from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


def leer_configuracion(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def columnas_historial(dias):
    return [f"t-{i}" for i in range(dias, 0, -1)]


def leer_serie_diaria(ruta, config):
    columnas = ["ESTACION", "FECHA", "HORA", "PM2_5"]
    datos = pd.read_csv(ruta, usecols=columnas)
    filas_csv = len(datos)
    datos = datos.loc[datos["ESTACION"].eq(config["estacion"])].copy()
    filas_estacion = len(datos)
    datos["FECHA"] = pd.to_datetime(datos["FECHA"].astype("string"), format="%Y%m%d", errors="coerce")
    datos["HORA"] = pd.to_numeric(datos["HORA"], errors="coerce")
    datos["PM2_5"] = pd.to_numeric(datos["PM2_5"], errors="coerce")
    hora_valida = datos["HORA"].between(0, 230000) & datos["HORA"].mod(10000).eq(0)
    pm_valido = datos["PM2_5"].ge(0) & np.isfinite(datos["PM2_5"])
    periodo = datos["FECHA"].between(config["inicio_datos"], config["fin_datos"])
    horas = datos.loc[hora_valida & pm_valido & periodo]
    sin_copias = horas.drop_duplicates(["FECHA", "HORA", "PM2_5"])
    duplicados_conflictivos = sin_copias.duplicated(["FECHA", "HORA"], keep=False)
    horas = sin_copias.loc[~duplicados_conflictivos]
    diario = horas.groupby("FECHA")["PM2_5"].agg(promedio="mean", horas_validas="size")
    calendario = pd.date_range(config["inicio_datos"], config["fin_datos"], name="fecha")
    diario = diario.reindex(calendario)
    diario["horas_validas"] = diario["horas_validas"].fillna(0).astype(int)
    diario["pm25"] = diario["promedio"].where(diario["horas_validas"].ge(config["min_horas_por_dia"]))
    if not diario["pm25"].notna().any():
        raise ValueError("No quedaron días válidos para la estación y el periodo elegidos.")
    with Path(ruta).open("rb") as archivo:
        huella = hashlib.file_digest(archivo, "sha256").hexdigest()
    resumen = {
        "filas_csv": filas_csv,
        "filas_de_la_estacion": filas_estacion,
        "horas_con_medidas_conflictivas_excluidas": int(
            sin_copias.loc[duplicados_conflictivos, ["FECHA", "HORA"]].drop_duplicates().shape[0]
        ),
        "dias_validos": int(diario["pm25"].notna().sum()),
        "sha256_csv": huella,
    }
    return diario[["pm25", "horas_validas"]], resumen


def preparar_ventanas(diario, config):
    serie = diario["pm25"]
    dias = config["historial_dias"]
    historial = pd.DataFrame({f"t-{i}": serie.shift(i) for i in range(dias, 0, -1)})
    ventanas = historial.assign(
        observado=serie,
        dias_disponibles=historial.notna().sum(axis=1),
        persistencia=historial.ffill(axis=1).iloc[:, -1],
    )
    ventanas = ventanas.loc[ventanas["observado"].notna()].copy()
    inicio_val = pd.Timestamp(config["inicio_validacion"])
    inicio_test = pd.Timestamp(config["inicio_prueba"])
    ventanas["particion"] = np.select(
        [ventanas.index < inicio_val, ventanas.index < inicio_test],
        ["entrenamiento", "validacion"],
        default="prueba",
    )
    observados_train = ventanas.loc[ventanas["particion"].eq("entrenamiento"), "observado"]
    centro = float(observados_train.mean())
    escala = float(observados_train.std(ddof=0))
    if not np.isfinite(centro) or not np.isfinite(escala) or escala <= 0:
        raise ValueError("La serie de entrenamiento debe tener valores válidos y varianza positiva.")
    parametros = {
        "media": centro,
        "escala": escala,
        "mediana": float(observados_train.median()),
        "umbral_alto": float(observados_train.quantile(config["cuantil_alto"])),
    }
    ventanas["alto"] = ventanas["observado"].ge(parametros["umbral_alto"])
    return ventanas, parametros


def codificar_historial(tabla, config, parametros, con_mascara):
    observaciones = tabla[columnas_historial(config["historial_dias"])]
    relleno = observaciones.ffill(axis=1).fillna(parametros["mediana"])
    valores = ((relleno.to_numpy() - parametros["media"]) / parametros["escala"]).astype(np.float32)
    mascara = observaciones.notna().to_numpy(dtype=np.float32) if con_mascara else np.zeros_like(valores)
    return np.stack((valores, mascara), axis=-1)


def medir_cobertura(ventanas, dias):
    filas = []
    for particion, tabla in ventanas.groupby("particion", sort=False):
        alto = tabla["alto"]
        for criterio, disponibles in [(f"{dias} días completos", tabla["dias_disponibles"].eq(dias)),
                                       ("Al menos un día observado", tabla["dias_disponibles"].gt(0))]:
            filas.append({"particion": particion, "criterio": criterio,
                          "dias_validos": len(tabla), "pronosticos": int(disponibles.sum()),
                          "cobertura_pct": float(100 * disponibles.mean()),
                          "dias_altos_validos": int(alto.sum()),
                          "dias_altos_con_pronostico": int((alto & disponibles).sum())})
    return pd.DataFrame(filas)
