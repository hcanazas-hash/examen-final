import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .datos import leer_configuracion, leer_serie_diaria, medir_cobertura, preparar_ventanas
from .modelo import ajustar, pronosticar


def evaluar(prueba, predicciones, dias):
    real = prueba["observado"].to_numpy()
    completos = prueba["dias_disponibles"].eq(dias).to_numpy()
    grupos = {"todas": np.ones(len(prueba), dtype=bool), "historial_completo": completos,
              "historial_incompleto": ~completos, "pm25_alto": prueba["alto"].to_numpy()}
    filas = []
    for (nombre, semilla), pred in predicciones.items():
        for grupo, mascara in grupos.items():
            errores = (pred - real)[mascara]
            filas.append({"modelo": nombre, "semilla": semilla, "grupo": grupo, "n": len(errores),
                          "mae": float(np.abs(errores).mean()) if len(errores) else np.nan,
                          "rmse": float(np.sqrt(np.square(errores).mean())) if len(errores) else np.nan})
    return pd.DataFrame(filas)


def graficar(salida, metricas, historial):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    principal = metricas.loc[metricas["grupo"].eq("todas")]
    nombres = ["Persistencia", "GRU sin máscara", "GRU con máscara"]
    resumen = principal.groupby("modelo")[["mae", "rmse"]].agg(["mean", "std"]).reindex(nombres)
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for eje, metrica in zip(ejes, ("mae", "rmse")):
        medias = resumen[(metrica, "mean")]
        eje.bar(nombres, medias, yerr=resumen[(metrica, "std")].fillna(0), capsize=4,
                color=["#6b7280", "#3978a8", "#147d77"])
        eje.set_ylabel(f"{metrica.upper()} (µg/m³)")
        eje.tick_params(axis="x", labelrotation=12)
    fig.suptitle(f"Pronóstico de PM2.5 en {int(principal['n'].iloc[0])} fechas comunes")
    fig.savefig(salida / "comparacion.png", dpi=180)
    fig.savefig(salida / "comparacion.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.3), layout="constrained")
    for nombre, filas in historial.groupby("modelo", sort=False):
        curva = filas.groupby("epoca")["mae_validacion"].mean()
        ax.plot(curva.index, curva, label=nombre)
    ax.set(xlabel="Época", ylabel="MAE medio de validación (µg/m³)")
    ax.legend()
    fig.savefig(salida / "curva_validacion.png", dpi=180)
    fig.savefig(salida / "curva_validacion.pdf")
    plt.close(fig)


def ejecutar(ruta_csv, ruta_config, ruta_salida, epocas_prueba=None):
    config = leer_configuracion(ruta_config)
    if epocas_prueba is not None:
        if epocas_prueba < 1:
            raise ValueError("Las épocas de prueba deben ser positivas.")
        config["epocas"] = epocas_prueba
    torch.set_num_threads(config["hilos_cpu"])
    salida = Path(ruta_salida)
    salida.mkdir(parents=True, exist_ok=True)
    diario, procedencia = leer_serie_diaria(ruta_csv, config)
    ventanas, parametros = preparar_ventanas(diario, config)
    dias = config["historial_dias"]
    cobertura = medir_cobertura(ventanas, dias)
    disponibles = ventanas.loc[ventanas["dias_disponibles"].gt(0)]
    train, val, test = (disponibles.loc[disponibles["particion"].eq(parte)]
                        for parte in ("entrenamiento", "validacion", "prueba"))
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("Se necesitan ventanas de entrenamiento, validación y prueba.")
    print(f"{config['estacion']}: {len(train)} ventanas de entrenamiento, {len(val)} de validación y {len(test)} de prueba.", flush=True)
    print(cobertura.loc[cobertura['particion'].eq('prueba')].to_string(index=False), flush=True)

    corridas, filas_historial, filas_tiempo = {}, [], []
    inicio = perf_counter()
    for nombre, con_mascara in (("GRU sin máscara", False), ("GRU con máscara", True)):
        for semilla in config["semillas"]:
            modelo, curva, epoca, mae, segundos = ajustar(train, val, config, parametros, con_mascara, semilla)
            corridas[(nombre, semilla)] = (modelo, con_mascara, mae)
            filas_historial.extend({"modelo": nombre, "semilla": semilla, **fila} for fila in curva)
            filas_tiempo.append({"modelo": nombre, "semilla": semilla, "epoca_elegida": epoca,
                                 "mae_validacion": mae, "segundos_ajuste": segundos})
            print(f"{nombre}, semilla {semilla}: MAE val {mae:.3f}, época {epoca}, {segundos:.1f} s", flush=True)
    segundos_total = perf_counter() - inicio

    # Sellar la selección usando validación antes de calcular métricas de prueba.
    ajustes = pd.DataFrame(filas_tiempo)
    ranking = ajustes.groupby("modelo")["mae_validacion"].mean().sort_values()
    nombre_elegido = ranking.index[0]
    mejor_fila = ajustes.loc[ajustes["modelo"].eq(nombre_elegido)].sort_values(["mae_validacion", "semilla"]).iloc[0]
    semilla_elegida = int(mejor_fila["semilla"])
    modelo_elegido, usa_mascara, mejor_mae = corridas[(nombre_elegido, semilla_elegida)]
    torch.save({"pesos": modelo_elegido.state_dict(), "config": config, "parametros": parametros,
                "modelo": nombre_elegido, "con_mascara": usa_mascara, "semilla": semilla_elegida,
                "mae_validacion": mejor_mae, "epoca": int(mejor_fila["epoca_elegida"])}, salida / "modelo_gru.pt")

    predicciones = {("Persistencia", ""): test["persistencia"].to_numpy()}
    for clave, (modelo, con_mascara, _) in corridas.items():
        predicciones[clave] = pronosticar(modelo, test, config, parametros, con_mascara)
    metricas = evaluar(test, predicciones, dias)
    resumen = metricas.groupby(["grupo", "modelo"], as_index=False, sort=False).agg(
        n=("n", "first"), mae_media=("mae", "mean"), mae_sd=("mae", "std"),
        rmse_medio=("rmse", "mean"), rmse_sd=("rmse", "std"))
    detalle = test[["observado", "dias_disponibles", "alto"]].copy()
    for (nombre, semilla), pred in predicciones.items():
        detalle[f"{nombre} {semilla}".strip()] = pred
    detalle["pronostico_modelo_exportado"] = predicciones[(nombre_elegido, semilla_elegida)]
    detalle["error_absoluto_modelo_exportado"] = (detalle["pronostico_modelo_exportado"] - detalle["observado"]).abs()

    diario.to_csv(salida / "serie_diaria.csv")
    detalle.to_csv(salida / "predicciones_prueba.csv")
    detalle.nlargest(5, "error_absoluto_modelo_exportado").to_csv(salida / "mayores_errores.csv")
    cobertura.to_csv(salida / "cobertura.csv", index=False)
    metricas.to_csv(salida / "metricas_por_corrida.csv", index=False)
    resumen.to_csv(salida / "resumen_metricas.csv", index=False)
    ajustes.to_csv(salida / "validacion_y_tiempos.csv", index=False)
    historial = pd.DataFrame(filas_historial)
    historial.to_csv(salida / "historial_entrenamiento.csv", index=False)
    manifiesto = {"modo": "prueba técnica" if epocas_prueba is not None else "experimento",
                  "config": config, "datos": procedencia, "normalizacion_y_umbral": parametros,
                  "modelo_exportado": {"variante": nombre_elegido, "semilla": semilla_elegida,
                                        "epoca": int(mejor_fila["epoca_elegida"]), "mae_val": mejor_mae},
                  "entorno": {"python": platform.python_version(), "torch": str(torch.__version__),
                             "numpy": np.__version__, "pandas": pd.__version__, "cpu": platform.processor() or platform.machine(),
                             "hilos_cpu": torch.get_num_threads(), "horas_gpu": 0},
                  "segundos_ajuste_y_validacion": segundos_total}
    (salida / "manifiesto.json").write_text(json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8")
    graficar(salida, metricas, historial)
    print(f"\nUmbral alto del entrenamiento: {parametros['umbral_alto']:.2f} µg/m³")
    print(resumen.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="—"))
    print(f"Ajuste y validación en CPU: {segundos_total:.1f} s. Salidas: {salida.resolve()}")
    return resumen


def cli():
    parser = argparse.ArgumentParser(description="Evalúa el pronóstico de PM2.5 con historiales incompletos.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--config", default="configs/experimento.json")
    parser.add_argument("--salida", default="resultados")
    parser.add_argument("--epocas-prueba", type=int, help="Reduce las épocas exclusivamente para pruebas técnicas.")
    argumentos = parser.parse_args()
    ejecutar(argumentos.csv, argumentos.config, argumentos.salida, argumentos.epocas_prueba)


if __name__ == "__main__":
    cli()
