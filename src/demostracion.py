import argparse
import json

import pandas as pd
import torch

from .datos import columnas_historial, leer_serie_diaria
from .modelo import PronosticoGRU, pronosticar


def demostrar(ruta_csv, ruta_modelo, fecha_objetivo=None):
    resultado, _ = pronostico_con_historial(ruta_csv, ruta_modelo, fecha_objetivo)
    return resultado


def pronostico_con_historial(ruta_csv, ruta_modelo, fecha_objetivo=None):
    paquete = torch.load(ruta_modelo, map_location="cpu", weights_only=True)
    config = paquete["config"]
    torch.set_num_threads(config["hilos_cpu"])
    diario, _ = leer_serie_diaria(ruta_csv, config)
    fecha = pd.Timestamp(fecha_objetivo) if fecha_objetivo else diario.index[-1] + pd.Timedelta(days=1)
    dias = config["historial_dias"]
    fechas = pd.date_range(end=fecha - pd.Timedelta(days=1), periods=dias)
    historia = diario["pm25"].reindex(fechas)
    observaciones = historia.dropna()
    if observaciones.empty:
        raise ValueError(f"No hay observaciones válidas en los {dias} días anteriores a {fecha:%Y-%m-%d}.")
    tabla = pd.DataFrame([historia.to_numpy()], columns=columnas_historial(dias))
    modelo = PronosticoGRU(config["ocultas"])
    modelo.load_state_dict(paquete["pesos"])
    valor = pronosticar(modelo.eval(), tabla, config, paquete["parametros"], paquete["con_mascara"])[0]
    observado = diario["pm25"].get(fecha)
    resultado = {"estacion": config["estacion"], "fecha_objetivo": fecha.strftime("%Y-%m-%d"),
            "modelo": paquete["modelo"], "dias_observados_en_ventana": len(observaciones),
            "pronostico_pm25": round(float(valor), 3), "persistencia_pm25": round(float(observaciones.iloc[-1]), 3),
            "observado_pm25_si_existe": None if pd.isna(observado) else round(float(observado), 3)}
    return resultado, historia


def mostrar(ruta_csv, ruta_modelo, fecha_objetivo, guardar=None):
    """Presenta un pronóstico retrospectivo y las mediciones que lo preceden."""
    import matplotlib.pyplot as plt

    resultado, historia = pronostico_con_historial(ruta_csv, ruta_modelo, fecha_objetivo)
    fecha = pd.Timestamp(resultado["fecha_objetivo"])
    observado = resultado["observado_pm25_si_existe"]
    prediccion = resultado["pronostico_pm25"]
    referencia = resultado["persistencia_pm25"]
    disponibles = resultado["dias_observados_en_ventana"]
    azul, verde, naranja = "#183951", "#00766c", "#bd4b19"
    gris = "#536779"

    def numero(valor):
        return "Sin dato" if valor is None else f"{valor:.2f}".replace(".", ",")

    error = None if observado is None else abs(observado - prediccion)
    indicadores = [("Pronóstico GRU", prediccion, verde), ("Observado", observado, naranja),
                   ("Persistencia", referencia, azul), ("Error absoluto GRU", error, azul)]
    fig, eje = plt.subplots(figsize=(11, 5.5), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.965, top=0.60, bottom=0.20)
    fig.text(0.06, 0.92, f"PM2.5 en San Juan de Lurigancho  ·  {fecha:%d/%m/%Y}",
             fontsize=18, weight="bold", color=azul)
    fig.text(0.06, 0.86, f"{resultado['modelo']}  ·  {disponibles} de {len(historia)} días previos con datos  ·  Valores en µg/m³",
             fontsize=11, color=gris)
    for i, (titulo, valor, color) in enumerate(indicadores):
        x = 0.06 + i * 0.235
        fig.text(x, 0.77, titulo, fontsize=11, color=gris)
        fig.text(x, 0.68, numero(valor), fontsize=21, weight="bold", color=color)

    posiciones = list(range(len(historia)))
    eje.set_facecolor("white")
    eje.set_axisbelow(True)
    eje.grid(axis="y", color="#e2e9ee")
    eje.spines[:].set_visible(False)
    eje.tick_params(colors=gris, length=0, pad=7)
    eje.bar(posiciones, historia.values, color="#6693b5", width=0.68)
    for i, valor in enumerate(historia):
        if pd.isna(valor):
            eje.text(i, 0.04, "×", transform=eje.get_xaxis_transform(), ha="center", color=gris, fontsize=15)
    objetivo = len(historia)
    eje.axvline(objetivo - 0.5, color=gris, linestyle=":", linewidth=1)
    eje.scatter(objetivo, prediccion, marker="D", s=85, color=verde, zorder=3)
    if observado is not None:
        eje.scatter(objetivo, observado, s=155, facecolors="none", edgecolors=naranja, linewidths=2, zorder=4)
    eje.set_ylim(bottom=0, top=max(historia.max(), prediccion, observado or 0, 1) * 1.15)
    eje.set_xticks(posiciones + [objetivo], [d.strftime("%d/%m") for d in [*historia.index, fecha]])
    eje.get_xticklabels()[-1].set_weight("bold")
    fig.text(0.06, 0.087, "Barras · Promedios previos del SENAMHI     × Día sin media válida", color=gris)
    fig.text(0.64, 0.087, "◆ Pronóstico", color=verde, weight="bold")
    fig.text(0.81, 0.087, "○ Observado", color=naranja, weight="bold")
    fig.text(0.06, 0.029, "La persistencia repite la última medición diaria disponible. El valor del día elegido solo se usa para evaluar.", color=gris)
    if guardar is None:
        plt.show()
    else:
        fig.savefig(guardar, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Carga pesos y emite un pronóstico con datos previos a la fecha objetivo.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--pesos", default="resultados/modelo_gru.pt")
    parser.add_argument("--fecha", help="Fecha objetivo AAAA-MM-DD. Por defecto, el día posterior al cierre del CSV.")
    args = parser.parse_args()
    print(json.dumps(demostrar(args.csv, args.pesos, args.fecha), ensure_ascii=False, indent=2))
