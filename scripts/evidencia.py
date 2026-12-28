"""Reproduce la figura de la demo y comprueba los resultados citados."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.demostracion import demostrar, mostrar


def comprobar():
    resultados = RAIZ / "resultados"
    muestra = RAIZ / "data/muestra_sjl.csv"
    pesos = resultados / "modelo_gru.pt"
    tabla = pd.read_csv(resultados / "predicciones_prueba.csv")
    mayo = tabla[tabla.fecha.str.startswith("2024-05")]
    for fila in mayo.itertuples():
        caso = demostrar(muestra, pesos, fila.fecha)
        if abs(caso["pronostico_pm25"] - fila.pronostico_modelo_exportado) > 0.001:
            raise ValueError(f"El pronóstico del {fila.fecha} difiere del registro.")
    print("Fechas reproducidas en mayo", len(mayo))
    error_referencia = (tabla.Persistencia - tabla.observado).abs()
    print("Días con menor error de la GRU exportada", (tabla.error_absoluto_modelo_exportado < error_referencia).sum())
    print("MAE del modelo exportado", tabla.error_absoluto_modelo_exportado.mean())
    print("Días altos con subestimación", (tabla.alto & (tabla.pronostico_modelo_exportado < tabla.observado)).sum())
    for dia in ("22", "24", "31"):
        fecha = "2024-05-" + dia
        print(demostrar(muestra, pesos, fecha))
    mostrar(muestra, pesos, "2024-05-22", guardar=resultados / "demo_mayo.png")


if __name__ == "__main__":
    comprobar()
