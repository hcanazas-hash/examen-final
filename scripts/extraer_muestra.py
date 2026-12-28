"""Extrae los registros horarios originales utilizados en la demostración."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


RAIZ = Path(__file__).resolve().parents[1]


def extraer(ruta):
    manifiesto = json.loads((RAIZ / "resultados/manifiesto.json").read_text(encoding="utf-8"))
    with ruta.open("rb") as archivo:
        if hashlib.file_digest(archivo, "sha256").hexdigest() != manifiesto["datos"]["sha256_csv"]:
            raise ValueError("El CSV difiere del usado en el experimento registrado.")
    columnas = ["ESTACION", "FECHA", "HORA", "PM2_5"]
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        filas = [fila for fila in csv.DictReader(archivo)
                 if fila["ESTACION"] == manifiesto["config"]["estacion"]
                 and "20240415" <= fila["FECHA"] <= "20240531"]
    if not filas:
        raise ValueError("No hay registros para el intervalo de la demostración.")
    destino = RAIZ / "data/muestra_sjl.csv"
    with destino.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas, extrasaction="ignore", lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"{len(filas)} registros en {destino}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    extraer(parser.parse_args().csv)
