from pathlib import Path
import base64
import json
import textwrap
import zlib


RAIZ = Path(__file__).resolve().parents[1]


def markdown(identificador, texto):
    return {"id": identificador, "cell_type": "markdown", "metadata": {}, "source": texto.splitlines(keepends=True)}


def codigo(identificador, texto):
    return {"id": identificador, "cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": texto.splitlines(keepends=True)}


def incorporar(identificador, ruta):
    return codigo(identificador, f"%%writefile {ruta}\n" + (RAIZ / ruta).read_text(encoding="utf-8"))


def guardar(nombre, celdas):
    directorio = RAIZ / "notebooks"
    directorio.mkdir(exist_ok=True)
    cuaderno = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"}},
                "cells": celdas}
    (directorio / nombre).write_text(json.dumps(cuaderno, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


inicio = codigo("carpetas-colab", "from pathlib import Path\nPath('src').mkdir(exist_ok=True)\nPath('configs').mkdir(exist_ok=True)")
comunes = [inicio, incorporar("fuente-datos", "src/datos.py"), incorporar("fuente-gru", "src/modelo.py")]
guardar("01_entrenamiento_colab.ipynb", [
    markdown("introduccion", "# Pronóstico de PM2.5 con historiales incompletos\n\n"
             "Ejecuta en CPU y selecciona el CSV de monitoreo del SENAMHI. Las primeras celdas colocan el código en el entorno de Colab. "
             "La corrida completa entrena dos variantes de GRU con tres semillas.\n\n"
             "[Fuente del CSV](https://www.datosabiertos.gob.pe/dataset/monitoreo-de-los-contaminantes-del-aire-en-lima-metropolitana-servicio-nacional-de)"),
    *comunes, incorporar("fuente-experimento", "src/experimento.py"), incorporar("configuracion", "configs/experimento.json"),
    codigo("carga-y-ejecucion", """from google.colab import files
from src.experimento import ejecutar

archivos = files.upload()
nombres = [nombre for nombre in archivos if nombre.lower().endswith('.csv')]
if len(nombres) != 1:
    raise ValueError('Selecciona un CSV del SENAMHI.')
ruta_csv = nombres[0]
del archivos
resumen = ejecutar(ruta_csv, 'configs/experimento.json', 'resultados')"""),
    codigo("figuras-colab", """from IPython.display import Image, display
display(Image(filename='resultados/comparacion.png'))
display(Image(filename='resultados/curva_validacion.png'))"""),
    codigo("descarga", """import shutil
archivo_zip = shutil.make_archive('resultados_pm25', 'zip', 'resultados')
files.download(archivo_zip)"""),
])
def formulario(identificador, texto):
    celda = codigo(identificador, texto)
    celda["metadata"]["cellView"] = "form"
    return celda


def preparar_demo():
    # El cuaderno lleva una copia exacta de los archivos para funcionar sin acceso al repositorio.
    lineas = ['''#@title 1. Preparar la muestra y cargar los archivos del modelo
from pathlib import Path
import base64
import sys
import tempfile
import zlib

directorio = Path(tempfile.mkdtemp(prefix="pm25_"))
paquete = directorio / "pm25_demo"
paquete.mkdir()
(paquete / "__init__.py").touch()
sys.path.insert(0, str(directorio))
''']
    for nombre in ("datos.py", "modelo.py", "demostracion.py"):
        fuente = (RAIZ / "src" / nombre).read_text(encoding="utf-8")
        lineas.append(f"""(paquete / "{nombre}").write_text(r'''{fuente}''', encoding="utf-8")""")
    for ruta in ("data/muestra_sjl.csv", "resultados/modelo_gru.pt"):
        archivo = RAIZ / ruta
        datos = base64.b64encode(zlib.compress(archivo.read_bytes())).decode("ascii")
        bloque = "\n".join(textwrap.wrap(datos, width=96))
        lineas.append(f"""(directorio / "{archivo.name}").write_bytes(zlib.decompress(base64.b64decode('''
{bloque}
''')))""")
    lineas.append('''from pm25_demo.demostracion import mostrar
print("Muestra y modelo disponibles. El pronóstico se ejecuta en CPU.")''')
    return "\n".join(lineas)


guardar("02_demostracion_colab.ipynb", [
    markdown("introduccion", """# Pronóstico de PM2.5 en San Juan de Lurigancho

**Selecciona CPU y pulsa Ejecutar todas.** El cuaderno incluye el modelo entrenado y 1.139 registros horarios del 15 de abril al 31 de mayo de 2024. La GRU usa los 14 días anteriores a la fecha elegida para estimar el promedio diario de PM2.5.

Fuente de la muestra · [SENAMHI, monitoreo de contaminantes del aire en Lima Metropolitana](https://www.datosabiertos.gob.pe/dataset/monitoreo-de-los-contaminantes-del-aire-en-lima-metropolitana-servicio-nacional-de) · Open Data Commons Attribution."""),
    formulario("preparacion-demo", preparar_demo()),
    markdown("instrucciones", """### Probar otra fecha

Cambia **fecha** y pulsa ▶ en la celda de abajo. Prueba el **22 de mayo** y después el **31 de mayo de 2024** para comparar un día típico con un pico que el modelo subestima. El **24 de mayo** permite mostrar un pronóstico sin medición diaria válida para evaluarlo.

Para usar datos propios, activa **cargar_archivos** y selecciona un CSV horario del SENAMHI de la misma estación y periodo del estudio. También puedes añadir un archivo de pesos `.pt` del proyecto. La media diaria requiere al menos 18 horas válidas."""),
    formulario("inferencia", '''#@title 2. Consultar el pronóstico
fecha = "2024-05-22" #@param {type:"date"}
cargar_archivos = False #@param {type:"boolean"}

csv = directorio / "muestra_sjl.csv"
pesos = directorio / "modelo_gru.pt"
if cargar_archivos:
    from google.colab import files
    archivos = files.upload()
    entradas = [n for n in archivos if n.lower().endswith(".csv")]
    modelos = [n for n in archivos if n.lower().endswith(".pt")]
    if len(entradas) != 1 or len(modelos) > 1:
        raise ValueError("Selecciona un CSV y, si deseas, un único archivo .pt.")
    csv = entradas[0]
    if modelos:
        pesos = modelos[0]
    del archivos

try:
    mostrar(csv, pesos, fecha)
except ValueError as error:
    print(f"No se pudo calcular el pronóstico. {error}")
    print("Con la muestra incluida, elige una fecha del 2 al 31 de mayo de 2024.")'''),
])
