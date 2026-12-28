# Datos de entrada

Fuente: [SENAMHI, Monitoreo de los contaminantes del aire en Lima Metropolitana](https://www.datosabiertos.gob.pe/dataset/monitoreo-de-los-contaminantes-del-aire-en-lima-metropolitana-servicio-nacional-de). La ficha indica licencia Open Data Commons Attribution.

Descargar el recurso CSV de monitoreo. El programa lee `ESTACION`, `FECHA` (`AAAAMMDD`), `HORA` (`HHMMSS`) y `PM2_5`. El CSV de referencia pesa 68 501 558 bytes y su SHA-256 es `896ae8a106fb128460e81b3f58096f6b9c4d582ef28fffa46e5394c5875c40d4`. Al correr el proyecto se registra el hash del archivo que realmente se usó.

Conserva el CSV completo fuera del control de versiones. En local se indica su ubicación con `--csv`. En Colab se elige cuando el cuaderno de entrenamiento solicita cargarlo.

## Muestra para la demostración

[muestra_sjl.csv](muestra_sjl.csv) contiene 1.139 registros horarios originales de la estación SAN_JUAN_DE_LURIGANCHO del 15 de abril al 31 de mayo de 2024. Conserva las cuatro columnas de entrada, los duplicados y los campos vacíos de la fuente. El cuaderno aplica el mismo procesamiento del experimento. Entre el 2 y el 31 de mayo hay 26 fechas con pronóstico y promedio diario observado válido.

Para extraer la misma muestra desde la raíz del proyecto, ejecuta `python scripts/extraer_muestra.py "ruta/al/archivo.csv"` con el CSV completo original. La herramienta comprueba su huella contra el manifiesto. Ejecuta después `python scripts/generar_notebooks.py` para incorporar el CSV pequeño y los pesos a la demo.
