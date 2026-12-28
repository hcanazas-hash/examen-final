# Pronóstico de PM2.5 con historiales incompletos

Proyecto de Tópicos Especiales de Inteligencia Artificial, UNI FIIS. Estudio retrospectivo de una estación de San Juan de Lurigancho, Lima.

**Pregunta.** ¿Una GRU que recibe una marca de los días sin medición mejora el pronóstico del promedio de PM2.5 del día siguiente frente a persistencia y frente a la misma GRU sin esa información?

## Accesos de la versión v1.0-final

- [Ejecutar la demostración en Colab](https://colab.research.google.com/github/hcanazas-hash/examen-final/blob/v1.0-final/notebooks/02_demostracion_colab.ipynb). Incluye los pesos y la muestra de mayo de 2024.
- [Entrenar desde cero en Colab](https://colab.research.google.com/github/hcanazas-hash/examen-final/blob/v1.0-final/notebooks/01_entrenamiento_colab.ipynb). Requiere el CSV completo del SENAMHI.
- [Descargar los pesos de la GRU](https://raw.githubusercontent.com/hcanazas-hash/examen-final/v1.0-final/resultados/modelo_gru.pt).
- [Ver el video de respaldo](presentacion/Demo_PM25.mp4). Contiene las salidas del 22, 24 y 31 de mayo, con explicación en pantalla.

## Protocolo

1. Una media diaria requiere al menos 18 horas válidas. Se excluyen horas inválidas, valores negativos y observaciones horarias conflictivas. El calendario conserva los días faltantes.
2. El pronóstico del día `t` utiliza únicamente los 14 días anteriores. Se emite cuando hay al menos una media diaria válida en ese historial. La persistencia usa la última disponible.
3. Las GRU tienen la misma arquitectura, 16 unidades ocultas, y los mismos valores imputados. Dentro de cada ventana se arrastra hacia delante el último dato conocido. Al comienzo de una ventana sin valor previo se usa la mediana del entrenamiento. El segundo canal contiene el indicador de observación o un cero constante en la ablación. La media, escala, mediana y percentil 90 se calculan usando solo entrenamiento.
4. Los objetivos se separan por fecha. Entrenamiento entre 2015 y 2021, validación en 2022 y prueba entre enero de 2023 y mayo de 2024. En un pronóstico de validación o prueba se permite utilizar observaciones previas a la fecha objetivo, como ocurriría en un pronóstico de un día.
5. Se entrena con MSE y Adam, 80 épocas y semillas 7, 21 y 42. Se conserva el mejor punto de cada corrida por MAE de validación. La variante exportada tiene el menor MAE medio de validación y sus pesos corresponden a la mejor semilla de esa variante en validación.
6. Los tres métodos se comparan en las mismas fechas. Se reporta MAE y RMSE, con media y desviación estándar muestral entre semillas para la GRU. La cobertura se mide como días con pronóstico dividido entre días con objetivo válido. Se reportan historiales completos, incompletos y episodios altos según el percentil 90 del entrenamiento. El subgrupo alto se interpreta de forma descriptiva por su tamaño.

### Relación con el piloto

El piloto exigió 14 días completos y evaluó 129 fechas. Esas observaciones motivaron el estudio de faltantes. El periodo de prueba se traslapa con el del piloto, por lo que la nueva evaluación es retrospectiva y exploratoria en ese sentido. La prueba no se utiliza para elegir pesos ni ajustar hiperparámetros del nuevo protocolo. No se afirma representatividad para otras estaciones ni aptitud operativa para emitir alertas.

## Resultado registrado

En prueba, 263 de 266 días con promedio válido admitieron un pronóstico con ventanas incompletas, frente a 129 con la regla de ventana completa. En esas 263 fechas comunes, los MAE fueron 4,854 para persistencia, 4,432 para la GRU sin indicador y 4,422 para la GRU con indicador, en µg/m³. La diferencia entre las dos GRU fue pequeña. El archivo exportado contiene la variante sin indicador, seleccionada por validación. La corrida registrada tomó 49,0 s de entrenamiento y validación en CPU.

## Demostración en Colab

1. En [Colab](https://colab.research.google.com/), elige **Archivo → Subir cuaderno** y abre [02_demostracion_colab.ipynb](notebooks/02_demostracion_colab.ipynb).
2. Usa **CPU**, deja desmarcada la opción `cargar_archivos` y pulsa **Ejecutar todas**. El cuaderno lleva una copia del [CSV pequeño](data/muestra_sjl.csv) y de los [pesos de la GRU](resultados/modelo_gru.pt).
3. El panel muestra el 22 de mayo de 2024. La GRU pronostica 28,49 µg/m³ y la medición es 27,52 µg/m³. La persistencia toma el último promedio disponible, 22,54 µg/m³.
4. Cambia **fecha** a `2024-05-31` y ejecuta solo la última celda. La GRU estima 32,16 µg/m³ frente a 48,65 µg/m³ observados. Este caso ilustra la dificultad de anticipar picos. Para mostrar un día sin medición válida, elige `2024-05-24`.

El CSV de demostración cubre del 15 de abril al 31 de mayo de 2024. Para cargar otro CSV horario del mismo formato, estación y periodo del estudio, activa `cargar_archivos`. Puedes seleccionar a la vez pesos compatibles del proyecto. El modelo usa solo los 14 días anteriores. El dato de la fecha elegida sirve para evaluar el pronóstico.

## Reproducción del experimento completo

El [CSV del SENAMHI](data/README.md) se descarga por separado.

En **Colab**, abre `notebooks/01_entrenamiento_colab.ipynb`, selecciona CPU y ejecuta todas las celdas con el CSV completo del SENAMHI. Al final podrás descargar el ZIP de resultados.

En **local**, desde la raíz del proyecto, con Python 3.11 o 3.12:

```bash
python -m pip install -r requirements.txt
python -m src.experimento --csv "ruta/al/archivo.csv"
python -m src.demostracion --csv data/muestra_sjl.csv --pesos resultados/modelo_gru.pt --fecha 2024-05-22
```

El modo `--epocas-prueba 1 --salida resultados_prueba` permite comprobar la instalación sin sobrescribir el experimento. El manifiesto identifica cualquier corrida que use ese modo como prueba técnica.

| Archivo en `resultados/` | Contenido |
| --- | --- |
| `resumen_metricas.csv` | MAE y RMSE generales y por subgrupo |
| `cobertura.csv` | Días válidos, utilizables y altos por partición |
| `predicciones_prueba.csv` y `mayores_errores.csv` | Evidencia para analizar predicciones y errores |
| `validacion_y_tiempos.csv` e `historial_entrenamiento.csv` | Época seleccionada, coste y evolución por semilla |
| `comparacion.pdf` y `curva_validacion.pdf` | Figuras reproducibles |
| `modelo_gru.pt` y `manifiesto.json` | Pesos, configuración, procedencia y versiones |

La configuración está en `configs/experimento.json`. Para regenerar los cuadernos, ejecuta `python scripts/generar_notebooks.py` después de preparar la muestra y los pesos.

### Tiempo por modelo

La Tabla III del artículo resume el tiempo de ajuste y validación de 80 épocas por semilla. En CPU, la GRU sin indicador acumuló 23,66 s y la GRU con indicador 23,39 s. La persistencia no requiere entrenamiento. El ciclo completo tomó 48,97 s, incluidos 1,92 s fuera de los cronómetros individuales. Estos tiempos dependen del equipo. Para calcular las medias, desviaciones estándar muestrales y totales de la corrida guardada, ejecuta desde la raíz del proyecto

```bash
python -c "import pandas as pd; t = pd.read_csv('resultados/validacion_y_tiempos.csv'); print(t.groupby('modelo', sort=False)['segundos_ajuste'].agg(['count', 'mean', 'std', 'sum']).round(2))"
```

## Cómo reproducir las tablas y figuras del artículo

El comando de entrenamiento genera la tabla I y la tabla II en `resultados/resumen_metricas.csv`. Para la primera, usa las filas del grupo `todas`. Para la segunda, usa los otros tres grupos. El comando anterior resume la tabla III. El manifiesto registra la duración total del ciclo de ajuste y validación. Los tiempos son propios de la ejecución de referencia.

La figura 1 es un diagrama en LaTeX de la arquitectura definida en `src/modelo.py`. El entrenamiento produce la curva de la figura 2. El siguiente comando genera la figura 3, contrasta la demo con las fechas de mayo y muestra el error del modelo exportado.

```bash
python scripts/evidencia.py
```

La GRU guardada obtuvo un MAE de 4,452 µg/m³, mientras que la media de sus tres semillas fue 4,432 µg/m³. El modelo individual tuvo menor error absoluto que la persistencia en 145 de 263 fechas y subestimó los siete casos altos.

## Material de la sustentación

- [Artículo IEEE](articulo/Articulo_PM25.pdf) y [fuente LaTeX](articulo/Articulo_PM25.tex). Para recompilar, ejecuta `tectonic Articulo_PM25.tex` desde `articulo/`. La bibliografía y las figuras se incluyen en el proyecto.
- [Diapositivas en PDF](presentacion/Exposicion_PM25.pdf) con los resultados de la corrida de referencia.
- [Manual de sustentación](presentacion/Manual_de_sustentacion.pdf) con tiempos de exposición y preguntas de práctica.
