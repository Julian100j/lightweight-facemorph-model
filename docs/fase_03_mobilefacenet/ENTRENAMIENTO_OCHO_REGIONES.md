# Entrenamiento y optimización del pipeline de ocho regiones

Se entrenó una corrección de la cabeza de MobileFaceNet por destilación usando el rostro completo como profesor y la máscara de ocho regiones como entrada. La resolución final se conserva en 112 × 112 y el embedding en 512 dimensiones. Las capas convolucionales preentrenadas permanecieron congeladas.

La cabeza se entrenó con mínimos cuadrados regularizados sobre 4.399 imágenes utilizables. Se compararon regularizaciones 0,1, 1, 10 y 100 en validación. La seleccionada fue 0.1, con exactitud de validación 99.57%. El error cuadrático de entrenamiento pasó de 0.318430 a 0.115131.

Se calibró después una versión INT8 QDQ por canal para Conv/Gemm usando 256 imágenes del conjunto de entrenamiento. La exportación se convirtió a opset 13 y se comprobó su equivalencia FP32 antes de cuantizar. El error de versión encontrado en una primera exportación se corrigió en el script reproducible.

## Datos y alcance

Las identidades de entrenamiento, validación y prueba son disjuntas. La partición original reservó 317 identidades con varias fotos que no aparecieron en los pares de desarrollo de la comparación anterior. Después de preparar las imágenes, se utilizaron 640 fotos de validación y 799 de prueba, con 1.160 y 1.006 pares balanceados respectivamente.

El intento compacto previo de 96 píxeles obtuvo 96,72 % de exactitud y 15,3 % de ahorro de pipeline. No cumplió el criterio de pérdida máxima de un punto porcentual y ahorro mínimo del 25 %. El cambio a entrenamiento a 112 píxeles y cuantización se decidió después de ese ensayo. Por ello, la evaluación de esta adaptación sobre las mismas identidades de prueba es exploratoria. Se necesita una evaluación independiente posterior para confirmar la selección. Los umbrales y regularizaciones de esta adaptación se ajustaron exclusivamente en validación.

Las métricas se refieren a pares con preparación válida. La cobertura de los intentos de detección y malla se conserva en preparacion.csv del piloto. El profesor conserva su preentrenamiento externo y este estudio no audita el solapamiento de identidades con ese preentrenamiento.

## Resultados exploratorios con el mismo motor CPU

| Configuración | Exactitud | F1 | FAR | FRR | Errores | Reconocimiento mediana ms | Pipeline estimado ms | ONNX MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| completo_fp32 | 99.70% | 0.9970 | 0.0020 | 0.0040 | 3 | 8.710 | 21.809 | 13.616 |
| ocho_sin_ajuste_fp32 | 99.40% | 0.9941 | 0.0119 | 0.0000 | 6 | 8.742 | 22.588 | 13.616 |
| ocho_entrenado_fp32 | 99.90% | 0.9990 | 0.0020 | 0.0000 | 1 | 8.676 | 22.521 | 13.604 |
| ocho_entrenado_int8 | 98.51% | 0.9851 | 0.0159 | 0.0139 | 15 | 24.130 | 37.976 | 3.668 |

## Carga y precisión

La candidata conservada es ocho_entrenado_fp32. Obtuvo 99.90% de exactitud. Su pipeline estimado tarda 22.521 ms frente a 31.367 ms del rostro completo con OpenCV, una reducción del 28.20%. Con el mismo motor ONNX Runtime, el rostro completo tarda 21.809 ms. El ahorro frente al sistema anterior procede del cambio de motor. La entrada de ocho regiones agrega preparación.

La versión INT8 se conserva como ensayo rechazado. Redujo el tamaño del archivo, pero perdió exactitud y fue más lenta en este equipo.

Las siguientes cifras corresponden al ensayo INT8, no al candidato FP32 conservado.

- Reducción del tamaño ONNX respecto al original FP32 — 73.06%.
- Reducción de tiempo de reconocimiento con el mismo motor — -177.04%.
- Reducción estimada del pipeline con el mismo motor — -74.13%.
- Reducción estimada frente al pipeline anterior con OpenCV — -21.07%.
- Diferencia de exactitud frente a rostro completo FP32 — -1.19 puntos porcentuales.
- Cumple el criterio del piloto de 25 % de ahorro de pipeline y pérdida máxima de 1 pp con el mismo motor — False.

El ahorro frente a OpenCV combina cambio de motor y cuantización. La comparación dentro de ONNX Runtime distingue el beneficio de la variante INT8. El número de operaciones Conv/Gemm se mantiene al conservar resolución y convoluciones. Cambian la precisión aritmética de las operaciones cuantizadas, el tamaño de los pesos y el tiempo observado.

ONNX Runtime se configuró con CPUExecutionProvider y un hilo. Se usaron diez inferencias de calentamiento y hasta 200 fotos para latencia. El reconocimiento incluye redimensionado, normalización y llamada de inferencia. El pipeline se estima sumando medianas de preparación y reconocimiento. La preparación incluye BlazeFace, Face Mesh, alineación y, cuando corresponde, construcción de máscara. Se excluyen carga del archivo, escritura de imágenes y creación de sesiones. Estas mediciones no son un benchmark de webcam ni una medida de memoria RAM de producción.

Las diferencias de exactitud provienen de un número pequeño de pares y no demuestran superioridad estadística. Los nombres en la evidencia son etiquetas del dataset. El ensayo mide verificación 1:1.

## Reproducción

Instalar el entorno base y requirements-entrenamiento.txt. Primero ejecutar entrenar_compacto8 para crear las particiones y el archivo entradas.npz. La preparación y las particiones del piloto se reutilizan en entrenar_compacto8_con_prior y entrenar_y_cuantizar8. Estos scripts exigen carpetas de salida nuevas y conservan sus parámetros y decisiones por par.

```powershell
python -m pip install -r requirements-entrenamiento.txt
python -m scripts.fase_03_mobilefacenet.entrenar_compacto8 --datos datos/lfw --modelo models/mobilefacenet/w600k_mbf.onnx --blazeface models/blaze_face_full_range_sparse.tflite --facemesh models/face_landmarker.task --salida resultados/fase_03_mobilefacenet/preparacion_nueva --max-entrenamiento 4500 --solo-preparar
python -m scripts.fase_03_mobilefacenet.entrenar_compacto8_con_prior --cache resultados/fase_03_mobilefacenet/preparacion_nueva --modelo models/mobilefacenet/w600k_mbf.onnx --salida resultados/fase_03_mobilefacenet/profesor_nuevo --solo-profesor
python -m scripts.fase_03_mobilefacenet.entrenar_y_cuantizar8 --cache resultados/fase_03_mobilefacenet/preparacion_nueva --referencia resultados/fase_03_mobilefacenet/profesor_nuevo --modelo models/mobilefacenet/w600k_mbf.onnx --salida resultados/fase_03_mobilefacenet/adaptacion_nueva
```

Los archivos principales del resultado son resultado_final.json, validacion_adaptacion.csv, seleccion_adaptacion.json, decisiones_*.csv, el modelo FP32 seleccionado y adaptado8_112_int8_v13.onnx. El checkpoint base y la candidata FP32 se publican en models/mobilefacenet. Las tablas están en [tablas/adaptacion_112](tablas/adaptacion_112/). Los datos, las imágenes y los checkpoints de ensayos rechazados se mantienen localmente.

SHA-256 del modelo INT8 — ba907be58cb5053804f091e5fd43d35da8a5da94aaa3816e91a7368904305fea.
