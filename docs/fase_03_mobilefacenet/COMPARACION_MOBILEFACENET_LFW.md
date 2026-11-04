# MobileFaceNet — comparación de rostro completo, 4 y 8 regiones

Se ejecutó verificación 1:1 con MobileFaceNet preentrenado, checkpoint w600k_mbf.onnx de InsightFace Buffalo S v0.7. El modelo ocupa 13.62 MB y devuelve embeddings de 512 valores.

## Preparación y corrección de selección

El ensayo inicial obtuvo 98,6 % de exactitud, pero la inspección visual encontró selección del acompañante en imágenes con varios rostros. La nueva preparación aplica BlazeFace Full Range Sparse (confianza 0,50), selecciona el candidato más próximo al centro de la imagen LFW, amplía la caja un 30 % y ejecuta Face Landmarker con confianza 0,30. Los cinco puntos de alineación se estiman sobre ese rostro. Se revisaron visualmente los casos señalados de Carla Del Ponte y Dennis Powell, que ahora contienen el sujeto central.

Los criterios se aplicaron a todas las fotos antes de calcular los embeddings. Las etiquetas de identidad proceden de LFW. La selección central es una regla geométrica y requiere revisión en escenas donde el sujeto etiquetado no sea central.

- Fotos requeridas por los pares de desarrollo — 4992.
- Fotos alineadas — 4956.
- Fotos con ocho regiones disponibles — 4866.
- Pares de ajuste comunes — 2095/2200.
- Pares de prueba comunes — 944/1000.

Las tres variantes utilizan exactamente los mismos pares comunes. Se excluyeron los pares con una imagen sin entrada válida. La cobertura respecto a los pares originales se reporta por separado de la exactitud condicionada a una entrada válida. Los umbrales se seleccionaron exclusivamente con pairsDevTrain.txt, maximizando la exactitud balanceada. pairsDevTest.txt se reservó para evaluación. Los conjuntos se comprobaron disjuntos por imagen. Se usa el protocolo de desarrollo de LFW, no el ensayo oficial de diez pliegues.

## Entradas comparadas

Todas las entradas son RGB de 112 × 112 y normalizadas a [-1, 1]. Cada imagen pasa una vez por MobileFaceNet. La variante de cuatro regiones conserva los píxeles pertenecientes a la unión de las cajas de ojos, cejas, nariz y boca. La variante de ocho regiones agrega frente, ambos pómulos y mentón. Los demás píxeles reciben el valor RGB 128. Las cajas se derivan de los mismos landmarks transformados y conservan su ubicación espacial.

Este diseño de máscaras se eligió para obtener una entrada por rostro y conservar la geometría facial. El modelo mantiene las mismas dimensiones, pesos y operaciones en los tres ensayos. La máscara por sí sola no reduce los cálculos internos de la CNN. Se evalúa el efecto de cambiar la información de entrada sobre un modelo preentrenado.

## Resultados sobre los pares comunes

| Entrada | Exactitud | Precisión | Recall/TAR | F1 | FAR | FRR | ROC AUC | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| completo | 0.9936 | 1.0000 | 0.9873 | 0.9936 | 0.0000 | 0.0127 | 0.9965 | 465 / 0 / 6 / 473 |
| regiones4 | 0.9735 | 0.9705 | 0.9766 | 0.9735 | 0.0296 | 0.0234 | 0.9960 | 460 / 14 / 11 / 459 |
| regiones8 | 0.9915 | 0.9957 | 0.9873 | 0.9915 | 0.0042 | 0.0127 | 0.9967 | 465 / 2 / 6 / 471 |

## Tiempos medidos en este equipo

OpenCV se ejecutó con un hilo configurado y diez inferencias de calentamiento. El orden de las variantes se alternó aleatoriamente por imagen con semilla 42. La columna pipeline suma detección, malla, alineación, construcción de la entrada, normalización y embedding. Excluye lectura de disco, exportación de evidencia y creación de modelos. Se reutiliza el tiempo de preparación común por imagen en las tres estimaciones.

| Entrada | Forward mediana (ms) | Construir máscara mediana (ms) | Pipeline mediana (ms) | Pipeline P95 (ms) |
|---|---:|---:|---:|---:|
| completo | 18.450 | 0.000 | 32.898 | 39.114 |
| regiones4 | 18.448 | 1.355 | 34.345 | 40.812 |
| regiones8 | 18.449 | 1.560 | 34.583 | 41.141 |

## Interpretación y límites

La mayor exactitud observada corresponde a completo (99.36%). Las diferencias se interpretan en este conjunto de desarrollo y con este checkpoint. Los resultados de variantes enmascaradas describen adaptación de entradas sin reentrenamiento. No se ha entrenado una red nueva en esta fase.

En este ensayo, ocho regiones obtuvieron 99.15% frente a 99.36% con el rostro completo. La diferencia de medianas del pipeline fue 1.685 ms. El rostro completo conserva la mejor referencia observada de exactitud y latencia. Las ocho regiones quedan como variante exploratoria para evaluar adaptación o entrenamiento posterior.

Los intervalos de Wilson de exactitud se incluyen en comparacion.json como referencia aproximada. Los pares comparten identidades y algunas imágenes, por lo que esos intervalos no capturan toda la dependencia estadística. Las métricas registradas no incluyen mediciones de memoria por variante ni una validación de asistencia estudiantil.

## Evidencias y trazabilidad

- comparacion.json y comparacion.csv contienen métricas, umbrales y tiempos.
- decisiones_completo.csv, decisiones_regiones4.csv y decisiones_regiones8.csv contienen todas las decisiones.
- preparacion_por_imagen.csv registra coordenadas, candidatos, fallos y áreas de las regiones.
- tiempos_por_imagen.csv registra las latencias individuales.
- auditoria contiene foto original, selección, rostro alineado y las dos máscaras.
- evidencias contiene ejemplos de aciertos y errores de cada variante.

## Reproducción

```powershell
python -m scripts.fase_03_mobilefacenet.comparar_variantes_mobilefacenet --datos datos/lfw --blazeface models/blaze_face_full_range_sparse.tflite --facemesh models/face_landmarker.task --modelo models/mobilefacenet/w600k_mbf.onnx --salida resultados/fase_03_mobilefacenet/comparacion_nueva
```

La carpeta de salida debe ser nueva para conservar las ejecuciones anteriores.

## Fuentes

- Checkpoint oficial — https://github.com/deepinsight/insightface/releases/tag/v0.7
- Normalización de InsightFace — https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/arcface_onnx.py
- Archivos LFW y hashes — https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py

SHA-256 del modelo — 9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f.
