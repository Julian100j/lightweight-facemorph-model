# Entrenamiento piloto de un alumno compacto para ocho regiones

El piloto entrenó una cabeza lineal de 128 dimensiones por destilación de embeddings. Las convoluciones preentrenadas de MobileFaceNet permanecen congeladas. Los objetivos de entrenamiento proceden del modelo profesor sobre el rostro completo. El alumno recibe la máscara de ocho regiones. Se usan 64, 80 y 96 píxeles como candidatos de resolución y regularizaciones ridge 0,1, 1, 10 y 100. La proyección se inicializa a partir de la cabeza preentrenada y aprende una corrección regularizada.

La reducción real de operaciones proviene de bajar la resolución de entrada y reemplazar la cabeza original de 512 dimensiones. La cabeza se entrenó mediante solución de mínimos cuadrados regularizados. Este ensayo no ajusta todos los filtros de la red por retropropagación.

Un primer ajuste que sustituyó la cabeza sin conservar sus pesos previos obtuvo alrededor de 80 % y 86 % en validación para 64 y 80 píxeles. Se detuvo antes de evaluar el conjunto de prueba. Esta evidencia motivó conservar la proyección preentrenada como prior en el siguiente ajuste.

## Datos y selección

Se reservaron 317 identidades con al menos dos imágenes que no habían participado en las comparaciones de desarrollo anteriores. La semilla 20261103 asignó esas identidades a validación y prueba. Las identidades restantes aportaron hasta 4.500 fotos para entrenar la proyección. Las particiones son disjuntas por identidad. El profesor conserva su preentrenamiento externo.

- Fotos utilizables de entrenamiento — 4399.
- Fotos utilizables de validación — 640.
- Fotos utilizables de prueba — 799.
- Pares de validación — 1160.
- Pares de prueba — 1006.

Los pares se generaron por identidad con un máximo de diez pares positivos por persona y el mismo número de negativos. La preparación conserva las fotos con rostro, malla y ocho regiones válidas. Los fallos están registrados en preparacion.csv.

Los hiperparámetros y umbrales se seleccionaron en validación. El criterio predefinido buscó una reducción de pipeline de al menos 25 % y una caída de exactitud máxima de un punto porcentual. Entre candidatos elegibles se selecciona la mayor exactitud balanceada. Si ninguno cumple, se registra el candidato de mayor exactitud y se reporta el incumplimiento. Solo el candidato seleccionado se evaluó en prueba.

Candidato seleccionado — entrada 96 × 96, regularización 0.1.

## Evaluación reservada

| Medida | Profesor, rostro completo | Alumno, ocho regiones |
|---|---:|---:|
| Exactitud | 99.70% | 96.72% |
| F1 | 0.9970 | 0.9674 |
| Recall/TAR | 0.9960 | 0.9722 |
| FAR | 0.0020 | 0.0378 |
| FRR | 0.0040 | 0.0278 |
| ROC AUC | 1.0000 | 0.9935 |
| TP / FP / FN / TN | 501 / 1 / 2 / 502 | 489 / 19 / 14 / 484 |
| Preparación de tensor + inferencia, mediana ms | 18.674 | 13.071 |
| Pipeline estimado, ms | 31.773 | 26.917 |
| Archivo ONNX, MB decimales | 13.616 | 8.360 |
| MACs Conv/Gemm, millones | 440.445 | 322.707 |

Reducción estimada del pipeline — 15.28%.
Reducción de MACs Conv/Gemm — 26.73%.
Reducción de tamaño de archivo — 38.60%.
Caída de exactitud — 2.98 puntos porcentuales.
Cumple el objetivo predefinido del piloto — False.

## Alcance

La latencia de reconocimiento se midió con OpenCV configurado con un hilo y diez inferencias de calentamiento sobre hasta 200 fotos de prueba. La estimación del pipeline suma la mediana de preparación y la mediana de reconocimiento. Excluye lectura de disco y exportación de evidencia. Los MACs contabilizan Conv y Gemm del grafo ONNX. No incluyen activaciones, normalización, detección ni Face Mesh.

La prueba usa una partición propia por identidad dentro de LFW y no el benchmark oficial de diez pliegues. El rendimiento se refiere al subconjunto con preparación válida. Falta evaluar memoria de ejecución, repetir tiempos bajo carga controlada y validar asistencia en el escenario de la tesis.

Las métricas determinan si este candidato puede sustituir a la línea base. Una reducción de cómputo con pérdida grande de reconocimiento exige continuar el entrenamiento con un conjunto más amplio de identidades.

## Archivos

- protocolo_predefinido.json y particion_predefinida.csv fijan criterios y particiones.
- validacion_candidatos.csv registra los doce candidatos.
- seleccion_congelada.json identifica el candidato seleccionado antes de evaluar prueba.
- decisiones_alumno8.csv y decisiones_baseline_completo.csv permiten auditar cada par.
- resultado_con_operaciones.json contiene el resumen completo.
- Los modelos ONNX y las entradas se conservan localmente en la carpeta de resultados.

## Reproducción

```powershell
python -m scripts.fase_03_mobilefacenet.entrenar_compacto8 --datos datos/lfw --modelo models/mobilefacenet/w600k_mbf.onnx --blazeface models/blaze_face_full_range_sparse.tflite --facemesh models/face_landmarker.task --salida resultados/fase_03_mobilefacenet/entrenamiento_nuevo --max-entrenamiento 4500
```
