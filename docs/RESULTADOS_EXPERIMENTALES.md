# Resultados experimentales consolidados

Este archivo resume los resultados seleccionados. Los archivos crudos permanecen en `resultados/` de forma local.

## Fase 1 — BlazeFace

Configuración seleccionada: `blaze_face_full_range_sparse.tflite`, confianza `0.50`, IoU `0.50`.

### Piloto WIDER FACE, 100 imágenes

| Métrica | Resultado |
|---|---:|
| Rostros reales | 1.095 |
| Detecciones | 128 |
| TP / FP / FN | 109 / 19 / 986 |
| Precisión | 0,8516 |
| Recall | 0,0995 |
| F1 | 0,1783 |
| Tiempo promedio | 4,849 ms |

La baja recuperación global se explica principalmente por los 831 rostros pequeños. Por tamaño, el recall fue 0,0000 en pequeños, 0,2843 en medianos y 0,8500 en grandes.

### Videos

| Video | Frames con detección | Cobertura |
|---|---:|---:|
| Normal | 289/289 | 100,00 % |
| Distancia media | 859/863 | 99,54 % |

## Fase 2 — MediaPipe Face Mesh

Configuración seleccionada: confianza `0.30`, margen facial `0.30`, 468 landmarks.

### Evaluación reservada de rostros grandes

| Métrica | Resultado |
|---|---:|
| Imágenes / rostros | 1.081 / 1.619 |
| Éxito Face Mesh condicionado a BlazeFace | 1.115/1.182 = 94,33 % |
| Cobertura extremo a extremo | 1.115/1.619 = 68,87 % |
| Cuatro regiones con malla válida | 100 % |
| Pipeline promedio | 13,062 ms |
| FPS teóricos | 76,56 |

### Ampliación a ocho regiones

Regiones: ojos, cejas, nariz, boca, frente, pómulo izquierdo, pómulo derecho y mentón.

| Métrica sobre mallas válidas | Resultado |
|---|---:|
| Mallas analizadas | 1.297 |
| Ojos, cejas, nariz y boca | 100,00 % cada una |
| Frente | 93,68 % |
| Pómulo izquierdo / derecho | 100,00 % / 100,00 % |
| Mentón | 99,92 % |
| Ocho regiones simultáneas | 1.214/1.297 = 93,60 % |
| Geometría base / extendida | 0,302 / 0,311 ms |
| Costo incremental | 0,009 ms; 0,078 % del tiempo de Face Mesh |

En video, las ocho regiones estuvieron completas en 274/274 mallas del video normal y en 781/783 mallas del video a distancia media.

## Interpretación

La ampliación geométrica no incorpora otro modelo neuronal y su costo es despreciable frente a Face Mesh. La precisión de identificación personal todavía debe evaluarse en la fase de MobileFaceNet; la disponibilidad de una región no equivale por sí sola a precisión de reconocimiento.
