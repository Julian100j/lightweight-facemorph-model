# Fase 3 — MobileFaceNet

Esta carpeta reúne los protocolos, resultados y tablas de verificación facial de la fase 3.

| Documento | Contenido |
|---|---|
| [Protocolo inicial](PROTOCOLO_MOBILEFACENET_LFW.md) | Ensayo histórico inicial y procedencia del modelo |
| [Comparación de entradas](COMPARACION_MOBILEFACENET_LFW.md) | Rostro completo, cuatro y ocho regiones sobre los mismos pares |
| [Alumno compacto](ENSAYO_COMPACTO_OCHO_REGIONES.md) | Entrenamiento con resolución reducida y resultados del intento |
| [Entrenamiento de ocho regiones](ENTRENAMIENTO_OCHO_REGIONES.md) | Adaptación de la cabeza, evaluación FP32/INT8 y reproducción |
| [Tablas](tablas/README.md) | Hiperparámetros, selección y decisiones individuales |

La candidata conservada es FP32 a 112 × 112. En la evaluación exploratoria obtuvo 99,90 % con un error en 1.006 pares. Las conclusiones y limitaciones están detalladas en el informe de entrenamiento.

Los checkpoints publicados y sus configuraciones están en [models/mobilefacenet](../../models/mobilefacenet/README.md).
