# Modelos de MobileFaceNet

| Archivo | Uso | SHA-256 |
|---|---|---|
| w600k_mbf.onnx | Referencia preentrenada | 9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f |
| ocho_regiones_entrenado_fp32.onnx | Candidata con cabeza adaptada a ocho regiones | 930d9ad823d88939187a87c7b961e4e97b084e836fc072763a2ad826f3e9cd34 |

El modelo base procede del paquete [Buffalo S de InsightFace v0.7](https://github.com/deepinsight/insightface/releases/tag/v0.7). InsightFace establece uso de sus modelos preentrenados para investigación no comercial. Consulte las [condiciones del proveedor](https://github.com/deepinsight/insightface#license). La adaptación parte de esos pesos y se presenta para el estudio académico del proyecto.

La candidata entrenada utiliza RGB NCHW de 112 × 112, normalizado mediante (pixel − 127,5) / 127,5. Recibe una sola imagen con la unión de las cajas de ocho regiones y fondo RGB 128. Devuelve un vector de 512 valores, que se normaliza con L2 antes de comparar por similitud coseno.

La configuración de ejecución y el umbral están en [configuracion_ocho_regiones_fp32.json](configuracion_ocho_regiones_fp32.json). Los parámetros se seleccionaron para este ensayo y requieren validación independiente antes de usarse en el caso de asistencia.

El [informe de entrenamiento](../../docs/fase_03_mobilefacenet/ENTRENAMIENTO_OCHO_REGIONES.md) contiene métodos, métricas y comandos. Para instalar las herramientas de entrenamiento use el entorno base y requirements-entrenamiento.txt.
