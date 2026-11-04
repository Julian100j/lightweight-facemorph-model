# Línea base de MobileFaceNet en LFW

Este documento conserva el ensayo inicial como registro histórico. La inspección visual posterior encontró selección de acompañantes en algunas fotos con varios rostros. La selección se corrigió en la comparación de entradas y en el entrenamiento posteriores. Consulte [la comparación corregida](COMPARACION_MOBILEFACENET_LFW.md) y [el entrenamiento](ENTRENAMIENTO_OCHO_REGIONES.md) para los resultados más recientes.

Se usó el LFW original, con los archivos de desarrollo `pairsDevTrain.txt` para ajustar el umbral y `pairsDevTest.txt` para evaluarlo. Los tres archivos descargados coinciden con los hashes del [cargador de scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py). Este piloto usa la partición de desarrollo y no equivale al protocolo oficial de diez pliegues.

Face Landmarker se ejecutó sobre cada imagen original. Cinco puntos derivados de la malla permiten estimar la transformación de similitud a la plantilla ArcFace de 112 × 112. Se excluyen los pares con una foto no alineada y los pares de prueba que reutilicen una foto de ajuste. La preparación conservó 2.193 de 2.200 pares de ajuste y los 1.000 pares de prueba.

El checkpoint `w600k_mbf.onnx` procede del paquete [buffalo_s de InsightFace v0.7](https://github.com/deepinsight/insightface/releases/tag/v0.7). SHA-256 `9CC6E4A75F0E2BF0B1AED94578F144D15175F357BDC05E815E5C4A02B319EB4F`. La entrada es RGB NCHW, normalizada a [-1, 1]. Cada imagen se evalúa una vez, sin volteo. El vector de 512 valores se normaliza con L2 y los pares se puntúan con similitud coseno.

La latencia del informe mide la llamada a `forward` y excluye decodificación, alineación y comparación. El experimento evalúa un modelo preentrenado y mide verificación 1:1.
