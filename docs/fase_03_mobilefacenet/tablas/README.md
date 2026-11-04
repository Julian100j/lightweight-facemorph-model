# Tablas experimentales de MobileFaceNet

Las subcarpetas mantienen el orden de los experimentos.

- comparacion_entradas contiene las decisiones de rostro completo y máscaras de cuatro y ocho regiones sobre los pares comunes.
- alumno_compacto contiene la validación de candidatos, la selección y las decisiones del alumno de menor resolución.
- adaptacion_112 contiene los hiperparámetros de entrenamiento y las decisiones de las cuatro configuraciones FP32/INT8.

En los CSV de decisiones, real indica la etiqueta de LFW y prediccion indica la decisión del modelo. El valor 1 representa la misma persona y 0 personas diferentes. score representa similitud coseno. Los umbrales se ajustaron en validación o ajuste, según el protocolo de cada ensayo.

Las fotos, recortes, entradas NumPy y resultados masivos permanecen en resultados/fase_03_mobilefacenet del proyecto local. Los informes explican las exclusiones de pares y el carácter exploratorio de la adaptación posterior.
