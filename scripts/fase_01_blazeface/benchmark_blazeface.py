import csv
import statistics
import time
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.rutas import RAIZ_PROYECTO

RUTA_MODELO = RAIZ_PROYECTO / "models/blaze_face_short_range.tflite"
RUTA_IMAGEN = RAIZ_PROYECTO / "datos/ejemplos/prueba.jpg"
RUTA_CSV = RAIZ_PROYECTO / "resultados/fase_01_blazeface/benchmark_blazeface.csv"

CALENTAMIENTO = 10
REPETICIONES = 100

RUTA_CSV.parent.mkdir(parents=True, exist_ok=True)

opciones = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(RUTA_MODELO)
    ),
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.5,
    min_suppression_threshold=0.3,
)

imagen_mp = mp.Image.create_from_file(str(RUTA_IMAGEN))

tiempos_ms = []
registros = []

with vision.FaceDetector.create_from_options(opciones) as detector:
    print(f"Realizando {CALENTAMIENTO} ejecuciones de calentamiento...")

    for _ in range(CALENTAMIENTO):
        detector.detect(imagen_mp)

    print(f"Realizando {REPETICIONES} ejecuciones medidas...")

    for numero in range(1, REPETICIONES + 1):
        inicio = time.perf_counter_ns()
        resultado = detector.detect(imagen_mp)
        fin = time.perf_counter_ns()

        tiempo_ms = (fin - inicio) / 1_000_000
        cantidad_rostros = len(resultado.detections)

        if cantidad_rostros > 0:
            confianza = max(
                deteccion.categories[0].score
                for deteccion in resultado.detections
            )
        else:
            confianza = 0.0

        tiempos_ms.append(tiempo_ms)

        registros.append(
            [
                numero,
                tiempo_ms,
                cantidad_rostros,
                confianza,
            ]
        )

promedio = statistics.mean(tiempos_ms)
mediana = statistics.median(tiempos_ms)
minimo = min(tiempos_ms)
maximo = max(tiempos_ms)
desviacion = statistics.pstdev(tiempos_ms)
percentil_95 = statistics.quantiles(
    tiempos_ms,
    n=100,
    method="inclusive",
)[94]

fps_estimados = 1000 / promedio

with open(RUTA_CSV, "w", newline="", encoding="utf-8") as archivo:
    escritor = csv.writer(archivo)

    escritor.writerow(
        [
            "ejecucion",
            "tiempo_ms",
            "rostros_detectados",
            "confianza_maxima",
        ]
    )

    escritor.writerows(registros)

print("\nRESULTADOS DEL BENCHMARK")
print("-" * 35)
print(f"Ejecuciones medidas: {REPETICIONES}")
print(f"Tiempo promedio:      {promedio:.3f} ms")
print(f"Mediana:              {mediana:.3f} ms")
print(f"Tiempo mínimo:        {minimo:.3f} ms")
print(f"Tiempo máximo:        {maximo:.3f} ms")
print(f"Desviación estándar:  {desviacion:.3f} ms")
print(f"Percentil 95:         {percentil_95:.3f} ms")
print(f"FPS estimados:        {fps_estimados:.2f}")
print(f"Resultados guardados: {RUTA_CSV}")
