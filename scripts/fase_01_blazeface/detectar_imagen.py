import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.rutas import RAIZ_PROYECTO

RUTA_MODELO = RAIZ_PROYECTO / "models/blaze_face_short_range.tflite"
RUTA_IMAGEN = RAIZ_PROYECTO / "datos/ejemplos/prueba.jpg"
RUTA_RESULTADO = RAIZ_PROYECTO / "resultados/fase_01_blazeface/prueba_detectada.jpg"

RUTA_RESULTADO.parent.mkdir(parents=True, exist_ok=True)

opciones = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(model_asset_path=str(RUTA_MODELO)),
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.5,
    min_suppression_threshold=0.3,
)

imagen_mp = mp.Image.create_from_file(str(RUTA_IMAGEN))
imagen_cv = cv2.imread(str(RUTA_IMAGEN))

if imagen_cv is None:
    raise FileNotFoundError(f"No se encontró la imagen: {RUTA_IMAGEN}")

with vision.FaceDetector.create_from_options(opciones) as detector:
    inicio = time.perf_counter()
    resultado = detector.detect(imagen_mp)
    tiempo_ms = (time.perf_counter() - inicio) * 1000

print(f"Rostros detectados: {len(resultado.detections)}")
print(f"Tiempo de detección: {tiempo_ms:.2f} ms")

for numero, deteccion in enumerate(resultado.detections, start=1):
    caja = deteccion.bounding_box
    confianza = deteccion.categories[0].score

    x1 = caja.origin_x
    y1 = caja.origin_y
    x2 = x1 + caja.width
    y2 = y1 + caja.height

    cv2.rectangle(imagen_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)

    texto = f"Rostro {numero}: {confianza:.2%}"
    cv2.putText(
        imagen_cv,
        texto,
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    print(f"Rostro {numero} - confianza: {confianza:.2%}")

if not cv2.imwrite(str(RUTA_RESULTADO), imagen_cv):
    raise OSError(f"No fue posible guardar el resultado: {RUTA_RESULTADO}")
print(f"Resultado guardado en: {RUTA_RESULTADO}")
