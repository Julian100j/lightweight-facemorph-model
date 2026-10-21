"""Prueba mínima del entorno sin generar archivos de resultados."""

import platform
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


RAIZ_PROYECTO = Path(__file__).resolve().parent
RUTA_MODELO = RAIZ_PROYECTO / "models/blaze_face_short_range.tflite"
RUTA_IMAGEN = RAIZ_PROYECTO / "datos/prueba.jpg"


def main():
    faltantes = [ruta for ruta in (RUTA_MODELO, RUTA_IMAGEN) if not ruta.is_file()]
    if faltantes:
        detalle = "\n".join(f"- {ruta}" for ruta in faltantes)
        raise FileNotFoundError(f"Faltan archivos para la prueba:\n{detalle}")

    opciones = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(RUTA_MODELO)),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
        min_suppression_threshold=0.3,
    )
    imagen = mp.Image.create_from_file(str(RUTA_IMAGEN))

    with vision.FaceDetector.create_from_options(opciones) as detector:
        resultado = detector.detect(imagen)

    print("Verificación completada correctamente")
    print(f"Sistema: {platform.system()} {platform.machine()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"MediaPipe: {mp.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"Rostros detectados en la muestra: {len(resultado.detections)}")


if __name__ == "__main__":
    main()
