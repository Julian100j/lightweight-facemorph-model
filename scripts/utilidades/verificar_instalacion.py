"""Verifica modelos, dependencias y las dos etapas del pipeline facial."""

import platform
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.rutas import RAIZ_PROYECTO


RAIZ = RAIZ_PROYECTO
MODELO_BLAZEFACE = RAIZ / "models/blaze_face_full_range_sparse.tflite"
MODELO_FACEMESH = RAIZ / "models/face_landmarker.task"
IMAGEN = RAIZ / "datos/ejemplos/prueba.jpg"


def main():
    requeridos = (MODELO_BLAZEFACE, MODELO_FACEMESH, IMAGEN)
    faltantes = [ruta for ruta in requeridos if not ruta.is_file()]
    if faltantes:
        detalle = "\n".join(f"- {ruta}" for ruta in faltantes)
        raise FileNotFoundError(f"Faltan archivos para la prueba:\n{detalle}")

    imagen_mp = mp.Image.create_from_file(str(IMAGEN))

    opciones_detector = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODELO_BLAZEFACE)),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
        min_suppression_threshold=0.3,
    )
    with vision.FaceDetector.create_from_options(opciones_detector) as detector:
        detecciones = detector.detect(imagen_mp)

    opciones_malla = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODELO_FACEMESH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
    )
    with vision.FaceLandmarker.create_from_options(opciones_malla) as landmarker:
        mallas = landmarker.detect(imagen_mp)

    cantidad_landmarks = len(mallas.face_landmarks[0]) if mallas.face_landmarks else 0

    print("Verificacion completada correctamente")
    print(f"Sistema: {platform.system()} {platform.machine()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"MediaPipe: {mp.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"Rostros detectados por BlazeFace: {len(detecciones.detections)}")
    print(f"Mallas faciales: {len(mallas.face_landmarks)}")
    print(f"Landmarks de la primera malla: {cantidad_landmarks}")

    if not detecciones.detections or cantidad_landmarks < 468:
        raise RuntimeError("La prueba funcional del pipeline no produjo el resultado esperado.")


if __name__ == "__main__":
    main()
