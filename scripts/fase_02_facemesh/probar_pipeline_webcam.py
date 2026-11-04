"""Prueba en tiempo real de BlazeFace + Face Mesh + ocho regiones faciales."""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.fase_02_facemesh import regiones_facemesh as regiones_util
from scripts.rutas import RAIZ_PROYECTO


RAIZ = RAIZ_PROYECTO


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta el pipeline final BlazeFace + MediaPipe Face Mesh con "
            "ocho regiones morfologicas sobre una webcam."
        )
    )
    parser.add_argument("--camara", type=int, default=0, help="Indice de la webcam.")
    parser.add_argument(
        "--modelo-blazeface",
        default="models/blaze_face_full_range_sparse.tflite",
    )
    parser.add_argument(
        "--modelo-facemesh",
        default="models/face_landmarker.task",
    )
    parser.add_argument("--confianza-blazeface", type=float, default=0.50)
    parser.add_argument("--confianza-facemesh", type=float, default=0.30)
    parser.add_argument("--margen", type=float, default=0.30)
    parser.add_argument("--ancho", type=int, default=640)
    parser.add_argument("--alto", type=int, default=480)
    parser.add_argument(
        "--backend",
        choices=("auto", "dshow", "msmf"),
        default="auto",
        help="Backend de captura para Windows.",
    )
    parser.add_argument(
        "--sin-espejo",
        action="store_true",
        help="No refleja horizontalmente la imagen de la webcam.",
    )
    parser.add_argument(
        "--persistencia",
        type=int,
        default=5,
        help=(
            "Mantiene la ultima malla durante N frames de fallo breve. "
            "Use 0 para desactivarlo."
        ),
    )
    parser.add_argument(
        "--guardar-video",
        default="",
        help="Ruta MP4 opcional para grabar la salida anotada.",
    )
    return parser.parse_args()


def resolver(valor: str) -> Path:
    ruta = Path(valor)
    return ruta if ruta.is_absolute() else RAIZ / ruta


def limitar(valor: int, minimo: int, maximo: int) -> int:
    return max(minimo, min(valor, maximo))


def ampliar_caja(caja, margen: float, ancho: int, alto: int) -> tuple[int, int, int, int]:
    extra_x = round(caja.width * margen)
    extra_y = round(caja.height * margen)
    x1 = limitar(caja.origin_x - extra_x, 0, ancho)
    y1 = limitar(caja.origin_y - extra_y, 0, alto)
    x2 = limitar(caja.origin_x + caja.width + extra_x, 0, ancho)
    y2 = limitar(caja.origin_y + caja.height + extra_y, 0, alto)
    return x1, y1, x2, y2


def deteccion_principal(detecciones):
    if not detecciones:
        return None
    return max(
        detecciones,
        key=lambda d: d.categories[0].score if d.categories else 0.0,
    )


def crear_captura(indice: int, backend: str):
    identificadores = {
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
    }
    if backend == "auto":
        return cv2.VideoCapture(indice)
    return cv2.VideoCapture(indice, identificadores[backend])


def dibujar_cajas(frame, cajas, origen_x: int, origen_y: int, persistente: bool) -> None:
    for nombre in regiones_util.REGIONES_EXTENDIDAS:
        caja = cajas.get(nombre)
        if caja is None:
            continue
        x1, y1, x2, y2 = caja
        x1, x2 = x1 + origen_x, x2 + origen_x
        y1, y2 = y1 + origen_y, y2 + origen_y
        color = regiones_util.COLORES[nombre]
        grosor = 1 if persistente else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, grosor)
        cv2.putText(
            frame,
            nombre,
            (x1, max(16, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )


def main() -> None:
    args = argumentos()
    modelo_blazeface = resolver(args.modelo_blazeface)
    modelo_facemesh = resolver(args.modelo_facemesh)
    for ruta, nombre in (
        (modelo_blazeface, "modelo BlazeFace"),
        (modelo_facemesh, "modelo Face Mesh"),
    ):
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontro {nombre}: {ruta}")

    captura = crear_captura(args.camara, args.backend)
    captura.set(cv2.CAP_PROP_FRAME_WIDTH, args.ancho)
    captura.set(cv2.CAP_PROP_FRAME_HEIGHT, args.alto)
    if not captura.isOpened():
        raise RuntimeError(
            f"No fue posible abrir la camara {args.camara}. "
            "Pruebe --camara 1 o --backend dshow."
        )

    fps_camara = float(captura.get(cv2.CAP_PROP_FPS)) or 30.0
    escritor = None
    ruta_video = resolver(args.guardar_video) if args.guardar_video else None

    opciones_detector = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(modelo_blazeface)),
        running_mode=vision.RunningMode.VIDEO,
        min_detection_confidence=args.confianza_blazeface,
        min_suppression_threshold=0.30,
    )
    opciones_malla = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(modelo_facemesh)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=args.confianza_facemesh,
        min_face_presence_confidence=args.confianza_facemesh,
        min_tracking_confidence=args.confianza_facemesh,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    historial_fps: deque[float] = deque(maxlen=30)
    ultimo_timestamp = -1
    ultimo_dibujo = None
    frames_persistencia = 0
    inicio = time.perf_counter()

    print("\nPIPELINE EN TIEMPO REAL")
    print("BlazeFace + Face Mesh + 8 regiones morfologicas")
    print("Teclas: Q o ESC = salir | S = guardar captura")

    try:
        with (
            vision.FaceDetector.create_from_options(opciones_detector) as detector,
            vision.FaceLandmarker.create_from_options(opciones_malla) as facemesh,
        ):
            while True:
                inicio_frame = time.perf_counter()
                correcto, frame = captura.read()
                if not correcto:
                    print("No fue posible leer un frame de la webcam.")
                    break
                if not args.sin_espejo:
                    frame = cv2.flip(frame, 1)

                alto, ancho = frame.shape[:2]
                timestamp = max(
                    ultimo_timestamp + 1,
                    int((time.perf_counter() - inicio) * 1000),
                )
                ultimo_timestamp = timestamp
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                t0 = time.perf_counter()
                resultado_detector = detector.detect_for_video(imagen_mp, timestamp)
                tiempo_detector = (time.perf_counter() - t0) * 1000
                deteccion = deteccion_principal(resultado_detector.detections)

                tiempo_malla = 0.0
                tiempo_regiones = 0.0
                estado = "SIN ROSTRO"
                color_estado = (0, 0, 255)
                dibujo_actual = None

                if deteccion is not None:
                    confianza = float(deteccion.categories[0].score)
                    caja = deteccion.bounding_box
                    x1, y1, x2, y2 = ampliar_caja(caja, args.margen, ancho, alto)
                    recorte = frame[y1:y2, x1:x2]
                    cv2.rectangle(
                        frame,
                        (caja.origin_x, caja.origin_y),
                        (caja.origin_x + caja.width, caja.origin_y + caja.height),
                        (0, 255, 0),
                        2,
                    )
                    if recorte.size:
                        recorte_rgb = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
                        recorte_mp = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=recorte_rgb,
                        )
                        t1 = time.perf_counter()
                        resultado_malla = facemesh.detect_for_video(recorte_mp, timestamp)
                        tiempo_malla = (time.perf_counter() - t1) * 1000
                        if resultado_malla.face_landmarks:
                            t2 = time.perf_counter()
                            cajas = regiones_util.extraer_regiones(
                                resultado_malla.face_landmarks[0],
                                recorte.shape[1],
                                recorte.shape[0],
                                extendidas=True,
                            )
                            tiempo_regiones = (time.perf_counter() - t2) * 1000
                            dibujo_actual = (cajas, x1, y1)
                            ultimo_dibujo = dibujo_actual
                            frames_persistencia = 0
                            estado = f"MALLA OK | {len(cajas)}/8 regiones"
                            color_estado = (0, 255, 0)
                    cv2.putText(
                        frame,
                        f"BlazeFace {confianza:.1%}",
                        (caja.origin_x, max(45, caja.origin_y - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                persistente = False
                if dibujo_actual is None and ultimo_dibujo is not None:
                    if frames_persistencia < max(0, args.persistencia):
                        dibujo_actual = ultimo_dibujo
                        frames_persistencia += 1
                        persistente = True
                        estado = f"PERSISTENCIA {frames_persistencia}/{args.persistencia}"
                        color_estado = (0, 200, 255)
                    else:
                        ultimo_dibujo = None
                if dibujo_actual is not None:
                    cajas, ox, oy = dibujo_actual
                    dibujar_cajas(frame, cajas, ox, oy, persistente)

                duracion_frame = time.perf_counter() - inicio_frame
                historial_fps.append(1.0 / duracion_frame if duracion_frame else 0.0)
                fps = sum(historial_fps) / len(historial_fps)
                tiempo_pipeline = tiempo_detector + tiempo_malla + tiempo_regiones
                cv2.rectangle(frame, (0, 0), (ancho, 68), (20, 20, 20), -1)
                cv2.putText(
                    frame,
                    estado,
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    color_estado,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    (
                        f"FPS {fps:.1f} | Blaze {tiempo_detector:.1f} ms | "
                        f"Mesh {tiempo_malla:.1f} ms | Reg {tiempo_regiones:.2f} ms | "
                        f"Total {tiempo_pipeline:.1f} ms"
                    ),
                    (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                if ruta_video is not None and escritor is None:
                    ruta_video.parent.mkdir(parents=True, exist_ok=True)
                    escritor = cv2.VideoWriter(
                        str(ruta_video),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps_camara,
                        (ancho, alto),
                    )
                    if not escritor.isOpened():
                        raise RuntimeError(f"No fue posible crear el video: {ruta_video}")
                if escritor is not None:
                    escritor.write(frame)

                cv2.imshow("Pipeline facial ligero - Q para salir", frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (27, ord("q"), ord("Q")):
                    break
                if tecla in (ord("s"), ord("S")):
                    ruta_captura = (
                        RAIZ
                        / "resultados/fase_02_facemesh"
                        / "webcam_captura.jpg"
                    )
                    ruta_captura.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(ruta_captura), frame)
                    print(f"Captura guardada: {ruta_captura}")
    finally:
        captura.release()
        if escritor is not None:
            escritor.release()
        cv2.destroyAllWindows()

    if ruta_video is not None:
        print(f"Video guardado: {ruta_video}")


if __name__ == "__main__":
    main()
