import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.rutas import RAIZ_PROYECTO




def resolver_desde_raiz(ruta):
    ruta = Path(ruta)
    return ruta if ruta.is_absolute() else RAIZ_PROYECTO / ruta


def construir_argumentos():
    analizador = argparse.ArgumentParser(
        description="Evaluación de BlazeFace sobre un archivo de video."
    )

    analizador.add_argument(
        "--video",
        required=True,
        help="Ruta del video de entrada.",
    )

    analizador.add_argument(
        "--modelo",
        default="models/blaze_face_full_range_sparse.tflite",
        help="Ruta del modelo BlazeFace TFLite.",
    )

    analizador.add_argument(
        "--confianza",
        type=float,
        default=0.50,
        help="Umbral mínimo de confianza.",
    )

    analizador.add_argument(
        "--nombre",
        default="prueba_video",
        help="Nombre utilizado para la carpeta de resultados.",
    )

    return analizador.parse_args()


def percentil(valores, porcentaje):
    if not valores:
        return 0.0

    return float(np.percentile(valores, porcentaje))


def limitar(valor, minimo, maximo):
    return max(minimo, min(valor, maximo))


def dibujar_detecciones(imagen, detecciones):
    alto, ancho = imagen.shape[:2]

    for numero, deteccion in enumerate(detecciones, start=1):
        caja = deteccion.bounding_box

        x1 = limitar(int(caja.origin_x), 0, ancho - 1)
        y1 = limitar(int(caja.origin_y), 0, alto - 1)
        x2 = limitar(int(caja.origin_x + caja.width), 0, ancho - 1)
        y2 = limitar(int(caja.origin_y + caja.height), 0, alto - 1)

        confianza = 0.0

        if deteccion.categories:
            confianza = float(deteccion.categories[0].score)

        cv2.rectangle(
            imagen,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        texto = f"Rostro {numero}: {confianza:.2%}"

        posicion_y = y1 - 10
        if posicion_y < 20:
            posicion_y = y1 + 25

        cv2.putText(
            imagen,
            texto,
            (x1, posicion_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def main():
    argumentos = construir_argumentos()

    ruta_video = resolver_desde_raiz(argumentos.video)
    ruta_modelo = resolver_desde_raiz(argumentos.modelo)

    if not ruta_video.exists():
        raise FileNotFoundError(
            f"No se encontró el video: {ruta_video}"
        )

    if not ruta_modelo.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {ruta_modelo}"
        )

    if not 0.0 <= argumentos.confianza <= 1.0:
        raise ValueError(
            "El valor de --confianza debe estar entre 0 y 1."
        )

    carpeta_salida = (
        RAIZ_PROYECTO
        / "resultados/fase_01_blazeface"
        / f"video_blazeface_{argumentos.nombre}"
    )
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    ruta_video_salida = carpeta_salida / "video_detectado.mp4"
    ruta_csv = carpeta_salida / "resultados_por_frame.csv"
    ruta_resumen = carpeta_salida / "resumen_video.txt"

    captura = cv2.VideoCapture(str(ruta_video))

    if not captura.isOpened():
        raise RuntimeError(
            f"No fue posible abrir el video: {ruta_video}"
        )

    fps_original = float(captura.get(cv2.CAP_PROP_FPS))
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_reportados = int(
        captura.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps_original <= 0:
        print(
            "Advertencia: no se pudo leer el FPS del video. "
            "Se utilizarán 30 FPS."
        )
        fps_original = 30.0

    if ancho <= 0 or alto <= 0:
        captura.release()
        raise RuntimeError(
            "No fue posible determinar el tamaño del video."
        )

    codec = cv2.VideoWriter_fourcc(*"mp4v")

    escritor_video = cv2.VideoWriter(
        str(ruta_video_salida),
        codec,
        fps_original,
        (ancho, alto),
    )

    if not escritor_video.isOpened():
        captura.release()
        raise RuntimeError(
            f"No fue posible crear el video: {ruta_video_salida}"
        )

    opciones_base = python.BaseOptions(
        model_asset_path=str(ruta_modelo)
    )

    opciones_detector = vision.FaceDetectorOptions(
        base_options=opciones_base,
        running_mode=vision.RunningMode.VIDEO,
        min_detection_confidence=argumentos.confianza,
        min_suppression_threshold=0.30,
    )

    registros = []
    tiempos_deteccion = []

    numero_frame = 0
    frames_con_deteccion = 0
    total_detecciones = 0
    confianza_acumulada = []

    print("\nEVALUACIÓN DE BLAZEFACE SOBRE VIDEO")
    print("------------------------------------")
    print(f"Video: {ruta_video}")
    print(f"Modelo: {ruta_modelo}")
    print(f"Confianza: {argumentos.confianza:.2f}")
    print(f"Resolución: {ancho} x {alto}")
    print(f"FPS del video: {fps_original:.2f}")
    print(f"Frames reportados: {frames_reportados}")
    print("\nProcesando video...")

    inicio_total = time.perf_counter()

    try:
        with vision.FaceDetector.create_from_options(
            opciones_detector
        ) as detector:

            while True:
                lectura_correcta, frame = captura.read()

                if not lectura_correcta:
                    break

                # VIDEO exige marcas de tiempo crecientes.
                timestamp_ms = int(
                    numero_frame * 1000.0 / fps_original
                )

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                imagen_mp = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=frame_rgb,
                )

                inicio_deteccion = time.perf_counter()

                resultado = detector.detect_for_video(
                    imagen_mp,
                    timestamp_ms,
                )

                tiempo_deteccion_ms = (
                    time.perf_counter() - inicio_deteccion
                ) * 1000.0

                tiempos_deteccion.append(tiempo_deteccion_ms)

                cantidad_detecciones = len(
                    resultado.detections
                )

                if cantidad_detecciones > 0:
                    frames_con_deteccion += 1

                total_detecciones += cantidad_detecciones

                confianzas_frame = []

                for deteccion in resultado.detections:
                    if deteccion.categories:
                        confianza = float(
                            deteccion.categories[0].score
                        )
                        confianzas_frame.append(confianza)
                        confianza_acumulada.append(confianza)

                confianza_maxima = (
                    max(confianzas_frame)
                    if confianzas_frame
                    else 0.0
                )

                confianza_promedio_frame = (
                    statistics.mean(confianzas_frame)
                    if confianzas_frame
                    else 0.0
                )

                dibujar_detecciones(
                    frame,
                    resultado.detections,
                )

                cv2.putText(
                    frame,
                    f"Frame: {numero_frame}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    f"Detecciones: {cantidad_detecciones}",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                escritor_video.write(frame)

                registros.append(
                    {
                        "frame": numero_frame,
                        "timestamp_ms": timestamp_ms,
                        "detecciones": cantidad_detecciones,
                        "confianza_maxima": confianza_maxima,
                        "confianza_promedio": (
                            confianza_promedio_frame
                        ),
                        "tiempo_deteccion_ms": (
                            tiempo_deteccion_ms
                        ),
                    }
                )

                numero_frame += 1

                if numero_frame % 50 == 0:
                    print(
                        f"Frames procesados: {numero_frame}",
                        end="\r",
                    )

    finally:
        captura.release()
        escritor_video.release()

    tiempo_total_segundos = (
        time.perf_counter() - inicio_total
    )

    if numero_frame == 0:
        raise RuntimeError(
            "El video no contiene frames que puedan procesarse."
        )

    frames_sin_deteccion = (
        numero_frame - frames_con_deteccion
    )

    duracion_video_segundos = (
        numero_frame / fps_original
    )

    promedio_ms = statistics.mean(tiempos_deteccion)
    mediana_ms = statistics.median(tiempos_deteccion)
    minimo_ms = min(tiempos_deteccion)
    maximo_ms = max(tiempos_deteccion)

    desviacion_ms = (
        statistics.pstdev(tiempos_deteccion)
        if len(tiempos_deteccion) > 1
        else 0.0
    )

    percentil_95_ms = percentil(
        tiempos_deteccion,
        95,
    )

    fps_deteccion_teoricos = (
        1000.0 / promedio_ms
        if promedio_ms > 0
        else 0.0
    )

    fps_extremo_a_extremo = (
        numero_frame / tiempo_total_segundos
        if tiempo_total_segundos > 0
        else 0.0
    )

    factor_tiempo_real = (
        fps_extremo_a_extremo / fps_original
        if fps_original > 0
        else 0.0
    )

    porcentaje_frames_deteccion = (
        frames_con_deteccion / numero_frame
    )

    detecciones_por_frame = (
        total_detecciones / numero_frame
    )

    confianza_promedio_global = (
        statistics.mean(confianza_acumulada)
        if confianza_acumulada
        else 0.0
    )

    with ruta_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as archivo_csv:

        campos = [
            "frame",
            "timestamp_ms",
            "detecciones",
            "confianza_maxima",
            "confianza_promedio",
            "tiempo_deteccion_ms",
        ]

        escritor_csv = csv.DictWriter(
            archivo_csv,
            fieldnames=campos,
        )

        escritor_csv.writeheader()

        for registro in registros:
            escritor_csv.writerow(
                {
                    "frame": registro["frame"],
                    "timestamp_ms": (
                        registro["timestamp_ms"]
                    ),
                    "detecciones": (
                        registro["detecciones"]
                    ),
                    "confianza_maxima": (
                        f"{registro['confianza_maxima']:.6f}"
                    ),
                    "confianza_promedio": (
                        f"{registro['confianza_promedio']:.6f}"
                    ),
                    "tiempo_deteccion_ms": (
                        f"{registro['tiempo_deteccion_ms']:.6f}"
                    ),
                }
            )

    resumen = f"""EVALUACIÓN DE BLAZEFACE SOBRE VIDEO
------------------------------------
Video de entrada: {ruta_video}
Modelo: {ruta_modelo}
Tamaño del modelo: {ruta_modelo.stat().st_size / 1024:.2f} KB
Umbral de confianza: {argumentos.confianza:.2f}

INFORMACIÓN DEL VIDEO
Resolución: {ancho} x {alto}
FPS original: {fps_original:.2f}
Frames procesados: {numero_frame}
Duración del video: {duracion_video_segundos:.2f} s

RESULTADOS DE DETECCIÓN
Frames con detección: {frames_con_deteccion}
Frames sin detección: {frames_sin_deteccion}
Porcentaje de frames con detección: {porcentaje_frames_deteccion:.4f}
Detecciones totales: {total_detecciones}
Detecciones promedio por frame: {detecciones_por_frame:.4f}
Confianza promedio de las detecciones: {confianza_promedio_global:.4f}

RENDIMIENTO DEL DETECTOR
Tiempo promedio: {promedio_ms:.3f} ms
Mediana: {mediana_ms:.3f} ms
Tiempo mínimo: {minimo_ms:.3f} ms
Tiempo máximo: {maximo_ms:.3f} ms
Desviación estándar: {desviacion_ms:.3f} ms
Percentil 95: {percentil_95_ms:.3f} ms
FPS teóricos del detector: {fps_deteccion_teoricos:.2f}

RENDIMIENTO EXTREMO A EXTREMO
Tiempo total de procesamiento: {tiempo_total_segundos:.3f} s
FPS extremo a extremo: {fps_extremo_a_extremo:.2f}
Factor de tiempo real: {factor_tiempo_real:.2f}x

ARCHIVOS GENERADOS
Video anotado: {ruta_video_salida}
CSV por frame: {ruta_csv}
Resumen: {ruta_resumen}
"""

    ruta_resumen.write_text(
        resumen,
        encoding="utf-8",
    )

    print("\n")
    print(resumen)


if __name__ == "__main__":
    main()
