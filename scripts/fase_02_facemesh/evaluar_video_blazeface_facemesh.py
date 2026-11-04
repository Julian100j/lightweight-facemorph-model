"""Evalua BlazeFace + MediaPipe Face Mesh sobre un archivo de video."""

from __future__ import annotations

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

from scripts.fase_02_facemesh import evaluar_facemesh_wider as util
from scripts.fase_02_facemesh import regiones_facemesh as regiones_util
from scripts.rutas import RAIZ_PROYECTO


COLORES = regiones_util.COLORES


def resolver(ruta: str) -> Path:
    resultado = Path(ruta)
    return resultado if resultado.is_absolute() else RAIZ_PROYECTO / resultado


def argumentos_linea_comandos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalua BlazeFace + MediaPipe Face Mesh sobre video."
    )
    parser.add_argument("--video", required=True)
    parser.add_argument(
        "--modelo-blazeface",
        default="models/blaze_face_full_range_sparse.tflite",
    )
    parser.add_argument(
        "--modelo-facemesh",
        default="models/face_landmarker.task",
    )
    parser.add_argument("--confianza-blazeface", type=float, default=0.50)
    parser.add_argument("--confianza-facemesh", type=float, default=0.50)
    parser.add_argument("--margen", type=float, default=0.20)
    parser.add_argument(
        "--regiones",
        choices=("base", "extendidas"),
        default="base",
        help=(
            "base: ojos, cejas, nariz y boca; extendidas: agrega frente, "
            "pomulos y menton usando los mismos 468 landmarks."
        ),
    )
    parser.add_argument(
        "--guardar-recortes-cada",
        type=int,
        default=0,
        help=(
            "Guarda el rostro y las regiones seleccionadas cada N frames validos; "
            "0 desactiva el guardado."
        ),
    )
    parser.add_argument("--nombre", required=True)
    return parser.parse_args()


def principal(detecciones):
    if not detecciones:
        return None
    return max(
        detecciones,
        key=lambda d: d.categories[0].score if d.categories else 0.0,
    )


def racha_maxima(valores: list[bool]) -> tuple[int, int, int]:
    mejor = 0
    mejor_inicio = -1
    actual = 0
    inicio_actual = 0
    for indice, valor in enumerate(valores):
        if valor:
            if actual == 0:
                inicio_actual = indice
            actual += 1
            if actual > mejor:
                mejor = actual
                mejor_inicio = inicio_actual
        else:
            actual = 0
    mejor_fin = mejor_inicio + mejor - 1 if mejor else -1
    return mejor, mejor_inicio, mejor_fin


def resumen_tiempos(valores: list[float], descartar: int = 5) -> dict:
    medidos = valores[descartar:] if len(valores) > descartar else valores
    if not medidos:
        return {k: 0.0 for k in ("promedio", "mediana", "minimo", "maximo", "desviacion", "p95")}
    return {
        "promedio": statistics.mean(medidos),
        "mediana": statistics.median(medidos),
        "minimo": min(medidos),
        "maximo": max(medidos),
        "desviacion": statistics.pstdev(medidos) if len(medidos) > 1 else 0.0,
        "p95": float(np.percentile(medidos, 95)),
    }


def main() -> None:
    args = argumentos_linea_comandos()
    ruta_video = resolver(args.video)
    modelo_blazeface = resolver(args.modelo_blazeface)
    modelo_facemesh = resolver(args.modelo_facemesh)
    usar_extendidas = args.regiones == "extendidas"
    nombres_regiones = (
        regiones_util.REGIONES_EXTENDIDAS
        if usar_extendidas
        else regiones_util.REGIONES_BASE
    )
    cantidad_objetivo = len(nombres_regiones)
    for ruta, descripcion in (
        (ruta_video, "video"),
        (modelo_blazeface, "modelo BlazeFace"),
        (modelo_facemesh, "modelo Face Mesh"),
    ):
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontro {descripcion}: {ruta}")

    salida = (
        RAIZ_PROYECTO
        / "resultados/fase_02_facemesh"
        / f"video_pipeline_{args.nombre}"
    )
    salida.mkdir(parents=True, exist_ok=True)
    ruta_video_salida = salida / "video_blazeface_facemesh.mp4"
    ruta_csv = salida / "resultados_por_frame.csv"
    ruta_resumen = salida / "resumen_video_facemesh.txt"
    carpeta_recortes = salida / "recortes_morfologicos"
    if args.guardar_recortes_cada > 0:
        carpeta_recortes.mkdir(parents=True, exist_ok=True)

    captura = cv2.VideoCapture(str(ruta_video))
    if not captura.isOpened():
        raise RuntimeError(f"No fue posible abrir el video: {ruta_video}")
    fps_original = float(captura.get(cv2.CAP_PROP_FPS)) or 30.0
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_reportados = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
    if ancho <= 0 or alto <= 0:
        captura.release()
        raise RuntimeError("No fue posible determinar la resolucion del video.")

    escritor = cv2.VideoWriter(
        str(ruta_video_salida),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_original,
        (ancho, alto),
    )
    if not escritor.isOpened():
        captura.release()
        raise RuntimeError(f"No fue posible crear: {ruta_video_salida}")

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
    registros = []
    tiempos_detector = []
    tiempos_malla = []
    tiempos_regiones = []
    tiempos_pipeline = []
    estados_sin_deteccion = []
    estados_sin_malla = []
    confianzas = []
    frames_deteccion = 0
    frames_malla = 0
    frames_regiones_completas = 0
    total_detecciones = 0
    conjuntos_recortes_guardados = 0
    numero_frame = 0

    print("\nEVALUACION DE BLAZEFACE + MEDIAPIPE FACE MESH EN VIDEO")
    print("-------------------------------------------------------")
    print(f"Video: {ruta_video}")
    print(f"Resolucion: {ancho} x {alto}")
    print(f"FPS original: {fps_original:.2f}")
    print(f"Frames reportados: {frames_reportados}")
    print(f"Configuracion de regiones: {args.regiones} ({cantidad_objetivo})")
    inicio_total = time.perf_counter()

    try:
        with (
            vision.FaceDetector.create_from_options(opciones_detector) as detector,
            vision.FaceLandmarker.create_from_options(opciones_malla) as facemesh,
        ):
            while True:
                correcto, frame = captura.read()
                if not correcto:
                    break
                timestamp_ms = int(numero_frame * 1000.0 / fps_original)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                inicio_detector = time.perf_counter()
                resultado_detector = detector.detect_for_video(imagen_mp, timestamp_ms)
                tiempo_detector = (time.perf_counter() - inicio_detector) * 1000
                tiempos_detector.append(tiempo_detector)
                total_detecciones += len(resultado_detector.detections)
                deteccion = principal(resultado_detector.detections)
                tiene_deteccion = deteccion is not None
                estados_sin_deteccion.append(not tiene_deteccion)

                confianza = 0.0
                tiempo_malla = 0.0
                tiempo_regiones = 0.0
                malla_exitosa = False
                cantidad_regiones = 0
                puntos_globales = []
                cajas_globales = {}
                caja_rostro = None
                recorte_rostro = None

                if deteccion is not None:
                    frames_deteccion += 1
                    confianza = float(deteccion.categories[0].score)
                    confianzas.append(confianza)
                    caja = deteccion.bounding_box
                    caja_rostro = (
                        caja.origin_x,
                        caja.origin_y,
                        caja.origin_x + caja.width,
                        caja.origin_y + caja.height,
                    )
                    x1, y1, x2, y2 = util.ampliar_xyxy(
                        caja_rostro, args.margen, ancho, alto
                    )
                    recorte = frame[y1:y2, x1:x2]
                    if recorte.size:
                        recorte_rostro = recorte.copy()
                        recorte_rgb = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
                        recorte_mp = mp.Image(
                            image_format=mp.ImageFormat.SRGB, data=recorte_rgb
                        )
                        inicio_malla = time.perf_counter()
                        resultado_malla = facemesh.detect_for_video(
                            recorte_mp, timestamp_ms
                        )
                        tiempo_malla = (time.perf_counter() - inicio_malla) * 1000
                        tiempos_malla.append(tiempo_malla)
                        if resultado_malla.face_landmarks:
                            malla_exitosa = True
                            frames_malla += 1
                            landmarks = resultado_malla.face_landmarks[0]
                            puntos_locales = util.puntos_locales(
                                landmarks, recorte.shape[1], recorte.shape[0]
                            )
                            puntos_globales = [
                                (x1 + px, y1 + py) for px, py in puntos_locales
                            ]
                            inicio_regiones = time.perf_counter()
                            cajas_locales = regiones_util.extraer_regiones(
                                landmarks,
                                recorte.shape[1],
                                recorte.shape[0],
                                extendidas=usar_extendidas,
                            )
                            tiempo_regiones = (
                                time.perf_counter() - inicio_regiones
                            ) * 1000
                            tiempos_regiones.append(tiempo_regiones)
                            for nombre in nombres_regiones:
                                caja_local = cajas_locales.get(nombre)
                                if caja_local is not None:
                                    lx1, ly1, lx2, ly2 = caja_local
                                    cajas_globales[nombre] = (
                                        x1 + lx1,
                                        y1 + ly1,
                                        x1 + lx2,
                                        y1 + ly2,
                                    )
                            cantidad_regiones = len(cajas_globales)
                            if cantidad_regiones == cantidad_objetivo:
                                frames_regiones_completas += 1

                recortes_guardados_frame = 0
                if (
                    args.guardar_recortes_cada > 0
                    and malla_exitosa
                    and cantidad_regiones == cantidad_objetivo
                    and numero_frame % args.guardar_recortes_cada == 0
                    and recorte_rostro is not None
                ):
                    carpeta_frame = carpeta_recortes / f"frame_{numero_frame:06d}"
                    carpeta_frame.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(carpeta_frame / "rostro_completo.jpg"), recorte_rostro)
                    for nombre, (rx1, ry1, rx2, ry2) in cajas_globales.items():
                        region = frame[ry1:ry2, rx1:rx2].copy()
                        if region.size:
                            cv2.imwrite(str(carpeta_frame / f"{nombre}.jpg"), region)
                    conjuntos_recortes_guardados += 1
                    recortes_guardados_frame = 1

                estados_sin_malla.append(not malla_exitosa)
                tiempo_pipeline = tiempo_detector + tiempo_malla + tiempo_regiones
                tiempos_pipeline.append(tiempo_pipeline)

                if caja_rostro is not None:
                    bx1, by1, bx2, by2 = caja_rostro
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"BlazeFace {confianza:.1%}",
                        (bx1, max(20, by1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )
                for punto in puntos_globales:
                    cv2.circle(frame, punto, 1, (255, 255, 255), -1)
                for nombre, (rx1, ry1, rx2, ry2) in cajas_globales.items():
                    cv2.rectangle(
                        frame, (rx1, ry1), (rx2, ry2), COLORES[nombre], 2
                    )

                estado = "Face Mesh OK" if malla_exitosa else "Sin Face Mesh"
                color_estado = (0, 255, 0) if malla_exitosa else (0, 0, 255)
                cv2.putText(
                    frame,
                    f"Frame {numero_frame} | {estado} | Regiones {cantidad_regiones}/{cantidad_objetivo}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    color_estado,
                    2,
                    cv2.LINE_AA,
                )
                escritor.write(frame)
                registros.append(
                    {
                        "frame": numero_frame,
                        "timestamp_ms": timestamp_ms,
                        "detecciones": len(resultado_detector.detections),
                        "confianza_principal": confianza,
                        "malla_exitosa": int(malla_exitosa),
                        "landmarks": 468 if malla_exitosa else 0,
                        "regiones_validas": cantidad_regiones,
                        "recortes_guardados": recortes_guardados_frame,
                        "tiempo_blazeface_ms": tiempo_detector,
                        "tiempo_facemesh_ms": tiempo_malla,
                        "tiempo_regiones_ms": tiempo_regiones,
                        "tiempo_pipeline_ms": tiempo_pipeline,
                    }
                )
                numero_frame += 1
                if numero_frame % 100 == 0:
                    print(f"Frames procesados: {numero_frame}/{frames_reportados}")
    finally:
        captura.release()
        escritor.release()

    duracion_proceso = time.perf_counter() - inicio_total
    if numero_frame == 0:
        raise RuntimeError("El video no contiene frames procesables.")

    with ruta_csv.open("w", newline="", encoding="utf-8-sig") as archivo:
        campos = list(registros[0].keys())
        escritor_csv = csv.DictWriter(archivo, fieldnames=campos)
        escritor_csv.writeheader()
        for fila in registros:
            escritor_csv.writerow(
                {
                    **fila,
                    "confianza_principal": f"{fila['confianza_principal']:.6f}",
                    "tiempo_blazeface_ms": f"{fila['tiempo_blazeface_ms']:.6f}",
                    "tiempo_facemesh_ms": f"{fila['tiempo_facemesh_ms']:.6f}",
                    "tiempo_regiones_ms": f"{fila['tiempo_regiones_ms']:.6f}",
                    "tiempo_pipeline_ms": f"{fila['tiempo_pipeline_ms']:.6f}",
                }
            )

    estad_detector = resumen_tiempos(tiempos_detector)
    estad_malla = resumen_tiempos(tiempos_malla)
    estad_regiones = resumen_tiempos(tiempos_regiones)
    estad_pipeline = resumen_tiempos(tiempos_pipeline)
    racha_deteccion = racha_maxima(estados_sin_deteccion)
    racha_malla = racha_maxima(estados_sin_malla)
    tasa_deteccion = frames_deteccion / numero_frame
    tasa_malla_condicional = frames_malla / frames_deteccion if frames_deteccion else 0.0
    cobertura_pipeline = frames_malla / numero_frame
    tasa_regiones = frames_regiones_completas / frames_malla if frames_malla else 0.0
    confianza_promedio = statistics.mean(confianzas) if confianzas else 0.0
    fps_teoricos = 1000 / estad_pipeline["promedio"] if estad_pipeline["promedio"] else 0.0
    fps_extremo = numero_frame / duracion_proceso if duracion_proceso else 0.0
    factor_real = fps_extremo / fps_original if fps_original else 0.0

    def bloque_tiempos(nombre: str, estad: dict) -> list[str]:
        return [
            nombre,
            f"  Promedio: {estad['promedio']:.3f} ms",
            f"  Mediana: {estad['mediana']:.3f} ms",
            f"  Minimo: {estad['minimo']:.3f} ms",
            f"  Maximo: {estad['maximo']:.3f} ms",
            f"  Desviacion estandar: {estad['desviacion']:.3f} ms",
            f"  Percentil 95: {estad['p95']:.3f} ms",
            "",
        ]

    lineas = [
        "EVALUACION DE BLAZEFACE + MEDIAPIPE FACE MESH EN VIDEO",
        "-------------------------------------------------------",
        f"Video: {ruta_video}",
        f"Modelo BlazeFace: {modelo_blazeface}",
        f"Modelo Face Mesh: {modelo_facemesh}",
        f"Confianza BlazeFace: {args.confianza_blazeface:.2f}",
        f"Confianza Face Mesh: {args.confianza_facemesh:.2f}",
        f"Margen facial: {args.margen:.2%}",
        "Landmarks utilizados: 468",
        f"Configuracion de regiones: {args.regiones}",
        f"Regiones objetivo ({cantidad_objetivo}): {', '.join(nombres_regiones)}",
        "",
        "INFORMACION DEL VIDEO",
        f"Resolucion: {ancho} x {alto}",
        f"FPS original: {fps_original:.2f}",
        f"Frames procesados: {numero_frame}",
        f"Duracion: {numero_frame / fps_original:.2f} s",
        "",
        "RESULTADOS",
        f"Frames con BlazeFace: {frames_deteccion}",
        f"Frames sin BlazeFace: {numero_frame - frames_deteccion}",
        f"Tasa de deteccion BlazeFace: {tasa_deteccion:.4f}",
        f"Detecciones totales: {total_detecciones}",
        f"Confianza promedio BlazeFace: {confianza_promedio:.4f}",
        f"Frames con Face Mesh: {frames_malla}",
        f"Frames sin Face Mesh: {numero_frame - frames_malla}",
        f"Exito Face Mesh condicionado a BlazeFace: {tasa_malla_condicional:.4f}",
        f"Cobertura completa del pipeline: {cobertura_pipeline:.4f}",
        f"Frames con todas las regiones: {frames_regiones_completas}",
        f"Regiones completas condicionadas a malla: {tasa_regiones:.4f}",
        f"Conjuntos de recortes guardados: {conjuntos_recortes_guardados}",
        "",
        "RACHAS DE FALLO",
        f"Mayor racha sin BlazeFace: {racha_deteccion[0]} frames",
        f"Desde frame: {racha_deteccion[1]} hasta: {racha_deteccion[2]}",
        f"Mayor racha sin Face Mesh: {racha_malla[0]} frames",
        f"Desde frame: {racha_malla[1]} hasta: {racha_malla[2]}",
        "",
        "RENDIMIENTO DESPUES DE 5 MEDICIONES DE CALENTAMIENTO",
    ]
    lineas += bloque_tiempos("BlazeFace", estad_detector)
    lineas += bloque_tiempos("Face Mesh", estad_malla)
    lineas += bloque_tiempos(
        f"Extraccion geometrica de regiones ({args.regiones})", estad_regiones
    )
    lineas += bloque_tiempos("Pipeline", estad_pipeline)
    lineas += [
        f"FPS teoricos del pipeline: {fps_teoricos:.2f}",
        f"Tiempo total de procesamiento: {duracion_proceso:.3f} s",
        f"FPS extremo a extremo: {fps_extremo:.2f}",
        f"Factor de tiempo real: {factor_real:.2f}x",
        "",
        "ARCHIVOS GENERADOS",
        f"Video anotado: {ruta_video_salida}",
        f"CSV por frame: {ruta_csv}",
        f"Resumen: {ruta_resumen}",
        f"Recortes morfologicos: {carpeta_recortes if args.guardar_recortes_cada > 0 else 'NO GUARDADOS'}",
    ]
    resumen = "\n".join(lineas)
    ruta_resumen.write_text(resumen, encoding="utf-8")
    print("\n" + resumen)


if __name__ == "__main__":
    main()
