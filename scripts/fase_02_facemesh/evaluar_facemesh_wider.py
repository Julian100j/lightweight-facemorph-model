"""Evalua MediaPipe Face Mesh y el pipeline BlazeFace + Face Mesh en WIDER FACE.

El protocolo conserva la seleccion operacional del experimento anterior:
- pequeno: raiz(area) < 32 px, ignorado;
- mediano: 32 <= raiz(area) < 96 px;
- grande: raiz(area) >= 96 px.

Se ejecutan dos pruebas sobre la misma muestra:
1. Face Mesh aislado, usando el recorte de la anotacion real de WIDER FACE.
2. Pipeline integrado, usando el recorte predicho por BlazeFace cuando existe TP.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import statistics
import time
import ctypes
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.fase_01_blazeface import evaluar_blazeface_wider_operacional as base


COLORES = {
    "ojos": (255, 120, 0),
    "cejas": (0, 180, 0),
    "nariz": (0, 180, 255),
    "boca": (0, 0, 255),
}


def argumentos_linea_comandos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evalua MediaPipe Face Mesh aislado y el pipeline BlazeFace + "
            "Face Mesh en rostros medianos y grandes de WIDER FACE."
        )
    )
    parser.add_argument(
        "--modelo-blazeface",
        default="models/blaze_face_full_range_sparse.tflite",
    )
    parser.add_argument(
        "--modelo-facemesh",
        default="models/face_landmarker.task",
    )
    parser.add_argument("--nombre", default="piloto_sparse")
    parser.add_argument("--confianza-blazeface", type=float, default=0.50)
    parser.add_argument("--confianza-facemesh", type=float, default=0.50)
    parser.add_argument("--supresion", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--margen", type=float, default=0.20)
    parser.add_argument(
        "--limite",
        type=int,
        default=100,
        help="Cantidad de imagenes; 0 procesa todo el subconjunto.",
    )
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--guardar-ejemplos", type=int, default=20)
    parser.add_argument(
        "--particion",
        choices=("todas", "ajuste", "evaluacion"),
        default="todas",
        help=(
            "Divide determinísticamente las imágenes candidatas. Use ajuste "
            "para seleccionar parámetros y evaluacion para el resultado final."
        ),
    )
    parser.add_argument(
        "--fraccion-ajuste",
        type=float,
        default=0.30,
        help="Fracción de imágenes reservada para ajuste (0 < valor < 1).",
    )
    parser.add_argument(
        "--filtrar-calidad",
        action="store_true",
        help="Ignora blur fuerte, oclusion fuerte y pose atipica.",
    )
    parser.add_argument(
        "--solo-grandes",
        action="store_true",
        help="Evalua exclusivamente rostros grandes.",
    )
    return parser.parse_args()


def limitar(valor: int, minimo: int, maximo: int) -> int:
    return max(minimo, min(valor, maximo))


def memoria_rss_mb() -> float:
    """Devuelve la memoria residente actual del proceso sin dependencias externas."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        contador = PROCESS_MEMORY_COUNTERS()
        contador.cb = ctypes.sizeof(contador)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        )
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        proceso = kernel32.GetCurrentProcess()
        correcto = psapi.GetProcessMemoryInfo(
            proceso, ctypes.byref(contador), contador.cb
        )
        return contador.WorkingSetSize / (1024 * 1024) if correcto else 0.0

    statm = Path("/proc/self/statm")
    if statm.exists():
        paginas = int(statm.read_text(encoding="utf-8").split()[1])
        return paginas * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    return 0.0


def ampliar_xyxy(
    caja: tuple[int, int, int, int],
    margen: float,
    ancho_imagen: int,
    alto_imagen: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = caja
    ancho = max(1, x2 - x1)
    alto = max(1, y2 - y1)
    extra_x = round(ancho * margen)
    extra_y = round(alto * margen)
    return (
        limitar(x1 - extra_x, 0, ancho_imagen),
        limitar(y1 - extra_y, 0, alto_imagen),
        limitar(x2 + extra_x, 0, ancho_imagen),
        limitar(y2 + extra_y, 0, alto_imagen),
    )


def indices_conexiones(conexiones) -> set[int]:
    indices: set[int] = set()
    for conexion in conexiones:
        indices.add(conexion.start)
        indices.add(conexion.end)
    return indices


def construir_regiones() -> dict[str, set[int]]:
    conexiones = vision.FaceLandmarksConnections
    return {
        "ojos": (
            indices_conexiones(conexiones.FACE_LANDMARKS_LEFT_EYE)
            | indices_conexiones(conexiones.FACE_LANDMARKS_RIGHT_EYE)
        ),
        "cejas": (
            indices_conexiones(conexiones.FACE_LANDMARKS_LEFT_EYEBROW)
            | indices_conexiones(conexiones.FACE_LANDMARKS_RIGHT_EYEBROW)
        ),
        "nariz": indices_conexiones(conexiones.FACE_LANDMARKS_NOSE),
        "boca": indices_conexiones(conexiones.FACE_LANDMARKS_LIPS),
    }


def puntos_locales(landmarks, ancho: int, alto: int) -> list[tuple[int, int]]:
    return [
        (
            limitar(round(punto.x * ancho), 0, max(0, ancho - 1)),
            limitar(round(punto.y * alto), 0, max(0, alto - 1)),
        )
        for punto in landmarks[:468]
    ]


def caja_region(
    puntos: list[tuple[int, int]],
    indices: set[int],
    ancho: int,
    alto: int,
    relleno: float = 0.18,
) -> tuple[int, int, int, int] | None:
    seleccionados = [puntos[i] for i in indices if i < len(puntos)]
    if not seleccionados:
        return None
    xs = [p[0] for p in seleccionados]
    ys = [p[1] for p in seleccionados]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    extra_x = max(3, round(max(1, x2 - x1) * relleno))
    extra_y = max(3, round(max(1, y2 - y1) * relleno))
    caja = (
        limitar(x1 - extra_x, 0, ancho),
        limitar(y1 - extra_y, 0, alto),
        limitar(x2 + extra_x, 0, ancho),
        limitar(y2 + extra_y, 0, alto),
    )
    return caja if caja[2] > caja[0] and caja[3] > caja[1] else None


def ejecutar_facemesh(
    facemesh,
    imagen,
    caja: tuple[int, int, int, int],
    margen: float,
    regiones: dict[str, set[int]],
) -> dict:
    alto_imagen, ancho_imagen = imagen.shape[:2]
    x1, y1, x2, y2 = ampliar_xyxy(
        caja, margen, ancho_imagen, alto_imagen
    )
    recorte = imagen[y1:y2, x1:x2].copy()
    if recorte.size == 0:
        return {
            "exito": False,
            "tiempo_ms": 0.0,
            "landmarks": 0,
            "regiones": {},
            "puntos_globales": [],
            "caja_recorte": (x1, y1, x2, y2),
            "recorte": recorte,
        }

    recorte_rgb = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
    imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=recorte_rgb)
    inicio = time.perf_counter()
    resultado = facemesh.detect(imagen_mp)
    tiempo_ms = (time.perf_counter() - inicio) * 1000
    if not resultado.face_landmarks:
        return {
            "exito": False,
            "tiempo_ms": tiempo_ms,
            "landmarks": 0,
            "regiones": {},
            "puntos_globales": [],
            "caja_recorte": (x1, y1, x2, y2),
            "recorte": recorte,
        }

    puntos = puntos_locales(
        resultado.face_landmarks[0], recorte.shape[1], recorte.shape[0]
    )
    cajas_regiones = {}
    for nombre, indices in regiones.items():
        caja_local = caja_region(
            puntos, indices, recorte.shape[1], recorte.shape[0]
        )
        if caja_local is not None:
            cajas_regiones[nombre] = caja_local
    puntos_globales = [(x1 + x, y1 + y) for x, y in puntos]
    return {
        "exito": True,
        "tiempo_ms": tiempo_ms,
        "landmarks": len(puntos),
        "regiones": cajas_regiones,
        "puntos_globales": puntos_globales,
        "caja_recorte": (x1, y1, x2, y2),
        "recorte": recorte,
    }


def guardar_recortes(resultado: dict, carpeta: Path) -> None:
    if not resultado["exito"]:
        return
    carpeta.mkdir(parents=True, exist_ok=True)
    recorte = resultado["recorte"]
    cv2.imwrite(str(carpeta / "rostro.jpg"), recorte)
    for nombre, (x1, y1, x2, y2) in resultado["regiones"].items():
        region = recorte[y1:y2, x1:x2]
        if region.size:
            cv2.imwrite(str(carpeta / f"{nombre}.jpg"), region)


def estadistica_tiempos(valores: list[float]) -> dict[str, float]:
    if not valores:
        return {
            "promedio": 0.0,
            "mediana": 0.0,
            "minimo": 0.0,
            "maximo": 0.0,
            "desviacion": 0.0,
            "p95": 0.0,
        }
    return {
        "promedio": statistics.mean(valores),
        "mediana": statistics.median(valores),
        "minimo": min(valores),
        "maximo": max(valores),
        "desviacion": statistics.pstdev(valores) if len(valores) > 1 else 0.0,
        "p95": base.percentil(valores, 0.95),
    }


def division(numerador: int, denominador: int) -> float:
    return numerador / denominador if denominador else 0.0


def nueva_cuenta() -> dict[str, int]:
    return {
        "reales": 0,
        "detectados": 0,
        "malla_aislada": 0,
        "regiones4_aislada": 0,
        "malla_integrada": 0,
        "regiones4_integrada": 0,
    }


def escribir_csv(ruta: Path, filas: list[dict]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if not filas:
        return
    with ruta.open("w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)


def main() -> None:
    args = argumentos_linea_comandos()
    if not 0 < args.fraccion_ajuste < 1:
        raise ValueError("--fraccion-ajuste debe estar entre 0 y 1.")
    modelo_blazeface = Path(args.modelo_blazeface)
    modelo_facemesh = Path(args.modelo_facemesh)
    for ruta, nombre in (
        (modelo_blazeface, "modelo BlazeFace"),
        (modelo_facemesh, "modelo Face Mesh"),
        (base.IMAGENES, "imagenes WIDER FACE"),
        (base.ANOTACIONES, "anotaciones WIDER FACE"),
    ):
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontro {nombre}: {ruta}")

    salida = Path("resultados/fase_02_facemesh") / f"wider_facemesh_{args.nombre}"
    salida_anotadas = salida / "imagenes_anotadas"
    salida_recortes = salida / "recortes_ejemplos"
    salida_anotadas.mkdir(parents=True, exist_ok=True)
    salida_recortes.mkdir(parents=True, exist_ok=True)

    registros = base.leer_anotaciones(base.ANOTACIONES)
    categorias_objetivo = {"grande"} if args.solo_grandes else {"mediano", "grande"}
    candidatos = []
    for registro in registros:
        objetivos = [
            caja
            for caja in registro["cajas"]
            if base.categoria_caja(caja) in categorias_objetivo
            and base.calidad_apta(caja, args.filtrar_calidad)
        ]
        if objetivos:
            candidatos.append(registro)

    candidatos_ordenados = sorted(candidatos, key=lambda r: r["imagen"])
    candidatos_barajados = list(candidatos_ordenados)
    random.Random(args.semilla).shuffle(candidatos_barajados)
    corte_ajuste = round(len(candidatos_barajados) * args.fraccion_ajuste)
    ajuste = candidatos_barajados[:corte_ajuste]
    evaluacion = candidatos_barajados[corte_ajuste:]
    if args.particion == "ajuste":
        seleccionados = ajuste
    elif args.particion == "evaluacion":
        seleccionados = evaluacion
    else:
        seleccionados = candidatos_ordenados

    if args.limite > 0 and args.limite < len(seleccionados):
        seleccionados = random.Random(args.semilla + 1).sample(
            seleccionados, args.limite
        )
    seleccionados.sort(key=lambda r: r["imagen"])

    cantidad_ejemplos = min(args.guardar_ejemplos, len(seleccionados))
    ejemplos = {
        registro["imagen"]
        for registro in random.Random(args.semilla).sample(
            seleccionados, cantidad_ejemplos
        )
    }

    opciones_detector = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(modelo_blazeface)),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=args.confianza_blazeface,
        min_suppression_threshold=args.supresion,
    )
    opciones_facemesh = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(modelo_facemesh)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=args.confianza_facemesh,
        min_face_presence_confidence=args.confianza_facemesh,
        min_tracking_confidence=args.confianza_facemesh,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    regiones = construir_regiones()
    cuentas = {
        "mediano": nueva_cuenta(),
        "grande": nueva_cuenta(),
        "mediano_grande": nueva_cuenta(),
    }
    acumulado_detector = base.nueva_estadistica()
    filas = []
    tiempos_detector = []
    tiempos_aislado = []
    tiempos_integrado = []
    tiempos_pipeline = []
    imagenes_faltantes = 0
    rss_inicial = memoria_rss_mb()
    rss_pico = rss_inicial

    print(f"Imagenes candidatas: {len(candidatos)}")
    print(f"Imagenes que se evaluaran: {len(seleccionados)}")

    with (
        vision.FaceDetector.create_from_options(opciones_detector) as detector,
        vision.FaceLandmarker.create_from_options(opciones_facemesh) as facemesh,
    ):
        rss_pico = max(rss_pico, memoria_rss_mb())
        # Calentamiento para excluir la inicializacion de las metricas.
        if seleccionados:
            primero = seleccionados[0]
            imagen_calentamiento = cv2.imread(
                str(base.IMAGENES / primero["imagen"])
            )
            if imagen_calentamiento is not None:
                rgb = cv2.cvtColor(imagen_calentamiento, cv2.COLOR_BGR2RGB)
                detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                caja_calentamiento = next(
                    (
                        caja
                        for caja in primero["cajas"]
                        if base.categoria_caja(caja) in categorias_objetivo
                        and base.calidad_apta(caja, args.filtrar_calidad)
                    ),
                    None,
                )
                if caja_calentamiento is not None:
                    ejecutar_facemesh(
                        facemesh,
                        imagen_calentamiento,
                        base.a_xyxy(caja_calentamiento),
                        args.margen,
                        regiones,
                    )

        for numero, registro in enumerate(seleccionados, start=1):
            ruta_imagen = base.IMAGENES / registro["imagen"]
            imagen = cv2.imread(str(ruta_imagen))
            if imagen is None:
                imagenes_faltantes += 1
                continue

            reales = []
            for indice, anotacion in enumerate(registro["cajas"]):
                reales.append(
                    {
                        "indice": indice,
                        "xyxy": base.a_xyxy(anotacion),
                        "categoria": base.categoria_caja(anotacion),
                        "calidad_apta": base.calidad_apta(
                            anotacion, args.filtrar_calidad
                        ),
                        "blur": anotacion["blur"],
                        "oclusion": anotacion["oclusion"],
                        "pose": anotacion["pose"],
                    }
                )
            objetivos = [
                real
                for real in reales
                if real["categoria"] in categorias_objetivo
                and real["calidad_apta"]
            ]

            imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
            imagen_mp = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=imagen_rgb
            )
            inicio_detector = time.perf_counter()
            resultado_detector = detector.detect(imagen_mp)
            tiempo_detector = (time.perf_counter() - inicio_detector) * 1000
            tiempos_detector.append(tiempo_detector)

            predicciones = []
            for indice, deteccion in enumerate(resultado_detector.detections):
                caja = deteccion.bounding_box
                predicciones.append(
                    {
                        "indice": indice,
                        "xyxy": (
                            caja.origin_x,
                            caja.origin_y,
                            caja.origin_x + caja.width,
                            caja.origin_y + caja.height,
                        ),
                        "confianza": deteccion.categories[0].score,
                    }
                )

            evaluacion_detector = base.evaluar_ambito(
                reales, predicciones, categorias_objetivo, args.iou
            )
            base.acumular(acumulado_detector, evaluacion_detector)
            coincidencias = {
                real["indice"]: (prediccion, valor)
                for real, prediccion, valor in evaluacion_detector["coincidencias"]
            }

            guardar_ejemplo = registro["imagen"] in ejemplos
            anotada = imagen.copy()
            tiempo_integrado_imagen = 0.0

            for real in objetivos:
                categoria = real["categoria"]
                resultado_aislado = ejecutar_facemesh(
                    facemesh,
                    imagen,
                    real["xyxy"],
                    args.margen,
                    regiones,
                )
                tiempos_aislado.append(resultado_aislado["tiempo_ms"])
                aislado_regiones = len(resultado_aislado["regiones"])

                coincidencia = coincidencias.get(real["indice"])
                prediccion, valor_iou = coincidencia or (None, 0.0)
                resultado_integrado = None
                if prediccion is not None:
                    resultado_integrado = ejecutar_facemesh(
                        facemesh,
                        imagen,
                        prediccion["xyxy"],
                        args.margen,
                        regiones,
                    )
                    tiempos_integrado.append(resultado_integrado["tiempo_ms"])
                    tiempo_integrado_imagen += resultado_integrado["tiempo_ms"]

                integrado_exito = bool(
                    resultado_integrado and resultado_integrado["exito"]
                )
                integrado_regiones = (
                    len(resultado_integrado["regiones"])
                    if resultado_integrado
                    else 0
                )

                for ambito in (categoria, "mediano_grande"):
                    cuenta = cuentas[ambito]
                    cuenta["reales"] += 1
                    cuenta["detectados"] += int(prediccion is not None)
                    cuenta["malla_aislada"] += int(resultado_aislado["exito"])
                    cuenta["regiones4_aislada"] += int(aislado_regiones == 4)
                    cuenta["malla_integrada"] += int(integrado_exito)
                    cuenta["regiones4_integrada"] += int(
                        integrado_regiones == 4
                    )

                x1, y1, x2, y2 = real["xyxy"]
                ancho_rostro = x2 - x1
                alto_rostro = y2 - y1
                filas.append(
                    {
                        "imagen": registro["imagen"],
                        "indice_gt": real["indice"],
                        "categoria": categoria,
                        "ancho_rostro": ancho_rostro,
                        "alto_rostro": alto_rostro,
                        "blur": real["blur"],
                        "oclusion": real["oclusion"],
                        "pose": real["pose"],
                        "malla_aislada": int(resultado_aislado["exito"]),
                        "regiones_aislada": aislado_regiones,
                        "tiempo_aislada_ms": f"{resultado_aislado['tiempo_ms']:.4f}",
                        "detectado_blazeface": int(prediccion is not None),
                        "iou_blazeface": f"{valor_iou:.4f}",
                        "confianza_blazeface": (
                            f"{prediccion['confianza']:.4f}"
                            if prediccion
                            else ""
                        ),
                        "malla_integrada": int(integrado_exito),
                        "regiones_integrada": integrado_regiones,
                        "tiempo_integrada_ms": (
                            f"{resultado_integrado['tiempo_ms']:.4f}"
                            if resultado_integrado
                            else ""
                        ),
                    }
                )

                if guardar_ejemplo:
                    color_gt = (0, 200, 0)
                    cv2.rectangle(anotada, (x1, y1), (x2, y2), color_gt, 2)
                    cv2.putText(
                        anotada,
                        f"GT {categoria}",
                        (x1, max(16, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color_gt,
                        1,
                    )
                    if resultado_integrado and resultado_integrado["exito"]:
                        for punto in resultado_integrado["puntos_globales"]:
                            cv2.circle(anotada, punto, 1, (255, 255, 255), -1)
                        rx0, ry0, _, _ = resultado_integrado["caja_recorte"]
                        for nombre, caja_local in resultado_integrado[
                            "regiones"
                        ].items():
                            lx1, ly1, lx2, ly2 = caja_local
                            cv2.rectangle(
                                anotada,
                                (rx0 + lx1, ry0 + ly1),
                                (rx0 + lx2, ry0 + ly2),
                                COLORES[nombre],
                                1,
                            )
                        nombre_seguro = registro["imagen"].replace("/", "__")
                        guardar_recortes(
                            resultado_integrado,
                            salida_recortes
                            / Path(nombre_seguro).stem
                            / f"rostro_{real['indice']}",
                        )
                    elif prediccion is not None:
                        px1, py1, px2, py2 = prediccion["xyxy"]
                        cv2.rectangle(
                            anotada, (px1, py1), (px2, py2), (0, 0, 255), 2
                        )

            tiempos_pipeline.append(tiempo_detector + tiempo_integrado_imagen)
            if guardar_ejemplo:
                nombre_salida = registro["imagen"].replace("/", "__")
                cv2.imwrite(str(salida_anotadas / nombre_salida), anotada)

            if numero % 10 == 0 or numero == len(seleccionados):
                print(f"Procesadas: {numero}/{len(seleccionados)}")
            rss_pico = max(rss_pico, memoria_rss_mb())

    escribir_csv(salida / "resultados_por_rostro.csv", filas)

    precision_detector, recall_detector, f1_detector, iou_detector = (
        base.metricas(acumulado_detector)
    )
    estad_detector = estadistica_tiempos(tiempos_detector)
    estad_aislado = estadistica_tiempos(tiempos_aislado)
    estad_integrado = estadistica_tiempos(tiempos_integrado)
    estad_pipeline = estadistica_tiempos(tiempos_pipeline)

    resumen = [
        "EVALUACION DE MEDIAPIPE FACE MESH EN WIDER FACE",
        "------------------------------------------------",
        f"Modelo BlazeFace: {modelo_blazeface}",
        f"Modelo Face Mesh: {modelo_facemesh}",
        f"Tamano modelo Face Mesh: {modelo_facemesh.stat().st_size / (1024 * 1024):.2f} MB",
        f"Plataforma: {platform.system()} {platform.machine()}",
        f"Procesador: {platform.processor() or 'No reportado'}",
        f"Semilla: {args.semilla}",
        f"Particion: {args.particion}",
        f"Fraccion de ajuste: {args.fraccion_ajuste:.2f}",
        f"Imagenes candidatas totales: {len(candidatos)}",
        f"Imagenes en ajuste: {len(ajuste)}",
        f"Imagenes en evaluacion: {len(evaluacion)}",
        f"Imagenes evaluadas: {len(seleccionados) - imagenes_faltantes}",
        f"Imagenes faltantes: {imagenes_faltantes}",
        f"Filtro de calidad: {'SI' if args.filtrar_calidad else 'NO'}",
        f"Solo grandes: {'SI' if args.solo_grandes else 'NO'}",
        f"Confianza BlazeFace: {args.confianza_blazeface:.2f}",
        f"Confianza Face Mesh: {args.confianza_facemesh:.2f}",
        f"IoU minimo: {args.iou:.2f}",
        f"Margen facial: {args.margen:.2%}",
        "Landmarks utilizados: 468",
        "",
        "PROTOCOLO",
        "Pequeno: raiz(area) < 32 px, ignorado.",
        "Mediano: 32 <= raiz(area) < 96 px.",
        "Grande: raiz(area) >= 96 px.",
        "Face Mesh aislado usa la caja real de WIDER FACE.",
        "Pipeline integrado usa la caja predicha por BlazeFace si es TP.",
        "",
        "BLAZEFACE EN EL SUBCONJUNTO",
        f"Rostros reales objetivo: {acumulado_detector['reales']}",
        f"Verdaderos positivos: {acumulado_detector['tp']}",
        f"Falsos positivos: {acumulado_detector['fp']}",
        f"Falsos negativos: {acumulado_detector['fn']}",
        f"Precision: {precision_detector:.4f}",
        f"Recall: {recall_detector:.4f}",
        f"F1: {f1_detector:.4f}",
        f"IoU promedio: {iou_detector:.4f}",
        "",
        "FACE MESH POR TAMANO",
    ]
    ambitos_resumen = (
        ["grande"] if args.solo_grandes else ["mediano", "grande", "mediano_grande"]
    )
    for ambito in ambitos_resumen:
        cuenta = cuentas[ambito]
        resumen.extend(
            [
                f"Ambito: {ambito}",
                f"  Rostros reales: {cuenta['reales']}",
                f"  Detectados por BlazeFace: {cuenta['detectados']}",
                (
                    "  Recall de BlazeFace: "
                    f"{division(cuenta['detectados'], cuenta['reales']):.4f}"
                ),
                f"  Malla aislada exitosa: {cuenta['malla_aislada']}",
                (
                    "  Tasa de malla aislada: "
                    f"{division(cuenta['malla_aislada'], cuenta['reales']):.4f}"
                ),
                f"  Cuatro regiones aisladas: {cuenta['regiones4_aislada']}",
                (
                    "  Tasa de cuatro regiones aisladas: "
                    f"{division(cuenta['regiones4_aislada'], cuenta['reales']):.4f}"
                ),
                f"  Malla integrada exitosa: {cuenta['malla_integrada']}",
                (
                    "  Exito Face Mesh condicionado a BlazeFace: "
                    f"{division(cuenta['malla_integrada'], cuenta['detectados']):.4f}"
                ),
                (
                    "  Cobertura extremo a extremo: "
                    f"{division(cuenta['malla_integrada'], cuenta['reales']):.4f}"
                ),
                f"  Cuatro regiones integradas: {cuenta['regiones4_integrada']}",
                "",
            ]
        )

    def agregar_tiempos(titulo: str, valores: dict[str, float]) -> None:
        resumen.extend(
            [
                titulo,
                f"  Promedio: {valores['promedio']:.3f} ms",
                f"  Mediana: {valores['mediana']:.3f} ms",
                f"  Minimo: {valores['minimo']:.3f} ms",
                f"  Maximo: {valores['maximo']:.3f} ms",
                f"  Desviacion estandar: {valores['desviacion']:.3f} ms",
                f"  Percentil 95: {valores['p95']:.3f} ms",
                "",
            ]
        )

    resumen.append("RENDIMIENTO DESPUES DEL CALENTAMIENTO")
    agregar_tiempos("BlazeFace por imagen", estad_detector)
    agregar_tiempos("Face Mesh aislado por rostro", estad_aislado)
    agregar_tiempos("Face Mesh integrado por rostro detectado", estad_integrado)
    agregar_tiempos("Pipeline por imagen", estad_pipeline)
    fps_pipeline = (
        1000 / estad_pipeline["promedio"]
        if estad_pipeline["promedio"]
        else 0.0
    )
    resumen.extend(
        [
            f"FPS teoricos del pipeline: {fps_pipeline:.2f}",
            f"Memoria RSS inicial: {rss_inicial:.2f} MB",
            f"Memoria RSS pico observada: {rss_pico:.2f} MB",
            f"Incremento RSS observado: {max(0.0, rss_pico - rss_inicial):.2f} MB",
            "",
            "ARCHIVOS GENERADOS",
            f"CSV por rostro: {salida / 'resultados_por_rostro.csv'}",
            f"Imagenes anotadas: {salida_anotadas}",
            f"Recortes de ejemplos: {salida_recortes}",
        ]
    )
    texto = "\n".join(resumen)
    (salida / "resumen_facemesh.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto)


if __name__ == "__main__":
    main()
