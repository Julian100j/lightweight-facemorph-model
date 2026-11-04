"""Compara el costo de 4 regiones base frente a 8 regiones de Face Mesh."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.fase_01_blazeface import evaluar_blazeface_wider_operacional as base
from scripts.fase_02_facemesh.regiones_facemesh import (
    COLORES,
    REGIONES_BASE,
    REGIONES_EXTENDIDAS,
    extraer_regiones,
)


def argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default="models/face_landmarker.task")
    p.add_argument("--nombre", default="piloto_extendido_100")
    p.add_argument("--confianza", type=float, default=0.30)
    p.add_argument("--margen", type=float, default=0.30)
    p.add_argument("--limite", type=int, default=100)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--particion", choices=("ajuste", "evaluacion", "todas"), default="evaluacion")
    p.add_argument("--fraccion-ajuste", type=float, default=0.30)
    p.add_argument("--solo-grandes", action="store_true")
    p.add_argument("--filtrar-calidad", action="store_true")
    p.add_argument("--guardar-ejemplos", type=int, default=30)
    p.add_argument(
        "--repeticiones-cajas",
        type=int,
        default=20,
        help="Repeticiones para medir con estabilidad el costo geometrico.",
    )
    return p.parse_args()


def limitar(v: int, minimo: int, maximo: int) -> int:
    return max(minimo, min(v, maximo))


def ampliar(caja, margen: float, ancho: int, alto: int):
    x, y, w, h = caja["caja"] if isinstance(caja, dict) else caja
    dx, dy = round(w * margen), round(h * margen)
    return (
        limitar(x - dx, 0, ancho),
        limitar(y - dy, 0, alto),
        limitar(x + w + dx, 0, ancho),
        limitar(y + h + dy, 0, alto),
    )


def p95(valores):
    return base.percentil(valores, 0.95) if valores else 0.0


def promedio(valores):
    return statistics.fmean(valores) if valores else 0.0


def porcentaje(n, d):
    return n / d if d else 0.0


def seleccionar(args):
    categorias = {"grande"} if args.solo_grandes else {"mediano", "grande"}
    candidatos = []
    for registro in base.leer_anotaciones(base.ANOTACIONES):
        cajas = [
            caja
            for caja in registro["cajas"]
            if base.categoria_caja(caja) in categorias
            and base.calidad_apta(caja, args.filtrar_calidad)
        ]
        if cajas:
            candidatos.append({"imagen": registro["imagen"], "cajas": cajas})
    candidatos.sort(key=lambda item: item["imagen"])
    barajados = list(candidatos)
    random.Random(args.semilla).shuffle(barajados)
    corte = round(len(barajados) * args.fraccion_ajuste)
    if args.particion == "ajuste":
        seleccionados = barajados[:corte]
    elif args.particion == "evaluacion":
        seleccionados = barajados[corte:]
    else:
        seleccionados = candidatos
    if 0 < args.limite < len(seleccionados):
        seleccionados = random.Random(args.semilla + 1).sample(seleccionados, args.limite)
    return sorted(seleccionados, key=lambda item: item["imagen"])


def main() -> None:
    args = argumentos()
    modelo = Path(args.modelo)
    for ruta, nombre in ((modelo, "modelo"), (base.IMAGENES, "imagenes"), (base.ANOTACIONES, "anotaciones")):
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontro {nombre}: {ruta}")
    if not 0 < args.fraccion_ajuste < 1:
        raise ValueError("--fraccion-ajuste debe estar entre 0 y 1")

    salida = Path("resultados/fase_02_facemesh") / f"regiones_facemesh_{args.nombre}"
    ejemplos = salida / "ejemplos_anotados"
    recortes = salida / "recortes_ejemplos"
    ejemplos.mkdir(parents=True, exist_ok=True)
    recortes.mkdir(parents=True, exist_ok=True)
    seleccionados = seleccionar(args)
    cantidad_imagenes_ejemplo = min(args.guardar_ejemplos, len(seleccionados))
    imagenes_ejemplo = {
        item["imagen"]
        for item in random.Random(args.semilla + 2).sample(
            seleccionados, cantidad_imagenes_ejemplo
        )
    }

    opciones = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(modelo)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=args.confianza,
        min_face_presence_confidence=args.confianza,
        min_tracking_confidence=args.confianza,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    caras = mallas = completas_base = completas_ext = 0
    disponibilidad = Counter()
    tiempos_malla = []
    tiempos_base = []
    tiempos_ext = []
    areas = defaultdict(list)
    filas = []
    ejemplos_guardados = 0

    with vision.FaceLandmarker.create_from_options(opciones) as facemesh:
        for registro in seleccionados:
            imagen = cv2.imread(str(base.IMAGENES / registro["imagen"]))
            if imagen is None:
                continue
            alto_img, ancho_img = imagen.shape[:2]
            for numero_cara, caja_gt in enumerate(registro["cajas"]):
                caras += 1
                x1, y1, x2, y2 = ampliar(caja_gt, args.margen, ancho_img, alto_img)
                rostro = imagen[y1:y2, x1:x2].copy()
                if rostro.size == 0:
                    continue
                rgb = cv2.cvtColor(rostro, cv2.COLOR_BGR2RGB)
                inicio = time.perf_counter_ns()
                resultado = facemesh.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                tiempos_malla.append((time.perf_counter_ns() - inicio) / 1e6)
                if not resultado.face_landmarks:
                    continue
                mallas += 1
                landmarks = resultado.face_landmarks[0]
                alto, ancho = rostro.shape[:2]

                cajas_base = extraer_regiones(landmarks, ancho, alto, extendidas=False)
                cajas_ext = extraer_regiones(landmarks, ancho, alto, extendidas=True)
                for repeticion in range(args.repeticiones_cajas):
                    if repeticion % 2 == 0:
                        inicio = time.perf_counter_ns()
                        extraer_regiones(landmarks, ancho, alto, extendidas=False)
                        tiempos_base.append((time.perf_counter_ns() - inicio) / 1e6)
                        inicio = time.perf_counter_ns()
                        extraer_regiones(landmarks, ancho, alto, extendidas=True)
                        tiempos_ext.append((time.perf_counter_ns() - inicio) / 1e6)
                    else:
                        inicio = time.perf_counter_ns()
                        extraer_regiones(landmarks, ancho, alto, extendidas=True)
                        tiempos_ext.append((time.perf_counter_ns() - inicio) / 1e6)
                        inicio = time.perf_counter_ns()
                        extraer_regiones(landmarks, ancho, alto, extendidas=False)
                        tiempos_base.append((time.perf_counter_ns() - inicio) / 1e6)

                for nombre in cajas_ext:
                    disponibilidad[nombre] += 1
                    bx1, by1, bx2, by2 = cajas_ext[nombre]
                    areas[nombre].append(((bx2 - bx1) * (by2 - by1)) / (ancho * alto))
                base_ok = all(nombre in cajas_base for nombre in REGIONES_BASE)
                ext_ok = all(nombre in cajas_ext for nombre in REGIONES_EXTENDIDAS)
                completas_base += int(base_ok)
                completas_ext += int(ext_ok)
                filas.append(
                    {
                        "imagen": registro["imagen"],
                        "cara": numero_cara,
                        "malla": 1,
                        "regiones_base_completas": int(base_ok),
                        "regiones_extendidas_completas": int(ext_ok),
                        "tiempo_malla_ms": tiempos_malla[-1],
                        "tiempo_cajas_base_ms": promedio(tiempos_base[-args.repeticiones_cajas:]),
                        "tiempo_cajas_extendidas_ms": promedio(tiempos_ext[-args.repeticiones_cajas:]),
                    }
                )

                if (
                    registro["imagen"] in imagenes_ejemplo
                    and ejemplos_guardados < args.guardar_ejemplos
                ):
                    anotada = rostro.copy()
                    carpeta = recortes / f"muestra_{ejemplos_guardados + 1:03d}"
                    carpeta.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(carpeta / "rostro.jpg"), rostro)
                    for nombre, (bx1, by1, bx2, by2) in cajas_ext.items():
                        color = COLORES[nombre]
                        cv2.rectangle(anotada, (bx1, by1), (bx2, by2), color, 2)
                        cv2.putText(anotada, nombre, (bx1, max(14, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
                        region = rostro[by1:by2, bx1:bx2]
                        if region.size:
                            cv2.imwrite(str(carpeta / f"{nombre}.jpg"), region)
                    cv2.imwrite(str(ejemplos / f"muestra_{ejemplos_guardados + 1:03d}.jpg"), anotada)
                    ejemplos_guardados += 1

    salida.mkdir(parents=True, exist_ok=True)
    if filas:
        with (salida / "resultados_por_rostro.csv").open("w", newline="", encoding="utf-8-sig") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=list(filas[0].keys()))
            escritor.writeheader()
            escritor.writerows(filas)

    t_malla = promedio(tiempos_malla)
    t_base = promedio(tiempos_base)
    t_ext = promedio(tiempos_ext)
    sobrecosto = max(0.0, t_ext - t_base)
    lineas = [
        "COMPARACION DE REGIONES FACEMESH",
        "---------------------------------",
        f"Particion: {args.particion}",
        f"Imagenes seleccionadas: {len(seleccionados)}",
        f"Rostros objetivo: {caras}",
        f"Mallas obtenidas: {mallas}",
        f"Exito de malla: {porcentaje(mallas, caras):.4f}",
        "",
        f"Conjunto base completo: {completas_base} / {mallas} = {porcentaje(completas_base, mallas):.4f}",
        f"Conjunto extendido completo: {completas_ext} / {mallas} = {porcentaje(completas_ext, mallas):.4f}",
        "",
        f"Tiempo Face Mesh promedio: {t_malla:.4f} ms",
        f"Tiempo cajas base promedio: {t_base:.6f} ms",
        f"Tiempo cajas extendidas promedio: {t_ext:.6f} ms",
        f"Sobrecosto de cajas extendidas: {sobrecosto:.6f} ms",
        f"Sobrecosto relativo frente a Face Mesh: {porcentaje(sobrecosto, t_malla) * 100:.4f} %",
        f"P95 cajas extendidas: {p95(tiempos_ext):.6f} ms",
        "",
        "DISPONIBILIDAD Y AREA MEDIA RELATIVA",
    ]
    for nombre in REGIONES_EXTENDIDAS:
        lineas.append(
            f"{nombre}: {disponibilidad[nombre]} / {mallas} = {porcentaje(disponibilidad[nombre], mallas):.4f}; area={promedio(areas[nombre]):.4f}"
        )
    lineas += [
        "",
        "Nota: las cajas adicionales se calculan sobre los mismos 468 landmarks; no ejecutan otra red neuronal.",
        "El costo de MobileFaceNet para usar estas regiones se medira por separado.",
        f"CSV: {salida / 'resultados_por_rostro.csv'}",
        f"Ejemplos: {ejemplos}",
    ]
    resumen = "\n".join(lineas)
    (salida / "resumen_regiones.txt").write_text(resumen, encoding="utf-8")
    print(resumen)


if __name__ == "__main__":
    main()
