"""Compara dos ejecuciones finales de Face Mesh separando resultados y tiempos."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


FUNCIONALES = (
    "imagen",
    "indice_gt",
    "categoria",
    "ancho_rostro",
    "alto_rostro",
    "blur",
    "oclusion",
    "pose",
    "malla_aislada",
    "regiones_aislada",
    "detectado_blazeface",
    "iou_blazeface",
    "confianza_blazeface",
    "malla_integrada",
    "regiones_integrada",
)


def leer_csv(ruta: Path) -> list[dict]:
    with ruta.open("r", encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


def extraer(texto: str, patron: str) -> float:
    coincidencia = re.search(patron, texto, re.M)
    if not coincidencia:
        raise ValueError(f"Patron no encontrado: {patron}")
    return float(coincidencia.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original",
        default="resultados/fase_02_facemesh/wider_facemesh_final_grandes_c030_m030",
    )
    parser.add_argument(
        "--repeticion",
        default="resultados/fase_02_facemesh/wider_facemesh_final_repeticion_c030_m030",
    )
    args = parser.parse_args()
    original = Path(args.original)
    repeticion = Path(args.repeticion)
    filas_a = leer_csv(original / "resultados_por_rostro.csv")
    filas_b = leer_csv(repeticion / "resultados_por_rostro.csv")

    diferencias = []
    for indice, (a, b) in enumerate(zip(filas_a, filas_b), start=1):
        distintos = [campo for campo in FUNCIONALES if a[campo] != b[campo]]
        if distintos:
            diferencias.append((indice, distintos))
    diferencias += [
        (0, ["cantidad_filas"])
        for _ in range(abs(len(filas_a) - len(filas_b)))
    ]

    texto_a = (original / "resumen_facemesh.txt").read_text(encoding="utf-8")
    texto_b = (repeticion / "resumen_facemesh.txt").read_text(encoding="utf-8")
    patron_tiempo = r"^Pipeline por imagen\s*\n\s+Promedio:\s*([0-9.]+)"
    patron_fps = r"^FPS teoricos del pipeline:\s*([0-9.]+)"
    tiempo_a = extraer(texto_a, patron_tiempo)
    tiempo_b = extraer(texto_b, patron_tiempo)
    fps_a = extraer(texto_a, patron_fps)
    fps_b = extraer(texto_b, patron_fps)

    lineas = [
        "COMPROBACION DE REPETIBILIDAD FACEMESH",
        "---------------------------------------",
        f"Filas ejecucion 1: {len(filas_a)}",
        f"Filas ejecucion 2: {len(filas_b)}",
        f"Diferencias funcionales: {len(diferencias)}",
        f"Resultados funcionales identicos: {'SI' if not diferencias else 'NO'}",
        "",
        f"Tiempo pipeline ejecucion 1: {tiempo_a:.3f} ms",
        f"Tiempo pipeline ejecucion 2: {tiempo_b:.3f} ms",
        f"Variacion absoluta: {abs(tiempo_a - tiempo_b):.3f} ms",
        f"FPS ejecucion 1: {fps_a:.2f}",
        f"FPS ejecucion 2: {fps_b:.2f}",
        "",
        "Las detecciones, mallas y regiones deben coincidir; los tiempos pueden variar por el sistema.",
    ]
    texto = "\n".join(lineas)
    (original / "resumen_repetibilidad.txt").write_text(texto, encoding="utf-8")
    print(texto)
    if diferencias:
        raise RuntimeError("Las ejecuciones no son funcionalmente identicas.")


if __name__ == "__main__":
    main()
