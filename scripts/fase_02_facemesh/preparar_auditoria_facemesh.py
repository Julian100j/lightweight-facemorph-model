"""Crea hojas de contacto para auditar visualmente 100 recortes de Face Mesh."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np


ORDEN = ("rostro", "ojos", "cejas", "nariz", "boca")
ANCHO_PANEL = 190
ALTO_PANEL = 135
ALTO_FILA = 175
POR_HOJA = 10


def ajustar(imagen: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    lienzo = np.full((alto, ancho, 3), 245, dtype=np.uint8)
    h, w = imagen.shape[:2]
    escala = min(ancho / w, alto / h)
    nuevo_w = max(1, round(w * escala))
    nuevo_h = max(1, round(h * escala))
    redimensionada = cv2.resize(imagen, (nuevo_w, nuevo_h))
    x = (ancho - nuevo_w) // 2
    y = (alto - nuevo_h) // 2
    lienzo[y : y + nuevo_h, x : x + nuevo_w] = redimensionada
    return lienzo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recortes",
        default=(
            "resultados/fase_02_facemesh/wider_facemesh_final_grandes_c030_m030/"
            "recortes_ejemplos"
        ),
    )
    parser.add_argument(
        "--salida",
        default=(
            "resultados/fase_02_facemesh/wider_facemesh_final_grandes_c030_m030/"
            "auditoria_visual"
        ),
    )
    parser.add_argument("--cantidad", type=int, default=100)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()

    raiz = Path(args.recortes)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    candidatos = sorted(
        p
        for p in raiz.rglob("rostro_*")
        if p.is_dir() and all((p / f"{nombre}.jpg").is_file() for nombre in ORDEN)
    )
    cantidad = min(args.cantidad, len(candidatos))
    muestra = random.Random(args.semilla).sample(candidatos, cantidad)
    muestra.sort(key=lambda p: str(p))

    filas_csv = []
    for indice, carpeta in enumerate(muestra, start=1):
        filas_csv.append(
            {
                "id": indice,
                "carpeta": str(carpeta),
                "hoja": (indice - 1) // POR_HOJA + 1,
                "fila": (indice - 1) % POR_HOJA + 1,
                "ojos": "",
                "cejas": "",
                "nariz": "",
                "boca": "",
                "resultado_global": "",
                "observacion": "",
            }
        )

    with (salida / "muestra_auditoria.csv").open(
        "w", encoding="utf-8", newline=""
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas_csv[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas_csv)

    total_hojas = (cantidad + POR_HOJA - 1) // POR_HOJA
    for numero_hoja in range(1, total_hojas + 1):
        inicio = (numero_hoja - 1) * POR_HOJA
        grupo = muestra[inicio : inicio + POR_HOJA]
        ancho = ANCHO_PANEL * len(ORDEN)
        alto = 38 + ALTO_FILA * len(grupo)
        hoja = np.full((alto, ancho, 3), 255, dtype=np.uint8)
        for columna, nombre in enumerate(ORDEN):
            cv2.putText(
                hoja,
                nombre.upper(),
                (columna * ANCHO_PANEL + 8, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (10, 10, 10),
                2,
                cv2.LINE_AA,
            )
        for fila, carpeta in enumerate(grupo):
            identificador = inicio + fila + 1
            y = 38 + fila * ALTO_FILA
            for columna, nombre in enumerate(ORDEN):
                imagen = cv2.imread(str(carpeta / f"{nombre}.jpg"))
                panel = ajustar(imagen, ANCHO_PANEL, ALTO_PANEL)
                x = columna * ANCHO_PANEL
                hoja[y : y + ALTO_PANEL, x : x + ANCHO_PANEL] = panel
                cv2.rectangle(
                    hoja, (x, y), (x + ANCHO_PANEL - 1, y + ALTO_PANEL - 1),
                    (190, 190, 190), 1
                )
            etiqueta = f"ID {identificador:03d}  {carpeta.parent.name[:70]} / {carpeta.name}"
            cv2.putText(
                hoja,
                etiqueta,
                (8, y + ALTO_PANEL + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(salida / f"hoja_{numero_hoja:02d}.jpg"), hoja)

    print(f"Rostros disponibles: {len(candidatos)}")
    print(f"Rostros seleccionados: {cantidad}")
    print(f"Hojas generadas: {total_hojas}")
    print(f"Manifest: {salida / 'muestra_auditoria.csv'}")


if __name__ == "__main__":
    main()
