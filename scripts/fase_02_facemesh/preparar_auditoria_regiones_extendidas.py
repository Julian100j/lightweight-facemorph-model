"""Genera hojas de contacto para auditar las ocho regiones extendidas."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.fase_02_facemesh.regiones_facemesh import REGIONES_EXTENDIDAS


ORDEN = ("rostro",) + REGIONES_EXTENDIDAS
ANCHO_PANEL = 140
ALTO_PANEL = 115
ALTO_FILA = 148
POR_HOJA = 5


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
    p = argparse.ArgumentParser()
    p.add_argument(
        "--recortes",
        default=(
            "resultados/fase_02_facemesh/"
            "regiones_facemesh_final_extendido_evaluacion/recortes_ejemplos"
        ),
    )
    p.add_argument(
        "--salida",
        default=(
            "resultados/fase_02_facemesh/"
            "regiones_facemesh_final_extendido_evaluacion/auditoria_visual"
        ),
    )
    args = p.parse_args()
    raiz = Path(args.recortes)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    candidatos = sorted(
        carpeta
        for carpeta in raiz.glob("muestra_*")
        if carpeta.is_dir() and (carpeta / "rostro.jpg").is_file()
    )

    filas = []
    for indice, carpeta in enumerate(candidatos, start=1):
        fila = {
            "id": indice,
            "carpeta": str(carpeta),
            "hoja": (indice - 1) // POR_HOJA + 1,
            "fila": (indice - 1) % POR_HOJA + 1,
        }
        for nombre in REGIONES_EXTENDIDAS:
            fila[nombre] = ""
        fila["resultado_global"] = ""
        fila["observacion"] = ""
        filas.append(fila)

    if filas:
        with (salida / "muestra_auditoria.csv").open("w", newline="", encoding="utf-8-sig") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=list(filas[0].keys()))
            escritor.writeheader()
            escritor.writerows(filas)

    total_hojas = (len(candidatos) + POR_HOJA - 1) // POR_HOJA
    for numero_hoja in range(1, total_hojas + 1):
        inicio = (numero_hoja - 1) * POR_HOJA
        grupo = candidatos[inicio : inicio + POR_HOJA]
        ancho = ANCHO_PANEL * len(ORDEN)
        alto = 38 + ALTO_FILA * len(grupo)
        hoja = np.full((alto, ancho, 3), 255, dtype=np.uint8)
        for columna, nombre in enumerate(ORDEN):
            etiqueta = nombre.replace("pomulo_", "pom_")[:12].upper()
            cv2.putText(hoja, etiqueta, (columna * ANCHO_PANEL + 5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (10, 10, 10), 1, cv2.LINE_AA)
        for fila, carpeta in enumerate(grupo):
            identificador = inicio + fila + 1
            y = 38 + fila * ALTO_FILA
            for columna, nombre in enumerate(ORDEN):
                ruta = carpeta / f"{nombre}.jpg"
                imagen = cv2.imread(str(ruta))
                if imagen is None:
                    panel = np.full((ALTO_PANEL, ANCHO_PANEL, 3), 225, dtype=np.uint8)
                    cv2.putText(panel, "FALTANTE", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 180), 1)
                else:
                    panel = ajustar(imagen, ANCHO_PANEL, ALTO_PANEL)
                x = columna * ANCHO_PANEL
                hoja[y : y + ALTO_PANEL, x : x + ANCHO_PANEL] = panel
                cv2.rectangle(hoja, (x, y), (x + ANCHO_PANEL - 1, y + ALTO_PANEL - 1), (190, 190, 190), 1)
            cv2.putText(hoja, f"ID {identificador:03d}", (6, y + ALTO_PANEL + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.imwrite(str(salida / f"hoja_{numero_hoja:02d}.jpg"), hoja)

    instrucciones = [
        "AUDITORIA DE REGIONES EXTENDIDAS",
        "Clasifique cada region como: correcta, parcial, incorrecta o faltante.",
        "Correcta: contiene principalmente la region anatomica esperada.",
        "Parcial: contiene la region, pero esta recortada o incluye demasiado contexto.",
        "Incorrecta: corresponde a otra zona o no permite reconocer la region.",
        "Faltante: el archivo no fue generado.",
    ]
    (salida / "INSTRUCCIONES.txt").write_text("\n".join(instrucciones), encoding="utf-8")
    print(f"Muestras: {len(candidatos)}")
    print(f"Hojas: {total_hojas}")
    print(f"CSV: {salida / 'muestra_auditoria.csv'}")


if __name__ == "__main__":
    main()
