"""Evalúa verificación facial con un MobileFaceNet ONNX de una sola entrada."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np


def cargar_pares(ruta):
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    pares = []
    for fila in filas:
        etiqueta = int(fila["misma_persona"])
        if etiqueta not in (0, 1):
            raise ValueError("misma_persona debe ser 0 o 1")
        a, b = ((ruta.parent / fila[campo]).resolve() for campo in ("a", "b"))
        if a == b:
            raise ValueError(f"Par con la misma imagen: {a}")
        pares.append((a, b, etiqueta))
    if {etiqueta for _, _, etiqueta in pares} != {0, 1}:
        raise ValueError(f"Se requieren pares positivos y negativos en {ruta}")
    return pares


def metricas(scores, etiquetas, umbral):
    aceptados = scores >= umbral
    positivos = etiquetas == 1
    far = float(aceptados[~positivos].mean())
    tar = float(aceptados[positivos].mean())
    return {
        "exactitud": float((aceptados == positivos).mean()),
        "exactitud_balanceada": (tar + 1 - far) / 2,
        "far": far,
        "tar": tar,
        "frr": 1 - tar,
    }


def calibrar(scores, etiquetas):
    candidatos = np.r_[np.nextafter(scores.max(), np.inf), np.unique(scores)[::-1]]
    return float(max(candidatos, key=lambda u: metricas(scores, etiquetas, u)["exactitud_balanceada"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", required=True, type=Path)
    parser.add_argument("--ajuste", required=True, type=Path)
    parser.add_argument("--prueba", required=True, type=Path)
    parser.add_argument("--salida", required=True, type=Path)
    parser.add_argument("--media", nargs=3, type=float, required=True, metavar=("R", "G", "B"))
    parser.add_argument("--desviacion", nargs=3, type=float, required=True, metavar=("R", "G", "B"))
    args = parser.parse_args()
    media = np.asarray(args.media, dtype=np.float32)
    desviacion = np.asarray(args.desviacion, dtype=np.float32)
    if not np.isfinite(media).all() or not np.isfinite(desviacion).all() or (desviacion <= 0).any():
        parser.error("La normalización RGB debe ser finita y la desviación positiva.")
    ajuste, prueba = cargar_pares(args.ajuste), cargar_pares(args.prueba)
    imagenes_ajuste = {p for a, b, _ in ajuste for p in (a, b)}
    imagenes_prueba = {p for a, b, _ in prueba for p in (a, b)}
    if imagenes_ajuste & imagenes_prueba:
        parser.error("Ajuste y prueba comparten imágenes.")

    red = cv2.dnn.readNetFromONNX(str(args.modelo))
    red.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    red.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    tiempos = []
    vectores = {}
    for ruta in sorted(imagenes_ajuste | imagenes_prueba):
        imagen = cv2.imread(str(ruta))
        if imagen is None or imagen.shape[:2] != (112, 112):
            raise ValueError(f"Se requiere un rostro alineado de 112 × 112: {ruta}")
        rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        tensor = ((rgb - media) / desviacion).transpose(2, 0, 1)[None]
        red.setInput(np.ascontiguousarray(tensor))
        inicio = time.perf_counter()
        vector = red.forward().reshape(-1).astype(np.float64)
        tiempos.append((time.perf_counter() - inicio) * 1000)
        norma = np.linalg.norm(vector)
        if not np.isfinite(norma) or norma == 0:
            raise ValueError(f"Embedding inválido: {ruta}")
        vectores[ruta] = vector / norma

    def puntuar(pares):
        scores = np.array([np.dot(vectores[a], vectores[b]) for a, b, _ in pares])
        etiquetas = np.array([etiqueta for _, _, etiqueta in pares])
        return scores, etiquetas

    umbral = calibrar(*puntuar(ajuste))
    scores, etiquetas = puntuar(prueba)
    latencias = tiempos[5:] if len(tiempos) > 5 else tiempos
    informe = {
        "modelo": str(args.modelo),
        "modelo_bytes": args.modelo.stat().st_size,
        "media_rgb": args.media,
        "desviacion_rgb": args.desviacion,
        "pares_ajuste": len(ajuste),
        "pares_prueba": len(prueba),
        "positivos_prueba": int(etiquetas.sum()),
        "umbral_coseno": umbral,
        "latencia_forward_mediana_ms": float(np.median(latencias)),
        "latencia_forward_p95_ms": float(np.percentile(latencias, 95)),
        **metricas(scores, etiquetas, umbral),
    }
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("x", encoding="utf-8") as archivo:
        json.dump(informe, archivo, indent=2, ensure_ascii=False)
    print(json.dumps(informe, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
