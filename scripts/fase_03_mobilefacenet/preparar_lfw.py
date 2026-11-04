"""Alinea los pares de desarrollo de LFW con los cinco puntos de ArcFace."""

import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

PLANTILLA = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32
)


def leer(ruta):
    filas = []
    for linea in ruta.read_text(encoding="utf-8").splitlines()[1:]:
        campos = linea.split()
        if not campos:
            continue
        if len(campos) == 3:
            a, i, j = campos
            b = a
        else:
            a, i, b, j = campos
        filas.append((f"{a}/{a}_{int(i):04d}.jpg", f"{b}/{b}_{int(j):04d}.jpg", int(a == b)))
    return filas


def alinear(imagen, detector):
    rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    resultado = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not resultado.face_landmarks:
        return None
    # LFW centra al sujeto etiquetado. Considerar varios rostros evita elegir
    # automáticamente a un acompañante cuando aparece en la fotografía.
    def distancia_centro(landmarks):
        centro = np.mean([(landmarks[i].x, landmarks[i].y) for i in (1, 33, 263, 152)], axis=0)
        return float(np.sum((centro - 0.5) ** 2))
    seleccion = min(resultado.face_landmarks, key=distancia_centro)
    puntos = np.array([(p.x, p.y) for p in seleccion]) * imagen.shape[1::-1]
    ojos = sorted([puntos[[33, 133]].mean(axis=0), puntos[[362, 263]].mean(axis=0)], key=lambda p: p[0])
    boca = sorted(puntos[[61, 291]], key=lambda p: p[0])
    origen = np.array([*ojos, puntos[1], *boca], dtype=np.float32)
    matriz, _ = cv2.estimateAffinePartial2D(origen, PLANTILLA, method=cv2.LMEDS)
    return None if matriz is None else cv2.warpAffine(imagen, matriz, (112, 112))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for nombre in ("lfw", "ajuste", "prueba", "modelo", "salida"):
        parser.add_argument(f"--{nombre}", type=Path, required=True)
    args = parser.parse_args()
    conjuntos = {"ajuste": leer(args.ajuste), "prueba": leer(args.prueba)}
    fotos = {p for filas in conjuntos.values() for a, b, _ in filas for p in (a, b)}
    args.salida.mkdir(parents=True, exist_ok=False)
    opciones = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.modelo)), num_faces=5
    )
    disponibles = set()
    with vision.FaceLandmarker.create_from_options(opciones) as detector:
        for foto in sorted(fotos):
            imagen = cv2.imread(str(args.lfw / foto))
            if imagen is None:
                raise ValueError(f"No se pudo leer {foto}")
            alineada = alinear(imagen, detector)
            if alineada is None:
                continue
            destino = args.salida / "rostros" / Path(foto).with_suffix(".png")
            destino.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destino), alineada):
                raise OSError(destino)
            disponibles.add(foto)
    usados_ajuste = set()
    for nombre, filas in conjuntos.items():
        with (args.salida / f"{nombre}.csv").open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.writer(archivo)
            escritor.writerow(("a", "b", "misma_persona"))
            aceptados = 0
            for a, b, etiqueta in filas:
                if not {a, b} <= disponibles or {a, b} & usados_ajuste:
                    continue
                escritor.writerow([*(Path("rostros", p).with_suffix(".png").as_posix() for p in (a, b)), etiqueta])
                aceptados += 1
        if nombre == "ajuste":
            usados_ajuste = {p for a, b, _ in filas if {a, b} <= disponibles for p in (a, b)}
        print(f"{nombre}: {aceptados}/{len(filas)} pares conservados")
    print(f"Fotos alineadas: {len(disponibles)}/{len(fotos)}")


if __name__ == "__main__":
    main()
