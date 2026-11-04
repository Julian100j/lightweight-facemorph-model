"""Valida y estandariza la salida de Face Mesh para la siguiente etapa."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


TAMANO = 112
ORDEN_REGIONES = ("ojos", "cejas", "nariz", "boca")


def letterbox(imagen: np.ndarray, tamano: int = TAMANO) -> np.ndarray:
    alto, ancho = imagen.shape[:2]
    escala = min(tamano / ancho, tamano / alto)
    nuevo_ancho = max(1, round(ancho * escala))
    nuevo_alto = max(1, round(alto * escala))
    redimensionada = cv2.resize(
        imagen, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_AREA
    )
    lienzo = np.full((tamano, tamano, 3), 127, dtype=np.uint8)
    x = (tamano - nuevo_ancho) // 2
    y = (tamano - nuevo_alto) // 2
    lienzo[y : y + nuevo_alto, x : x + nuevo_ancho] = redimensionada
    return lienzo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--auditoria",
        default=(
            "resultados/fase_02_facemesh/wider_facemesh_final_grandes_c030_m030/"
            "auditoria_visual/auditoria_manual_completada.csv"
        ),
    )
    parser.add_argument(
        "--salida",
        default=(
            "resultados/fase_02_facemesh/wider_facemesh_final_grandes_c030_m030/"
            "preparacion_mobilefacenet"
        ),
    )
    args = parser.parse_args()
    auditoria = Path(args.auditoria)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    with auditoria.open("r", encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))

    manifest = []
    validos = 0
    invalidos = 0
    for fila in filas:
        identificador = int(fila["id"])
        origen = Path(fila["carpeta"])
        destino = salida / f"muestra_{identificador:03d}"
        destino.mkdir(parents=True, exist_ok=True)
        archivos = ("rostro",) + ORDEN_REGIONES
        registro = {
            "id": identificador,
            "resultado_auditoria": fila["resultado_global"],
            "valido": 1,
            "forma": f"{TAMANO}x{TAMANO}x3",
            "normalizacion_min": "-1.0",
            "normalizacion_max": "1.0",
        }
        for nombre in archivos:
            ruta = origen / f"{nombre}.jpg"
            imagen = cv2.imread(str(ruta))
            if imagen is None:
                registro["valido"] = 0
                continue
            preparada = letterbox(imagen)
            tensor_rgb = cv2.cvtColor(preparada, cv2.COLOR_BGR2RGB).astype(np.float32)
            tensor_rgb = tensor_rgb / 127.5 - 1.0
            if tensor_rgb.shape != (TAMANO, TAMANO, 3):
                registro["valido"] = 0
            cv2.imwrite(str(destino / f"{nombre}_112.jpg"), preparada)
        if registro["valido"]:
            validos += 1
        else:
            invalidos += 1
        manifest.append(registro)

    with (salida / "manifest_preparacion.csv").open(
        "w", encoding="utf-8", newline=""
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(manifest[0].keys()))
        escritor.writeheader()
        escritor.writerows(manifest)

    configuracion = {
        "landmarks_utilizados": 468,
        "orden_regiones": list(ORDEN_REGIONES),
        "tamano_entrada": [TAMANO, TAMANO, 3],
        "espacio_color_tensor": "RGB",
        "normalizacion": "pixel / 127.5 - 1.0",
        "preservacion_aspecto": "letterbox",
        "valor_relleno_uint8": 127,
        "configuracion_A": "un tensor de rostro completo",
        "configuracion_B": "cuatro tensores ordenados: ojos, cejas, nariz, boca",
        "manejo_region_faltante": "marcar muestra invalida; no rellenar con tensor cero",
        "fusion_embeddings": "se definira y comparara en la experimentacion MobileFaceNet",
        "convencion_nombre": "muestra_NNN/{pieza}_112.jpg",
    }
    (salida / "configuracion_salida_facemesh.json").write_text(
        json.dumps(configuracion, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lineas = [
        "PREPARACION DE SALIDA FACEMESH PARA MOBILEFACENET",
        "-------------------------------------------------",
        f"Muestras procesadas: {len(filas)}",
        f"Muestras validas: {validos}",
        f"Muestras invalidas por archivo/forma: {invalidos}",
        f"Forma de cada tensor: {TAMANO} x {TAMANO} x 3",
        "Color: RGB",
        "Normalizacion: [-1, 1]",
        "Aspecto: conservado mediante letterbox con relleno 127",
        "Orden: ojos, cejas, nariz, boca",
        "Faltantes: muestra invalida; no se fabrican regiones con ceros",
        "La fusion de embeddings se evaluara con MobileFaceNet.",
        "",
        f"Configuracion: {salida / 'configuracion_salida_facemesh.json'}",
        f"Manifest: {salida / 'manifest_preparacion.csv'}",
    ]
    texto = "\n".join(lineas)
    (salida / "resumen_preparacion.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
