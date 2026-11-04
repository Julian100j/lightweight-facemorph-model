"""Registra y resume la auditoría visual manual de 100 recortes morfológicos."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


REGIONES = ("ojos", "cejas", "nariz", "boca")

# Correcto: región visible y centrada.
# Parcial: localización semántica correcta, pero degradada/oculta/recortada.
# Incorrecto: el recorte no contiene la pieza morfológica esperada.
PARCIALES = {
    2: {"ojos", "cejas"},
    12: set(REGIONES),
    14: {"ojos", "cejas", "nariz"},
    19: {"ojos", "cejas"},
    22: set(REGIONES),
    31: set(REGIONES),
    40: {"ojos", "cejas"},
    41: set(REGIONES),
    42: set(REGIONES),
    44: set(REGIONES),
    48: set(REGIONES),
    53: {"ojos", "cejas", "nariz"},
    63: {"ojos", "cejas"},
    66: set(REGIONES),
    67: set(REGIONES),
    68: set(REGIONES),
    74: {"ojos", "cejas", "nariz"},
    75: {"ojos", "cejas"},
    80: set(REGIONES),
    81: set(REGIONES),
    84: set(REGIONES),
    85: set(REGIONES),
    88: set(REGIONES),
    91: set(REGIONES),
    93: {"ojos", "cejas"},
    97: {"ojos", "cejas", "nariz"},
    98: set(REGIONES),
    99: set(REGIONES),
}

INCORRECTOS = {
    29: {"boca"},
    30: set(REGIONES),
    35: {"boca"},
    53: {"boca"},
    97: {"boca"},
}

OBSERVACIONES = {
    29: "La flor cubre la boca; el recorte contiene el oclusor.",
    30: "Dos rostros superpuestos; la malla queda desplazada y las cuatro regiones fallan.",
    35: "Un vaso cubre completamente la boca.",
    53: "La mano cubre completamente la boca.",
    97: "Las manos cubren la boca y la baja resolución degrada las demás regiones.",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=(
            "resultados/fase_02_facemesh/wider_facemesh_final_grandes_c030_m030/"
            "auditoria_visual/muestra_auditoria.csv"
        ),
    )
    args = parser.parse_args()
    manifest = Path(args.manifest)
    salida = manifest.parent

    with manifest.open("r", encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))

    conteos = {region: Counter() for region in REGIONES}
    globales = Counter()
    for fila in filas:
        identificador = int(fila["id"])
        estados = []
        for region in REGIONES:
            if region in INCORRECTOS.get(identificador, set()):
                estado = "incorrecto"
            elif region in PARCIALES.get(identificador, set()):
                estado = "parcial"
            else:
                estado = "correcto"
            fila[region] = estado
            conteos[region][estado] += 1
            estados.append(estado)
        if "incorrecto" in estados:
            global_resultado = "incorrecto"
        elif "parcial" in estados:
            global_resultado = "parcial"
        else:
            global_resultado = "correcto"
        fila["resultado_global"] = global_resultado
        fila["observacion"] = OBSERVACIONES.get(identificador, "")
        globales[global_resultado] += 1

    ruta_detalle = salida / "auditoria_manual_completada.csv"
    with ruta_detalle.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)

    ruta_metricas = salida / "metricas_auditoria.csv"
    with ruta_metricas.open("w", encoding="utf-8", newline="") as archivo:
        campos = ("ambito", "correcto", "parcial", "incorrecto", "aceptable")
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        for region in REGIONES:
            c = conteos[region]
            escritor.writerow(
                {
                    "ambito": region,
                    "correcto": c["correcto"],
                    "parcial": c["parcial"],
                    "incorrecto": c["incorrecto"],
                    "aceptable": c["correcto"] + c["parcial"],
                }
            )
        escritor.writerow(
            {
                "ambito": "conjunto_completo",
                "correcto": globales["correcto"],
                "parcial": globales["parcial"],
                "incorrecto": globales["incorrecto"],
                "aceptable": globales["correcto"] + globales["parcial"],
            }
        )

    lineas = [
        "AUDITORIA VISUAL DE RECORTES FACEMESH",
        "--------------------------------------",
        f"Muestra aleatoria: {len(filas)} rostros",
        "Semilla de seleccion: 42",
        "Correcto: pieza visible y centrada.",
        "Parcial: localizacion correcta con blur, oclusion o recorte parcial.",
        "Incorrecto: no contiene la pieza esperada.",
        "",
    ]
    for region in REGIONES:
        c = conteos[region]
        lineas.extend(
            [
                f"Region: {region}",
                f"  Correctos: {c['correcto']}",
                f"  Parciales: {c['parcial']}",
                f"  Incorrectos: {c['incorrecto']}",
                f"  Localizacion aceptable: {c['correcto'] + c['parcial']}%",
                "",
            ]
        )
    lineas.extend(
        [
            "Conjunto completo de cuatro regiones",
            f"  Correctos: {globales['correcto']}",
            f"  Parciales: {globales['parcial']}",
            f"  Incorrectos: {globales['incorrecto']}",
            f"  Localizacion aceptable: {globales['correcto'] + globales['parcial']}%",
            "",
            "La auditoria valida localizacion semantica, no error geometrico de landmarks.",
            f"Detalle: {ruta_detalle}",
            f"Metricas: {ruta_metricas}",
        ]
    )
    texto = "\n".join(lineas)
    (salida / "resumen_auditoria.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
