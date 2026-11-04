"""Desglosa el resultado final de Face Mesh por blur, oclusion y pose."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ETIQUETAS = {
    "blur": {0: "sin_blur", 1: "blur_moderado", 2: "blur_fuerte"},
    "oclusion": {0: "sin_oclusion", 1: "oclusion_parcial", 2: "oclusion_fuerte"},
    "pose": {0: "pose_tipica", 1: "pose_atipica"},
}


def dividir(a: int, b: int) -> float:
    return a / b if b else 0.0


def calcular(variable: str, nivel: str, filas: list[dict]) -> dict:
    reales = len(filas)
    detectados = sum(int(f["detectado_blazeface"]) for f in filas)
    aisladas = sum(int(f["malla_aislada"]) for f in filas)
    integradas = sum(int(f["malla_integrada"]) for f in filas)
    regiones = sum(int(f["regiones_integrada"]) == 4 for f in filas)
    return {
        "variable": variable,
        "nivel": nivel,
        "rostros_reales": reales,
        "detectados_blazeface": detectados,
        "recall_blazeface": f"{dividir(detectados, reales):.6f}",
        "malla_aislada": aisladas,
        "tasa_malla_aislada": f"{dividir(aisladas, reales):.6f}",
        "malla_integrada": integradas,
        "exito_condicionado": f"{dividir(integradas, detectados):.6f}",
        "cobertura_e2e": f"{dividir(integradas, reales):.6f}",
        "cuatro_regiones": regiones,
        "regiones_condicionadas": f"{dividir(regiones, integradas):.6f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default=(
            "resultados/fase_02_facemesh/wider_facemesh_final_grandes_c030_m030/"
            "resultados_por_rostro.csv"
        ),
    )
    parser.add_argument(
        "--salida",
        default="resultados/fase_02_facemesh/wider_facemesh_final_grandes_c030_m030",
    )
    args = parser.parse_args()
    ruta_csv = Path(args.csv)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    with ruta_csv.open("r", encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))

    resultados = [calcular("global", "todos", filas)]
    for variable, etiquetas in ETIQUETAS.items():
        for valor, etiqueta in etiquetas.items():
            grupo = [f for f in filas if int(f[variable]) == valor]
            resultados.append(calcular(variable, etiqueta, grupo))

    aptos = [
        f
        for f in filas
        if int(f["blur"]) < 2
        and int(f["oclusion"]) < 2
        and int(f["pose"]) == 0
    ]
    dificiles = [f for f in filas if f not in aptos]
    resultados.append(calcular("calidad", "condicion_utilizable", aptos))
    resultados.append(calcular("calidad", "condicion_dificil", dificiles))

    campos = list(resultados[0].keys())
    ruta_salida = salida / "analisis_condiciones.csv"
    with ruta_salida.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(resultados)

    lineas = [
        "ANALISIS DE FACE MESH POR CONDICIONES VISUALES",
        "------------------------------------------------",
        "Los grupos de blur, oclusion y pose se solapan entre si.",
        "No se excluyo ningun caso del resultado global.",
        "",
    ]
    for r in resultados:
        lineas.extend(
            [
                f"{r['variable']} - {r['nivel']}",
                f"  Rostros: {r['rostros_reales']}",
                f"  Recall BlazeFace: {float(r['recall_blazeface']):.4f}",
                f"  Malla aislada: {float(r['tasa_malla_aislada']):.4f}",
                f"  Exito Face Mesh condicionado: {float(r['exito_condicionado']):.4f}",
                f"  Cobertura E2E: {float(r['cobertura_e2e']):.4f}",
                f"  Cuatro regiones: {r['cuatro_regiones']}",
                "",
            ]
        )
    lineas.append(f"CSV: {ruta_salida}")
    texto = "\n".join(lineas)
    (salida / "resumen_condiciones.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
