"""Ejecuta y resume el barrido de confianza y margen de Face Mesh en WIDER FACE."""

from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path


CONFIANZAS = (0.30, 0.40, 0.50)
MARGENES = (0.20, 0.30)
RAIZ_RESULTADOS = Path("resultados/fase_02_facemesh")
SALIDA = RAIZ_RESULTADOS / "optimizacion_facemesh"


def numero_resumen(texto: str, etiqueta: str) -> float:
    coincidencia = re.search(rf"^{re.escape(etiqueta)}:\s*([0-9.]+)", texto, re.M)
    if not coincidencia:
        raise ValueError(f"No se encontro '{etiqueta}' en el resumen.")
    return float(coincidencia.group(1))


def tiempo_pipeline(texto: str) -> float:
    coincidencia = re.search(
        r"^Pipeline por imagen\s*\n\s+Promedio:\s*([0-9.]+)", texto, re.M
    )
    if not coincidencia:
        raise ValueError("No se encontro el tiempo promedio del pipeline.")
    return float(coincidencia.group(1))


def resumir(nombre: str, confianza: float, margen: float) -> dict:
    carpeta = RAIZ_RESULTADOS / f"wider_facemesh_{nombre}"
    with (carpeta / "resultados_por_rostro.csv").open(
        "r", encoding="utf-8", newline=""
    ) as archivo:
        filas = list(csv.DictReader(archivo))

    reales = len(filas)
    detectados = sum(int(f["detectado_blazeface"]) for f in filas)
    malla_aislada = sum(int(f["malla_aislada"]) for f in filas)
    malla_integrada = sum(int(f["malla_integrada"]) for f in filas)
    regiones4 = sum(int(f["regiones_integrada"]) == 4 for f in filas)
    texto = (carpeta / "resumen_facemesh.txt").read_text(encoding="utf-8")

    return {
        "nombre": nombre,
        "confianza_facemesh": f"{confianza:.2f}",
        "margen": f"{margen:.2f}",
        "rostros_reales": reales,
        "detectados_blazeface": detectados,
        "malla_aislada": malla_aislada,
        "tasa_malla_aislada": f"{malla_aislada / reales:.6f}",
        "malla_integrada": malla_integrada,
        "exito_condicionado": f"{malla_integrada / detectados:.6f}",
        "cobertura_e2e": f"{malla_integrada / reales:.6f}",
        "cuatro_regiones": regiones4,
        "tiempo_pipeline_ms": f"{tiempo_pipeline(texto):.3f}",
        "memoria_rss_pico_mb": f"{numero_resumen(texto, 'Memoria RSS pico observada'):.2f}",
    }


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    resultados = []
    for confianza in CONFIANZAS:
        for margen in MARGENES:
            nombre = f"ajuste_c{int(confianza * 100):02d}_m{int(margen * 100):02d}"
            comando = [
                sys.executable,
                "evaluar_facemesh_wider.py",
                "--nombre", nombre,
                "--confianza-facemesh", f"{confianza:.2f}",
                "--margen", f"{margen:.2f}",
                "--limite", "0",
                "--semilla", "42",
                "--guardar-ejemplos", "0",
                "--particion", "ajuste",
                "--fraccion-ajuste", "0.30",
                "--solo-grandes",
            ]
            print(f"Ejecutando {nombre}...", flush=True)
            proceso = subprocess.run(
                comando, text=True, capture_output=True, encoding="utf-8"
            )
            if proceso.returncode:
                print(proceso.stdout)
                print(proceso.stderr, file=sys.stderr)
                raise SystemExit(proceso.returncode)
            resultados.append(resumir(nombre, confianza, margen))

    resultados.sort(
        key=lambda r: (
            -float(r["cobertura_e2e"]),
            -float(r["exito_condicionado"]),
            float(r["tiempo_pipeline_ms"]),
        )
    )
    campos = list(resultados[0].keys())
    with (SALIDA / "barrido_parametros.csv").open(
        "w", encoding="utf-8", newline=""
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(resultados)

    mejor = resultados[0]
    lineas = [
        "OPTIMIZACION DE MEDIAPIPE FACE MESH",
        "------------------------------------",
        "Particion: ajuste (30 % de imagenes candidatas con rostro grande)",
        "Semilla: 42",
        "Criterio: mayor cobertura E2E; desempate por exito condicionado y tiempo.",
        "",
        "CONFIGURACION SELECCIONADA",
        f"Confianza Face Mesh: {mejor['confianza_facemesh']}",
        f"Margen facial: {float(mejor['margen']):.0%}",
        f"Rostros reales: {mejor['rostros_reales']}",
        f"Cobertura E2E: {float(mejor['cobertura_e2e']):.4f}",
        f"Exito condicionado: {float(mejor['exito_condicionado']):.4f}",
        f"Malla aislada: {float(mejor['tasa_malla_aislada']):.4f}",
        f"Cuatro regiones: {mejor['cuatro_regiones']}",
        f"Tiempo pipeline: {mejor['tiempo_pipeline_ms']} ms",
        "",
        f"Tabla completa: {SALIDA / 'barrido_parametros.csv'}",
    ]
    texto = "\n".join(lineas)
    (SALIDA / "resumen_optimizacion.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto)


if __name__ == "__main__":
    main()
