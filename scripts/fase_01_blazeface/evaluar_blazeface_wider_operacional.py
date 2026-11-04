"""Evalua BlazeFace en el subconjunto operacional de WIDER FACE.

El subconjunto incluye todas las imagenes de validacion que contienen al menos
un rostro mediano o grande. Los rostros pequenos se conservan como regiones
ignoradas: no generan falsos negativos y una prediccion que coincida con ellos
no se contabiliza como falso positivo.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


IMAGENES = Path("datos/widerface/WIDER_val/images")
ANOTACIONES = Path("datos/widerface/wider_face_split/wider_face_val_bbx_gt.txt")


def argumentos_linea_comandos():
    parser = argparse.ArgumentParser(
        description=(
            "Evalua BlazeFace en rostros medianos y grandes de WIDER FACE, "
            "ignorando correctamente los rostros pequenos."
        )
    )
    parser.add_argument(
        "--modelo",
        default="models/blaze_face_full_range_sparse.tflite",
        help="Ruta del modelo TFLite.",
    )
    parser.add_argument(
        "--nombre",
        default="mediano_grande",
        help="Nombre de la carpeta de resultados.",
    )
    parser.add_argument(
        "--confianza", type=float, default=0.50, help="Umbral de confianza."
    )
    parser.add_argument(
        "--supresion", type=float, default=0.30, help="Umbral de supresion."
    )
    parser.add_argument(
        "--iou", type=float, default=0.50, help="IoU minimo para una coincidencia."
    )
    parser.add_argument(
        "--limite",
        type=int,
        default=0,
        help="Numero maximo de imagenes; 0 procesa todo el subconjunto.",
    )
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument(
        "--guardar-anotadas",
        type=int,
        default=50,
        help="Cantidad de ejemplos anotados que se guardaran.",
    )
    parser.add_argument(
        "--filtrar-calidad",
        action="store_true",
        help=(
            "Evalua solo rostros sin blur fuerte, sin oclusion fuerte y "
            "con pose tipica. Los demas rostros se ignoran."
        ),
    )
    parser.add_argument(
        "--solo-grandes",
        action="store_true",
        help=(
            "Selecciona solo imagenes con al menos un rostro grande apto y "
            "evalua exclusivamente esa categoria."
        ),
    )
    return parser.parse_args()


def leer_anotaciones(ruta):
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    registros = []
    indice = 0
    while indice < len(lineas):
        nombre = lineas[indice].strip()
        indice += 1
        if not nombre:
            continue
        cantidad = int(lineas[indice].strip())
        indice += 1
        cajas = []
        for _ in range(cantidad):
            valores = [int(v) for v in lineas[indice].split()]
            indice += 1
            valores += [0] * (10 - len(valores))
            x, y, ancho, alto = valores[:4]
            blur, expresion, iluminacion = valores[4:7]
            invalida, oclusion, pose = valores[7:10]
            if ancho > 0 and alto > 0 and not invalida:
                cajas.append(
                    {
                        "caja": (x, y, ancho, alto),
                        "blur": blur,
                        "expresion": expresion,
                        "iluminacion": iluminacion,
                        "oclusion": oclusion,
                        "pose": pose,
                    }
                )
        registros.append({"imagen": nombre, "cajas": cajas})
    return registros


def categoria_caja(caja):
    if isinstance(caja, dict):
        caja = caja["caja"]
    _, _, ancho, alto = caja
    escala = math.sqrt(ancho * alto)
    if escala < 32:
        return "pequeno"
    if escala < 96:
        return "mediano"
    return "grande"


def calidad_apta(anotacion, aplicar_filtro):
    if not aplicar_filtro:
        return True
    return (
        anotacion["blur"] < 2
        and anotacion["oclusion"] < 2
        and anotacion["pose"] == 0
    )


def a_xyxy(caja):
    if isinstance(caja, dict):
        caja = caja["caja"]
    x, y, ancho, alto = caja
    return (x, y, x + ancho, y + alto)


def iou(caja_a, caja_b):
    ax1, ay1, ax2, ay2 = caja_a
    bx1, by1, bx2, by2 = caja_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    interseccion = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - interseccion
    return interseccion / union if union else 0.0


def emparejar(reales, predicciones, umbral_iou, disponibles=None):
    if disponibles is None:
        disponibles = set(range(len(predicciones)))
    candidatos = []
    for indice_real, real in enumerate(reales):
        for indice_pred in disponibles:
            valor = iou(real["xyxy"], predicciones[indice_pred]["xyxy"])
            if valor >= umbral_iou:
                candidatos.append((valor, indice_real, indice_pred))
    candidatos.sort(reverse=True)
    reales_usados = set()
    predicciones_usadas = set()
    coincidencias = []
    for valor, indice_real, indice_pred in candidatos:
        if indice_real in reales_usados or indice_pred in predicciones_usadas:
            continue
        reales_usados.add(indice_real)
        predicciones_usadas.add(indice_pred)
        coincidencias.append((reales[indice_real], predicciones[indice_pred], valor))
    return coincidencias, predicciones_usadas


def evaluar_ambito(reales, predicciones, categorias_objetivo, umbral_iou):
    objetivo = [
        r
        for r in reales
        if r["categoria"] in categorias_objetivo and r["calidad_apta"]
    ]
    ignoradas = [r for r in reales if r not in objetivo]

    coincidencias, usadas_objetivo = emparejar(
        objetivo, predicciones, umbral_iou
    )
    restantes = set(range(len(predicciones))) - usadas_objetivo
    coincidencias_ignoradas, usadas_ignoradas = emparejar(
        ignoradas, predicciones, umbral_iou, restantes
    )
    falsos_positivos = restantes - usadas_ignoradas

    return {
        "reales": len(objetivo),
        "predicciones": len(predicciones),
        "tp": len(coincidencias),
        "fp": len(falsos_positivos),
        "fn": len(objetivo) - len(coincidencias),
        "predicciones_ignoradas": len(usadas_ignoradas),
        "coincidencias": coincidencias,
        "coincidencias_ignoradas": coincidencias_ignoradas,
        "indices_fp": falsos_positivos,
    }


def nueva_estadistica():
    return {
        "reales": 0,
        "predicciones": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "predicciones_ignoradas": 0,
        "ious": [],
    }


def acumular(acumulado, resultado):
    for clave in (
        "reales",
        "predicciones",
        "tp",
        "fp",
        "fn",
        "predicciones_ignoradas",
    ):
        acumulado[clave] += resultado[clave]
    acumulado["ious"].extend(c[2] for c in resultado["coincidencias"])


def division(numerador, denominador):
    return numerador / denominador if denominador else 0.0


def metricas(estadistica):
    precision = division(
        estadistica["tp"], estadistica["tp"] + estadistica["fp"]
    )
    recall = division(
        estadistica["tp"], estadistica["tp"] + estadistica["fn"]
    )
    f1 = division(2 * precision * recall, precision + recall)
    iou_promedio = (
        statistics.mean(estadistica["ious"]) if estadistica["ious"] else 0.0
    )
    return precision, recall, f1, iou_promedio


def percentil(datos, porcentaje):
    if not datos:
        return 0.0
    ordenados = sorted(datos)
    posicion = max(0, math.ceil(porcentaje * len(ordenados)) - 1)
    return ordenados[posicion]


def escribir_csv(ruta, encabezados, filas):
    with ruta.open("w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=encabezados)
        escritor.writeheader()
        escritor.writerows(filas)


def nombre_salida(nombre_imagen):
    return nombre_imagen.replace("/", "__").replace("\\", "__")


def dibujar_ejemplo(imagen, reales, predicciones, resultado):
    colores_gt = {
        "pequeno": (150, 150, 150),
        "mediano": (0, 200, 0),
        "grande": (255, 180, 0),
    }
    for real in reales:
        x1, y1, x2, y2 = map(int, real["xyxy"])
        color = (
            colores_gt[real["categoria"]]
            if real["calidad_apta"]
            else (150, 150, 150)
        )
        rol = "GT" if real["calidad_apta"] else "IGN"
        cv2.rectangle(imagen, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            imagen,
            rol + " " + real["categoria"],
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    indices_tp = {p["indice"] for _, p, _ in resultado["coincidencias"]}
    indices_ignorados = {
        p["indice"] for _, p, _ in resultado["coincidencias_ignoradas"]
    }
    for prediccion in predicciones:
        indice = prediccion["indice"]
        if indice in indices_tp:
            color, etiqueta = (255, 0, 0), "TP"
        elif indice in indices_ignorados:
            color, etiqueta = (0, 215, 255), "IGN"
        else:
            color, etiqueta = (0, 0, 255), "FP"
        x1, y1, x2, y2 = map(int, prediccion["xyxy"])
        cv2.rectangle(imagen, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            imagen,
            f"{etiqueta} {prediccion['confianza']:.2f}",
            (x1, min(imagen.shape[0] - 5, y2 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return imagen


def main():
    args = argumentos_linea_comandos()
    modelo = Path(args.modelo)
    if not modelo.exists():
        raise FileNotFoundError(f"No se encontro el modelo: {modelo}")
    if not IMAGENES.exists():
        raise FileNotFoundError(f"No se encontro la carpeta: {IMAGENES}")
    if not ANOTACIONES.exists():
        raise FileNotFoundError(f"No se encontraron anotaciones: {ANOTACIONES}")
    if not 0 <= args.confianza <= 1 or not 0 <= args.iou <= 1:
        raise ValueError("Los umbrales deben estar entre 0 y 1.")

    salida = Path("resultados/fase_01_blazeface") / f"wider_operacional_{args.nombre}"
    salida_anotadas = salida / "imagenes_anotadas"
    salida.mkdir(parents=True, exist_ok=True)
    salida_anotadas.mkdir(parents=True, exist_ok=True)

    registros = leer_anotaciones(ANOTACIONES)
    candidatos = []
    manifiesto = []
    total_por_categoria = {"pequeno": 0, "mediano": 0, "grande": 0}
    exclusiones_calidad = {
        "blur_fuerte": 0,
        "oclusion_fuerte": 0,
        "pose_atipica": 0,
        "total_no_aptos": 0,
    }
    for registro in registros:
        conteos = {"pequeno": 0, "mediano": 0, "grande": 0}
        aptos = {"mediano": 0, "grande": 0}
        for caja in registro["cajas"]:
            categoria = categoria_caja(caja)
            conteos[categoria] += 1
            total_por_categoria[categoria] += 1
            if categoria in aptos:
                es_apta = calidad_apta(caja, args.filtrar_calidad)
                if es_apta:
                    aptos[categoria] += 1
                else:
                    exclusiones_calidad["total_no_aptos"] += 1
                    if caja["blur"] >= 2:
                        exclusiones_calidad["blur_fuerte"] += 1
                    if caja["oclusion"] >= 2:
                        exclusiones_calidad["oclusion_fuerte"] += 1
                    if caja["pose"] != 0:
                        exclusiones_calidad["pose_atipica"] += 1
        if args.solo_grandes:
            seleccionada = aptos["grande"] > 0
        else:
            seleccionada = aptos["mediano"] + aptos["grande"] > 0
        manifiesto.append(
            {
                "imagen": registro["imagen"],
                "rostros_validos": len(registro["cajas"]),
                "pequenos_ignorados": conteos["pequeno"],
                "medianos": conteos["mediano"],
                "grandes": conteos["grande"],
                "medianos_objetivo": aptos["mediano"],
                "grandes_objetivo": aptos["grande"],
                "seleccionada": int(seleccionada),
            }
        )
        if seleccionada:
            candidatos.append(registro)

    escribir_csv(
        salida / "manifest_imagenes.csv",
        [
            "imagen",
            "rostros_validos",
            "pequenos_ignorados",
            "medianos",
            "grandes",
            "medianos_objetivo",
            "grandes_objetivo",
            "seleccionada",
        ],
        manifiesto,
    )

    seleccionados = list(candidatos)
    if args.limite > 0 and args.limite < len(seleccionados):
        seleccionados = random.Random(args.semilla).sample(seleccionados, args.limite)
        seleccionados.sort(key=lambda r: r["imagen"])

    cantidad_ejemplos = min(args.guardar_anotadas, len(seleccionados))
    nombres_ejemplos = {
        r["imagen"]
        for r in random.Random(args.semilla).sample(seleccionados, cantidad_ejemplos)
    }

    if args.solo_grandes:
        ambitos = {"grande": {"grande"}}
        ambito_principal = "grande"
        categorias_principales = {"grande"}
    else:
        ambitos = {
            "mediano": {"mediano"},
            "grande": {"grande"},
            "mediano_grande": {"mediano", "grande"},
        }
        ambito_principal = "mediano_grande"
        categorias_principales = {"mediano", "grande"}
    acumulados = {nombre: nueva_estadistica() for nombre in ambitos}
    filas_imagenes = []
    filas_rostros = []
    tiempos = []
    imagenes_con_deteccion = 0
    imagenes_faltantes = 0

    opciones = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(modelo)),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=args.confianza,
        min_suppression_threshold=args.supresion,
    )

    print(f"Imagenes WIDER val: {len(registros)}")
    etiqueta_candidatas = "grande" if args.solo_grandes else "mediano/grande"
    print(f"Imagenes candidatas ({etiqueta_candidatas}): {len(candidatos)}")
    print(f"Imagenes que se evaluaran: {len(seleccionados)}")

    with vision.FaceDetector.create_from_options(opciones) as detector:
        for numero, registro in enumerate(seleccionados, start=1):
            ruta_imagen = IMAGENES / registro["imagen"]
            imagen_cv = cv2.imread(str(ruta_imagen))
            if imagen_cv is None:
                imagenes_faltantes += 1
                continue

            reales = []
            for indice_real, caja in enumerate(registro["cajas"]):
                reales.append(
                    {
                        "indice": indice_real,
                        "xyxy": a_xyxy(caja),
                        "categoria": categoria_caja(caja),
                        "calidad_apta": calidad_apta(
                            caja, args.filtrar_calidad
                        ),
                        "blur": caja["blur"],
                        "oclusion": caja["oclusion"],
                        "pose": caja["pose"],
                    }
                )

            imagen_rgb = cv2.cvtColor(imagen_cv, cv2.COLOR_BGR2RGB)
            imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=imagen_rgb)
            inicio = time.perf_counter()
            resultado_mp = detector.detect(imagen_mp)
            tiempo_ms = (time.perf_counter() - inicio) * 1000
            tiempos.append(tiempo_ms)

            predicciones = []
            for indice_pred, deteccion in enumerate(resultado_mp.detections):
                caja = deteccion.bounding_box
                confianza = deteccion.categories[0].score
                predicciones.append(
                    {
                        "indice": indice_pred,
                        "xyxy": (
                            caja.origin_x,
                            caja.origin_y,
                            caja.origin_x + caja.width,
                            caja.origin_y + caja.height,
                        ),
                        "confianza": confianza,
                    }
                )
            if predicciones:
                imagenes_con_deteccion += 1

            resultados = {}
            for nombre, categorias in ambitos.items():
                resultados[nombre] = evaluar_ambito(
                    reales, predicciones, categorias, args.iou
                )
                acumular(acumulados[nombre], resultados[nombre])

            operacional = resultados[ambito_principal]
            filas_imagenes.append(
                {
                    "imagen": registro["imagen"],
                    "pequenos_ignorados": sum(
                        r["categoria"] == "pequeno" for r in reales
                    ),
                    "medianos": sum(r["categoria"] == "mediano" for r in reales),
                    "grandes": sum(r["categoria"] == "grande" for r in reales),
                    "medianos_objetivo": sum(
                        r["categoria"] == "mediano" and r["calidad_apta"]
                        for r in reales
                    ),
                    "grandes_objetivo": sum(
                        r["categoria"] == "grande" and r["calidad_apta"]
                        for r in reales
                    ),
                    "predicciones": len(predicciones),
                    "tp": operacional["tp"],
                    "fp": operacional["fp"],
                    "fn": operacional["fn"],
                    "predicciones_ignoradas": operacional[
                        "predicciones_ignoradas"
                    ],
                    "tiempo_ms": f"{tiempo_ms:.4f}",
                }
            )

            mapa_coincidencias = {
                real["indice"]: (prediccion, valor)
                for real, prediccion, valor in operacional["coincidencias"]
            }
            mapa_ignoradas = {
                real["indice"]: (prediccion, valor)
                for real, prediccion, valor in operacional[
                    "coincidencias_ignoradas"
                ]
            }
            for real in reales:
                coincidencia = mapa_coincidencias.get(real["indice"])
                ignorada = mapa_ignoradas.get(real["indice"])
                prediccion, valor = coincidencia or ignorada or (None, 0.0)
                filas_rostros.append(
                    {
                        "imagen": registro["imagen"],
                        "indice_gt": real["indice"],
                        "categoria": real["categoria"],
                        "rol_operacional": (
                            "objetivo"
                            if real["categoria"] in categorias_principales
                            and real["calidad_apta"]
                            else "ignorado"
                        ),
                        "blur": real["blur"],
                        "oclusion": real["oclusion"],
                        "pose": real["pose"],
                        "detectado": int(coincidencia is not None),
                        "prediccion_ignorada_asociada": int(ignorada is not None),
                        "iou": f"{valor:.4f}",
                        "confianza": (
                            f"{prediccion['confianza']:.4f}" if prediccion else ""
                        ),
                    }
                )

            if registro["imagen"] in nombres_ejemplos:
                anotada = dibujar_ejemplo(
                    imagen_cv.copy(), reales, predicciones, operacional
                )
                cv2.imwrite(
                    str(salida_anotadas / nombre_salida(registro["imagen"])),
                    anotada,
                )

            if numero % 100 == 0 or numero == len(seleccionados):
                print(f"Procesadas: {numero}/{len(seleccionados)}")

    escribir_csv(
        salida / "resultados_por_imagen.csv",
        [
            "imagen",
            "pequenos_ignorados",
            "medianos",
            "grandes",
            "medianos_objetivo",
            "grandes_objetivo",
            "predicciones",
            "tp",
            "fp",
            "fn",
            "predicciones_ignoradas",
            "tiempo_ms",
        ],
        filas_imagenes,
    )
    escribir_csv(
        salida / "resultados_por_rostro.csv",
        [
            "imagen",
            "indice_gt",
            "categoria",
            "rol_operacional",
            "blur",
            "oclusion",
            "pose",
            "detectado",
            "prediccion_ignorada_asociada",
            "iou",
            "confianza",
        ],
        filas_rostros,
    )

    filas_resumen = []
    for nombre, acumulado in acumulados.items():
        precision, recall, f1, iou_promedio = metricas(acumulado)
        filas_resumen.append(
            {
                "ambito": nombre,
                "rostros_reales": acumulado["reales"],
                "predicciones": acumulado["predicciones"],
                "tp": acumulado["tp"],
                "fp": acumulado["fp"],
                "fn": acumulado["fn"],
                "predicciones_ignoradas": acumulado[
                    "predicciones_ignoradas"
                ],
                "precision": f"{precision:.4f}",
                "recall": f"{recall:.4f}",
                "f1": f"{f1:.4f}",
                "iou_promedio": f"{iou_promedio:.4f}",
            }
        )
    escribir_csv(
        salida / "resumen_metricas.csv",
        [
            "ambito",
            "rostros_reales",
            "predicciones",
            "tp",
            "fp",
            "fn",
            "predicciones_ignoradas",
            "precision",
            "recall",
            "f1",
            "iou_promedio",
        ],
        filas_resumen,
    )

    promedio = statistics.mean(tiempos) if tiempos else 0.0
    mediana = statistics.median(tiempos) if tiempos else 0.0
    minimo = min(tiempos) if tiempos else 0.0
    maximo = max(tiempos) if tiempos else 0.0
    desviacion = statistics.pstdev(tiempos) if len(tiempos) > 1 else 0.0
    p95 = percentil(tiempos, 0.95)
    fps = 1000 / promedio if promedio else 0.0

    lineas = [
        "EVALUACION OPERACIONAL DE BLAZEFACE EN WIDER FACE",
        "--------------------------------------------------",
        f"Modelo: {modelo}",
        f"Tamano del modelo: {modelo.stat().st_size / 1024:.2f} KB",
        f"Confianza: {args.confianza:.2f}",
        f"Supresion: {args.supresion:.2f}",
        f"IoU minimo: {args.iou:.2f}",
        f"Semilla: {args.semilla}",
        "",
        "PROTOCOLO DE SELECCION",
        "Pequeno (ignorado): raiz(area) < 32 px",
        "Mediano (objetivo): 32 <= raiz(area) < 96 px",
        "Grande/cercano (objetivo): raiz(area) >= 96 px",
        f"Evaluacion exclusiva de rostros grandes: {'SI' if args.solo_grandes else 'NO'}",
        (
            "En modo solo-grandes, los rostros pequenos y medianos se ignoran."
            if args.solo_grandes
            else "Se evaluan conjuntamente los rostros medianos y grandes."
        ),
        f"Filtro de calidad activado: {'SI' if args.filtrar_calidad else 'NO'}",
        (
            "Con filtro: se ignoran blur fuerte (2), oclusion fuerte (2) "
            "y pose atipica (1)."
            if args.filtrar_calidad
            else "Sin filtro adicional de blur, oclusion o pose."
        ),
        "Una prediccion sobre un rostro pequeno se ignora y no es falso positivo.",
        "",
        f"Imagenes totales de WIDER val: {len(registros)}",
        f"Imagenes candidatas con rostro {etiqueta_candidatas}: {len(candidatos)}",
        f"Imagenes evaluadas: {len(filas_imagenes)}",
        f"Imagenes faltantes/no legibles: {imagenes_faltantes}",
        f"Imagenes con alguna deteccion: {imagenes_con_deteccion}",
        f"Rostros validos originales pequenos: {total_por_categoria['pequeno']}",
        f"Rostros validos originales medianos: {total_por_categoria['mediano']}",
        f"Rostros validos originales grandes: {total_por_categoria['grande']}",
        f"Rostros mediano/grande no aptos por calidad: {exclusiones_calidad['total_no_aptos']}",
        f"  Con blur fuerte: {exclusiones_calidad['blur_fuerte']}",
        f"  Con oclusion fuerte: {exclusiones_calidad['oclusion_fuerte']}",
        f"  Con pose atipica: {exclusiones_calidad['pose_atipica']}",
        "Nota: un rostro puede aparecer en mas de un motivo de exclusion.",
        "",
        "METRICAS",
    ]
    for fila in filas_resumen:
        lineas.extend(
            [
                f"Ambito: {fila['ambito']}",
                f"  Rostros reales: {fila['rostros_reales']}",
                f"  Predicciones emitidas: {fila['predicciones']}",
                f"  Verdaderos positivos: {fila['tp']}",
                f"  Falsos positivos: {fila['fp']}",
                f"  Falsos negativos: {fila['fn']}",
                f"  Predicciones ignoradas: {fila['predicciones_ignoradas']}",
                f"  Precision: {fila['precision']}",
                f"  Recall: {fila['recall']}",
                f"  F1: {fila['f1']}",
                f"  IoU promedio: {fila['iou_promedio']}",
                "",
            ]
        )
    lineas.extend(
        [
            "RENDIMIENTO",
            f"Tiempo promedio: {promedio:.3f} ms",
            f"Mediana: {mediana:.3f} ms",
            f"Tiempo minimo: {minimo:.3f} ms",
            f"Tiempo maximo: {maximo:.3f} ms",
            f"Desviacion estandar: {desviacion:.3f} ms",
            f"Percentil 95: {p95:.3f} ms",
            f"FPS teoricos del detector: {fps:.2f}",
            "",
            "ARCHIVOS",
            f"Manifest: {salida / 'manifest_imagenes.csv'}",
            f"Por imagen: {salida / 'resultados_por_imagen.csv'}",
            f"Por rostro: {salida / 'resultados_por_rostro.csv'}",
            f"Resumen CSV: {salida / 'resumen_metricas.csv'}",
            f"Ejemplos anotados: {salida_anotadas}",
        ]
    )
    resumen = "\n".join(lineas)
    (salida / "resumen_operacional.txt").write_text(resumen, encoding="utf-8")
    print("\n" + resumen)


if __name__ == "__main__":
    main()
