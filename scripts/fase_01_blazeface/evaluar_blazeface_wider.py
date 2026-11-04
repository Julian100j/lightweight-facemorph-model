import argparse
import csv
import random
import statistics
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.rutas import RAIZ_PROYECTO


# ============================================================
# ARGUMENTOS
# ============================================================

analizador = argparse.ArgumentParser(
    description="Evaluación piloto de BlazeFace con WIDER FACE"
)

analizador.add_argument(
    "--modelo",
    required=True,
    help="Ruta del modelo BlazeFace en formato TFLite",
)

analizador.add_argument(
    "--nombre",
    required=True,
    help="Nombre utilizado para identificar los resultados",
)

analizador.add_argument(
    "--confianza",
    type=float,
    default=0.50,
    help="Umbral mínimo de confianza",
)

argumentos = analizador.parse_args()


# ============================================================
# CONFIGURACIÓN
# ============================================================



def resolver_desde_raiz(ruta):
    ruta = Path(ruta)
    return ruta if ruta.is_absolute() else RAIZ_PROYECTO / ruta


MODELO = resolver_desde_raiz(argumentos.modelo)
NOMBRE_MODELO = argumentos.nombre

IMAGENES = RAIZ_PROYECTO / Path(
    "datos/widerface/WIDER_val/images"
)

ANOTACIONES = RAIZ_PROYECTO / Path(
    "datos/widerface/wider_face_split/"
    "wider_face_val_bbx_gt.txt"
)

SALIDA = (
    RAIZ_PROYECTO / "resultados/fase_01_blazeface"
    / f"wider_piloto_{NOMBRE_MODELO}"
)

SALIDA_ANOTADAS = (
    SALIDA / "imagenes_anotadas"
)

SALIDA_RECORTES = (
    SALIDA / "rostros_recortados"
)

SALIDA_CSV = (
    SALIDA / "resultados_blazeface_wider.csv"
)

SALIDA_RESUMEN = (
    SALIDA / "resumen_blazeface.txt"
)

NUMERO_IMAGENES = 100
SEMILLA = 42
UMBRAL_IOU = 0.50
UMBRAL_CONFIANZA = argumentos.confianza
UMBRAL_SUPRESION = 0.30
EJECUCIONES_CALENTAMIENTO = 5


# ============================================================
# VALIDACIÓN DE ARCHIVOS
# ============================================================

if not MODELO.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo: {MODELO}"
    )

if not IMAGENES.exists():
    raise FileNotFoundError(
        f"No se encontró la carpeta de imágenes: {IMAGENES}"
    )

if not ANOTACIONES.exists():
    raise FileNotFoundError(
        f"No se encontró el archivo de anotaciones: "
        f"{ANOTACIONES}"
    )


# ============================================================
# FUNCIONES
# ============================================================

def leer_anotaciones(ruta_anotaciones):
    """
    Lee las cajas reales del archivo de WIDER FACE.

    Cada registro contiene:
    - Ruta relativa de la imagen.
    - Lista de cajas (x, y, ancho, alto).
    """

    lineas = ruta_anotaciones.read_text(
        encoding="utf-8"
    ).splitlines()

    registros = []
    indice = 0

    while indice < len(lineas):
        ruta_imagen = lineas[indice].strip()
        indice += 1

        if not ruta_imagen:
            continue

        if indice >= len(lineas):
            break

        cantidad_cajas = int(
            lineas[indice].strip()
        )
        indice += 1

        cajas_validas = []

        for _ in range(cantidad_cajas):
            if indice >= len(lineas):
                break

            valores = list(
                map(
                    int,
                    lineas[indice].split(),
                )
            )
            indice += 1

            if len(valores) < 4:
                continue

            x, y, ancho, alto = valores[:4]

            # En WIDER FACE la posición 7 indica
            # si la anotación es inválida.
            invalida = (
                valores[7]
                if len(valores) > 7
                else 0
            )

            if (
                ancho > 0
                and alto > 0
                and invalida == 0
            ):
                cajas_validas.append(
                    (x, y, ancho, alto)
                )

        if cajas_validas:
            registros.append(
                (
                    ruta_imagen,
                    cajas_validas,
                )
            )

    return registros


def calcular_iou(caja_a, caja_b):
    """
    Calcula Intersection over Union entre dos cajas.

    Formato:
    (x, y, ancho, alto)
    """

    ax, ay, aw, ah = caja_a
    bx, by, bw, bh = caja_b

    ax2 = ax + aw
    ay2 = ay + ah

    bx2 = bx + bw
    by2 = by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_ancho = max(
        0,
        inter_x2 - inter_x1,
    )

    inter_alto = max(
        0,
        inter_y2 - inter_y1,
    )

    area_interseccion = (
        inter_ancho * inter_alto
    )

    area_a = aw * ah
    area_b = bw * bh

    area_union = (
        area_a
        + area_b
        - area_interseccion
    )

    if area_union <= 0:
        return 0.0

    return area_interseccion / area_union


def emparejar_cajas(
    cajas_reales,
    cajas_predichas,
):
    """
    Empareja cajas reales y predichas usando IoU.

    Cada caja se puede utilizar solamente una vez.
    """

    candidatos = []

    for indice_real, caja_real in enumerate(
        cajas_reales
    ):
        for indice_pred, prediccion in enumerate(
            cajas_predichas
        ):
            iou = calcular_iou(
                caja_real,
                prediccion[:4],
            )

            candidatos.append(
                (
                    iou,
                    indice_real,
                    indice_pred,
                )
            )

    candidatos.sort(reverse=True)

    reales_utilizadas = set()
    predichas_utilizadas = set()
    coincidencias = []

    for (
        iou,
        indice_real,
        indice_pred,
    ) in candidatos:
        if iou < UMBRAL_IOU:
            break

        if indice_real in reales_utilizadas:
            continue

        if indice_pred in predichas_utilizadas:
            continue

        reales_utilizadas.add(
            indice_real
        )

        predichas_utilizadas.add(
            indice_pred
        )

        coincidencias.append(
            (
                indice_real,
                indice_pred,
                iou,
            )
        )

    return (
        coincidencias,
        predichas_utilizadas,
    )


def limitar_caja(
    caja,
    ancho_imagen,
    alto_imagen,
):
    """
    Evita que una caja quede fuera de la imagen.
    """

    x, y, ancho, alto = caja

    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(
        ancho_imagen,
        x + ancho,
    )

    y2 = min(
        alto_imagen,
        y + alto,
    )

    return x1, y1, x2, y2


def convertir_a_mediapipe(imagen_bgr):
    """
    Convierte una imagen de OpenCV a MediaPipe.
    """

    imagen_rgb = cv2.cvtColor(
        imagen_bgr,
        cv2.COLOR_BGR2RGB,
    )

    return mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=imagen_rgb,
    )


# ============================================================
# PREPARACIÓN
# ============================================================

SALIDA_ANOTADAS.mkdir(
    parents=True,
    exist_ok=True,
)

SALIDA_RECORTES.mkdir(
    parents=True,
    exist_ok=True,
)

print("=" * 60)
print("EVALUACIÓN PILOTO DE BLAZEFACE")
print("=" * 60)
print(f"Modelo: {NOMBRE_MODELO}")
print(f"Archivo: {MODELO}")
print(f"Imágenes solicitadas: {NUMERO_IMAGENES}")
print(f"Semilla: {SEMILLA}")
print(f"Umbral IoU: {UMBRAL_IOU}")
print(f"Umbral confianza: {UMBRAL_CONFIANZA}")
print("=" * 60)

print("Leyendo anotaciones de WIDER FACE...")

registros = leer_anotaciones(
    ANOTACIONES
)

if not registros:
    raise RuntimeError(
        "No se encontraron anotaciones válidas."
    )

print(
    f"Imágenes con anotaciones válidas: "
    f"{len(registros)}"
)

generador = random.Random(
    SEMILLA
)

muestra = generador.sample(
    registros,
    min(
        NUMERO_IMAGENES,
        len(registros),
    ),
)


# ============================================================
# CONFIGURACIÓN DE BLAZEFACE
# ============================================================

opciones = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(MODELO)
    ),
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=UMBRAL_CONFIANZA,
    min_suppression_threshold=UMBRAL_SUPRESION,
)


# ============================================================
# VARIABLES DE RESULTADOS
# ============================================================

filas_csv = []
tiempos_ms = []
todos_los_iou = []

total_reales = 0
total_predichas = 0
total_tp = 0
total_fp = 0
total_fn = 0
recortes_guardados = 0
imagenes_con_deteccion = 0
imagenes_sin_deteccion = 0


# ============================================================
# EJECUCIÓN DEL MODELO
# ============================================================

with vision.FaceDetector.create_from_options(
    opciones
) as detector:

    # --------------------------------------------------------
    # Calentamiento
    # --------------------------------------------------------

    primera_ruta = (
        IMAGENES / muestra[0][0]
    )

    primera_imagen = cv2.imread(
        str(primera_ruta)
    )

    if primera_imagen is None:
        raise RuntimeError(
            f"No se pudo leer: {primera_ruta}"
        )

    primera_mp = convertir_a_mediapipe(
        primera_imagen
    )

    print(
        f"Realizando "
        f"{EJECUCIONES_CALENTAMIENTO} "
        f"ejecuciones de calentamiento..."
    )

    for _ in range(
        EJECUCIONES_CALENTAMIENTO
    ):
        detector.detect(
            primera_mp
        )

    print("Procesando muestra...")
    print()

    # --------------------------------------------------------
    # Procesamiento
    # --------------------------------------------------------

    for numero, (
        ruta_relativa,
        cajas_reales,
    ) in enumerate(
        muestra,
        start=1,
    ):
        ruta_imagen = (
            IMAGENES / ruta_relativa
        )

        imagen = cv2.imread(
            str(ruta_imagen)
        )

        if imagen is None:
            print(
                f"No se pudo leer: "
                f"{ruta_imagen}"
            )
            continue

        # Copia limpia para guardar recortes sin cajas.
        imagen_original = imagen.copy()

        alto_imagen, ancho_imagen = (
            imagen.shape[:2]
        )

        imagen_mp = convertir_a_mediapipe(
            imagen_original
        )

        inicio = time.perf_counter_ns()

        resultado = detector.detect(
            imagen_mp
        )

        fin = time.perf_counter_ns()

        tiempo_ms = (
            fin - inicio
        ) / 1_000_000

        tiempos_ms.append(
            tiempo_ms
        )

        cajas_predichas = []

        for deteccion in resultado.detections:
            if not deteccion.categories:
                continue

            caja = deteccion.bounding_box
            confianza = (
                deteccion.categories[0].score
            )

            cajas_predichas.append(
                (
                    caja.origin_x,
                    caja.origin_y,
                    caja.width,
                    caja.height,
                    confianza,
                )
            )

        if cajas_predichas:
            imagenes_con_deteccion += 1
        else:
            imagenes_sin_deteccion += 1

        (
            coincidencias,
            predichas_correctas,
        ) = emparejar_cajas(
            cajas_reales,
            cajas_predichas,
        )

        verdaderos_positivos = len(
            coincidencias
        )

        falsos_positivos = (
            len(cajas_predichas)
            - verdaderos_positivos
        )

        falsos_negativos = (
            len(cajas_reales)
            - verdaderos_positivos
        )

        total_reales += len(
            cajas_reales
        )

        total_predichas += len(
            cajas_predichas
        )

        total_tp += verdaderos_positivos
        total_fp += falsos_positivos
        total_fn += falsos_negativos

        valores_iou = [
            coincidencia[2]
            for coincidencia in coincidencias
        ]

        todos_los_iou.extend(
            valores_iou
        )

        iou_promedio = (
            statistics.mean(valores_iou)
            if valores_iou
            else 0.0
        )

        confianza_maxima = (
            max(
                prediccion[4]
                for prediccion
                in cajas_predichas
            )
            if cajas_predichas
            else 0.0
        )

        # ----------------------------------------------------
        # Dibujar cajas reales en verde
        # ----------------------------------------------------

        for caja_real in cajas_reales:
            x1, y1, x2, y2 = limitar_caja(
                caja_real,
                ancho_imagen,
                alto_imagen,
            )

            cv2.rectangle(
                imagen,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

        # ----------------------------------------------------
        # Dibujar predicciones y guardar recortes
        # ----------------------------------------------------

        for indice_pred, prediccion in enumerate(
            cajas_predichas
        ):
            x1, y1, x2, y2 = limitar_caja(
                prediccion[:4],
                ancho_imagen,
                alto_imagen,
            )

            es_correcta = (
                indice_pred
                in predichas_correctas
            )

            # Azul: detección correcta.
            # Rojo: posible falso positivo.
            color = (
                (255, 0, 0)
                if es_correcta
                else (0, 0, 255)
            )

            cv2.rectangle(
                imagen,
                (x1, y1),
                (x2, y2),
                color,
                2,
            )

            cv2.putText(
                imagen,
                f"{prediccion[4]:.2f}",
                (
                    x1,
                    max(20, y1 - 5),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

            # El recorte se obtiene de la imagen limpia.
            if (
                es_correcta
                and x2 > x1
                and y2 > y1
            ):
                recorte = imagen_original[
                    y1:y2,
                    x1:x2,
                ]

                nombre_recorte = (
                    f"{numero:03d}_"
                    f"rostro_"
                    f"{indice_pred:02d}.jpg"
                )

                ruta_recorte = (
                    SALIDA_RECORTES
                    / nombre_recorte
                )

                cv2.imwrite(
                    str(ruta_recorte),
                    recorte,
                )

                recortes_guardados += 1

        # ----------------------------------------------------
        # Guardar imagen anotada
        # ----------------------------------------------------

        nombre_salida = (
            f"{numero:03d}_"
            f"{Path(ruta_relativa).stem}.jpg"
        )

        ruta_salida_anotada = (
            SALIDA_ANOTADAS
            / nombre_salida
        )

        cv2.imwrite(
            str(ruta_salida_anotada),
            imagen,
        )

        # ----------------------------------------------------
        # Registrar resultados de la imagen
        # ----------------------------------------------------

        filas_csv.append(
            [
                numero,
                NOMBRE_MODELO,
                ruta_relativa,
                ancho_imagen,
                alto_imagen,
                len(cajas_reales),
                len(cajas_predichas),
                verdaderos_positivos,
                falsos_positivos,
                falsos_negativos,
                confianza_maxima,
                iou_promedio,
                tiempo_ms,
            ]
        )

        print(
            f"[{numero:03d}/{len(muestra)}] "
            f"reales={len(cajas_reales)} "
            f"detectadas={len(cajas_predichas)} "
            f"TP={verdaderos_positivos} "
            f"FP={falsos_positivos} "
            f"FN={falsos_negativos} "
            f"tiempo={tiempo_ms:.2f} ms"
        )


# ============================================================
# GUARDAR CSV
# ============================================================

with open(
    SALIDA_CSV,
    "w",
    newline="",
    encoding="utf-8",
) as archivo:
    escritor = csv.writer(
        archivo
    )

    escritor.writerow(
        [
            "numero",
            "modelo",
            "imagen",
            "ancho_imagen",
            "alto_imagen",
            "rostros_reales",
            "rostros_detectados",
            "verdaderos_positivos",
            "falsos_positivos",
            "falsos_negativos",
            "confianza_maxima",
            "iou_promedio",
            "tiempo_ms",
        ]
    )

    escritor.writerows(
        filas_csv
    )


# ============================================================
# MÉTRICAS FINALES
# ============================================================

precision = (
    total_tp
    / (total_tp + total_fp)
    if total_tp + total_fp > 0
    else 0.0
)

recall = (
    total_tp
    / (total_tp + total_fn)
    if total_tp + total_fn > 0
    else 0.0
)

f1 = (
    2
    * precision
    * recall
    / (precision + recall)
    if precision + recall > 0
    else 0.0
)

if tiempos_ms:
    promedio_ms = statistics.mean(
        tiempos_ms
    )

    mediana_ms = statistics.median(
        tiempos_ms
    )

    minimo_ms = min(
        tiempos_ms
    )

    maximo_ms = max(
        tiempos_ms
    )

    desviacion_ms = statistics.pstdev(
        tiempos_ms
    )

    percentil_95_ms = statistics.quantiles(
        tiempos_ms,
        n=100,
        method="inclusive",
    )[94]

    fps = 1000 / promedio_ms
else:
    promedio_ms = 0.0
    mediana_ms = 0.0
    minimo_ms = 0.0
    maximo_ms = 0.0
    desviacion_ms = 0.0
    percentil_95_ms = 0.0
    fps = 0.0

iou_global_promedio = (
    statistics.mean(todos_los_iou)
    if todos_los_iou
    else 0.0
)

tamano_modelo_kb = (
    MODELO.stat().st_size / 1024
)


# ============================================================
# RESUMEN
# ============================================================

resumen = f"""
PRUEBA PILOTO BLAZEFACE CON WIDER FACE
--------------------------------------
Modelo: {NOMBRE_MODELO}
Archivo: {MODELO}
Tamaño del modelo: {tamano_modelo_kb:.2f} KB
Semilla: {SEMILLA}
Umbral de confianza: {UMBRAL_CONFIANZA:.2f}
Umbral IoU: {UMBRAL_IOU:.2f}

Imágenes procesadas: {len(filas_csv)}
Imágenes con detección: {imagenes_con_deteccion}
Imágenes sin detección: {imagenes_sin_deteccion}

Rostros reales: {total_reales}
Rostros detectados: {total_predichas}
Verdaderos positivos: {total_tp}
Falsos positivos: {total_fp}
Falsos negativos: {total_fn}

Precisión: {precision:.4f}
Recall: {recall:.4f}
F1: {f1:.4f}
IoU promedio de coincidencias: {iou_global_promedio:.4f}

Tiempo promedio: {promedio_ms:.3f} ms
Mediana: {mediana_ms:.3f} ms
Tiempo mínimo: {minimo_ms:.3f} ms
Tiempo máximo: {maximo_ms:.3f} ms
Desviación estándar: {desviacion_ms:.3f} ms
Percentil 95: {percentil_95_ms:.3f} ms
FPS teóricos: {fps:.2f}

Recortes guardados: {recortes_guardados}
"""

SALIDA_RESUMEN.write_text(
    resumen,
    encoding="utf-8",
)

print(resumen)

print(
    f"CSV: {SALIDA_CSV}"
)

print(
    f"Resumen: {SALIDA_RESUMEN}"
)

print(
    f"Imágenes anotadas: "
    f"{SALIDA_ANOTADAS}"
)

print(
    f"Recortes: "
    f"{SALIDA_RECORTES}"
)
