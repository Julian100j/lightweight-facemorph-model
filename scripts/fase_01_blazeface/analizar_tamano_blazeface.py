import csv
import random
import statistics
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.rutas import RAIZ_PROYECTO


# ============================================================
# CONFIGURACIÓN DEL EXPERIMENTO
# ============================================================


MODELO = RAIZ_PROYECTO / Path(
    "models/blaze_face_full_range_sparse.tflite"
)

IMAGENES = RAIZ_PROYECTO / Path(
    "datos/widerface/WIDER_val/images"
)

ANOTACIONES = RAIZ_PROYECTO / Path(
    "datos/widerface/wider_face_split/"
    "wider_face_val_bbx_gt.txt"
)

SALIDA = RAIZ_PROYECTO / Path(
    "resultados/fase_01_blazeface/analisis_tamano_blazeface"
)

CSV_ROSTROS = SALIDA / "resultados_por_rostro.csv"
CSV_RESUMEN = SALIDA / "resumen_por_tamano.csv"
TXT_RESUMEN = SALIDA / "resumen_por_tamano.txt"

NUMERO_IMAGENES = 100
SEMILLA = 42
UMBRAL_CONFIANZA = 0.50
UMBRAL_IOU = 0.50
CALENTAMIENTO = 5


# ============================================================
# CLASIFICACIÓN DE TAMAÑO
# ============================================================

AREA_PEQUENA_MAX = 32 * 32
AREA_MEDIANA_MAX = 96 * 96


def clasificar_tamano(ancho, alto):
    area = ancho * alto

    if area < AREA_PEQUENA_MAX:
        return "pequeno"

    if area < AREA_MEDIANA_MAX:
        return "mediano"

    return "grande"


# ============================================================
# LECTURA DE WIDER FACE
# ============================================================

def leer_anotaciones(ruta):
    lineas = ruta.read_text(
        encoding="utf-8"
    ).splitlines()

    registros = []
    indice = 0

    while indice < len(lineas):
        ruta_imagen = lineas[indice].strip()
        indice += 1

        if not ruta_imagen:
            continue

        cantidad = int(
            lineas[indice].strip()
        )
        indice += 1

        cajas = []

        for _ in range(cantidad):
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
                cajas.append(
                    (x, y, ancho, alto)
                )

        if cajas:
            registros.append(
                (ruta_imagen, cajas)
            )

    return registros


# ============================================================
# INTERSECTION OVER UNION
# ============================================================

def calcular_iou(caja_a, caja_b):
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


# ============================================================
# EMPAREJAMIENTO ENTRE CAJAS
# ============================================================

def emparejar_cajas(
    cajas_reales,
    cajas_predichas,
):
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

    return coincidencias, predichas_utilizadas


def convertir_a_mediapipe(imagen_bgr):
    imagen_rgb = cv2.cvtColor(
        imagen_bgr,
        cv2.COLOR_BGR2RGB,
    )

    return mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=imagen_rgb,
    )


# ============================================================
# VALIDACIONES
# ============================================================

if not MODELO.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo: {MODELO}"
    )

if not IMAGENES.exists():
    raise FileNotFoundError(
        f"No se encontró: {IMAGENES}"
    )

if not ANOTACIONES.exists():
    raise FileNotFoundError(
        f"No se encontró: {ANOTACIONES}"
    )

SALIDA.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SELECCIÓN REPRODUCIBLE
# ============================================================

registros = leer_anotaciones(
    ANOTACIONES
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
# CONTADORES
# ============================================================

estadisticas = {
    "pequeno": {
        "reales": 0,
        "tp": 0,
        "fn": 0,
        "ious": [],
    },
    "mediano": {
        "reales": 0,
        "tp": 0,
        "fn": 0,
        "ious": [],
    },
    "grande": {
        "reales": 0,
        "tp": 0,
        "fn": 0,
        "ious": [],
    },
}

filas_rostros = []

total_predicciones = 0
total_tp = 0
total_fp = 0


# ============================================================
# MODELO
# ============================================================

opciones = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(MODELO)
    ),
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=UMBRAL_CONFIANZA,
    min_suppression_threshold=0.30,
)


# ============================================================
# PROCESAMIENTO
# ============================================================

with vision.FaceDetector.create_from_options(
    opciones
) as detector:

    # Calentamiento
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

    for _ in range(CALENTAMIENTO):
        detector.detect(primera_mp)

    # Evaluación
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
                f"No se pudo leer: {ruta_imagen}"
            )
            continue

        imagen_mp = convertir_a_mediapipe(
            imagen
        )

        resultado = detector.detect(
            imagen_mp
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

        (
            coincidencias,
            predichas_utilizadas,
        ) = emparejar_cajas(
            cajas_reales,
            cajas_predichas,
        )

        coincidencias_por_real = {
            indice_real: (
                indice_pred,
                iou,
            )
            for (
                indice_real,
                indice_pred,
                iou,
            ) in coincidencias
        }

        verdaderos_positivos = len(
            coincidencias
        )

        falsos_positivos = (
            len(cajas_predichas)
            - verdaderos_positivos
        )

        total_predicciones += len(
            cajas_predichas
        )

        total_tp += verdaderos_positivos
        total_fp += falsos_positivos

        for indice_real, caja_real in enumerate(
            cajas_reales
        ):
            x, y, ancho, alto = caja_real
            area = ancho * alto

            categoria = clasificar_tamano(
                ancho,
                alto,
            )

            estadisticas[categoria][
                "reales"
            ] += 1

            detectado = (
                indice_real
                in coincidencias_por_real
            )

            if detectado:
                indice_pred, iou = (
                    coincidencias_por_real[
                        indice_real
                    ]
                )

                confianza = (
                    cajas_predichas[
                        indice_pred
                    ][4]
                )

                estadisticas[categoria][
                    "tp"
                ] += 1

                estadisticas[categoria][
                    "ious"
                ].append(iou)

            else:
                indice_pred = ""
                iou = 0.0
                confianza = 0.0

                estadisticas[categoria][
                    "fn"
                ] += 1

            filas_rostros.append(
                [
                    numero,
                    ruta_relativa,
                    indice_real,
                    x,
                    y,
                    ancho,
                    alto,
                    area,
                    categoria,
                    int(detectado),
                    indice_pred,
                    confianza,
                    iou,
                ]
            )

        print(
            f"[{numero:03d}/{len(muestra)}] "
            f"reales={len(cajas_reales)} "
            f"predicciones={len(cajas_predichas)} "
            f"TP={verdaderos_positivos} "
            f"FP={falsos_positivos}"
        )


# ============================================================
# CÁLCULO DE RESULTADOS
# ============================================================

filas_resumen = []

for categoria in [
    "pequeno",
    "mediano",
    "grande",
]:
    datos = estadisticas[categoria]

    reales = datos["reales"]
    tp = datos["tp"]
    fn = datos["fn"]

    recall = (
        tp / reales
        if reales > 0
        else 0.0
    )

    iou_promedio = (
        statistics.mean(datos["ious"])
        if datos["ious"]
        else 0.0
    )

    filas_resumen.append(
        [
            categoria,
            reales,
            tp,
            fn,
            recall,
            iou_promedio,
        ]
    )

total_reales = sum(
    datos["reales"]
    for datos in estadisticas.values()
)

total_fn = sum(
    datos["fn"]
    for datos in estadisticas.values()
)

precision_global = (
    total_tp / (total_tp + total_fp)
    if total_tp + total_fp > 0
    else 0.0
)

recall_global = (
    total_tp / total_reales
    if total_reales > 0
    else 0.0
)


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

with open(
    CSV_ROSTROS,
    "w",
    newline="",
    encoding="utf-8",
) as archivo:
    escritor = csv.writer(archivo)

    escritor.writerow(
        [
            "numero_imagen",
            "imagen",
            "indice_rostro",
            "x",
            "y",
            "ancho",
            "alto",
            "area_pixeles",
            "categoria_tamano",
            "detectado",
            "indice_prediccion",
            "confianza",
            "iou",
        ]
    )

    escritor.writerows(
        filas_rostros
    )


with open(
    CSV_RESUMEN,
    "w",
    newline="",
    encoding="utf-8",
) as archivo:
    escritor = csv.writer(archivo)

    escritor.writerow(
        [
            "categoria",
            "rostros_reales",
            "verdaderos_positivos",
            "falsos_negativos",
            "recall",
            "iou_promedio",
        ]
    )

    escritor.writerows(
        filas_resumen
    )


# ============================================================
# MOSTRAR RESUMEN
# ============================================================

lineas = [
    "",
    "ANÁLISIS DE BLAZEFACE POR TAMAÑO FACIAL",
    "----------------------------------------",
    f"Modelo: {MODELO}",
    f"Imágenes: {len(muestra)}",
    f"Semilla: {SEMILLA}",
    f"Confianza: {UMBRAL_CONFIANZA:.2f}",
    f"IoU mínimo: {UMBRAL_IOU:.2f}",
    "",
]

for fila in filas_resumen:
    (
        categoria,
        reales,
        tp,
        fn,
        recall,
        iou_promedio,
    ) = fila

    lineas.extend(
        [
            f"Categoría: {categoria}",
            f"  Rostros reales: {reales}",
            f"  Detectados correctamente: {tp}",
            f"  Falsos negativos: {fn}",
            f"  Recall: {recall:.4f}",
            f"  IoU promedio: {iou_promedio:.4f}",
            "",
        ]
    )

lineas.extend(
    [
        "RESULTADO GLOBAL",
        f"Rostros reales: {total_reales}",
        f"Predicciones: {total_predicciones}",
        f"Verdaderos positivos: {total_tp}",
        f"Falsos positivos: {total_fp}",
        f"Falsos negativos: {total_fn}",
        f"Precisión global: {precision_global:.4f}",
        f"Recall global: {recall_global:.4f}",
        "",
        f"Detalle: {CSV_ROSTROS}",
        f"Resumen: {CSV_RESUMEN}",
    ]
)

resumen_texto = "\n".join(
    lineas
)

TXT_RESUMEN.write_text(
    resumen_texto,
    encoding="utf-8",
)

print(resumen_texto)
