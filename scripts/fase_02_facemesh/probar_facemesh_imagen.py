import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.fase_02_facemesh import regiones_facemesh as regiones_util
from scripts.rutas import RAIZ_PROYECTO

COLORES = regiones_util.COLORES


def crear_argumentos() -> argparse.Namespace:
    analizador = argparse.ArgumentParser(
        description=(
            "Prueba del pipeline BlazeFace + MediaPipe Face Mesh sobre una imagen."
        )
    )
    analizador.add_argument(
        "--imagen",
        default="datos/ejemplos/prueba.jpg",
        help="Ruta de la imagen de entrada.",
    )
    analizador.add_argument(
        "--modelo-detector",
        default="models/blaze_face_full_range_sparse.tflite",
        help="Ruta del modelo BlazeFace.",
    )
    analizador.add_argument(
        "--modelo-facemesh",
        default="models/face_landmarker.task",
        help="Ruta del paquete de MediaPipe Face Mesh.",
    )
    analizador.add_argument(
        "--confianza-detector",
        type=float,
        default=0.50,
        help="Confianza minima de BlazeFace.",
    )
    analizador.add_argument(
        "--confianza-malla",
        type=float,
        default=0.50,
        help="Confianza minima de presencia facial para Face Mesh.",
    )
    analizador.add_argument(
        "--margen",
        type=float,
        default=0.20,
        help="Margen proporcional agregado alrededor del rostro.",
    )
    analizador.add_argument(
        "--regiones",
        choices=("base", "extendidas"),
        default="base",
        help=(
            "base: ojos, cejas, nariz y boca; extendidas: agrega frente, "
            "pomulos y menton sin ejecutar otro modelo."
        ),
    )
    analizador.add_argument(
        "--salida",
        default="resultados/fase_02_facemesh/facemesh_prueba",
        help="Directorio donde se guardan los resultados.",
    )
    return analizador.parse_args()


def resolver_ruta(raiz: Path, valor: str) -> Path:
    ruta = Path(valor)
    if not ruta.is_absolute():
        ruta = raiz / ruta
    return ruta.resolve()


def limitar(valor: int, minimo: int, maximo: int) -> int:
    return max(minimo, min(valor, maximo))


def ampliar_caja(
    x: int,
    y: int,
    ancho: int,
    alto: int,
    margen: float,
    ancho_imagen: int,
    alto_imagen: int,
) -> tuple[int, int, int, int]:
    margen_x = round(ancho * margen)
    margen_y = round(alto * margen)
    x1 = limitar(x - margen_x, 0, ancho_imagen)
    y1 = limitar(y - margen_y, 0, alto_imagen)
    x2 = limitar(x + ancho + margen_x, 0, ancho_imagen)
    y2 = limitar(y + alto + margen_y, 0, alto_imagen)
    return x1, y1, x2, y2


def indices_conexiones(conexiones) -> set[int]:
    indices: set[int] = set()
    for conexion in conexiones:
        indices.add(conexion.start)
        indices.add(conexion.end)
    return indices


def construir_regiones() -> dict[str, set[int]]:
    conexiones = vision.FaceLandmarksConnections
    return {
        "ojos": (
            indices_conexiones(conexiones.FACE_LANDMARKS_LEFT_EYE)
            | indices_conexiones(conexiones.FACE_LANDMARKS_RIGHT_EYE)
        ),
        "cejas": (
            indices_conexiones(conexiones.FACE_LANDMARKS_LEFT_EYEBROW)
            | indices_conexiones(conexiones.FACE_LANDMARKS_RIGHT_EYEBROW)
        ),
        "nariz": indices_conexiones(conexiones.FACE_LANDMARKS_NOSE),
        "boca": indices_conexiones(conexiones.FACE_LANDMARKS_LIPS),
    }


def convertir_landmarks_a_pixeles(
    landmarks,
    x_origen: int,
    y_origen: int,
    ancho_recorte: int,
    alto_recorte: int,
) -> list[tuple[int, int]]:
    puntos: list[tuple[int, int]] = []
    # La tesis define la malla facial principal de 468 puntos.
    for landmark in landmarks[:468]:
        x = x_origen + round(landmark.x * ancho_recorte)
        y = y_origen + round(landmark.y * alto_recorte)
        puntos.append((x, y))
    return puntos


def caja_de_region(
    puntos: list[tuple[int, int]],
    indices: set[int],
    ancho_imagen: int,
    alto_imagen: int,
    relleno: float = 0.18,
) -> tuple[int, int, int, int] | None:
    seleccionados = [puntos[i] for i in sorted(indices) if i < len(puntos)]
    if not seleccionados:
        return None

    valores_x = [punto[0] for punto in seleccionados]
    valores_y = [punto[1] for punto in seleccionados]
    x1, x2 = min(valores_x), max(valores_x)
    y1, y2 = min(valores_y), max(valores_y)

    ancho = max(1, x2 - x1)
    alto = max(1, y2 - y1)
    extra_x = max(3, round(ancho * relleno))
    extra_y = max(3, round(alto * relleno))

    x1 = limitar(x1 - extra_x, 0, ancho_imagen)
    y1 = limitar(y1 - extra_y, 0, alto_imagen)
    x2 = limitar(x2 + extra_x, 0, ancho_imagen)
    y2 = limitar(y2 + extra_y, 0, alto_imagen)

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def guardar_imagen(ruta: Path, imagen) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if imagen is None or imagen.size == 0:
        raise ValueError(f"La imagen que se intento guardar esta vacia: {ruta}")
    if not cv2.imwrite(str(ruta), imagen):
        raise OSError(f"No fue posible guardar la imagen: {ruta}")


def main() -> None:
    argumentos = crear_argumentos()
    raiz = RAIZ_PROYECTO

    ruta_imagen = resolver_ruta(raiz, argumentos.imagen)
    ruta_detector = resolver_ruta(raiz, argumentos.modelo_detector)
    ruta_facemesh = resolver_ruta(raiz, argumentos.modelo_facemesh)
    salida = resolver_ruta(raiz, argumentos.salida)

    for ruta, descripcion in (
        (ruta_imagen, "imagen"),
        (ruta_detector, "modelo BlazeFace"),
        (ruta_facemesh, "modelo Face Mesh"),
    ):
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontro {descripcion}: {ruta}")

    imagen_original = cv2.imread(str(ruta_imagen))
    if imagen_original is None:
        raise ValueError(f"OpenCV no pudo leer la imagen: {ruta_imagen}")

    salida.mkdir(parents=True, exist_ok=True)
    imagen_anotada = imagen_original.copy()
    alto_imagen, ancho_imagen = imagen_original.shape[:2]
    usar_extendidas = argumentos.regiones == "extendidas"
    nombres_regiones = (
        regiones_util.REGIONES_EXTENDIDAS
        if usar_extendidas
        else regiones_util.REGIONES_BASE
    )

    opciones_detector = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(ruta_detector)),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=argumentos.confianza_detector,
        min_suppression_threshold=0.30,
    )
    opciones_facemesh = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(ruta_facemesh)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=argumentos.confianza_malla,
        min_face_presence_confidence=argumentos.confianza_malla,
        min_tracking_confidence=argumentos.confianza_malla,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    imagen_rgb = cv2.cvtColor(imagen_original, cv2.COLOR_BGR2RGB)
    imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=imagen_rgb)

    inicio_total = time.perf_counter()
    with vision.FaceDetector.create_from_options(opciones_detector) as detector:
        inicio_detector = time.perf_counter()
        resultado_detector = detector.detect(imagen_mp)
        tiempo_detector_ms = (time.perf_counter() - inicio_detector) * 1000

    rostros_con_malla = 0
    regiones_guardadas = 0
    tiempos_malla: list[float] = []
    tiempos_regiones: list[float] = []
    detalle: list[str] = []

    with vision.FaceLandmarker.create_from_options(opciones_facemesh) as facemesh:
        for numero, deteccion in enumerate(resultado_detector.detections, start=1):
            caja = deteccion.bounding_box
            confianza = deteccion.categories[0].score
            x1, y1, x2, y2 = ampliar_caja(
                caja.origin_x,
                caja.origin_y,
                caja.width,
                caja.height,
                argumentos.margen,
                ancho_imagen,
                alto_imagen,
            )
            rostro = imagen_original[y1:y2, x1:x2].copy()
            if rostro.size == 0:
                detalle.append(f"Rostro {numero}: recorte vacio")
                continue

            carpeta_rostro = salida / f"rostro_{numero}"
            guardar_imagen(carpeta_rostro / "rostro_completo.jpg", rostro)

            rostro_rgb = cv2.cvtColor(rostro, cv2.COLOR_BGR2RGB)
            rostro_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rostro_rgb)
            inicio_malla = time.perf_counter()
            resultado_malla = facemesh.detect(rostro_mp)
            tiempo_malla_ms = (time.perf_counter() - inicio_malla) * 1000
            tiempos_malla.append(tiempo_malla_ms)

            cv2.rectangle(imagen_anotada, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                imagen_anotada,
                f"Rostro {numero}: {confianza:.1%}",
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 0),
                2,
            )

            if not resultado_malla.face_landmarks:
                detalle.append(
                    f"Rostro {numero}: sin malla; BlazeFace={confianza:.4f}; "
                    f"FaceMesh={tiempo_malla_ms:.3f} ms"
                )
                continue

            rostros_con_malla += 1
            landmarks = resultado_malla.face_landmarks[0]
            puntos = convertir_landmarks_a_pixeles(
                landmarks,
                x1,
                y1,
                rostro.shape[1],
                rostro.shape[0],
            )

            for punto in puntos:
                cv2.circle(imagen_anotada, punto, 1, (255, 255, 255), -1)

            inicio_regiones = time.perf_counter()
            cajas_locales = regiones_util.extraer_regiones(
                landmarks,
                rostro.shape[1],
                rostro.shape[0],
                extendidas=usar_extendidas,
            )
            tiempo_regiones_ms = (time.perf_counter() - inicio_regiones) * 1000
            tiempos_regiones.append(tiempo_regiones_ms)

            regiones_validas = 0
            for nombre in nombres_regiones:
                caja_local = cajas_locales.get(nombre)
                caja_region = None
                if caja_local is not None:
                    lx1, ly1, lx2, ly2 = caja_local
                    caja_region = (x1 + lx1, y1 + ly1, x1 + lx2, y1 + ly2)
                if caja_region is None:
                    continue
                rx1, ry1, rx2, ry2 = caja_region
                recorte_region = imagen_original[ry1:ry2, rx1:rx2].copy()
                guardar_imagen(carpeta_rostro / f"{nombre}.jpg", recorte_region)
                cv2.rectangle(
                    imagen_anotada,
                    (rx1, ry1),
                    (rx2, ry2),
                    COLORES[nombre],
                    2,
                )
                cv2.putText(
                    imagen_anotada,
                    nombre,
                    (rx1, max(18, ry1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    COLORES[nombre],
                    1,
                )
                regiones_validas += 1
                regiones_guardadas += 1

            detalle.append(
                f"Rostro {numero}: malla={len(puntos)} puntos; "
                f"regiones={regiones_validas}/{len(nombres_regiones)}; "
                f"BlazeFace={confianza:.4f}; FaceMesh={tiempo_malla_ms:.3f} ms; "
                f"geometria={tiempo_regiones_ms:.3f} ms"
            )

    tiempo_total_ms = (time.perf_counter() - inicio_total) * 1000
    tiempo_malla_total_ms = sum(tiempos_malla)
    tiempo_malla_promedio_ms = (
        tiempo_malla_total_ms / len(tiempos_malla) if tiempos_malla else 0.0
    )
    tiempo_regiones_total_ms = sum(tiempos_regiones)
    tiempo_regiones_promedio_ms = (
        tiempo_regiones_total_ms / len(tiempos_regiones)
        if tiempos_regiones
        else 0.0
    )

    ruta_anotada = salida / "imagen_landmarks_y_regiones.jpg"
    guardar_imagen(ruta_anotada, imagen_anotada)

    resumen = [
        "PRUEBA BLAZEFACE + MEDIAPIPE FACE MESH",
        "----------------------------------------",
        f"Imagen: {ruta_imagen}",
        f"Modelo BlazeFace: {ruta_detector}",
        f"Modelo Face Mesh: {ruta_facemesh}",
        f"Confianza BlazeFace: {argumentos.confianza_detector:.2f}",
        f"Confianza Face Mesh: {argumentos.confianza_malla:.2f}",
        f"Margen facial: {argumentos.margen:.2%}",
        "Landmarks utilizados: 468",
        f"Configuracion de regiones: {argumentos.regiones}",
        f"Regiones objetivo ({len(nombres_regiones)}): {', '.join(nombres_regiones)}",
        "",
        f"Rostros detectados por BlazeFace: {len(resultado_detector.detections)}",
        f"Rostros con malla facial: {rostros_con_malla}",
        f"Regiones guardadas: {regiones_guardadas}",
        f"Tiempo BlazeFace: {tiempo_detector_ms:.3f} ms",
        f"Tiempo Face Mesh total: {tiempo_malla_total_ms:.3f} ms",
        f"Tiempo Face Mesh promedio: {tiempo_malla_promedio_ms:.3f} ms",
        f"Tiempo geometria promedio: {tiempo_regiones_promedio_ms:.3f} ms",
        f"Tiempo total extremo a extremo: {tiempo_total_ms:.3f} ms",
        "",
        "DETALLE",
        *detalle,
        "",
        f"Imagen anotada: {ruta_anotada}",
    ]
    texto_resumen = "\n".join(resumen)
    (salida / "resumen.txt").write_text(texto_resumen, encoding="utf-8")

    print(texto_resumen)


if __name__ == "__main__":
    main()
