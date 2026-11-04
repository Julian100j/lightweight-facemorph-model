"""Definiciones centralizadas de regiones semanticas sobre 468 landmarks."""

from __future__ import annotations

from mediapipe.tasks.python import vision


REGIONES_BASE = ("ojos", "cejas", "nariz", "boca")
REGIONES_EXTENDIDAS = REGIONES_BASE + (
    "frente",
    "pomulo_izquierdo",
    "pomulo_derecho",
    "menton",
)

COLORES = {
    "ojos": (255, 120, 0),
    "cejas": (0, 180, 0),
    "nariz": (0, 180, 255),
    "boca": (0, 0, 255),
    "frente": (255, 0, 180),
    "pomulo_izquierdo": (180, 0, 255),
    "pomulo_derecho": (255, 180, 0),
    "menton": (0, 220, 220),
}


def limitar(valor: int, minimo: int, maximo: int) -> int:
    return max(minimo, min(valor, maximo))


def indices_conexiones(conexiones) -> set[int]:
    resultado: set[int] = set()
    for conexion in conexiones:
        resultado.add(conexion.start)
        resultado.add(conexion.end)
    return resultado


def conjuntos_landmarks() -> dict[str, set[int]]:
    c = vision.FaceLandmarksConnections
    return {
        "ojo_izquierdo": indices_conexiones(c.FACE_LANDMARKS_LEFT_EYE),
        "ojo_derecho": indices_conexiones(c.FACE_LANDMARKS_RIGHT_EYE),
        "ceja_izquierda": indices_conexiones(c.FACE_LANDMARKS_LEFT_EYEBROW),
        "ceja_derecha": indices_conexiones(c.FACE_LANDMARKS_RIGHT_EYEBROW),
        "nariz": indices_conexiones(c.FACE_LANDMARKS_NOSE),
        "boca": indices_conexiones(c.FACE_LANDMARKS_LIPS),
    }


def puntos_locales(landmarks, ancho: int, alto: int) -> list[tuple[int, int]]:
    return [
        (
            limitar(round(punto.x * ancho), 0, max(0, ancho - 1)),
            limitar(round(punto.y * alto), 0, max(0, alto - 1)),
        )
        for punto in landmarks[:468]
    ]


def normalizar_caja(x1, y1, x2, y2, ancho: int, alto: int):
    caja = (
        limitar(round(x1), 0, ancho),
        limitar(round(y1), 0, alto),
        limitar(round(x2), 0, ancho),
        limitar(round(y2), 0, alto),
    )
    return caja if caja[2] > caja[0] and caja[3] > caja[1] else None


def caja_indices(
    puntos: list[tuple[int, int]],
    indices: set[int],
    ancho: int,
    alto: int,
    relleno: float = 0.18,
):
    seleccionados = [puntos[i] for i in indices if i < len(puntos)]
    if not seleccionados:
        return None
    xs = [p[0] for p in seleccionados]
    ys = [p[1] for p in seleccionados]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    dx = max(3, round(max(1, x2 - x1) * relleno))
    dy = max(3, round(max(1, y2 - y1) * relleno))
    return normalizar_caja(x1 - dx, y1 - dy, x2 + dx, y2 + dy, ancho, alto)


def unir(cajas, ancho: int, alto: int, relleno: float = 0.04):
    validas = [caja for caja in cajas if caja is not None]
    if not validas:
        return None
    x1 = min(c[0] for c in validas)
    y1 = min(c[1] for c in validas)
    x2 = max(c[2] for c in validas)
    y2 = max(c[3] for c in validas)
    dx = max(2, round((x2 - x1) * relleno))
    dy = max(2, round((y2 - y1) * relleno))
    return normalizar_caja(x1 - dx, y1 - dy, x2 + dx, y2 + dy, ancho, alto)


def centro(caja) -> tuple[float, float]:
    return (caja[0] + caja[2]) / 2.0, (caja[1] + caja[3]) / 2.0


def extraer_regiones(landmarks, ancho: int, alto: int, extendidas: bool = False):
    """Calcula cajas sin ejecutar inferencias adicionales."""
    puntos = puntos_locales(landmarks, ancho, alto)
    ids = conjuntos_landmarks()
    ojo_i = caja_indices(puntos, ids["ojo_izquierdo"], ancho, alto, 0.24)
    ojo_d = caja_indices(puntos, ids["ojo_derecho"], ancho, alto, 0.24)
    ceja_i = caja_indices(puntos, ids["ceja_izquierda"], ancho, alto, 0.25)
    ceja_d = caja_indices(puntos, ids["ceja_derecha"], ancho, alto, 0.25)
    nariz = caja_indices(puntos, ids["nariz"], ancho, alto, 0.15)
    boca = caja_indices(puntos, ids["boca"], ancho, alto, 0.18)

    cajas = {
        "ojos": unir((ojo_i, ojo_d), ancho, alto),
        "cejas": unir((ceja_i, ceja_d), ancho, alto),
        "nariz": nariz,
        "boca": boca,
    }
    if not extendidas or any(caja is None for caja in cajas.values()):
        return {nombre: caja for nombre, caja in cajas.items() if caja is not None}

    # Frente: entre el punto superior del ovalo (10) y la linea de cejas.
    cejas = cajas["cejas"]
    frente_top = puntos[10][1]
    frente_bottom = min(ceja_i[1], ceja_d[1])
    margen_x = 0.05 * (cejas[2] - cejas[0])
    frente = normalizar_caja(
        cejas[0] - margen_x,
        frente_top - 0.02 * alto,
        cejas[2] + margen_x,
        frente_bottom,
        ancho,
        alto,
    )

    # Pomulos: zonas compactas inmediatamente debajo de cada ojo. Se evita
    # extenderlas hasta el contorno facial para no incorporar cabello u orejas.
    _, boca_cy = centro(boca)
    ojo_i_cx, _ = centro(ojo_i)
    ojo_d_cx, _ = centro(ojo_d)
    ancho_ojo_i = ojo_i[2] - ojo_i[0]
    ancho_ojo_d = ojo_d[2] - ojo_d[0]
    fondo_i = max(ojo_i[3] + 0.08 * alto, boca_cy)
    fondo_d = max(ojo_d[3] + 0.08 * alto, boca_cy)
    pomulo_izquierdo = normalizar_caja(
        ojo_i_cx - 0.80 * ancho_ojo_i,
        ojo_i[3] - 0.02 * alto,
        ojo_i_cx + 0.80 * ancho_ojo_i,
        fondo_i,
        ancho,
        alto,
    )
    pomulo_derecho = normalizar_caja(
        ojo_d_cx - 0.80 * ancho_ojo_d,
        ojo_d[3] - 0.02 * alto,
        ojo_d_cx + 0.80 * ancho_ojo_d,
        fondo_d,
        ancho,
        alto,
    )

    # Menton: desde el borde inferior de los labios hasta el punto 152.
    ancho_boca = boca[2] - boca[0]
    fondo_menton = max(puntos[152][1], boca[3] + 0.08 * alto)
    menton = normalizar_caja(
        boca[0] - 0.18 * ancho_boca,
        boca[3],
        boca[2] + 0.18 * ancho_boca,
        fondo_menton,
        ancho,
        alto,
    )

    cajas.update(
        {
            "frente": frente,
            "pomulo_izquierdo": pomulo_izquierdo,
            "pomulo_derecho": pomulo_derecho,
            "menton": menton,
        }
    )
    return {nombre: caja for nombre, caja in cajas.items() if caja is not None}
