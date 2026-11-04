"""Rutas comunes del repositorio."""

from pathlib import Path


RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
DATOS = RAIZ_PROYECTO / "datos"
MODELOS = RAIZ_PROYECTO / "models"
RESULTADOS = RAIZ_PROYECTO / "resultados"


def resolver(valor: str | Path) -> Path:
    """Resuelve una ruta absoluta o una ruta relativa a la raíz del proyecto."""
    ruta = Path(valor)
    return ruta if ruta.is_absolute() else RAIZ_PROYECTO / ruta
