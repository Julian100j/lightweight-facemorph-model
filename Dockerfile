# syntax=docker/dockerfile:1
FROM python:3.14.4-slim-bookworm

LABEL org.opencontainers.image.title="BlazeFace experiments"
LABEL org.opencontainers.image.description="Entorno reproducible para detección y evaluación de rostros con MediaPipe BlazeFace"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Bibliotecas de ejecución requeridas por OpenCV/MediaPipe en Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libegl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --requirement requirements.txt

# El runtime nativo de MediaPipe enlaza GLES directamente.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgles2 \
    && rm -rf /var/lib/apt/lists/*

# Copias explícitas: los datasets, videos y resultados no entran en la imagen.
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY datos/ejemplos/prueba.jpg ./datos/ejemplos/prueba.jpg

RUN mkdir -p /app/resultados /app/datos/videos /app/datos/widerface

CMD ["python", "-m", "scripts.fase_01_blazeface.detectar_imagen"]
