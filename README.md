# BlazeFace: detección y evaluación de rostros

Proyecto reproducible para ejecutar BlazeFace mediante MediaPipe sobre imágenes,
videos y el conjunto de evaluación WIDER FACE. Puede utilizarse con Docker
(recomendado) o con un entorno virtual local de Python.

## Inicio rápido con Docker

### Requisitos

- Git.
- Docker Desktop en Windows/macOS, o Docker Engine con Compose en Linux.
- Al menos 2 GB libres para construir la imagen.

Después de clonar el repositorio:

```bash
git clone URL_DEL_REPOSITORIO
cd blazeface
docker compose build
docker compose run --rm blazeface
```

La última orden analiza `datos/prueba.jpg` y guarda el resultado en
`resultados/prueba_detectada.jpg`.

Compruebe el entorno completo con:

```bash
docker compose run --rm blazeface python verificar_instalacion.py
```

La imagen Docker fija Python 3.14.4 y las versiones de todas las dependencias.
No es necesario instalar Python ni copiar un entorno virtual al segundo PC.

## Uso local sin Docker

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --requirement requirements.txt
python verificar_instalacion.py
python detectar_imagen.py
```

### Linux o macOS

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --requirement requirements.txt
python verificar_instalacion.py
python detectar_imagen.py
```

El entorno `.venv` es local y está excluido de Git. Cada computador debe crear
el suyo a partir de `requirements.txt`.

## Comandos disponibles

### Detectar una imagen de muestra

```bash
docker compose run --rm blazeface python detectar_imagen.py
```

### Ejecutar el benchmark de imagen

```bash
docker compose run --rm blazeface python benchmark_blazeface.py
```

### Evaluar un video

Coloque el video en `datos/videos/` y ejecute:

```bash
docker compose run --rm blazeface python evaluar_video_blazeface.py \
  --video datos/videos/video-real.mp4 \
  --modelo models/blaze_face_full_range_sparse.tflite \
  --nombre video_real \
  --confianza 0.50
```

En PowerShell puede escribir el comando en una línea o reemplazar `\` por el
carácter de continuación `` ` ``.

### Evaluar WIDER FACE

El dataset no se versiona. Debe tener esta estructura local:

```text
datos/
└── widerface/
    ├── WIDER_val/
    │   └── images/
    └── wider_face_split/
        └── wider_face_val_bbx_gt.txt
```

Después ejecute:

```bash
docker compose run --rm blazeface python evaluar_blazeface_wider.py \
  --modelo models/blaze_face_full_range_sparse.tflite \
  --nombre sparse_c050 \
  --confianza 0.50
```

El análisis por tamaño se inicia con:

```bash
docker compose run --rm blazeface python analizar_tamano_blazeface.py
```

## Datos y resultados

Compose monta:

- `datos/` en `/app/datos` como solo lectura.
- `resultados/` en `/app/resultados` con permiso de escritura.

Por eso los archivos generados sobreviven cuando termina el contenedor y quedan
visibles en el computador anfitrión. Git ignora datasets, videos y resultados
para mantener liviano el repositorio.

## Estructura del repositorio

```text
blazeface/
├── datos/
│   ├── prueba.jpg
│   ├── videos/                 # archivos locales, ignorados por Git
│   └── widerface/              # dataset local, ignorado por Git
├── models/                     # modelos TFLite
├── resultados/                 # salidas generadas, ignoradas por Git
├── Dockerfile
├── compose.yaml
├── requirements.in             # dependencias directas
├── requirements.txt            # entorno completo fijado
├── verificar_instalacion.py
└── programas de evaluación
```

## Publicación en GitHub

Antes de publicar, confirme que puede redistribuir `datos/prueba.jpg` y los
modelos de `models/`. WIDER FACE, los videos locales, los resultados y los
entornos virtuales no se incluyen.

Una vez creado un repositorio vacío en GitHub:

```bash
git remote add origin URL_DEL_REPOSITORIO
git add .
git commit -m "Preparar proyecto BlazeFace reproducible con Docker"
git push -u origin main
```

No ejecute `git add -f` sobre archivos ignorados, porque podría incluir datos o
resultados pesados accidentalmente.

## Solución de problemas

- Si Docker responde que no puede conectar con el daemon, abra Docker Desktop y
  espere a que indique que el motor está en ejecución.
- Ejecute `docker compose config` para validar la configuración.
- Ejecute `python verificar_instalacion.py` dentro del contenedor para comprobar
  versiones, modelo e imagen de muestra.
- Las métricas de velocidad pueden cambiar entre CPUs aun usando la misma imagen.
- Para empezar completamente de cero use `docker compose build --no-cache`.

## Licencias y atribución

El repositorio aún no declara una licencia propia. Antes de hacerlo público,
seleccione una licencia para el código y documente el origen y las condiciones
de redistribución de cada modelo, imagen, video y dataset de terceros.
