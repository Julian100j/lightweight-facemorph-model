# Pipeline ligero de reconocimiento facial

Proyecto experimental de grado para construir y evaluar un pipeline facial ligero. La etapa implementada actualmente detecta el rostro con **BlazeFace Full Range Sparse**, obtiene la malla mediante **MediaPipe Face Landmarker (metodología Face Mesh)** y recorta cuatro regiones morfológicas: **ojos, cejas, nariz y boca**. El modelo devuelve 478 puntos (468 de la malla base y 10 del iris); la implementación utiliza los 468 puntos definidos en la metodología.

> Estado del proyecto: detección y extracción morfológica terminadas y evaluadas. La identificación con MobileFaceNet y la optimización final corresponden a las siguientes etapas.

## Arquitectura implementada

```text
Imagen o video
      ↓
BlazeFace Full Range Sparse
      ↓
Recorte facial con margen
      ↓
MediaPipe Face Landmarker / Face Mesh (468 puntos utilizados)
      ↓
Ojos + cejas + nariz + boca
      ↓
Embeddings e identificación con MobileFaceNet (trabajo siguiente)
```

`FaceLandmarker` es la API moderna de MediaPipe utilizada para ejecutar la malla facial; por eso el código usa ese nombre aunque metodológicamente se reporte como Face Mesh. La prueba de instalación muestra los 478 puntos crudos del modelo, mientras los experimentos conservan los primeros 468.

## Configuración seleccionada

| Componente | Configuración |
|---|---|
| Detector | `models/blaze_face_full_range_sparse.tflite` |
| Confianza BlazeFace | `0.50` |
| Supresión | `0.30` |
| IoU de evaluación | `0.50` |
| Malla | `models/face_landmarker.task` |
| Confianza Face Mesh en video | `0.30` |
| Margen del recorte facial | `0.30` |
| Repetibilidad WIDER FACE | semilla `42` |

## Resultados principales

### WIDER FACE: rostros grandes

Prueba sobre 100 imágenes, sin excluir rostros por calidad:

| Métrica | Resultado |
|---|---:|
| Rostros reales grandes | 155 |
| TP / FP / FN de BlazeFace | 125 / 16 / 30 |
| Precisión | 0.8865 |
| Recall | 0.8065 |
| F1 | 0.8446 |
| IoU promedio | 0.6955 |
| Cobertura Face Mesh aislada | 129/155 = 0.8323 |
| Face Mesh condicionado a BlazeFace | 118/125 = 0.9440 |
| Cobertura extremo a extremo | 118/155 = 0.7613 |
| Extracción de las cuatro regiones | 118/118 |
| Tiempo promedio del pipeline | 15.443 ms/imagen |

La evaluación por tamaño mostró que BlazeFace es apropiado para rostros medianos y, especialmente, grandes; los rostros pequeños/lejanos se reportan por separado y no se mezclan con el escenario operativo definido para el proyecto.

### Videos reales

| Video | Frames | BlazeFace | Face Mesh | Cobertura E2E | FPS E2E* |
|---|---:|---:|---:|---:|---:|
| Normal | 289 | 289 (100 %) | 274 | 94.81 % | 33.08 |
| Distancia media | 863 | 859 (99.54 %) | 783 | 90.73 % | 48.96 |

\* Incluye lectura, inferencia, dibujo, escritura del video y guardado periódico de recortes. En todos los frames con malla válida se obtuvieron las cuatro regiones morfológicas.

Los resúmenes, CSV e imágenes/videos anotados están en `resultados/`.

## Instalación local

Se recomienda Python 3.14, que fue la versión empleada en el experimento.

### Windows PowerShell

```powershell
git clone https://github.com/Julian100j/blazeface.git
cd blazeface
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --requirement requirements.txt
python verificar_instalacion.py
```

### Linux o macOS

```bash
git clone https://github.com/Julian100j/blazeface.git
cd blazeface
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --requirement requirements.txt
python verificar_instalacion.py
```

El entorno virtual no se comparte: cada equipo lo reconstruye con `requirements.txt`.

## Ejecución con Docker

```bash
docker compose build
docker compose run --rm blazeface python verificar_instalacion.py
```

Compose monta `datos/` como solo lectura y `resultados/` con escritura, de modo que los productos generados permanecen en el computador anfitrión. Todos los comandos Python de las secciones siguientes pueden ejecutarse anteponiendo `docker compose run --rm blazeface`.

## Cómo ejecutar cada experimento

Los comandos se muestran para un entorno virtual activo y deben ejecutarse desde la raíz del repositorio.

### 1. Detección en una imagen

```powershell
python detectar_imagen.py
python benchmark_blazeface.py
```

Usan `datos/prueba.jpg`. El primer programa dibuja la detección y el segundo mide latencia en ejecuciones repetidas.

### 2. Comparación de BlazeFace con WIDER FACE

```powershell
python evaluar_blazeface_wider.py --modelo models\blaze_face_full_range_sparse.tflite --nombre sparse_c050 --confianza 0.50
python analizar_tamano_blazeface.py
```

La primera orden calcula precisión, recall, F1, IoU y tiempos; la segunda separa el recall en rostros pequeños, medianos y grandes.

### 3. Escenario operativo: medianos y grandes

```powershell
python evaluar_blazeface_wider_operacional.py --modelo models\blaze_face_full_range_sparse.tflite --nombre mediano_grande --confianza 0.50 --limite 100 --semilla 42
```

Solo rostros grandes:

```powershell
python evaluar_blazeface_wider_operacional.py --modelo models\blaze_face_full_range_sparse.tflite --nombre solo_grandes --confianza 0.50 --limite 100 --semilla 42 --solo-grandes
```

El parámetro opcional `--filtrar-calidad` permite un análisis secundario que ignora blur fuerte, oclusión fuerte y pose atípica. No debe sustituir el resultado principal sin justificar el criterio metodológico.

### 4. Face Mesh y recortes en una imagen

```powershell
python probar_facemesh_imagen.py --imagen datos\prueba.jpg --modelo-detector models\blaze_face_full_range_sparse.tflite --modelo-facemesh models\face_landmarker.task --confianza-detector 0.50 --confianza-malla 0.30 --margen 0.30 --salida resultados\facemesh_prueba
```

Genera la imagen con landmarks y los recortes del rostro, ojos, cejas, nariz y boca.

### 5. Pipeline BlazeFace + Face Mesh en WIDER FACE

Medianos y grandes:

```powershell
python evaluar_facemesh_wider.py --modelo-blazeface models\blaze_face_full_range_sparse.tflite --modelo-facemesh models\face_landmarker.task --nombre piloto_sparse --confianza-blazeface 0.50 --confianza-facemesh 0.30 --margen 0.30 --limite 100 --semilla 42
```

Solo grandes, configuración usada en el resultado principal:

```powershell
python evaluar_facemesh_wider.py --modelo-blazeface models\blaze_face_full_range_sparse.tflite --modelo-facemesh models\face_landmarker.task --nombre solo_grandes_sparse --confianza-blazeface 0.50 --confianza-facemesh 0.30 --margen 0.30 --limite 100 --semilla 42 --solo-grandes
```

### 6. BlazeFace sobre video

```powershell
python evaluar_video_blazeface.py --video datos\videos\video-real.mp4 --modelo models\blaze_face_full_range_sparse.tflite --confianza 0.50 --nombre video_real
python evaluar_video_blazeface.py --video datos\videos\video-distancia.mp4 --modelo models\blaze_face_full_range_sparse.tflite --confianza 0.50 --nombre distancia
```

### 7. Pipeline completo sobre video

Video normal:

```powershell
python evaluar_video_blazeface_facemesh.py --video datos\videos\video-real.mp4 --modelo-blazeface models\blaze_face_full_range_sparse.tflite --modelo-facemesh models\face_landmarker.task --confianza-blazeface 0.50 --confianza-facemesh 0.30 --margen 0.30 --guardar-recortes-cada 10 --nombre normal_optimizado_recortes
```

Video a distancia media:

```powershell
python evaluar_video_blazeface_facemesh.py --video datos\videos\video-distancia.mp4 --modelo-blazeface models\blaze_face_full_range_sparse.tflite --modelo-facemesh models\face_landmarker.task --confianza-blazeface 0.50 --confianza-facemesh 0.30 --margen 0.30 --guardar-recortes-cada 10 --nombre distancia_optimizado_recortes
```

`--guardar-recortes-cada 0` desactiva los recortes. Las carpetas masivas de recortes se excluyen de Git porque pueden reconstruirse con estos comandos; los resúmenes, CSV y videos finales sí se conservan.

## Estructura relevante

```text
blazeface/
├── datos/
│   ├── prueba.jpg
│   ├── videos/
│   └── widerface/
├── models/
│   ├── blaze_face_full_range_sparse.tflite
│   └── face_landmarker.task
├── resultados/
├── evaluar_blazeface_wider_operacional.py
├── evaluar_facemesh_wider.py
├── evaluar_video_blazeface_facemesh.py
├── probar_facemesh_imagen.py
├── Dockerfile
├── compose.yaml
└── requirements.txt
```

WIDER FACE debe conservar esta disposición:

```text
datos/widerface/
├── WIDER_val/images/
└── wider_face_split/wider_face_val_bbx_gt.txt
```

## Archivos de salida

Según el experimento, cada carpeta en `resultados/` contiene:

- `resumen_*.txt`: configuración y métricas agregadas.
- `resultados_*.csv`: resultados por imagen o frame.
- `imagenes_anotadas/` o `video_detectado.mp4`: inspección visual.
- `recortes_morfologicos/`: rostro y regiones extraídas cuando se solicita.

## Reproducibilidad y lectura de métricas

- Mantenga el mismo modelo, semilla, subconjunto y umbrales para comparar ejecuciones.
- Precisión mide cuántas detecciones son correctas; recall, cuántos rostros reales se recuperan; F1 equilibra ambas métricas.
- Los FPS teóricos corresponden principalmente a inferencia. Los FPS extremo a extremo incluyen entrada/salida y son la referencia para uso real.
- Las métricas de velocidad dependen del CPU, aunque las versiones estén fijadas.

## Solución de problemas

- Compruebe el entorno con `python verificar_instalacion.py`.
- Si PowerShell bloquea la activación: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.
- Si VS Code no encuentra MediaPipe, seleccione `.venv\Scripts\python.exe` como intérprete.
- Si un MP4 no abre en VS Code, reprodúzcalo con el reproductor del sistema; esto no implica que el archivo esté dañado.
- Valide Docker con `docker compose config` y asegúrese de que Docker Desktop esté activo.

## Datos, privacidad y licencias

Antes de hacer público el repositorio, verifique los permisos de distribución de WIDER FACE, los modelos y los videos. Los videos con personas deben contar con consentimiento y no deben emplearse fuera del objetivo académico. El repositorio todavía no declara una licencia propia para el código.
