# Pipeline ligero de reconocimiento facial por regiones morfológicas

Proyecto de grado orientado a reducir la carga computacional del reconocimiento facial en equipos con recursos limitados. La implementación actual detecta el rostro con BlazeFace, obtiene 468 landmarks con MediaPipe Face Landmarker/Face Mesh y extrae ocho regiones morfológicas sin ejecutar una red adicional.

> Estado: BlazeFace y Face Mesh están implementados y evaluados. MobileFaceNet tiene una primera comparación experimental de rostro completo y máscaras de cuatro y ocho regiones sobre LFW.

## Arquitectura actual

```text
Imagen, video o webcam
        ↓
BlazeFace Full Range Sparse
        ↓
Recorte facial con margen 0,30
        ↓
MediaPipe Face Mesh — 468 landmarks
        ↓
Ojos · cejas · nariz · boca · frente · pómulos · mentón
        ↓
MobileFaceNet adaptado a ocho regiones — candidato FP32
```

Las regiones adicionales se calculan geométricamente sobre la misma malla. No se incorpora otro detector y el costo incremental medido fue aproximadamente 0,009 ms por rostro.

## Organización del repositorio

```text
blazeface/
├── scripts/
│   ├── fase_01_blazeface/       # Detección, benchmark y WIDER FACE
│   ├── fase_02_facemesh/        # Malla, regiones, auditoría y video/webcam
│   ├── fase_03_mobilefacenet/    # Verificación, entrenamiento y cuantización
│   ├── utilidades/               # Verificación del entorno
│   └── rutas.py                  # Rutas comunes del proyecto
├── datos/
│   ├── ejemplos/
│   ├── videos/                   # Local; excluido de Git
│   └── widerface/                # Local; excluido de Git
├── models/                       # Modelos TFLite/MediaPipe
├── resultados/                  # Salidas locales separadas por fase
├── docs/                        # Resultados consolidados
├── Dockerfile
├── compose.yaml
└── requirements.txt
```

Los comandos deben ejecutarse desde la raíz del repositorio mediante `python -m`. Esto mantiene estables los imports y las rutas.

## Instalación

### Windows PowerShell

```powershell
git clone https://github.com/Julian100j/blazeface.git
cd blazeface
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --requirement requirements.txt
python -m scripts.utilidades.verificar_instalacion
```

Si PowerShell bloquea la activación:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

## Datos y modelos

Los modelos esperados son:

```text
models/blaze_face_short_range.tflite
models/blaze_face_full_range.tflite
models/blaze_face_full_range_sparse.tflite
models/face_landmarker.task
models/mobilefacenet/w600k_mbf.onnx
models/mobilefacenet/ocho_regiones_entrenado_fp32.onnx
```

Consulte [datos/README.md](datos/README.md) para preparar WIDER FACE, LFW y los videos locales.

## Fase 1 — BlazeFace

### Prueba sobre una imagen

```powershell
python -m scripts.fase_01_blazeface.detectar_imagen
```

### Benchmark

```powershell
python -m scripts.fase_01_blazeface.benchmark_blazeface
```

### Piloto WIDER FACE

```powershell
python -m scripts.fase_01_blazeface.evaluar_blazeface_wider --modelo models\blaze_face_full_range_sparse.tflite --nombre full_range_sparse
```

### Evaluación operacional por tamaño

```powershell
python -m scripts.fase_01_blazeface.evaluar_blazeface_wider_operacional --modelo models\blaze_face_full_range_sparse.tflite --nombre solo_grandes --confianza 0.50 --limite 100 --semilla 42 --solo-grandes
python -m scripts.fase_01_blazeface.analizar_tamano_blazeface
```

### Video

```powershell
python -m scripts.fase_01_blazeface.evaluar_video_blazeface --video datos\videos\video-real.mp4 --modelo models\blaze_face_full_range_sparse.tflite --confianza 0.50 --nombre video_real
```

## Fase 2 — MediaPipe Face Mesh

Configuración seleccionada:

| Parámetro | Valor |
|---|---|
| BlazeFace | Full Range Sparse |
| Confianza BlazeFace | `0.50` |
| Face Mesh | `face_landmarker.task` |
| Confianza Face Mesh | `0.30` |
| Margen facial | `0.30` |
| Landmarks utilizados | 468 |
| Regiones finales | 8 |

### Imagen y ocho regiones

```powershell
python -m scripts.fase_02_facemesh.probar_facemesh_imagen --imagen datos\ejemplos\prueba.jpg --confianza-detector 0.50 --confianza-malla 0.30 --margen 0.30 --regiones extendidas --salida resultados\fase_02_facemesh\facemesh_prueba_extendida
```

### Optimización y evaluación WIDER FACE

```powershell
python -m scripts.fase_02_facemesh.evaluar_facemesh_wider --nombre final_grandes_c030_m030 --confianza-facemesh 0.30 --margen 0.30 --limite 0 --semilla 42 --particion evaluacion --fraccion-ajuste 0.30 --solo-grandes
python -m scripts.fase_02_facemesh.optimizar_facemesh_wider
```

### Evaluación de ocho regiones

```powershell
python -m scripts.fase_02_facemesh.evaluar_regiones_extendidas_facemesh --modelo models\face_landmarker.task --nombre final_extendido_evaluacion --confianza 0.30 --margen 0.30 --limite 0 --semilla 42 --particion evaluacion --fraccion-ajuste 0.30 --solo-grandes --guardar-ejemplos 100 --repeticiones-cajas 10
```

### Videos normal y a distancia

```powershell
python -m scripts.fase_02_facemesh.evaluar_video_blazeface_facemesh --video datos\videos\video-real.mp4 --confianza-blazeface 0.50 --confianza-facemesh 0.30 --margen 0.30 --regiones extendidas --nombre normal_extendido
python -m scripts.fase_02_facemesh.evaluar_video_blazeface_facemesh --video datos\videos\video-distancia.mp4 --confianza-blazeface 0.50 --confianza-facemesh 0.30 --margen 0.30 --regiones extendidas --nombre distancia_extendido
```

### Webcam en tiempo real

```powershell
python -m scripts.fase_02_facemesh.probar_pipeline_webcam --camara 0 --confianza-blazeface 0.50 --confianza-facemesh 0.30 --margen 0.30 --persistencia 5
```

Para grabar:

```powershell
python -m scripts.fase_02_facemesh.probar_pipeline_webcam --camara 0 --persistencia 5 --guardar-video resultados\fase_02_facemesh\webcam_pipeline.mp4
```

Controles: `Q` o `Esc` cierra; `S` guarda una captura. Si la cámara no abre, pruebe `--camara 1` o `--backend dshow`.

## Fase 3 — MobileFaceNet

La comparación de las tres entradas utiliza los mismos 944 pares de prueba de LFW que conservaron todas las regiones válidas.

| Entrada | Exactitud | F1 | Pipeline mediana |
|---|---:|---:|---:|
| Rostro completo | 99,36 % | 0,9936 | 32,90 ms |
| Cuatro regiones | 97,35 % | 0,9735 | 34,34 ms |
| Ocho regiones | 99,15 % | 0,9915 | 34,58 ms |

Se ajustó un umbral por variante sobre 2.095 pares de desarrollo separados de los de prueba. La cobertura de pares de prueba fue 944/1.000. El tamaño de entrada permanece en 112 × 112 y se ejecuta una inferencia por imagen. Las máscaras conservan parte de los píxeles del rostro y agregan un costo de preparación.

Consulte [el informe de comparación](docs/fase_03_mobilefacenet/COMPARACION_MOBILEFACENET_LFW.md), que incluye los comandos de reproducción. La documentación de esta fase está agrupada en [su índice](docs/fase_03_mobilefacenet/README.md). La preparación inicial de entradas anterior permanece disponible mediante

```powershell
python -m scripts.fase_03_mobilefacenet.preparar_entradas_mobilefacenet
```

### Entrenamiento y optimización exploratoria de ocho regiones

Se entrenó una corrección de la cabeza preentrenada con 4.399 imágenes utilizables. Se separaron identidades de entrenamiento, validación y prueba. La configuración de 112 × 112 en FP32 obtuvo 99,90 % en 1.006 pares exploratorios, frente a 99,70 % del rostro completo.

| Configuración CPU | Exactitud | Pipeline estimado |
|---|---:|---:|
| Rostro completo, OpenCV anterior | 99,70 % | 31,37 ms |
| Rostro completo, ONNX Runtime | 99,70 % | 21,81 ms |
| Ocho regiones entrenadas FP32, ONNX Runtime | 99,90 % | 22,52 ms |
| Ocho regiones entrenadas INT8, ONNX Runtime | 98,51 % | 37,98 ms |

La candidata conservada es FP32. El ahorro de 28,2 % frente al sistema anterior procede del cambio de motor. Con ONNX Runtime en ambos casos, el rostro completo continúa siendo un poco más rápido. La reducción de operaciones de la CNN conservando precisión sigue pendiente. La cuantización INT8 se rechazó por rendimiento en este equipo.

Se entrenaron también alumnos de menor resolución con cabezas compactas. El seleccionado de 96 píxeles alcanzó 96,72 % y no cumplió la tolerancia de precisión. La adaptación posterior a 112 píxeles reutilizó las identidades de prueba, por lo que requiere confirmación independiente. Las diferencias de exactitud observadas corresponden a pocos errores.

El checkpoint base y la candidata entrenada se incluyen en [models/mobilefacenet](models/mobilefacenet/README.md), junto con procedencia, hashes y configuración. Los datasets y los resultados con imágenes se distribuyen externamente.

Consulte [el informe de entrenamiento y reproducción](docs/fase_03_mobilefacenet/ENTRENAMIENTO_OCHO_REGIONES.md). La memoria de ejecución y la evaluación del caso de asistencia siguen pendientes.

## Docker

Construcción y prueba funcional:

```powershell
docker compose build
docker compose run --rm blazeface
```

El contenedor incluye código, modelos e imagen de ejemplo. WIDER FACE, videos y resultados se montan desde el equipo local y no se copian en la imagen.

## Resultados

Las salidas se crean en:

```text
resultados/fase_01_blazeface/
resultados/fase_02_facemesh/
resultados/fase_03_mobilefacenet/
```

Los resultados con imágenes se conservan localmente. Las tablas de la fase 3 están publicadas en [docs/fase_03_mobilefacenet/tablas](docs/fase_03_mobilefacenet/tablas/README.md). Consulte [docs/RESULTADOS_EXPERIMENTALES.md](docs/RESULTADOS_EXPERIMENTALES.md) para el resumen anterior.

## Recuperar el proyecto experimental completo

El paquete actualizado se llama `artefactos_experimentales_completo.zip`. Incluye las carpetas datos, models y resultados completas, con WIDER FACE, LFW, videos y las tres fases experimentales. El código y la documentación se obtienen al clonar GitHub.

Después de clonar, [descargue el ZIP completo desde Google Drive](https://drive.google.com/file/d/1borxQnsw_ODC-EfZLkdhI0XULL_AbZV0/view?usp=drive_link). Guarde el archivo en su equipo y ejecute el comando indicando su ruta local.

```powershell
powershell -ExecutionPolicy Bypass -File .\preparar_proyecto.ps1 -ArchivoArtefactos "C:\ruta\artefactos_experimentales_completo.zip" -Sha256 "9307C1647DE92D0B786247D1AADD4A6B06CF69010283BBA911F6B2B64FE72ABD"
```

El instalador restaura las carpetas locales, crea el entorno virtual, instala las dependencias base y de entrenamiento de MobileFaceNet y ejecuta la prueba funcional. También admite `-ArtefactosUrl` cuando se configure un enlace de descarga directa. El manifiesto de la versión está en distribucion/artefactos.json. Consulte [distribucion/README.md](distribucion/README.md).

## Reproducibilidad y privacidad

- Mantenga modelo, semilla, partición y umbrales al comparar ejecuciones.
- Los FPS dependen del CPU y de la carga del sistema.
- La disponibilidad geométrica de una región no equivale a precisión de reconocimiento.
- No publique WIDER FACE dentro del repositorio.
- Los videos con personas requieren consentimiento y permanecen excluidos de Git.
