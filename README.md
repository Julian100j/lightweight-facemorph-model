# Pipeline ligero de reconocimiento facial por regiones morfológicas

Proyecto de grado orientado a reducir la carga computacional del reconocimiento facial en equipos con recursos limitados. La implementación actual detecta el rostro con BlazeFace, obtiene 468 landmarks con MediaPipe Face Landmarker/Face Mesh y extrae ocho regiones morfológicas sin ejecutar una red adicional.

> Estado: las fases de BlazeFace y Face Mesh están implementadas y evaluadas. MobileFaceNet corresponde a la siguiente fase experimental.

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
MobileFaceNet — siguiente fase
```

Las regiones adicionales se calculan geométricamente sobre la misma malla. No se incorpora otro detector y el costo incremental medido fue aproximadamente 0,009 ms por rostro.

## Organización del repositorio

```text
blazeface/
├── scripts/
│   ├── fase_01_blazeface/       # Detección, benchmark y WIDER FACE
│   ├── fase_02_facemesh/        # Malla, regiones, auditoría y video/webcam
│   ├── fase_03_mobilefacenet/    # Preparación de la siguiente fase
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
```

WIDER FACE y los videos no se publican. Consulte [datos/README.md](datos/README.md) para preparar las rutas locales.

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

La fase todavía no está ejecutada. La preparación inicial se encuentra en:

```powershell
python -m scripts.fase_03_mobilefacenet.preparar_entradas_mobilefacenet
```

La experimentación deberá comparar rostro completo, cuatro regiones y ocho regiones, midiendo precisión de identificación, latencia, memoria y tamaño del modelo.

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

Los resultados crudos no se versionan. Consulte [docs/RESULTADOS_EXPERIMENTALES.md](docs/RESULTADOS_EXPERIMENTALES.md) para las métricas consolidadas.

## Recuperar el proyecto experimental completo

El repositorio se mantiene ligero. El dataset, los videos autorizados y todos los resultados se distribuyen en `artefactos_experimentales.zip` mediante almacenamiento externo.

Después de clonar, descargue el ZIP y ejecute:

```powershell
powershell -ExecutionPolicy Bypass -File .\preparar_proyecto.ps1 -ArchivoArtefactos "C:\ruta\artefactos_experimentales.zip" -Sha256 "2EC73A8D306C833AEA606A6EC8EE76B54D1EF57E169304329647AAEDAE262928"
```

El instalador restaura las carpetas locales, crea el entorno virtual, instala dependencias y ejecuta la prueba funcional. También admite `-ArtefactosUrl` cuando se configure un enlace de descarga directa. Consulte [distribucion/README.md](distribucion/README.md).

## Reproducibilidad y privacidad

- Mantenga modelo, semilla, partición y umbrales al comparar ejecuciones.
- Los FPS dependen del CPU y de la carga del sistema.
- La disponibilidad geométrica de una región no equivale a precisión de reconocimiento.
- No publique WIDER FACE dentro del repositorio.
- Los videos con personas requieren consentimiento y permanecen excluidos de Git.
