# Datos locales

Esta carpeta separa los insumos por finalidad:

```text
datos/
├── ejemplos/        # Imagen pequeña para pruebas funcionales
├── videos/          # Videos propios; no se publican en Git
└── widerface/       # Dataset WIDER FACE; no se publica en Git
```

## WIDER FACE

Descargue localmente las imágenes de validación y las anotaciones oficiales. La disposición esperada es:

```text
datos/widerface/
├── WIDER_val/images/
└── wider_face_split/wider_face_val_bbx_gt.txt
```

El dataset se excluye del repositorio por tamaño y licencia. Los scripts muestran un error claro si no encuentran estas rutas.

## Videos

Coloque aquí los videos de prueba, por ejemplo:

```text
datos/videos/video-real.mp4
datos/videos/video-distancia.mp4
```

Los videos con personas requieren consentimiento y están excluidos de Git.

## LFW para MobileFaceNet

Los scripts de entrenamiento esperan esta disposición local.

```text
datos/lfw/
├── lfw/
│   └── Nombre_Persona/Nombre_Persona_0001.jpg
├── pairsDevTrain.txt
└── pairsDevTest.txt
```

Las descargas y sus hashes proceden del [cargador LFW de scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py). Se utilizó el archivo original lfw.tgz.

Desde la raíz del proyecto, para una instalación que aún no tenga LFW, ejecute

```powershell
New-Item -ItemType Directory -Force datos\lfw
Invoke-WebRequest https://ndownloader.figshare.com/files/5976018 -OutFile datos\lfw\lfw.tgz
Get-FileHash datos\lfw\lfw.tgz -Algorithm SHA256
```

Compruebe que el hash sea 055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0 antes de extraer. Después continúe con

```powershell
tar.exe -xzf datos\lfw\lfw.tgz -C datos\lfw
Invoke-WebRequest https://ndownloader.figshare.com/files/5976012 -OutFile datos\lfw\pairsDevTrain.txt
Invoke-WebRequest https://ndownloader.figshare.com/files/5976009 -OutFile datos\lfw\pairsDevTest.txt
```

Las imágenes se mantienen fuera de Git. Las instrucciones de entrenamiento y las métricas están en [la documentación de la fase 3](../docs/fase_03_mobilefacenet/README.md).
