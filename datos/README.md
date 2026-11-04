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
