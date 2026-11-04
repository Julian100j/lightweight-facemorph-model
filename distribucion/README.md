# Paquete experimental externo

La versión completa actual se llama `artefactos_experimentales_completo.zip` y se extrae en la raíz del repositorio clonado. Contiene todos los archivos locales de estas carpetas:

- datos, incluyendo WIDER FACE, LFW, ejemplos y videos.
- models, incluyendo BlazeFace, Face Landmarker, MobileFaceNet base y la candidata entrenada.
- resultados, incluyendo las tres fases, tablas, auditorías, imágenes, modelos de ensayos y entradas preparadas.

El código y la documentación corresponden al repositorio de GitHub. La versión anterior artefactos_experimentales.zip conserva los experimentos de BlazeFace y Face Mesh.

## Para quien clona el repositorio

[Descargue el ZIP completo desde Google Drive](https://drive.google.com/file/d/1borxQnsw_ODC-EfZLkdhI0XULL_AbZV0/view?usp=drive_link). Guarde el archivo en su equipo y ejecute el comando indicando su ruta local.

```powershell
powershell -ExecutionPolicy Bypass -File .\preparar_proyecto.ps1 -ArchivoArtefactos "C:\ruta\artefactos_experimentales_completo.zip" -Sha256 "9307C1647DE92D0B786247D1AADD4A6B06CF69010283BBA911F6B2B64FE72ABD"
```

El enlace publicado abre la página de Google Drive. Para instalar con ese archivo, utilice -ArchivoArtefactos como en el ejemplo anterior. La opción -ArtefactosUrl admite enlaces que devuelvan directamente el ZIP.

```powershell
powershell -ExecutionPolicy Bypass -File .\preparar_proyecto.ps1 -ArtefactosUrl "ENLACE_DIRECTO" -Sha256 "9307C1647DE92D0B786247D1AADD4A6B06CF69010283BBA911F6B2B64FE72ABD"
```

El instalador extrae el paquete, crea .venv, instala las dependencias base y de entrenamiento de MobileFaceNet y ejecuta una verificación funcional. Use -OmitirEntorno para extraer únicamente los artefactos.

## Para regenerar el paquete

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\utilidades\crear_paquete_experimental.ps1
```

Si ya existe el archivo de salida, use -Salida distribucion\otro_nombre.zip. El generador exige un nombre nuevo, crea un archivo temporal y escribe el manifiesto y el hash del paquete terminado.
