# Paquete experimental externo

El archivo `artefactos_experimentales.zip` contiene los elementos pesados que no se publican en Git:

- `datos/widerface/`
- `datos/videos/`
- `resultados/fase_01_blazeface/`
- `resultados/fase_02_facemesh/`

## Para quien clona el repositorio

Descargue el ZIP compartido por el autor y ejecute:

```powershell
powershell -ExecutionPolicy Bypass -File .\preparar_proyecto.ps1 -ArchivoArtefactos "C:\ruta\artefactos_experimentales.zip"
```

También se puede usar un enlace de descarga directa:

```powershell
powershell -ExecutionPolicy Bypass -File .\preparar_proyecto.ps1 -ArtefactosUrl "ENLACE_DIRECTO" -Sha256 "2EC73A8D306C833AEA606A6EC8EE76B54D1EF57E169304329647AAEDAE262928"
```

El instalador extrae el paquete, crea `.venv`, instala las dependencias y ejecuta una verificación funcional.

## Para regenerar el paquete

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\utilidades\crear_paquete_experimental.ps1
```
