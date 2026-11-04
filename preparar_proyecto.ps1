param(
    [string]$ArtefactosUrl = "",
    [string]$ArchivoArtefactos = "",
    [string]$Sha256 = "",
    [switch]$OmitirEntorno
)

$ErrorActionPreference = "Stop"
$raiz = [System.IO.Path]::GetFullPath($PSScriptRoot)
$distribucion = Join-Path $raiz "distribucion"
$nombrePaquete = "artefactos_experimentales_completo.zip"
New-Item -ItemType Directory -Force -Path $distribucion | Out-Null

if ($ArchivoArtefactos) {
    $zip = [System.IO.Path]::GetFullPath($ArchivoArtefactos)
} elseif ($ArtefactosUrl) {
    $zip = Join-Path $distribucion $nombrePaquete
    Write-Host "Descargando artefactos experimentales..."
    Invoke-WebRequest -Uri $ArtefactosUrl -OutFile $zip
} else {
    $zip = Join-Path $distribucion $nombrePaquete
    if (-not (Test-Path -LiteralPath $zip)) {
        $zip = Join-Path $distribucion "artefactos_experimentales.zip"
    }
}

if (-not (Test-Path -LiteralPath $zip -PathType Leaf)) {
    throw @"
No se encontro el paquete experimental.
Use una de estas opciones:
  .\preparar_proyecto.ps1 -ArchivoArtefactos C:\ruta\artefactos_experimentales_completo.zip
  .\preparar_proyecto.ps1 -ArtefactosUrl "ENLACE_DE_DESCARGA_DIRECTA"
"@
}

if ($Sha256) {
    $hashReal = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    if ($hashReal -ne $Sha256.ToUpperInvariant()) {
        throw "El hash SHA-256 no coincide. Esperado: $Sha256; obtenido: $hashReal"
    }
    Write-Host "Integridad SHA-256 verificada."
}

Write-Host "Extrayendo datos, videos y resultados..."
Expand-Archive -LiteralPath $zip -DestinationPath $raiz -Force

if (-not $OmitirEntorno) {
    $pythonVenv = Join-Path $raiz ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $pythonVenv)) {
        Write-Host "Creando entorno virtual..."
        & py -3.14 -m venv (Join-Path $raiz ".venv")
        if ($LASTEXITCODE -ne 0) {
            throw "No fue posible crear el entorno con Python 3.14."
        }
    }
    Write-Host "Instalando dependencias..."
    & $pythonVenv -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        throw "Fallo la actualizacion de pip."
    }
    & $pythonVenv -m pip install --requirement (Join-Path $raiz "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Fallo la instalacion de dependencias."
    }
    $requisitosEntrenamiento = Join-Path $raiz "requirements-entrenamiento.txt"
    if (Test-Path -LiteralPath $requisitosEntrenamiento) {
        & $pythonVenv -m pip install --requirement $requisitosEntrenamiento
        if ($LASTEXITCODE -ne 0) {
            throw "Fallo la instalacion de las herramientas de MobileFaceNet."
        }
    }
    Write-Host "Ejecutando verificacion funcional..."
    Push-Location $raiz
    try {
        & $pythonVenv -m scripts.utilidades.verificar_instalacion
        if ($LASTEXITCODE -ne 0) {
            throw "La verificacion funcional fallo."
        }
    } finally {
        Pop-Location
    }
}

Write-Host "Proyecto preparado correctamente."
Write-Host "Raiz: $raiz"
