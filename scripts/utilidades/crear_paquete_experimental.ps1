param(
    [string]$Salida = "distribucion\artefactos_experimentales.zip"
)

$ErrorActionPreference = "Stop"
$raiz = [System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot "..\..")
)
$salidaAbsoluta = if ([System.IO.Path]::IsPathRooted($Salida)) {
    [System.IO.Path]::GetFullPath($Salida)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $raiz $Salida))
}

$rutas = @(
    "datos\widerface",
    "datos\videos",
    "resultados\fase_01_blazeface",
    "resultados\fase_02_facemesh"
)

foreach ($ruta in $rutas) {
    $absoluta = Join-Path $raiz $ruta
    if (-not (Test-Path -LiteralPath $absoluta)) {
        throw "No se encontro la ruta requerida: $absoluta"
    }
}

$carpetaSalida = Split-Path -Parent $salidaAbsoluta
New-Item -ItemType Directory -Force -Path $carpetaSalida | Out-Null
if (Test-Path -LiteralPath $salidaAbsoluta) {
    Remove-Item -LiteralPath $salidaAbsoluta -Force
}

Write-Host "Creando paquete experimental..."
Push-Location $raiz
try {
    & tar.exe -a -c -f $salidaAbsoluta @rutas
    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe termino con codigo $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$hash = (Get-FileHash -LiteralPath $salidaAbsoluta -Algorithm SHA256).Hash
$archivoHash = "$salidaAbsoluta.sha256"
Set-Content -LiteralPath $archivoHash -Value "$hash  artefactos_experimentales.zip" -Encoding utf8

$archivo = Get-Item -LiteralPath $salidaAbsoluta
Write-Host "Paquete: $salidaAbsoluta"
Write-Host ("Tamano: {0:N2} MB" -f ($archivo.Length / 1MB))
Write-Host "SHA-256: $hash"
Write-Host "Hash guardado en: $archivoHash"
