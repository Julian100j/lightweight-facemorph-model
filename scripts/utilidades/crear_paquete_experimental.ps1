param(
    [string]$Salida = "distribucion\artefactos_experimentales_completo.zip",
    [string]$TemporalExistente = ""
)

$ErrorActionPreference = "Stop"
$raiz = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$salidaAbsoluta = if ([System.IO.Path]::IsPathRooted($Salida)) {
    [System.IO.Path]::GetFullPath($Salida)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $raiz $Salida))
}
if (Test-Path -LiteralPath $salidaAbsoluta) {
    throw "Ya existe el paquete. Use -Salida con un nombre nuevo: $salidaAbsoluta"
}

$rutas = @("datos", "models", "resultados")
$inventario = @()
$esperados = @{}
foreach ($ruta in $rutas) {
    $absoluta = Join-Path $raiz $ruta
    if (-not (Test-Path -LiteralPath $absoluta -PathType Container)) {
        throw "No se encontro la carpeta requerida: $absoluta"
    }
    $archivos = @(Get-ChildItem -LiteralPath $absoluta -File -Recurse -Force)
    $inventario += [pscustomobject][ordered]@{
        ruta = $ruta
        archivos = $archivos.Count
        bytes = [long](($archivos | Measure-Object Length -Sum).Sum)
    }
    foreach ($archivo in $archivos) {
        $relativa = $archivo.FullName.Substring($raiz.Length + 1).Replace('\', '/')
        $esperados[$relativa] = $archivo.Length
    }
}

$carpetaSalida = Split-Path -Parent $salidaAbsoluta
New-Item -ItemType Directory -Force -Path $carpetaSalida | Out-Null
$temporal = if ($TemporalExistente) {
    [System.IO.Path]::GetFullPath($TemporalExistente)
} else {
    Join-Path $carpetaSalida ("generando_" + [guid]::NewGuid().ToString("N") + ".zip")
}
if ($TemporalExistente) {
    if (-not $temporal.StartsWith($carpetaSalida + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "El archivo temporal debe estar en la carpeta de salida."
    }
    if (-not (Test-Path -LiteralPath $temporal -PathType Leaf)) {
        throw "No existe el archivo temporal: $temporal"
    }
} else {
    Write-Host "Creando paquete completo con datos, modelos y las tres fases..."
    Push-Location $raiz
    try {
        & tar.exe -a -c -f $temporal @rutas
        if ($LASTEXITCODE -ne 0) {
            throw "La compresion termino con codigo $LASTEXITCODE. Archivo parcial: $temporal"
        }
    } finally {
        Pop-Location
    }
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead($temporal)
try {
    $entradas = @($zip.Entries)
    $cantidad = $entradas.Count
    $archivosZip = @($entradas | Where-Object {$_.Name -ne ""}).Count
    $cantidadEsperada = ($inventario | Measure-Object archivos -Sum).Sum
    if ($archivosZip -ne $cantidadEsperada) {
        throw "Cantidad inesperada de archivos. ZIP: $archivosZip; origen: $cantidadEsperada"
    }
    $vistos = @{}
    foreach ($entrada in $entradas) {
        if ($entrada.Name -eq "") { continue }
        if ($vistos.ContainsKey($entrada.FullName)) { throw "Entrada duplicada en el ZIP." }
        $vistos[$entrada.FullName] = $true
        if (-not $esperados.ContainsKey($entrada.FullName) -or $esperados[$entrada.FullName] -ne $entrada.Length) {
            throw "El archivo del ZIP difiere del inventario: $($entrada.FullName)"
        }
    }
} finally {
    $zip.Dispose()
}

Move-Item -LiteralPath $temporal -Destination $salidaAbsoluta
$hash = (Get-FileHash -LiteralPath $salidaAbsoluta -Algorithm SHA256).Hash
$nombreArchivo = [System.IO.Path]::GetFileName($salidaAbsoluta)
Set-Content -LiteralPath "$salidaAbsoluta.sha256" -Value "$hash  $nombreArchivo" -Encoding utf8
$archivo = Get-Item -LiteralPath $salidaAbsoluta
$commit = (& git -C $raiz rev-parse HEAD)
$manifiesto = [ordered]@{
    archivo = $nombreArchivo
    version = 2
    creado_utc = (Get-Date).ToUniversalTime().ToString("o")
    git_commit_referencia = $commit
    tamano_bytes = $archivo.Length
    sha256 = $hash
    entradas_zip = $cantidad
    archivos_zip = $archivosZip
    url_descarga = "PENDIENTE_NUEVA_VERSION_GOOGLE_DRIVE"
    contenido = $rutas
    inventario = $inventario
}
$manifiesto | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $carpetaSalida "artefactos.json") -Encoding utf8
Write-Host "Paquete: $salidaAbsoluta"
Write-Host ("Tamano: {0:N2} MB" -f ($archivo.Length / 1MB))
Write-Host "Archivos: $archivosZip"
Write-Host "SHA-256: $hash"
