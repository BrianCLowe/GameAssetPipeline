param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$ScriptPath,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = "Stop"

$blenderExe = $env:BLENDER_EXE
if (-not $blenderExe -or -not (Test-Path $blenderExe)) {
    $candidates = @(
        "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
        (Get-Command blender -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)
    )
    $blenderExe = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}

if (-not $blenderExe) {
    throw "Blender executable not found. Set BLENDER_EXE or install Blender 5.3."
}

$resolvedScript = (Resolve-Path $ScriptPath).Path
$outputDir = Join-Path $PSScriptRoot "Output"
try {
    New-Item -ItemType Directory -Force -Path $outputDir -ErrorAction Stop | Out-Null
}
catch {
    $outputDir = Join-Path ([System.IO.Path]::GetTempPath()) "GameAssetPipeline_BlenderOutput"
    New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
}
$env:OPTIX_CACHE_PATH = $outputDir

$argsList = @("--background", "--factory-startup", "--python", $resolvedScript)
if ($ScriptArgs -and $ScriptArgs.Count -gt 0) {
    $argsList += "--"
    $argsList += $ScriptArgs
}

Push-Location $outputDir
try {
    & $blenderExe @argsList
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
if ($exitCode -ne 0) {
    exit $exitCode
}
