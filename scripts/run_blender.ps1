$ErrorActionPreference = "Stop"

$allArgs = @($args)
if ($allArgs.Count -ge 2 -and $allArgs[0] -ieq "-ScriptPath") {
    $ScriptPath = [string]$allArgs[1]
    $remainingArgs = if ($allArgs.Count -gt 2) { @($allArgs[2..($allArgs.Count - 1)]) } else { @() }
}
elseif ($allArgs.Count -ge 1) {
    $ScriptPath = [string]$allArgs[0]
    $remainingArgs = if ($allArgs.Count -gt 1) { @($allArgs[1..($allArgs.Count - 1)]) } else { @() }
}
else {
    throw "Missing required ScriptPath argument. Usage: run_blender.ps1 <script.py> [script args...]"
}

if ($remainingArgs.Count -gt 0 -and $remainingArgs[0] -eq "--") {
    $remainingArgs = if ($remainingArgs.Count -gt 1) { @($remainingArgs[1..($remainingArgs.Count - 1)]) } else { @() }
}

$blenderExe = $env:BLENDER_EXE
if (-not $blenderExe -or -not (Test-Path -LiteralPath $blenderExe -PathType Leaf)) {
    $discovered5 = @()
    $bfRoot = "C:\Program Files\Blender Foundation"
    if (Test-Path -LiteralPath $bfRoot -PathType Container) {
        $discovered5 = @(
            Get-ChildItem -LiteralPath $bfRoot -Directory -Filter "Blender 5.*" -ErrorAction SilentlyContinue |
            Sort-Object -Descending -Property {
                if ($_.Name -match 'Blender\s+(\d+(?:\.\d+)*)') {
                    try { [version]$Matches[1] } catch { [version]"0.0" }
                }
                else {
                    [version]"0.0"
                }
            }, Name |
            ForEach-Object { Join-Path $_.FullName "blender.exe" }
        )
    }
    $cmdBlender = Get-Command blender -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
    $candidates = @($discovered5) + @($cmdBlender)
    $blenderExe = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
}

if (-not $blenderExe) {
    throw "Blender executable not found. Set BLENDER_EXE or install Blender 5.x."
}

if (-not (Test-Path -LiteralPath $ScriptPath -PathType Leaf)) {
    throw "Script file not found: $ScriptPath"
}
$resolvedScript = (Resolve-Path -LiteralPath $ScriptPath).Path

$prevOptixCache = $env:OPTIX_CACHE_PATH
$setOptixCache = $false
if (-not $env:OPTIX_CACHE_PATH) {
    $outputDir = Join-Path $PSScriptRoot "Output"
    try {
        New-Item -ItemType Directory -Force -Path $outputDir -ErrorAction Stop | Out-Null
    }
    catch {
        $outputDir = Join-Path ([System.IO.Path]::GetTempPath()) "GameAssetPipeline_BlenderOutput"
        New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
    }
    $env:OPTIX_CACHE_PATH = $outputDir
    $setOptixCache = $true
}

$argsList = @("--background", "--factory-startup", "--python-exit-code", "1", "--python", $resolvedScript)
if ($remainingArgs.Count -gt 0) {
    $argsList += "--"
    $argsList += $remainingArgs
}

$prevEap = $ErrorActionPreference
$hasNativePref = Test-Path Variable:\PSNativeCommandUseErrorActionPreference
$prevNativePref = if ($hasNativePref) { $PSNativeCommandUseErrorActionPreference } else { $null }
$exitCode = 1
try {
    $ErrorActionPreference = "Continue"
    if ($hasNativePref) {
        $PSNativeCommandUseErrorActionPreference = $false
    }
    & $blenderExe @argsList
    $exitCode = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
}
finally {
    $ErrorActionPreference = $prevEap
    if ($hasNativePref) {
        $PSNativeCommandUseErrorActionPreference = $prevNativePref
    }
    if ($setOptixCache) {
        if ($null -eq $prevOptixCache) {
            Remove-Item Env:OPTIX_CACHE_PATH -ErrorAction SilentlyContinue
        }
        else {
            $env:OPTIX_CACHE_PATH = $prevOptixCache
        }
    }
}
exit $exitCode
