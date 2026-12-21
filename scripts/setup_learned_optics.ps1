<#
.SYNOPSIS
  Reproduce the Tier-2 "Learned Optics" sidecar environment (scripts/learned_optics.py) from scratch.

.DESCRIPTION
  Creates a dedicated, gitignored uv venv (default <repo>/.venv-optics, Python 3.12) and installs:
    torch/torchvision (PyTorch CUDA 13.0 or CPU index with explicit local tags), onnxruntime-gpu (or CPU
    onnxruntime under -Cpu), insightface (buffalo_l), timm (DINOv2), lpips, mediapipe (HandLandmarker +
    PoseLandmarker), geffnet (DSINE encoder), opencv-python-headless, fastapi/uvicorn.
  Then runs `learned_optics.py --selftest`, which downloads every model weight (including
  pose_landmarker_lite.task) into the gitignored cache <repo>/.optics_models/ (INSIGHTFACE_HOME /
  TORCH_HOME / HF_HOME are forced there by the script) and verifies CUDAExecutionProvider + torch.cuda.

  WHY CUDA 13.0 torch (not cu12x): onnxruntime-gpu 1.32 on PyPI is built for CUDA 13 + cuDNN 9 and borrows
  cublas64_13 / cudart64_13 / cudnn from the torch wheel (onnxruntime.preload_dlls). With torch cu128 the
  CUDAExecutionProvider silently falls back to CPU. Driver >= 580 required (dev box: 617.14, RTX 4090).

  WHY the uninstall/reinstall step: insightface depends on CPU `onnxruntime` and mediapipe on
  `opencv-contrib-python`; both share import names with onnxruntime-gpu / opencv-python-headless and shadow them.

.EXAMPLE
  pwsh scripts/setup_learned_optics.ps1
  pwsh scripts/setup_learned_optics.ps1 -Force            # wipe and rebuild the venv
  pwsh scripts/setup_learned_optics.ps1 -Cpu              # CPU-only box (torch cpu + onnxruntime)
#>
param(
    [switch]$Force,
    [switch]$Cpu,
    [switch]$SkipSelftest,
    [string]$Python = "3.12",
    [string]$VenvPath = ""
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
if (-not $VenvPath) { $VenvPath = Join-Path $Repo ".venv-optics" }
$Req = Join-Path $PSScriptRoot "requirements-learned-optics.txt"
$TorchIndex = if ($Cpu) { "https://download.pytorch.org/whl/cpu" } else { "https://download.pytorch.org/whl/cu130" }
$TorchTag = if ($Cpu) { "+cpu" } else { "+cu130" }

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
function Invoke-UvUninstall([string[]]$Packages) {
    $prevEap = $ErrorActionPreference
    $hasNativePref = $null -ne (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue)
    if ($hasNativePref) { $prevNative = $PSNativeCommandUseErrorActionPreference }
    try {
        $ErrorActionPreference = "Continue"
        if ($hasNativePref) { $PSNativeCommandUseErrorActionPreference = $false }
        & $uv pip uninstall --python $py @Packages 2>$null | Out-Null
    } finally {
        $ErrorActionPreference = $prevEap
        if ($hasNativePref) { $PSNativeCommandUseErrorActionPreference = $prevNative }
    }
}

$uv = (Get-Command uv -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
if (-not $uv) { $uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe" }
if (-not (Test-Path $uv)) { throw "uv not found. Install: powershell -c `"irm https://astral.sh/uv/install.ps1 | iex`"" }

if ($Force -and (Test-Path $VenvPath)) { Step "Removing $VenvPath"; Remove-Item -Recurse -Force $VenvPath }

Step "Python $Python via uv"
& $uv python install $Python; Check "uv python install"
$py = Join-Path $VenvPath "Scripts\python.exe"
if (-not (Test-Path $py)) { & $uv venv --python $Python $VenvPath; Check "uv venv" }

Step "torch + torchvision ($TorchTag) from $TorchIndex"
& $uv pip install --python $py --reinstall-package torch --reinstall-package torchvision "torch==2.14.1$TorchTag" "torchvision==0.29.1$TorchTag" --index-url $TorchIndex; Check "torch install"

Step "Sidecar requirements ($Req)"
# torch==2.14.1 in the requirements is already satisfied by the +cu130/+cpu local build (PEP 440 local-version match)
& $uv pip install --python $py -r $Req; Check "requirements install"

Step "Removing shadowing wheels & installing target ONNX / headless OpenCV runtime"
$shadowPkgs = @("onnxruntime", "opencv-python", "opencv-contrib-python")
if ($Cpu) { $shadowPkgs += "onnxruntime-gpu" }
Invoke-UvUninstall $shadowPkgs

$verifyAbsencePy = @'
import importlib.metadata as md, sys
still = []
for name in sys.argv[1:]:
    try:
        md.distribution(name)
        still.append(name)
    except md.PackageNotFoundError:
        pass
if still:
    sys.stderr.write(
        "ERROR: shadowing wheel(s) still present after uninstall: "
        + ", ".join(still)
        + "\nStop any running `learned_optics.py --serve` or Python process locking DLLs in the venv and re-run setup_learned_optics.ps1 (or pass -Force).\n"
    )
    sys.exit(1)
'@
$verifyAbsencePy | & $py - @shadowPkgs
Check "shadowing wheel removal check"

if ($Cpu) {
    & $uv pip install --python $py --no-deps --reinstall "onnxruntime==1.32.0" "opencv-python-headless==5.1.0.95"; Check "cpu runtime reinstall"
} else {
    & $uv pip install --python $py --no-deps --reinstall "onnxruntime-gpu==1.32.0" "opencv-python-headless==5.1.0.95"; Check "gpu runtime reinstall"
}

Step "Verifying imports + GPU providers"
$requireCuda = if ($Cpu) { "0" } else { "1" }
$verifyImportsPy = @'
import sys, torch, onnxruntime as ort, cv2, insightface, timm, lpips, mediapipe, geffnet, fastapi
require_cuda = sys.argv[1] == "1"
if hasattr(ort, "preload_dlls") and torch.cuda.is_available():
    ort.preload_dlls(directory="")
provs = ort.get_available_providers()
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda)
print("onnxruntime", ort.__version__, provs)
print("insightface", insightface.__version__, "mediapipe", mediapipe.__version__, "timm", timm.__version__, "cv2", cv2.__version__)
if require_cuda:
    assert torch.cuda.is_available(), "CUDA requested but torch.cuda.is_available() is False"
    assert "CUDAExecutionProvider" in provs, f"CUDA requested but CUDAExecutionProvider missing from {provs}"
'@
$verifyImportsPy | & $py - $requireCuda
Check "import check"

if (-not $SkipSelftest) {
    Step "learned_optics.py --selftest (downloads weights into $Repo\.optics_models on first run)"
    $dev = if ($Cpu) { "cpu" } else { "cuda" }
    & $py (Join-Path $PSScriptRoot "learned_optics.py") --selftest --device $dev; Check "selftest"
}
Write-Host "`nLearned Optics env ready: $py" -ForegroundColor Green
Write-Host "  run : $py scripts/learned_optics.py character --roi-dir <roi> --ref-face <01_front.png>"
Write-Host "  warm: $py scripts/learned_optics.py --serve 127.0.0.1:8791   (then add --server http://127.0.0.1:8791 or set LEARNED_OPTICS_SERVER)"
