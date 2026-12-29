# SafeSight: train the PPE models on an NVIDIA GPU (Windows).
#
# Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File "D:\Git hub project\SafeSight\ml\train_gpu.ps1"
#
# It sets up its own Python environment (.venv-train), downloads YOLOX, the COCO weights and
# the PPE dataset, trains YOLOX-nano and YOLOX-S, scores both on the test images through the
# edge's own ONNX code, and copies them to models\. Safe to run again: finished steps are skipped.
# Out of GPU memory? Run again with a smaller batch, e.g.  -BatchS 8  or  -BatchNano 16

param(
    [int]$EpochsNano = 80,
    [int]$EpochsS = 60,
    [int]$BatchNano = 32,
    [int]$BatchS = 16,
    [int]$Workers = 4,
    [switch]$NanoOnly,
    [switch]$SOnly,
    [switch]$Retrain
)

$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"          # makes Invoke-WebRequest much faster
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force runs, models, data, third_party | Out-Null
Start-Transcript -Path (Join-Path $Root "runs\train_gpu.log") -Append | Out-Null

function Step($msg) { Write-Host "`n=== $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "`nFAILED: $msg" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
function Run([string]$Exe, [string[]]$ArgList, [string]$What) {
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) { Fail "$What (exit code $LASTEXITCODE)" }
}

# ------------------------------------------------------------------ GPU
Step "GPU"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "nvidia-smi not found: install the NVIDIA driver" }
$smi = (& nvidia-smi) -join "`n"
Write-Host ($smi.Split("`n")[0..11] -join "`n")
# older drivers print "CUDA Version: 12.4", newer ones "CUDA UMD Version: 13.5"
$m = [regex]::Match($smi, "CUDA (?:UMD )?Version:\s*([0-9]+)\.([0-9]+)")
if ($m.Success) {
    $driverCuda = [int]$m.Groups[1].Value * 10 + [int]$m.Groups[2].Value
    Write-Host "driver supports CUDA up to $($m.Groups[1].Value).$($m.Groups[2].Value)"
} else {
    $driverCuda = 999                              # unknown: try every PyTorch build, newest first
    Write-Host "could not read the driver's CUDA version; will try PyTorch builds newest first"
}

# smaller GPUs: smaller batches unless the batch was given on the command line
$vram = 0
$q = (& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits) | Select-Object -First 1
if ($q -match "^\s*([0-9]+)") { $vram = [int]$Matches[1] }
Write-Host "GPU memory: $vram MiB"
if ($vram -gt 0 -and $vram -lt 8000) {
    if (-not $PSBoundParameters.ContainsKey("BatchS")) { $BatchS = 8 }
    if (-not $PSBoundParameters.ContainsKey("BatchNano")) { $BatchNano = 32 }
    Write-Host "under 8 GB: batch $BatchNano for nano, $BatchS for S"
}

# ------------------------------------------------------------------ Python + PyTorch (CUDA)
Step "Python environment (.venv-train)"
$sysPy = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $sysPy) { Fail "python not found on PATH (install Python 3.10-3.13 from python.org)" }
& $sysPy --version
$py = Join-Path $Root ".venv-train\Scripts\python.exe"
if (-not (Test-Path $py)) { Run $sysPy @("-m", "venv", ".venv-train") "create venv" }
Run $py @("-m", "pip", "install", "--quiet", "--upgrade", "pip") "upgrade pip"

& $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
    $builds = @(@("cu130", 130), @("cu129", 129), @("cu128", 128), @("cu126", 126), @("cu124", 124), @("cu121", 121), @("cu118", 118))
    $done = $false
    foreach ($b in $builds) {
        if ($b[1] -gt $driverCuda) { continue }
        Write-Host "trying PyTorch build $($b[0]) ..."
        & $py -m pip install --quiet --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/$($b[0])"
        if ($LASTEXITCODE -ne 0) { continue }
        & $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
        if ($LASTEXITCODE -eq 0) { $done = $true; break }
    }
    if (-not $done) { Fail "no CUDA build of PyTorch works with this driver; update the NVIDIA driver" }
}
& $py -c "import torch; print('PyTorch', torch.__version__, 'on', torch.cuda.get_device_name(0))"
Run $py @("-m", "pip", "install", "--quiet", "loguru", "tabulate", "pycocotools", "psutil", "onnx", "onnxruntime",
          "opencv-python", "huggingface_hub", "pyyaml", "numpy", "scipy", "thop") "install packages"

# ------------------------------------------------------------------ YOLOX source and COCO weights
Step "YOLOX"
$yolox = Join-Path $Root "third_party\YOLOX"
if (-not (Test-Path (Join-Path $yolox "yolox"))) {
    if (Get-Command git -ErrorAction SilentlyContinue) {
        Run git @("clone", "--depth", "1", "https://github.com/Megvii-BaseDetection/YOLOX.git", $yolox) "clone YOLOX"
    } else {
        $zip = Join-Path $Root "third_party\yolox.zip"
        Invoke-WebRequest "https://github.com/Megvii-BaseDetection/YOLOX/archive/refs/heads/main.zip" -OutFile $zip -UseBasicParsing
        Expand-Archive $zip (Join-Path $Root "third_party") -Force
        Rename-Item (Join-Path $Root "third_party\YOLOX-main") $yolox
        Remove-Item $zip
    }
}
$wdir = Join-Path $Root "third_party\weights"
New-Item -ItemType Directory -Force $wdir | Out-Null
foreach ($w in @("yolox_nano", "yolox_s")) {
    $f = Join-Path $wdir "$w.pth"
    if (-not (Test-Path $f)) {
        Write-Host "downloading $w.pth"
        Invoke-WebRequest "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/$w.pth" -OutFile $f -UseBasicParsing
    }
}

# ------------------------------------------------------------------ dataset
Step "PPE dataset (VincentGOURBIN/ppe-detection, CC BY 4.0)"
if (-not (Test-Path "data\ppe_raw\data.yaml")) {
    Run $py @("-c", "from huggingface_hub import snapshot_download as s; s('VincentGOURBIN/ppe-detection', repo_type='dataset', local_dir='data/ppe_raw', max_workers=8)") "download dataset"
}
if (-not (Test-Path "data\ppe_coco\annotations\train.json")) {
    Run $py @("ml\prepare_dataset.py", "--src", "data\ppe_raw", "--out", "data\ppe_coco") "prepare dataset"
}

# ------------------------------------------------------------------ train, score, ship
function Train([string]$Tag, [string]$Arch, [int]$Epochs, [int]$Batch) {
    $out = "runs\ppe_$Tag"
    if ((Test-Path "$out\model.onnx") -and -not $Retrain) {
        Write-Host "$Tag already trained ($out\model.onnx); use -Retrain to train again"
    } else {
        Step "Train $Arch ($Epochs epochs, batch $Batch)"
        $w = Join-Path $wdir (($Arch -replace "-", "_") + ".pth")
        & $py ml\train_yolox.py --data data\ppe_coco --model $Arch --weights $w --epochs $Epochs `
            --batch $Batch --workers $Workers --yolox-dir $yolox --out $out
        if ($LASTEXITCODE -ne 0) {
            Fail "training $Arch. If the log says 'out of memory', run again with a smaller batch (-BatchS 8 / -BatchNano 16). If it fails in a DataLoader worker, add -Workers 0"
        }
    }
    Step "Score $Tag on the test images (through the edge's ONNX code)"
    Run $py @("ml\eval_onnx.py", "--model", "$out\model.onnx", "--data", "data\ppe_coco", "--split", "test",
              "--out", "$out\test_eval.json") "score $Tag"
    Copy-Item "$out\model.onnx" "models\safesight_ppe_$Tag.onnx" -Force
    Write-Host "-> models\safesight_ppe_$Tag.onnx" -ForegroundColor Green
}

$t0 = Get-Date
if (-not $SOnly) { Train "nano" "yolox-nano" $EpochsNano $BatchNano }
if (-not $NanoOnly) { Train "s" "yolox-s" $EpochsS $BatchS }

$mins = [math]::Round(((Get-Date) - $t0).TotalMinutes)
Step "Done in $mins minutes"
foreach ($t in @("nano", "s")) {
    $f = "runs\ppe_$t\test_eval.json"
    if (Test-Path $f) { Write-Host "`n$t :"; Get-Content $f | Write-Host }
}
Write-Host "`nLog: runs\train_gpu.log. Tell Claude it has finished." -ForegroundColor Green
Stop-Transcript | Out-Null
