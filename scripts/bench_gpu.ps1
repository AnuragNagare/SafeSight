# SafeSight: speed test on an NVIDIA GPU (Windows). CPU vs CUDA vs TensorRT.
#
#   powershell -ExecutionPolicy Bypass -File "D:\Git hub project\SafeSight\scripts\bench_gpu.ps1"
#
# 1. Re-exports your trained PPE models so they take any batch size (needs .venv-train from
#    ml\train_gpu.ps1). The new files are checked against the old ones before they replace them.
# 2. Sets up its own Python environment (.venv-bench) with onnxruntime-gpu, CUDA, cuDNN and
#    TensorRT from pip (about 3 GB to download the first time).
# 3. Downloads the person and pose models and the construction clips if missing.
# 4. Times each model, then the full pipeline on real footage, and saves runs\bench_gpu.json.
# Safe to run again. Close games and other GPU programs first for clean numbers.

param([switch]$NoTensorRT, [switch]$SkipExport)

$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force runs, models, data | Out-Null
Start-Transcript -Path (Join-Path $Root "runs\bench_gpu.log") | Out-Null

function Step($msg) { Write-Host "`n=== $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "`nFAILED: $msg" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }

Step "GPU"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "nvidia-smi not found: install the NVIDIA driver" }
& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# ------------------------------------------------------------------ 1. PPE models: any batch size
$trainPy = Join-Path $Root ".venv-train\Scripts\python.exe"
if (-not $SkipExport -and (Test-Path $trainPy)) {
    foreach ($t in @(@("nano", "yolox-nano"), @("s", "yolox-s"))) {
        $ck = "runs\ppe_$($t[0])\best.pth"
        if (-not (Test-Path $ck)) { Write-Host "no $ck, skipping"; continue }
        Step "Re-export PPE $($t[0]) with any batch size"
        & $trainPy ml\train_yolox.py --data data\ppe_coco --model $t[1] --export-only $ck `
            --out "runs\ppe_$($t[0])\dyn" --yolox-dir third_party\YOLOX
        if ($LASTEXITCODE -ne 0) { Write-Host "export failed; keeping the old model" -ForegroundColor Yellow }
    }
} elseif (-not $SkipExport) {
    Write-Host "no .venv-train: skipping the re-export (run ml\train_gpu.ps1 first to get it)"
}

# ------------------------------------------------------------------ 2. Python environment
Step "Python environment (.venv-bench)"
$sysPy = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $sysPy) { Fail "python not found on PATH" }
$py = Join-Path $Root ".venv-bench\Scripts\python.exe"
if (-not (Test-Path $py)) { & $sysPy -m venv .venv-bench; if ($LASTEXITCODE -ne 0) { Fail "create venv" } }
& $py -m pip install --quiet --upgrade pip
& $py -m pip install --quiet "onnxruntime-gpu[cuda,cudnn]>=1.21" numpy opencv-python scipy PyYAML httpx
if ($LASTEXITCODE -ne 0) {
    Write-Host "retrying with the CUDA libraries named one by one"
    & $py -m pip install --quiet "onnxruntime-gpu>=1.20" nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cublas-cu12 `
        nvidia-cufft-cu12 nvidia-curand-cu12 numpy opencv-python scipy PyYAML httpx
    if ($LASTEXITCODE -ne 0) { Fail "installing onnxruntime-gpu" }
}
if (-not $NoTensorRT) {
    Write-Host "installing TensorRT (large download, once)..."
    & $py -m pip install --quiet "tensorrt-cu12>=10,<11"
    if ($LASTEXITCODE -ne 0) { Write-Host "TensorRT did not install; the test runs CPU and CUDA only" -ForegroundColor Yellow }
}
& $py -m pip install --quiet --no-deps -e edge
if ($LASTEXITCODE -ne 0) { Fail "installing the SafeSight edge package" }

# check the re-exported PPE models give the same answers, then use them
foreach ($t in @("nano", "s")) {
    $new = "runs\ppe_$t\dyn\model.onnx"; $old = "models\safesight_ppe_$t.onnx"
    if (-not (Test-Path $new)) { continue }
    & $py -c @"
import sys, numpy as np, onnxruntime as ort
o = ort.InferenceSession(r'$old', providers=['CPUExecutionProvider'])
n = ort.InferenceSession(r'$new', providers=['CPUExecutionProvider'])
s = [1] + [d if isinstance(d, int) else 640 for d in o.get_inputs()[0].shape[1:]]
x = np.random.default_rng(0).random(s, dtype=np.float32)
a = o.run(None, {o.get_inputs()[0].name: x})[0]; b = n.run(None, {n.get_inputs()[0].name: x})[0]
d = float(np.abs(a - b).max()); print('largest difference', d, '| batch axis:', n.get_inputs()[0].shape[0])
sys.exit(0 if d < 1e-3 and not isinstance(n.get_inputs()[0].shape[0], int) else 1)
"@
    if ($LASTEXITCODE -eq 0) {
        Copy-Item $old "$old.batch1.bak" -Force
        Copy-Item $new $old -Force
        Write-Host "-> $old now takes any batch size (old one kept as $old.batch1.bak)" -ForegroundColor Green
    } else { Write-Host "re-exported $t model differs: keeping the old one" -ForegroundColor Yellow }
}

# ------------------------------------------------------------------ 3. models and footage
Step "Models and construction clips"
& $py scripts\download_models.py yolox_s.onnx rtmpose_t.onnx
& $py scripts\download_construction_clips.py

# ------------------------------------------------------------------ 4. the test
Step "Speed test"
& $py scripts\bench_gpu.py
Stop-Transcript | Out-Null
Write-Host "`nDone. Results: runs\bench_gpu.json  Log: runs\bench_gpu.log. Tell Claude it has finished." -ForegroundColor Green
