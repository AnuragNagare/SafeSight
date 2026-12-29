# Training the PPE model

SafeSight's PPE detector is a YOLOX model fine-tuned from COCO weights. Everything here is
Apache-2.0 or MIT code; the dataset licence is listed in [docs/models.md](../docs/models.md).

## 1. Get data

Any YOLO-format dataset with a `data.yaml` works. The one used for the shipped model:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download as s; s('VincentGOURBIN/ppe-detection', repo_type='dataset', local_dir='data/ppe_raw')"
```

## 2. Convert to SafeSight's classes

```bash
python ml/prepare_dataset.py --src data/ppe_raw --out data/ppe_coco
# several datasets at once, with your own class names mapped:
python ml/prepare_dataset.py --src data/a data/b --out data/merged --class-map my_map.yaml
```

Classes are always `person, helmet, vest, no_helmet, no_vest`. Names such as `hardhat`,
`no-helmet` or `head` are mapped automatically; anything else is dropped.

## 3. Train

**Windows with an NVIDIA GPU: one command does steps 1-4** (environment, data, both models,
scoring, copying to `models\`):

```powershell
powershell -ExecutionPolicy Bypass -File "D:\Git hub project\SafeSight\ml\train_gpu.ps1"
```

Manual steps (any OS):

```bash
git clone https://github.com/Megvii-BaseDetection/YOLOX.git third_party/YOLOX
pip install torch torchvision loguru tabulate pycocotools psutil onnx onnxruntime opencv-python
curl -LO https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth

# GPU (recommended): about 1 minute per epoch for nano on an RTX 3060
python ml/train_yolox.py --data data/ppe_coco --model yolox-nano --weights yolox_nano.pth \
    --epochs 60 --batch 32 --out runs/ppe_nano

# CPU: works, about 6 minutes per epoch on 2 cores; cap it with a time budget
python ml/train_yolox.py ... --epochs 9 --batch 16 --max-minutes 100 --workers 1
```

Bigger models (`--model yolox-s --weights yolox_s.pth`) are more accurate and slower on the edge.

## 4. Check and ship

```bash
python ml/eval_onnx.py --model runs/ppe_nano/model.onnx --data data/ppe_coco --split test
cp runs/ppe_nano/model.onnx models/safesight_ppe_nano.onnx
```

`eval_onnx.py` runs the exported ONNX file through SafeSight's own detector code, so the
score is what the edge will actually get, not what PyTorch got.
