# Models and data

## SafeSight PPE detector

| | nano | S |
|---|---|---|
| File | `models/safesight_ppe_nano.onnx` (3.7 MB) | `models/safesight_ppe_s.onnx` (36 MB) |
| Architecture | YOLOX-nano, 416 px input | YOLOX-S, 640 px input |
| Start | YOLOX COCO weights (Megvii, Apache-2.0) | YOLOX COCO weights |
| Training | 80 epochs, batch 32, RTX 3050 laptop, 1.0 min/epoch | 60 epochs, batch 8, same GPU, 2.3 min/epoch |
| Best epoch (validation) | 48 | 34 |
| Speed, CPU (2 cores, ONNX Runtime) | 21 ms | 202 ms |
| Use | CPU edge computers, many cameras | GPU edge computers, best accuracy |

Classes: `person, helmet, vest, no_helmet, no_vest`. SafeSight uses the PPE classes from this
model and takes people from the COCO person detector (see `configs/example_camera.yaml`).

### Test results

101 test images never used in training, scored through SafeSight's own ONNX code
(`ml/eval_onnx.py`). AP at IoU 0.5:

| Model | person | helmet | vest | no_helmet | no_vest | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| nano, CPU-trained (5 epochs, interim) | 0.89 | 0.86 | 0.75 | 0.66 | 0.61 | 0.75 | 0.30 |
| **nano, GPU** | 0.95 | 0.87 | 0.87 | 0.75 | 0.66 | **0.82** | 0.41 |
| **S, GPU** | 0.96 | 0.91 | 0.89 | 0.82 | 0.72 | **0.86** | 0.45 |

### Known weaknesses

- **Data is not CCTV.** Most images are photos taken at eye level, with large, clear people.
  Real site cameras look down from high up, at small people, in poor light. Expect lower
  accuracy until labelled site footage is added.
- **No Indian sites** in the data yet: helmet styles, colours and clothing differ.
- **Round objects can look like helmets** (seen on insulators in a test image). SafeSight only
  counts a helmet that sits in the head region of a tracked person, which removes most of these.
- **`no_vest` is the weakest class** (0.66-0.72). The rule engine treats "vest not seen" and an
  explicit `no_vest` detection alike, and needs the problem to last 3 s before alarming.
- Validation peaked mid-training (epoch 48 of 80, 34 of 60) and the best checkpoint is kept,
  so the models are not over-fitted to the end of training; more data, not more epochs, is
  the way to improve them.

## Training data

**PPE Detection** by Vincent Gourbin, `huggingface.co/datasets/VincentGOURBIN/ppe-detection`,
licensed **CC BY 4.0** (commercial use allowed with attribution). 3,712 images (3,447 train,
164 validation, 101 test), 21,053 boxes. This attribution must stay in any product or
publication that uses the models.

## Pretrained models (downloaded by `scripts/download_models.py`)

| Model | Use | Licence | Source |
|---|---|---|---|
| YOLOX nano / tiny / S (COCO) | people | Apache-2.0 | github.com/Megvii-BaseDetection/YOLOX releases |
| RTMPose-t / -s (body7) | pose, 17 keypoints | Apache-2.0 | OpenMMLab, mirrored at huggingface.co/Tau-J/RTMPose |

## Test footage

`data/vtest.avi` from OpenCV's sample data (Apache-2.0), used only for checks; not stored in git.
