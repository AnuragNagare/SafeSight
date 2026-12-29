# Speed on a laptop GPU (NVIDIA RTX 3050 6 GB Laptop)

Measured with `scripts/bench_gpu.ps1` (one command on Windows; results in `rtx3050_bench.json`).
ONNX Runtime 1.32, TensorRT 10 in FP16, CUDA 12. CPU: the same laptop's Intel CPU (16 threads).

## Full pipeline (one camera, real construction footage)

Everything per frame: both detectors, tracking, helmet/vest matching, pose, head blurring, rules
and the clip buffer.

| Scene | CUDA | TensorRT |
|---|---|---|
| 2 workers (brickwork) | 53 ms (19 fps) | **42 ms (24 fps)** |
| 12 workers (concrete pour) | 85 ms (12 fps) | **75 ms (13 fps)** |
| 12 workers, TensorRT before the fix below | | 2,060 ms (0.5 fps) |

![Full pipeline speed](../../docs/images/results/gpu_speed.png)

**Where the time goes now** (12 workers, TensorRT): detection 31 ms, of which the two networks
take about 9 ms and the rest is resizing, decoding and merging boxes in Python; drawing and the
clip buffer 28 ms; pose 10 ms. The GPU is no longer the bottleneck: the next gains are moving
pre- and post-processing onto the GPU (or into C++), and drawing overlays only when someone is
watching.

## Each model alone (milliseconds per image)

| Model | CPU | CUDA | TensorRT FP16 | TensorRT, batch of 8 |
|---|---|---|---|---|
| YOLOX-S people (fixed batch of 1) | 54 | 12 | 4.6 | |
| SafeSight PPE S | 51 | 13 | 4.6 | 3.1 each |
| SafeSight PPE nano | 78 | 11 | 2.5 | 0.9 each |
| RTMPose-t (pose, per person) | 2.3 | 2.6 | 1.2 | 0.3 each |

## The TensorRT fix

The first run (`rtx3050_bench_before_trt_fix.json`) took 2.3 s a frame for pose on the busy
site. The pose model runs on all people at once, so its batch size changes whenever someone walks
in or out of view, and TensorRT built a new engine each time. `runtime.py` now gives TensorRT one
engine for batches of 1 to 16 when a model takes any batch size: 2,060 ms → 75 ms a frame.

The first run's CPU figures are not used: they were 5 to 10 times slower than the second run's
for the same models (577 ms against 54 ms for YOLOX-S), most likely because of the laptop's power
mode or other programs running; the cause was not pinned down.

The PPE models were also re-exported so they take any batch size (checked against the old files:
largest difference 0.0), so one GPU can batch several cameras.
