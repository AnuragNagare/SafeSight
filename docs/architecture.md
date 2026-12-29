# Architecture

## Overview

```
SITE (edge computer: Jetson Orin, or a PC with a GPU)
  cameras --RTSP--> safesight-edge (one pipeline per camera)
                      detector -> tracker -> PPE matching -> privacy -> rules -> events
                      outbox/: event JSON + snapshot + clip       (raw video never leaves the site)
                      uploader -------------------------------------------------------+
                                                                                      |
CLOUD                                                                                 v
  API (FastAPI) <- events, clips -> object storage (S3 / MinIO), Postgres + TimescaleDB
  alert service -> WhatsApp / Telegram / email, grouped, with cooldown
  dashboard (Next.js): live events, review (true / false alarm), heatmaps, zone editor
  model loop: reviewed false alarms -> labelling -> retraining -> new model to the edge
```

Built so far: all of the above except the model retraining loop (milestone 4).

## Design decisions

**Edge first, events only.** Video stays on the site; only short, blurred clips of events go to
the cloud. This keeps bandwidth low (a site with 16 cameras sends megabytes a day, not
terabytes) and makes the privacy story simple.

**Rules see tracks, not detections.** A detector is noisy frame to frame. Rules work on tracked
workers, and every rule goes through the same temporal vote (duration, share of frames,
cooldown), so alarm behaviour is consistent and tunable per camera.

**"Cannot judge" is not "violation".** When a worker is too small, cut off, lying down or
hidden, the PPE rule records nothing for that frame. Most false PPE alarms in real systems come
from treating "no helmet detected" as "no helmet worn".

**Privacy before storage.** Heads are pixelated before a frame enters the clip buffer, so no
code path can save an unblurred face. Person detections are used as well as tracks, so a worker
is blurred from the first frame, not after the tracker confirms them.

**Outbox with atomic writes.** Events are written to a temporary file and renamed, so an uploader
never reads half a file, and events survive network outages and restarts.

**Swappable detector.** The pipeline depends only on `detect(image) -> list[Detection]`. The
scripted backend replays ground truth with added errors for development and tests; the ONNX
backend runs a real model, with TensorRT or CUDA used automatically when present.

**Normalised coordinates in config.** Zones are stored in 0..1, so a camera that changes
resolution keeps its zones.

## Measurement

`safesight_edge.evaluate` scores alarms at the event level: an alarm is correct if it has the
right label and fires inside the expected window. It reports precision, recall, false alarms per
hour and alert delay. Real-site numbers will come from labelled footage from each pilot camera.

## Throughput plan

| Stage | Plan |
|---|---|
| Decode | hardware decode (NVDEC) through GStreamer or DeepStream |
| Inference | one batched model for all cameras on a GPU, TensorRT FP16 |
| Per camera | 10 analysed frames a second is enough for safety rules |
| Target | 12+ cameras on an RTX 3060, 4+ on a Jetson Orin Nano (to be measured) |
