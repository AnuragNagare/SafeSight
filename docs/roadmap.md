# Roadmap

Four milestones of about three weeks each.

## Milestone 1: edge core (done)

- [x] Frame sources: files, webcams, RTSP with reconnect
- [x] Detector interface; scripted detector with model-like noise; ONNX YOLOX backend
- [x] Person tracker (two-pass IoU, plus foot-position matching for falls)
- [x] PPE matching (helmet, vest; "head" / "no_helmet" negative classes)
- [x] Rules: PPE, restricted zone, fall; shared temporal vote with cooldown
- [x] Head pixelation before storage
- [x] Event outbox: JSON + snapshot + pre/post-roll clip, atomic writes
- [x] Synthetic clip with ground truth; event-level evaluation
- [x] 21 tests, CI, fake RTSP cameras for development

## Milestone 2: real models and real footage (done, with open items)

- [x] PPE detectors: YOLOX-nano (mAP50 0.82) and YOLOX-S (0.86) trained on GPU on a public
      CC BY 4.0 PPE dataset, exported to ONNX and scored through the edge's own detector code
- [x] Training pipeline: dataset conversion with class mapping, CPU/GPU training, ONNX export
- [x] Real COCO person detector (YOLOX) verified on real footage; multi-model detector
- [x] Pose (RTMPose): torso-angle falls, unsafe-lifting posture rule, keypoint head blurring
- [x] Multi-camera site runner: shared models, newest-frame capture, per-camera report
- [x] Benchmark command (cameras per machine) and event-labelling tool for real footage
- [ ] Indian site footage in training data (needs a partner site)
- [ ] 2-3 hours of labelled real workplace footage with alarms scored per camera
- [x] Longer GPU training and a larger model (YOLOX-S) for comparison

## Milestone 3: cloud and alerts (done)

- [x] Edge uploader: offline-first, retries with backoff, idempotent, heartbeats per camera
- [x] FastAPI service: PostgreSQL (or SQLite), MinIO/S3 (or a folder) for clips, per-site API keys,
      user roles, signed media links, upload validation
- [x] Alerts on Telegram / WhatsApp / email: severity routing, grouping, rate limits, late-upload
      summaries, retries
- [x] Worker: clips converted to H.264 for browsers, media retention
- [x] Dashboard (React): live events, clip player, review with keyboard shortcuts, cameras online
      status, statistics with precision per camera and per rule, alert log
- [x] Docker image and compose file (PostgreSQL + MinIO + API + worker); CI on SQLite and PostgreSQL
- [ ] Zone editor in the dashboard, pushed to site computers (moved to milestone 4)
- [ ] Heatmaps of where events happen (moved to milestone 4)

## Milestone 4: production (done in code; the pilot itself is the next step)

- [x] Zone editor in the dashboard on a live (blurred) preview of each camera; site computers pull
      the settings within 30 s and apply them without a restart; versions and change history
- [x] Rule settings per camera from the dashboard (validated, whitelisted), cached on the site
      computer so they survive a restart without network
- [x] Heatmaps of where events happen on each camera
- [x] Advice from reviews: per camera and rule, with a one-click settings change; judged only on
      events since the last change
- [x] Model comparison: precision per model version on the dashboard
- [x] Retraining loop: reviewed events exported as a labelling job that feeds `ml/prepare_dataset.py`
- [x] Faster inference: CUDA / TensorRT / FP16 settings, models exported for any batch size,
      cameras batched through shared models on a GPU (off on CPU, where it measured slower),
      `bench --cameras`
- [x] Monitoring: cloud `/metrics` (Prometheus), site computer `/health` + `/metrics` and a status file
- [x] Edge Docker image; Windows service (NSSM) and Linux systemd setup; camera address guide
- [x] Pilot plan with success measures: [pilot.md](pilot.md)
- [ ] **Run the pilot at a real site** and publish the results (the most important next step)
- [ ] GPU numbers measured on the RTX 3050 (`bench --cameras 8`)
- [ ] Docker images built and started (written, but not run: no Docker engine was available)

## Later

- Gym module (rep counting, form scores) on the same pose pipeline
- Model serving with Triton / DeepStream for 32+ cameras per GPU
- Multi-site organisations in the cloud (today: sites share one organisation)
