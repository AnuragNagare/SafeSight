# SafeSight

**Edge AI that watches the CCTV a construction site already has, and alerts when a worker is
missing a helmet or vest, walks into a restricted zone, or falls and stays down.** It runs on a
computer at the site, blurs every face before anything is saved, and sends each alert with a
short clip to a review dashboard and to Telegram, WhatsApp or email.

What makes this project different is the evaluation: SafeSight is measured on real construction
footage, against labels made by hand, with its weaknesses stated.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB) ![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%7C%20CUDA%20%7C%20TensorRT-555) ![FastAPI](https://img.shields.io/badge/FastAPI-cloud-009688) ![React](https://img.shields.io/badge/React-dashboard-61DAFB) ![Tests](https://img.shields.io/badge/tests-66%20passing-brightgreen) ![License](https://img.shields.io/badge/license-MIT-blue)

![SafeSight on real construction footage](docs/images/demo.gif)

*Real construction footage (Pexels). Each worker is tracked, checked for helmet and vest, and
given a 17-point pose. Red: an alert is firing. Orange: PPE missing right now. Green: compliant.*

## Results at a glance

Measured on **35 real construction clips (8.5 minutes, 1 to 13 workers in view)**, with **261
workers labelled by hand**, blind to the model. Full method and tables:
[eval/real_footage](eval/real_footage/README.md).

| What | Result |
|---|---|
| Helmet and vest alerts that were right (precision) | **57%** (helmet 48%, vest 63%) |
| Workers missing a helmet or vest who got an alert (recall) | **65%** |
| Waiting 3 s before alerting, vs alerting at once | **62% fewer false alarms**, 24 points less recall |
| False fall alerts, old rule → new rule | **8 → 1** |
| Full pipeline on a laptop RTX 3050 (TensorRT) | **24 fps** with 2 workers, **13 fps** with 12 |
| Bugs found by this evaluation, now fixed | **2** (see below) |

> **Status: not deployable yet.** About 4 in 10 PPE alerts are still wrong, mostly helmets
> missed on workers seen from behind, from above or bent over. The model was trained on
> close-up photos; the next step is fine-tuning it on labelled CCTV frames, then a
> [pilot](docs/pilot.md) on a real site.

## What it detects

| Rule | How |
|---|---|
| **Missing helmet or vest** | a person detector + SafeSight's own helmet/vest model, matched to each tracked worker |
| **Restricted zone** | zones drawn on the camera image; a worker's feet inside for long enough |
| **Fall** | 17-point pose: the torso tilts past 60° **and** the hips come down near the ground, after the worker was upright |
| **Unsafe lifting** | pose: back bent with straight knees |

Each rule waits until the problem has lasted (3 s in 70% of frames for PPE) before it alerts.

## On real footage

| No helmets, no vests | Street crew pouring concrete |
|---|---|
| ![](docs/images/footage_no_ppe.jpg) | ![](docs/images/footage_street_crew.jpg) |
| **Helmets on, no high-visibility vests** | **Weak spot: helmets seen from above** |
| ![](docs/images/footage_helmets_no_vest.jpg) | ![](docs/images/footage_top_down.jpg) |

## How it was evaluated

1. **Footage:** 35 clips from Pexels (free licence): bricklayers, road and street crews, a rebar
   deck seen from above, a night pour, crews of up to 13.
2. **Detect once:** the detectors run once over all footage at 10 frames a second; the output is
   saved, so every experiment uses identical detections.
3. **Label blind:** two crops of the original video per tracked worker, with no model output
   drawn on them, marked helmet / vest: wearing it, not wearing it, or cannot tell.
4. **Replay and score:** each setting is replayed through the real pipeline; every alert is
   scored against the labels.

A spot check of 16 wrong helmet alerts, picked at random, confirmed all 16 labels: the workers
were wearing helmets; the model was wrong.

### Waiting before alerting: what it buys and what it costs

![How long to wait before alerting](docs/images/results/wait_tradeoff.png)

| Setting | Precision | Recall | False alarms per camera-hour |
|---|---|---|---|
| Alert at once | 41% | 89% | 1,530 |
| Wait 1 s | 50% | 87% | 1,041 |
| Wait 2 s | 53% | 77% | 807 |
| **Wait 3 s (default)** | **57%** | **65%** | **581** |
| Wait 5 s | 60% | 54% | 432 |

Waiting removes flicker, a detection blinking on and off. It cannot fix a model that is
consistently wrong, which is what most remaining false alarms are. Sites set the wait per camera
in the dashboard.

### Crouching is not a fall

![False fall alerts before and after](docs/images/results/falls.png)

The old rule treated any torso tilted 60° or more as lying down, so workers bending, kneeling or
squatting raised 8 false falls. The new rule also needs the hips near the ground (bent over or
squatting, they stay a thigh's length above the feet): 1 false fall left, a pipe mistaken for a
person. No clip shows a real fall, so missed falls on real footage are not measured; the
synthetic test still catches its fall in every run.

### Two bugs only real data found

1. **Rules with a 1 s wait never fired on 30 fps cameras.** At 29.97 fps every 3rd frame is
   analysed; the rule's window kept 0.9 s of samples while the vote needed 0.95 s. The zone
   rule's default is 1 s, so zone alerts silently never happened on those cameras. Found because
   "wait 1 s" caught fewer violators than "wait 2 s". Fixed, with a test at five frame rates.
2. **TensorRT rebuilt the pose engine whenever the number of people changed:** 2,060 ms a frame
   on a busy site. One engine for batches of 1 to 16: 75 ms.

## Speed on a laptop GPU

![Full pipeline speed on an RTX 3050](docs/images/results/gpu_speed.png)

Full pipeline (detection, tracking, pose, blurring, rules, clips), one camera, RTX 3050 6 GB
laptop: **42 ms a frame (24 fps) with 2 workers, 75 ms (13 fps) with 12**, TensorRT in FP16.
The networks are now about a quarter of each frame; the rest is Python pre/post-processing and
drawing, which is the next thing to optimise. Model-by-model numbers: [eval/gpu](eval/gpu/README.md).

## Review dashboard

| Events as they arrive | Watch the clip, mark true or false alarm |
|---|---|
| ![](docs/images/dashboard_real_events.jpg) | ![](docs/images/dashboard_real_detail.jpg) |
| **Draw zones on the blurred live view; heatmap of events** | **Precision per camera; advice from reviews** |
| ![](docs/images/dashboard_real_camera.jpg) | ![](docs/images/dashboard_real_stats.jpg) |

- **Offline-first:** events wait on the site computer until the cloud confirms them; an internet
  outage loses nothing.
- **Alerts:** routed by severity, grouped, rate-limited per camera; falls always go out.
- **Tuning:** zone and rule changes reach the site computer within 30 seconds; reviews become
  one-click advice and a labelling job for retraining.
- **Privacy:** faces are blurred on site; media links are signed and expire; media is deleted
  after 30 days; no identities are stored.

## Quick start

Python 3.10 or newer.

```bash
cd edge
pip install -e ".[onnx,dev]"
python ../scripts/download_models.py               # person detector + pose model (about 35 MB)
python ../scripts/download_construction_clips.py   # 6 real construction clips (about 37 MB)

safesight-edge run --config ../configs/construction/concrete_pour.yaml --show   # real footage
safesight-edge demo                                # synthetic warehouse clip, scored automatically
pytest -q                                          # 44 edge tests (22 more in cloud/)
```

On Windows, if `safesight-edge` is not found, use `python -m safesight_edge ...`. The trained
helmet and vest models are included in `models/` (nano 3.7 MB, S 36 MB); retrain them with
[ml/](ml/README.md). GPU speed test,
one command on Windows: `scripts/bench_gpu.ps1`.

**Cloud and dashboard** (details: [cloud/README.md](cloud/README.md)):

```bash
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build   # PostgreSQL, MinIO, API, worker
```

or without Docker:

```bash
cd cloud
pip install -e ".[dev]"
export SAFESIGHT_SECRET_KEY=any-long-random-text      # PowerShell: $env:SAFESIGHT_SECRET_KEY="..."
safesight-cloud create-admin --email you@example.com
safesight-cloud create-site --id wh3 --name "Warehouse 3" --route log:me:medium   # prints the site's API key
safesight-cloud serve                                 # http://localhost:8000
safesight-cloud worker                                # second terminal: alerts, clip conversion, retention
```

Then set `SAFESIGHT_API_KEY` on the site computer and run
`safesight-edge site --config ../configs/site_demo.yaml` with its `uploader:` lines enabled.

## How it works

```
camera (RTSP / file / webcam)
  -> detectors         people (COCO YOLOX) + helmet/vest (SafeSight PPE model)   ONNX Runtime
  -> tracker           same ID for each worker across frames                     ByteTrack-style
  -> PPE matching      which helmet and vest belong to which worker
  -> pose              17 body keypoints per worker                              RTMPose
  -> privacy           pixelate every head before anything is stored
  -> rules             PPE, restricted zone, fall, unsafe lifting
  -> temporal vote     alert only if the problem lasts
  -> event             JSON + snapshot + clip, uploaded when the network allows
```

- **No verdict without evidence:** workers too small, cut off at the top of the frame, lying
  down, or with the head hidden behind someone nearer the camera give no PPE sample.
- **No repeat alarm** for the same worker and rule during a cooldown.
- **Falls** need the same worker to have been upright just before; the tracker keeps a worker's
  ID through a fall by matching on foot position.
- **Runtimes:** CPU, CUDA or TensorRT (FP16, one engine for batches of 1 to 16); cameras can be
  batched on one GPU.

## Other results

**Helmet/vest model** (trained for SafeSight on an RTX 3050 laptop in 3.7 hours; 101 unseen test
photos; AP at IoU 0.5). Strong on photos; weaker on CCTV angles, as the real-footage results show.

| Model | person | helmet | vest | no_helmet | no_vest | mAP50 |
|---|---|---|---|---|---|---|
| nano | 0.95 | 0.87 | 0.87 | 0.75 | 0.66 | **0.82** |
| S | 0.96 | 0.91 | 0.89 | 0.82 | 0.72 | **0.86** |

Details and the dataset licence: [docs/models.md](docs/models.md).

**Synthetic clip** (events known, detector errors added on purpose): all 3 events found with 0
false alarms in 20 of 20 noise seeds; 20/20 and 19/20 with 30% and 45% of helmets missed.

**Street CCTV** (OpenCV's pedestrian clip, 79.5 s): no one enters the taped-off area or falls,
and the run raised no alarms.

## Commands

| Command | What it does |
|---|---|
| `safesight-edge run --config cam.yaml` | one camera (file, webcam or RTSP) |
| `safesight-edge site --config site.yaml` | every camera of a site in one process, models shared |
| `safesight-edge bench --config cam.yaml [--cameras 8]` | speed per stage; batched vs one-by-one |
| `safesight-edge demo` | synthetic clip with known events, end to end |
| `safesight-edge label` / `evaluate` | label real events by keyboard; precision, recall, false alarms per hour |
| `safesight-cloud serve` / `worker` | cloud API + dashboard / alerts, clip conversion, retention |
| `safesight-cloud export-reviews --out dir` | reviewed events as a labelling job, for retraining |
| `python eval/real_footage/score.py` | replay and score every rule setting on the labelled footage |

## Repository layout

```
edge/safesight_edge/   capture, detectors, tracker, PPE matching, pose, privacy, rules,
                       clips, events, site runner, uploader, benchmark, runtimes
cloud/safesight_cloud/ FastAPI API, alerts, tuning advice, media, background worker
cloud/web/             React + TypeScript review dashboard
ml/                    dataset conversion, YOLOX training, ONNX evaluation
eval/real_footage/     clip list, labels, detection cache, replay, scoring, charts, results
eval/gpu/              RTX 3050 speed test results
configs/               camera and site configs (construction/ for the real clips)
deploy/                docker-compose (PostgreSQL, MinIO, API, worker)
scripts/               model and clip downloads, GPU speed test, fake RTSP cameras
docs/                  architecture, models and data, privacy, roadmap, site setup, pilot plan
```

## Licences

SafeSight is MIT-licensed. Models are Apache-2.0 (YOLOX, RTMPose); no AGPL code (such as
Ultralytics YOLO) is used, so the product could be sold as closed software. The helmet/vest
training data is CC BY 4.0: see [docs/models.md](docs/models.md).

The construction clips are Pexels videos (free licence, no attribution required) and are not
stored in this repository; [eval/real_footage/clips.json](eval/real_footage/clips.json) links each
one.
