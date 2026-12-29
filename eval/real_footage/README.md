# SafeSight on real construction footage: measured

35 real construction clips (Pexels, free licence; 8.5 minutes; 1 to 13 workers in view), 261
tracked workers labelled by hand, every alert scored against those labels. Two real bugs were
found and fixed along the way.

| What | Result (shipped settings) |
|---|---|
| Helmet and vest alerts that were right (precision) | **57%** (helmet 48%, vest 63%) |
| Workers missing a helmet or vest who got an alert (recall) | **65%** (helmet 62%, vest 67%) |
| False alarms per camera per hour | 581 (busy sites, 1 to 13 workers in view) |
| False falls | **8 → 1** after the fall fix (the 1 left: a pipe detected as a person) |
| Full pipeline on a laptop RTX 3050 | **24 fps** with 2 workers, **13 fps** with 12 (TensorRT) |

**Not deployable yet.** About 4 in 10 PPE alerts are still wrong. Most wrong helmet alerts are on
workers who are wearing one, seen from behind, above or bent over. The model is trained on
close-up photos; the next step is fine-tuning it on labelled frames from real CCTV (this
evaluation's 261 labelled workers are a start).

![How long to wait before alerting](../../docs/images/results/wait_tradeoff.png)

## How it was measured

1. **Footage.** 6 clips from the earlier test plus 29 more from Pexels (`clips.json` lists each
   source). One time-lapse clip was left out: people jump between frames, so nothing can be tracked.
2. **Detection, once** (`cache_detections.py`). The larger models (YOLOX-S people + SafeSight PPE S)
   run at the product's analysis rate of 10 frames a second, and their output is saved.
3. **Replay** (`replay.py`). Every experiment pushes the saved detections through the real
   pipeline (tracking, helmet/vest matching, pose, blurring, rules, clips). So settings and code
   changes are compared on identical detections.
4. **Labels** (`make_sheets.py`, `labels.json`). One tile per tracked worker (followed for at
   least 1 second): two crops of the original video, with no model output on them, so the labels
   were made blind. Each worker is marked for helmet and vest: wearing it, not wearing it, or
   cannot tell. A baseball cap is not a helmet; any high-visibility vest or shirt counts as a vest.
   261 workers: 60 without a helmet, 104 without a vest, 33 partly unclear, 2 false tracks.
5. **Scoring** (`score.py`). An alert on a worker labelled "not wearing it" is correct; on a
   worker wearing it, or on a false track, it is a false alarm; on "cannot tell" it is left out.
   Recall: labelled violators who got at least one alert. None of the clips shows a real fall, so
   every fall alert counts as false.

Label check: 16 wrong helmet alerts, picked at random, were looked at again at the moment they
fired. All 16 show a worker wearing a helmet: the labels held; the model was wrong.

## Result 1: waiting before alerting

Each PPE rule waits until the problem has lasted a set time (in 70% of frames) before alerting.

| Setting | Alerts | Right | Wrong | Precision | Recall | False alarms per camera-hour |
|---|---|---|---|---|---|---|
| Alert at once (3 frames) | 423 | 146 | 210 | 41% | 89% | 1,530 |
| Wait 1 s | 314 | 143 | 146 | 50% | 87% | 1,041 |
| Wait 2 s | 258 | 126 | 113 | 53% | 77% | 807 |
| **Wait 3 s (shipped)** | **198** | **107** | **81** | **57%** | **65%** | **581** |
| Wait 5 s | 158 | 88 | 60 | 60% | 54% | 432 |

Waiting 3 s removes 62% of false alarms and lifts precision from 41% to 57%, but catches 24
points fewer violators: most short-lived alerts were flicker, but some workers are only in view
for a few seconds. Sites choose the trade-off per camera in the dashboard; 3 s stays the default.
Errors that last (a helmet missed for the whole time a worker is bent over) get through any wait:
waiting fixes flicker, not a weak model.

The visibility checks (no verdict on workers under 60 px, with the head cut off, or not upright)
remove 12 false alarms (93 → 81) and cost 7 points of recall (73% → 65%). They stay on.

## Result 2: the fall rule

The old rule called someone "down" when the torso tilted 60 degrees or more. On real footage that
raised 8 false falls: workers bending over, kneeling or squatting to work at ground level. The new
rule also needs the hips near the ground (no more than 0.3 of body length above the lowest knee or
ankle): bent over or squatting, the hips stay a thigh's length above the feet.

| Rule | False falls on the 35 clips | Synthetic test with a real fall |
|---|---|---|
| Torso angle only (old) | 8 | found |
| Torso angle + hip height (new) | **1** (a pipe detected as a person) | found |

Limit: no clip shows a real fall, so recall on real falls is not measured. Open fall datasets
were either research-only or hours long at 1 frame a second.

## Bugs this evaluation found

1. **Short rules never fired on 30 fps cameras.** At 29.97 fps the analysis takes every 3rd frame
   (9.99 fps). The rule window dropped every sample older than the window, leaving 0.9 s of
   samples in a 1 s window; the vote demands 0.95 s, so a 1 s rule (the zone rule's default)
   could never fire. Found because "wait 1 s" scored lower recall than "wait 2 s". Fixed in
   `rules/base.py` (the window keeps the sample at its start) with a test at five frame rates.
2. **TensorRT rebuilt the pose engine on every change in head count**: 2.3 s a frame on a busy
   site. Fixed in `runtime.py` with one engine for batches of 1 to 16 (see `eval/gpu/`).

The results before the window fix are kept in `results_before_vote_fix.json`.

## Reproduce

```bash
python scripts/download_construction_clips.py        # the first 6 clips
# the other 29: see clips.json for each Pexels page; save them as data/construction/pexels/pexels_<id>.mp4
cd eval/real_footage
python cache_detections.py      # about 40 min on 2 CPU cores, a few minutes on a GPU
python make_sheets.py           # labelling sheets (labels.json is already filled in)
python score.py                 # about 70 min on 2 CPU cores -> results.json
python charts.py                # docs/images/results/*.png
```
