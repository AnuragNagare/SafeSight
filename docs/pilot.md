# Running the first pilot

Everything so far is tested on synthetic clips, public photos and one street video. A pilot
at a real site is what turns SafeSight from a demo into a product: it measures accuracy on real
cameras and produces the footage that makes the models better. This is the plan for one site,
4 to 8 cameras, 6 weeks.

## What success looks like (agree this with the site before starting)

| Measure | Target by week 6 | Where it comes from |
|---|---|---|
| Alarms that are real (precision) | 80% or more per camera | dashboard, Statistics, from reviews |
| False alarms | under 2 per camera per day | same |
| Real problems caught (recall) | 80% or more of the labelled events | 2 hours of labelled footage per camera, `safesight-edge evaluate` |
| Time from event to phone alert | under 30 s | alert log vs event time |
| Cameras online | 99% of working hours | Cameras page, edge `/metrics` |
| Safety officer reviews per day | under 10 minutes | ask them |

Precision comes for free from daily reviews. Recall needs labelled footage, because missed
events never appear in the dashboard: that is why step 4 matters.

## Before week 1: agreements

- **Written agreement with the site** on purpose (safety only), what is recorded (only short
  blurred clips of events), who can see it, retention (30 days), and that no individual is
  identified or scored. Base it on [privacy.md](privacy.md).
- **Workers are told** before cameras go live (briefing plus signage at entrances), with a
  contact for concerns. India's DPDP Act 2023 applies to video of people; get the agreement
  reviewed by a lawyer for anything beyond a pilot.
- **Data for training:** to retrain the PPE model, frames must show helmets clearly, which the
  normal face pixelation hides. Collecting unblurred frames needs explicit written consent for a
  limited period, stored separately with access for the labelling team only, deleted after
  labelling. Without that consent, train only on what reviews and blurred frames allow.
- **One named safety officer** at the site who reviews alerts daily.

## Week 1: install and watch

1. Walk the site with the safety officer: pick 4-8 cameras where the risks are (loading docks,
   forklift lanes, work at height, machine areas). Prefer cameras mounted 3-5 m high, looking
   down at 30-45 degrees, with people at least 80 px tall in the sub-stream.
2. Install the site computer ([deploy-edge.md](deploy-edge.md)), connect to the cloud, check
   every camera shows online.
3. Draw zones in the dashboard with the safety officer, on the live preview.
4. **Alerts off** (no routes) for the first week. SafeSight runs, events collect, nobody is
   paged by an untuned system.

## Week 2: tune

1. The safety officer reviews every event (keys `T` / `F` / `N`: a few minutes a day).
2. Read Statistics > Advice from reviews, apply the changes that make sense, redraw zones
   that catch people walking past.
3. Turn off rules that do not apply to a camera (e.g. PPE in an office corridor).
4. Target before going live: precision at least 70% on every camera.

## Weeks 3-4: live alerts

1. Add alert routes: critical (falls) to the safety officer's phone on Telegram or WhatsApp,
   high and medium to a daily email.
2. Keep reviewing. Watch false alarms per day per camera; act on advice weekly.
3. **Label footage for recall:** record 2 hours per camera at busy times (with consent), label
   every real event with `safesight-edge label`, run the same video through SafeSight, and score
   it with `safesight-edge evaluate`. This is the only honest recall number.

## Weeks 5-6: improve the model and report

1. `safesight-cloud export-reviews --out exports/week5` gives every reviewed event as a labelling
   job. Label it fully (plus consented unblurred frames if collected), merge it with the public
   data (`ml/prepare_dataset.py`), retrain on a GPU (`ml/train_gpu.ps1`).
2. Roll the new model out to half the cameras first. After a week, compare precision per model
   version (Statistics > By model version) on the same cameras before switching everything.
3. Write the pilot report: the measures table above, before and after tuning and retraining,
   what alarms caught real problems (with the site's permission), what still fails and why.

## Common problems and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| Zone alarms for people walking past | zone edge too loose, or too short a time | redraw the edge, require 2-3 s inside |
| PPE alarms for distant people | helmets only a few pixels | raise "ignore people under" px, or use a closer camera |
| PPE alarms when hands or boxes hide the head | head not visible | already skipped when another person hides it; raise "must last" |
| Fall alarms for people kneeling or lying under machines | real low work | raise "must last" for falls, or turn falls off on that camera |
| Camera keeps going offline | network or camera overload | use the sub-stream, check cabling, see the edge log |
| Missed helmets on a type of helmet | not in training data | export reviews, label, retrain |
