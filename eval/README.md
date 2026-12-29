# Real-footage labels

Expected events for real clips, made by watching the footage (`safesight-edge label`).
Score a run with:

    safesight-edge run --config configs/real_street.yaml --out outbox
    safesight-edge evaluate --summary outbox/street-cam-01/run_summary.json \
        --expected eval/vtest_expected_events.json

| Clip | Labels | Notes |
|---|---|---|
| `data/vtest.avi` (OpenCV sample, 79.5 s, about 8 people at a time) | `vtest_expected_events.json` | Nobody enters the taped car park; nobody falls or lifts. Checked by eye every 2 s. So every alarm on this clip is a false alarm. |

Real construction footage (6 Pexels clips): see [construction_results.md](construction_results.md).

The street clip is one short clip. It shows the pipeline runs on real CCTV-like video and does not
alarm on ordinary walking; it is not a workplace and proves nothing about PPE accuracy.
