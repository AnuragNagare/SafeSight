# Installing a site computer

The site computer reads the cameras, analyses them and sends events to the cloud. It needs
no open inbound ports: it only makes outgoing HTTPS calls.

## 1. Hardware

| Cameras | Computer | Settings |
|---|---|---|
| up to 4 | any PC with a recent 4-core CPU, 8 GB RAM | `yolox_tiny`, `rtmpose_t`, `process_fps: 10` |
| 4-16 | PC with an NVIDIA GPU (RTX 3050 or better) | `device: cuda`, batching on (automatic) |
| 16+ | GPU with TensorRT | `device: tensorrt`, `fp16: true` |

Measure instead of guessing: `safesight-edge bench --config configs/<camera>.yaml` prints how
many cameras this machine can run at 10 frames per second, and `--cameras 8` compares batched
and one-by-one detection.

Disk: the outbox keeps events (about 1-3 MB each with the clip) until they are uploaded, and
deletes uploaded clips after 7 days (`uploader.keep_days`). 20 GB is plenty for most sites.

Clock: event times come from the site computer. Keep its clock synchronised (Windows does this
by default; on Linux enable `systemd-timesyncd` or `chrony`).

## 2. Camera addresses (RTSP)

Use the camera's **sub-stream** (lower resolution): the models do not need full HD, and it
cuts decoding work by 4-8 times. Common formats (check your camera's manual):

| Make | Main stream | Sub-stream |
|---|---|---|
| Hikvision | `rtsp://user:pass@IP:554/Streaming/Channels/101` | `.../Channels/102` |
| Dahua, CP Plus and other Dahua-based | `rtsp://user:pass@IP:554/cam/realmonitor?channel=1&subtype=0` | `...&subtype=1` |
| NVR channel N (Hikvision) | `.../Streaming/Channels/N01` | `.../Streaming/Channels/N02` |

Test an address with VLC (Media > Open Network Stream) before putting it in a config. Create a
separate read-only camera user for SafeSight; never use the admin password. Keep passwords out
of the config files: `source: rtsp://safesight:${CAM_PASS}@192.168.1.64:554/Streaming/Channels/102`
reads the password from the `CAM_PASS` environment variable (the camera refuses to start if it
is not set).

## 3. Install

Windows or Linux, Python 3.10-3.13:

```bash
git clone <your repository> safesight && cd safesight/edge
pip install -e ".[onnx]"                 # NVIDIA GPU: pip install -e . && pip install onnxruntime-gpu
python ../scripts/download_models.py
# copy your PPE model to models/safesight_ppe_nano.onnx
```

Write one config per camera (start from `configs/example_camera.yaml`) and a site file:

```yaml
site: Warehouse 3
cameras: [dock1.yaml, dock2.yaml, aisle4.yaml]
uploader:
  url: https://safesight.example.com
  api_key_env: SAFESIGHT_API_KEY
status_port: 9108            # http://127.0.0.1:9108/health and /metrics
```

Run it once in the foreground and watch the log: `safesight-edge site --config site.yaml`.
Then draw the zones in the dashboard (Cameras > camera > Draw a zone): the site computer picks
them up within 30 seconds, no restart needed.

## 4. Keep it running

**Windows:** install [NSSM](https://nssm.cc) and create a service that starts at boot:

```powershell
nssm install SafeSight "C:\Python313\Scripts\safesight-edge.exe" site --config D:\safesight\configs\site.yaml
nssm set SafeSight AppDirectory D:\safesight\configs
nssm set SafeSight AppEnvironmentExtra SAFESIGHT_API_KEY=ssk_...
nssm set SafeSight AppStdout D:\safesight\logs\edge.log
nssm set SafeSight AppStderr D:\safesight\logs\edge.log
nssm start SafeSight
```

Also set the power plan so the PC never sleeps.

**Linux (systemd):** `/etc/systemd/system/safesight-edge.service`

```ini
[Unit]
Description=SafeSight edge
After=network-online.target
Wants=network-online.target

[Service]
User=safesight
WorkingDirectory=/opt/safesight/configs
Environment=SAFESIGHT_API_KEY=ssk_...
ExecStart=/opt/safesight/venv/bin/safesight-edge site --config /opt/safesight/configs/site.yaml
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

`sudo systemctl enable --now safesight-edge`, logs with `journalctl -u safesight-edge -f`.

**Docker:** see the header of `edge/Dockerfile`.

## 5. GPU

1. `pip uninstall onnxruntime && pip install onnxruntime-gpu` (match the CUDA version of your
   driver, see onnxruntime.ai).
2. In each camera config: `detector: {device: cuda}` and `pose: {device: cuda}`. For TensorRT:
   `device: tensorrt`, `fp16: true`; the first start builds an engine (minutes) and caches it in
   `models/trt_cache`.
3. Batching several cameras into one model call needs models exported for any batch size.
   Models exported before version 0.4 take one image at a time; re-export them:
   `python ml/train_yolox.py --data x --export-only runs/ppe_nano/best.pth --out runs/ppe_nano`
   and, for the COCO person model, from the official `yolox_tiny.pth`:
   `python ml/train_yolox.py --data x --model yolox-tiny --export-only yolox_tiny.pth --out models/coco_tiny`.
4. Check: `safesight-edge bench --config cam.yaml --cameras 8`.

## 6. Monitoring

- Dashboard > Cameras shows each camera online/offline (heartbeat every 60 s).
- `status_port` serves `/health` (HTTP 503 if a camera has stopped delivering frames) and
  `/metrics` (Prometheus) on the site computer itself; the status is also written to
  `outbox/_status.json` every 5 seconds.
- The cloud serves `/metrics` too (set `SAFESIGHT_METRICS_TOKEN` to protect it).
