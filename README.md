# Elderly Fall Detection

A camera-based fall-detection project built with MediaPipe Pose and a lightweight, rule-based state machine. Camera frames are converted into posture features, tracked per person, and classified as **NORMAL → FALLING → FALLEN**. The shared detection pipeline drives a local dashboard or command-line viewer, raises a local alarm, can send an SMS, and saves short clips around detected events.

> **Safety notice:** This is a university prototype, not a medical device or a substitute for supervision. It can miss falls and produce false alarms. Do not rely on it as the sole means of protection.

## Dashboard preview

| Live view (camera stopped) | Held-out evaluation results |
|---|---|
| ![Dashboard Live page showing its camera-off placeholder](docs/assets/dashboard-live-camera-off.png) | ![Dashboard results page showing measured fall detection and false-alarm rates](docs/assets/dashboard-results.png) |

These are real dashboard pages rendered with a fake, stopped runner; the camera-off view is a UI placeholder, not a live detection recording. The results page uses the checked-in evaluation summary.

## Measured results

Evaluation replays recorded clips through the same pipeline used for live detection. On the held-out split, the detector caught **79 of 88 fall clips (89.8%)** and triggered on **7 of 61 normal-activity clips (11.5%)**. A clip counts as caught if any tracked person enters FALLING or FALLEN anywhere in that clip; this is not event-time accuracy.

| Evaluation set | Fall clips caught | Normal clips with a false alarm | Notes |
|---|---:|---:|---|
| Public held-out split | 79 / 88 | 7 / 61 | UR Fall, Le2i and CAUCAFall; 149 clips total |
| Own original recordings | 21 / 27 | 17 alerts over 7.9 min | First FALLING/FALLEN trigger; small, non-held-out set |

The public test split was viewed once during selection of the final rule, and the report discloses this. Dataset camera angles differ from a home installation; false alarms per hour and performance on a Raspberry Pi have not been established. See [`evaluation/results/dataset_results.md`](evaluation/results/dataset_results.md) and [`evaluation/results/own_results.md`](evaluation/results/own_results.md) for methods, missed clips, and limitations.

## Architecture

![System architecture from camera input through pose features and person-specific detection to dashboard, alerts, and clips](docs/assets/architecture.svg)

## Run locally

Use Python 3.12 or newer and install the pinned packages:

```bash
python -m pip install -r requirements.txt
python app/dashboard/app.py
```

Open `http://localhost:5000` or, from another device on the same trusted Wi-Fi, `http://<computer-LAN-IP>:5000`. The dashboard has **no login** and listens on all network interfaces. Keep it on a private trusted network; do not port-forward it or expose it to the internet.

Other entry points:

```bash
python scripts/run_detector.py       # OpenCV live view; Q/ESC stop, O = I'm OK, P = pause alerts
python scripts/pose_viewer.py         # pose/framing viewer without fall alerts
python tests/core/test_fall_detector.py # simulated detector tests; no camera needed
```

Each `tests/**/test_*.py` module is executable on its own; tests are plain functions called by that module's `main()`. Camera, sensitivity, room name, and alert recipients can be changed in the dashboard Settings page. Its local settings file is `app/dashboard/settings.json` and is git-ignored. The MediaPipe Lite model downloads automatically on first use when it is missing.

### Optional SMS configuration

SMS uses the TextBee Android gateway and requires internet access plus a configured Android phone. Copy `.env.example` to `.env`, then set `TEXTBEE_API_KEY` and `ALERT_TO` (comma-separated phone numbers) locally. Never commit or share `.env`. Without both values, alerts run in dry-run mode. A fall starts the local alarm; SMS is delayed for the configured confirmation window so it can be cancelled with **I'm OK**.

## Repository map

| Path | Responsibility |
|---|---|
| `app/dashboard/` | Flask routes, dashboard runner, templates, static assets, local results |
| `core/` | Camera, pose/quality, features, person tracking, fall state machine, alerts, clips, shared session |
| `evaluation/` | Dataset preparation, replay evaluators, checked-in reports |
| `scripts/` | CLI entry points, dataset utilities, test runner |
| `tests/` | Core, dashboard, and evaluation test modules |
| `datasets/` | Small annotations and split metadata; raw videos and generated CSVs are excluded |
| `docs/` | Project history, research, archived design notes, images |
| `experiments/archive/` | Preserved tracker experiment |

Each detection run writes JSON event/alert/clip metadata and short `.webm` clips under `experiments/runs/`. Full-run video is not recorded. Large datasets, model weights, secrets, and generated runs are excluded from Git.

## Deployment status

The project is developed on a laptop with a Raspberry Pi 5 as the intended target. Pi camera support exists through `picamera2`, but end-to-end Pi operation, frame rate, and clip playback remain unverified. Multi-person tracking is implemented; real multi-person and long-duration home-camera testing remain important next steps.
