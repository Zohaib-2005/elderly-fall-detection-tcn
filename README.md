# Elderly Fall Detection System (FYP)

A camera-based fall detector for elderly people. A webcam feeds MediaPipe Pose Landmarker, posture features go into a rule-based state machine (NORMAL → FALLING → FALLEN), and a confirmed fall raises an alarm and an SMS/WhatsApp alert. Developed on a Windows laptop; the final target is a Raspberry Pi 5.

## Run

From the project root:

```
python phase7_dashboard\app.py                                 # web dashboard: open http://<laptop LAN IP>:5000 on a phone on the same WiFi
python phase5_fall_detection_system\main.py                    # developer CLI: OpenCV window (Q / ESC stop, O "I'm OK", P pause alerts 15 min)
python phase1_mediapipe_pose\main.py                           # pose tracking only (check framing)
python phase5_fall_detection_system\tests\test_fall_classifier.py   # detector tests, no camera
python phase2_feature_extraction\feature_engineering.py        # feature calculator self-test
```

Install: `pip install -r requirements.txt`.

SMS alerts are sent from an Android phone's own SIM by the open-source [textbee](https://github.com/vernu/textbee) app, through textbee's cloud API (needs internet on the laptop/Pi and the phone). Copy `.env.example` to `.env` and set `TEXTBEE_API_KEY` (from the textbee dashboard) and `ALERT_TO` (comma-separated numbers). `.env` is git-ignored; without it the alert system runs in dry-run mode. The dashboard has no login (anyone on the same network can open it), so run it only on a private home WiFi or hotspot. Camera, sensitivity, room name and caregiver phones are set on the dashboard's Settings page (`phase7_dashboard/settings.json`, git-ignored; used by the CLI too).

Each run writes `experiments/runs/run_<date>_<time>/`: `alerts.json`, `fall_events.json`, `clips.json` and short fall clips `clips/clip_*.webm` (about 3 s before to 3 s after a fall). There is no full-run video any more.

## Layout

| Folder | Contents | Status |
|---|---|---|
| `phase1_mediapipe_pose/` | camera, MediaPipe setup, landmark quality checks, shared `config.py`, MediaPipe models | working |
| `phase2_feature_extraction/` | live feature calculator (`feature_engineering.py`) | working |
| `phase3_dataset_preparation/` | `prepare_dataset.py`: runs the live pipeline over dataset clips → per-frame CSVs | working |
| `phase4_model_training/` | `evaluate.py` / `evaluate_own.py`: replay, threshold sweep, measured confidence; reports in `results/` (no ML model: rules won) | working |
| `phase5_fall_detection_system/` | live system: tracker, rule-based classifier, alerts, `DetectionSession` (per-frame loop), fall-clip recorder, CLI, tests | working |
| `phase7_dashboard/` | Flask web dashboard (no login): Live (feed, Start/Stop, I'm OK, test SMS), History (alerts + clips), Results, Settings | working, live phone test pending |
| `datasets/` | download/augment scripts, `own_fall_times.json`; `raw/urfd/` (UR Fall), `processed/` (CSVs), `splits/`. Le2i, CAUCAFall and our own recordings (13 originals + augmented copies) are on `E:/fall_datasets/` (too big for C:). The live system needs no dataset; the CSVs + `own_fall_times.json` + `splits/` are enough to reproduce the reports | |
| `docs/` | `PROJECT_HISTORY.md` (what was tried, what failed, results), design specs and plans | |
| `experiments/runs/` | recorded live runs | |
| `tasks/` | working task notes | |

Raspberry Pi deployment (phase 6) is not started yet; `phase1_mediapipe_pose/camera.py` already uses picamera2 when it is installed.

See `docs/PROJECT_HISTORY.md` for the project story, `PROGRESS.md` for status and next steps, and `CODEGRAPH.md` for the code map.
