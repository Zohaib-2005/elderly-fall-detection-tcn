# Elderly Fall Detection

A camera-based fall detector for elderly care, built for a Raspberry Pi 5. MediaPipe Pose turns each camera frame
into body keypoints; a small **temporal convolutional network (TCN)** reads the last 1.6 seconds of each person's
posture and classifies it as **NORMAL → FALLING → FALLEN**. A confirmed fall raises a local alarm, can send an SMS
to caregivers, and saves a short clip. The original rule-based detector is kept as a fallback.

> **Safety notice:** This is a university final-year prototype, not a medical device or a substitute for
> supervision. It can miss falls and produce false alarms. Do not rely on it as the sole means of protection.

## Headline results

On a 149-clip public test set that was never used for training or tuning (UR Fall, Le2i, CAUCAFall):

| Detector | Falls caught | Normal clips with a false alarm |
|---|---:|---:|
| Rule-based (previous version) | 79 / 88 (89.8%) | 7 / 61 (11.5%) |
| TCN, tuned | 79 / 88 (89.8%) | 3 / 61 (4.9%) |
| **Hard-negative TCN, tuned (default)** | **82 / 88 (93.2%)** | **1 / 61 (1.6%)** |

On a Raspberry Pi 5 the full pipeline runs at **17.4 FPS** on a 720p video, with the TCN taking about 1 ms per frame
(details below).

## Dashboard preview

| Live view (camera stopped) | Held-out evaluation results |
|---|---|
| ![Dashboard Live page showing its camera-off placeholder](docs/assets/dashboard-live-camera-off.png) | ![Dashboard results page showing measured fall detection and false-alarm rates](docs/assets/dashboard-results.png) |

The screenshots are real dashboard pages rendered with a stopped runner (no live recording). The results page shows
the earlier rule-based evaluation.

## How it works

![System architecture from camera input through pose features and person-specific detection to dashboard, alerts, and clips](docs/assets/architecture.svg)

1. **Pose:** MediaPipe Pose Landmarker Lite finds up to several people per frame (33 landmarks each).
2. **Tracking:** each skeleton is matched to a person id, so every person gets their own detector.
3. **Features (46 per frame):** 13 joints (nose, shoulders, elbows, wrists, hips, knees, ankles) as x/y relative to the
   hip centre, scaled by torso length, plus a visibility flag each (39 values); and 7 posture values: hip height,
   body angle, hip drop, vertical hip speed, body width-to-height ratio, hips above feet, legs visible.
4. **Sequence model:** features are resampled to 20 Hz; the TCN reads a 32-frame window (1.6 s) and outputs
   probabilities for NORMAL, FALLING and FALLEN.
5. **Person check:** a skeleton may only start an alarm if both shoulders and both hips are visible, limb lengths
   are humanly possible, and this holds in 6 of the last 10 frames. This stops fake skeletons that MediaPipe fits
   to a hand near the lens or a chair. It is always on and cost no falls on validation.
6. **Alarm logic:** the probability of falling (FALLING + FALLEN) is smoothed (EMA 0.65). When it stays at or above
   0.92 long enough to fill an 8-frame confirmation counter, the person enters FALLING and the alarm starts.
   FALLEN is confirmed while they stay down; standing up again returns them to NORMAL.

### Three states

| State | Meaning | Action |
|---|---|---|
| NORMAL | Standing, walking, sitting, bending | Monitoring |
| FALLING | A fall is in progress | Local alarm starts; SMS countdown (cancel with **I'm OK**) |
| FALLEN | Person is on the ground | Alarm continues; event clip saved |

### Model

| | Hard-negative TCN (default) |
|---|---|
| Layers | 1x1 input conv, 3 causal residual blocks (dilation 1, 2, 4, kernel 3), 2-layer head |
| Parameters | 34,843 |
| ONNX file | `models/fall_tcn_hn.onnx`, 151 KB |
| Inference | 0.136 ms per window (ONNX Runtime, CPU, 2 threads) |
| Training | focal loss (gamma 1.5), class weights, AdamW, 30 epochs; mirror, scale, rotation, speed and noise augmentation |
| Hard negatives | normal windows the first model scored as a fall (P >= 0.5) repeated 4x in a second training stage; fall class weights x0.85 |

## Data and evaluation method

| Dataset | Clips used | Labels |
|---|---:|---|
| [UR Fall Detection](https://fenix.ur.edu.pl/mkepski/ds/uf.html) | 70 | fall / daily activity per clip |
| Le2i | 127 | annotated fall start and end frames |
| CAUCAFall | 100 | fall / activity per clip |
| Own recordings | 13 videos, 27 falls, 7.9 min of normal activity | marked fall times |

- **Public test (149 clips)** is fixed and identical to the rule-based baseline's test set. It was used only to score
  final models, never to train or tune them.
- **Validation:** 5 folds. Each fold validates on 30 public-val clips plus a fold of own videos, split with
  StratifiedGroupKFold by video, so no recording contributes frames to both training and validation. Each own fall is
  therefore scored by a model that never saw its video.
- **Leakage checks** (`evaluation/verify_ml.py`): train/val/test share no clip; the 5 folds cover all 13 own videos
  exactly once; no training window is byte-identical to any validation or test window. All checks pass.
- **Alarm thresholds** were chosen on the validation folds only (`scripts/tune_ml_thresholds.py`, 343 settings per
  model), maximising F1 while keeping false alarms below the rule-based baseline.

## Results

### Public test set, by dataset

| Dataset | Rule-based falls | Rule-based false-alarm clips | Hard-negative TCN falls | Hard-negative TCN false-alarm clips |
|---|---:|---:|---:|---:|
| URFD | 12 / 15 | 3 / 20 | 14 / 15 | 0 / 20 |
| Le2i | 44 / 48 | 0 / 16 | 44 / 48 | 0 / 16 |
| CAUCAFall | 23 / 25 | 4 / 25 | 24 / 25 | 1 / 25 |
| **All** | **79 / 88** | **7 / 61** | **82 / 88** | **1 / 61** |

### Own recordings (out-of-fold)

| Detector | Falls caught | False alarms per minute of normal activity |
|---|---:|---:|
| Rule-based | 21 / 27 | 2.15 |
| TCN, untuned | 26 / 27 | 5.68 |
| TCN, tuned | 18 / 27 | 1.39 |
| **Hard-negative TCN, tuned (default)** | **20 / 27** | **1.39** |

The own clips were also used to choose the thresholds, so the tuned own numbers are validation results, not an
independent test.

### Model development

| Model (untuned, 5-fold CV) | Params | Macro F1 | Fall F1 | Fall recall | False alarms / min |
|---|---:|---:|---:|---:|---:|
| TCN | 34,843 | 0.717 | 0.782 | 99.1% | 4.60 |
| GRU (2 layers) | 29,695 | 0.715 | 0.778 | 98.3% | 4.37 |
| Hard-negative TCN | 34,843 | 0.731 | 0.801 | 97.4% | 4.04 |

Without tuned thresholds both models caught nearly every fall but alarmed on about half of normal public clips, which
is why the alarm thresholds were tuned. After tuning, the TCN outperformed the GRU on the public test (79/88 vs 69/88
falls at similar false-alarm rates) and was kept; hard-negative training then improved it further.

### Threshold and confirmation experiment (validation folds)

| Setting | Own falls | Own false alarms / min | Public-val normal clips alarmed | F1 |
|---|---:|---:|---:|---:|
| 0.92 / 8 frames (default) | 20 / 27 | 1.39 | 6 / 60 | 0.811 |
| 0.92 / 6 frames | 20 / 27 | 1.52 | 7 / 60 | 0.810 |
| 0.92 / 5 frames | 20 / 27 | 1.52 | 8 / 60 | 0.803 |
| 0.90 / 8 frames | 21 / 27 | 1.39 | 7 / 60 | 0.814 |

Fewer confirmation frames added false alarms without catching more own falls.

### Sensitivity settings

| Setting | Threshold / frames | Own falls | Own false alarms / min | Public-val normal clips alarmed |
|---|---|---:|---:|---:|
| Low | 0.95 / 10 | 18 / 27 | 1.39 | 4 / 60 |
| Medium (default) | 0.92 / 8 | 20 / 27 | 1.39 | 6 / 60 |
| High | 0.86 / 8 | 21 / 27 | 1.64 | 7 / 60 |

These are validation numbers; only Medium has been scored on the public test.

### What the model still misses

An audit of the 7 missed own falls (`evaluation/audit_missed_falls.py`) found: 4 where the model never became
confident enough (peaks 0.84–0.93, mostly slow chair slides and forward falls), 2 where it was above the threshold for
only 2 frames, and 1 that alarmed 3.6 s before its marked time (outside the scoring window). Pose drop-outs or the
person being split into several tracks contributed in 3 of them. More recordings of slow chair slides and forward falls
are the clearest next step.

## Raspberry Pi 5 performance

Measured on a Raspberry Pi 5 on 13 December 2026 with `scripts/benchmark_pi5.py`, using a recorded 720p video
(`own_fall_left_1.mp4`) looped for 10 minutes. A live Pi camera run has not been measured yet.

| Measure | Result |
|---|---:|
| End-to-end frame rate | 17.4 FPS (17.8 first minute, 17.0 last minute) |
| Time per frame | 57.5 ms mean, 84.9 ms p95 |
| MediaPipe pose | 54.4 ms (about 95% of each frame) |
| Tracking + features + TCN | about 1.0 ms |
| Video read | 2.1 ms |
| CPU | 157% for the process, 40% system-wide |
| RAM | 284 MB |
| Temperature | 56.9 °C average, 60.1 °C peak, no throttling |

Pose estimation is the bottleneck; the TCN adds almost nothing.

## Testing

All 14 test modules (218 tests) pass. They use fakes, so no camera, model download, web server or SMS is needed.

| Module | Tests |
|---|---:|
| `tests/core/test_alerts.py` | 41 |
| `tests/core/test_fall_detector.py` (rule-based fallback) | 21 |
| `tests/core/test_person_monitor.py` | 19 |
| `tests/core/test_person_tracker.py` | 19 |
| `tests/core/test_session.py` | 19 |
| `tests/core/test_clip_recorder.py` | 17 |
| `tests/core/test_features.py` | 9 |
| `tests/core/test_ml_fall_detector.py` | 6 |
| `tests/dashboard/test_dashboard_store.py` | 16 |
| `tests/dashboard/test_dashboard.py` | 14 |
| `tests/dashboard/test_dashboard_runner.py` | 14 |
| `tests/evaluation/test_evaluate.py` | 11 |
| `tests/evaluation/test_evaluate_own.py` | 8 |
| `tests/evaluation/test_evaluate_got_up.py` | 4 |

```bash
python tests/core/test_ml_fall_detector.py   # any module runs on its own
python evaluation/verify_ml.py               # leakage + ONNX loading checks
```

## Quick start

Python 3.12 or newer:

```bash
python -m pip install -r requirements.txt
python app/dashboard/app.py
```

Open `http://localhost:5000`, or `http://<computer-LAN-IP>:5000` from another device on the same trusted Wi-Fi. The
dashboard has **no login** and listens on all interfaces: keep it on a private network and never port-forward it.

```bash
python scripts/run_detector.py                  # OpenCV live view; Q/ESC stop, O = I'm OK, P = pause alerts
python scripts/run_detector.py --detector rule  # use the rule-based fallback
python scripts/benchmark_pi5.py --camera-type pi --duration 600   # Pi 5 benchmark
```

The detector (ML model or rule-based), sensitivity, camera, room name and caregiver phones are set on the dashboard
Settings page (`app/dashboard/settings.json`, git-ignored). The MediaPipe model downloads on first use.

### Optional SMS

SMS uses the TextBee Android gateway (internet and a configured Android phone needed). Copy `.env.example` to `.env`
and set `TEXTBEE_API_KEY` and `ALERT_TO`. Never commit `.env`. Without them, alerts run in dry-run mode.

### Reproducing the models

```bash
python scripts/prepare_sequences.py      # pose tracks + labelled windows (needs the raw videos)
python scripts/train_models.py --archs TCN --hard-negatives 4 --pos-weight-scale 0.85 --tag hn \
    --folds-from models/cv_results_run2.json
python scripts/tune_ml_thresholds.py --grid recovery --oof models/oof_logits_hn.npz --archs TCN_HN --tag recovery
python evaluation/evaluate_ml.py --model models/fall_tcn_hn.onnx --preset models/tuned_presets_recovery.json
```

Training was run on Google Colab (T4 GPU); `scripts/train_models.py` also runs on CPU.

## Using existing CCTV cameras

The Pi can sit beside an existing CCTV system instead of using its own camera. Most DVRs (analog cameras) and NVRs
(IP cameras) stream each camera over the network as an RTSP link. Connect the Pi to the same network, preferably by
Ethernet, and point it at a camera's **sub-stream** (lower resolution, lighter for the Pi). The CCTV keeps recording
as normal. From the benchmark above, one Pi 5 handles about **one camera** in real time.

The model was trained mostly on side views at about chest height. High ceiling-corner CCTV angles may reduce
accuracy, so test with the real cameras before relying on them. RTSP input is not built into the app yet.

## Repository map

| Path | Responsibility |
|---|---|
| `core/` | Camera, pose, features (`ml_features.py`), tracking, ML detector (`ml_fall_detector.py`), rule detector, alerts, clips, session |
| `app/dashboard/` | Flask dashboard, runner, templates, settings |
| `scripts/` | CLI, training (`train_models.py`), tuning (`tune_ml_thresholds.py`), data prep, Pi benchmark |
| `evaluation/` | Replay evaluators, leakage checks, audits, reports in `evaluation/results/` |
| `models/` | ONNX models, checkpoints, CV results, tuned presets |
| `experiments/` | Diagnostics (missed-fall audit, threshold experiment, benchmarks) |
| `tests/` | Core, dashboard and evaluation tests |
| `datasets/` | Splits and annotations; raw videos and processed data are not committed |

## Limitations and next steps

- Own data is small (13 videos, 27 falls, 7.9 normal minutes); false alarms per hour of real home use are unknown.
- CAUCAFall subjects appear in both training and test (different videos), so CAUCAFall results may be optimistic.
- URFD and CAUCAFall fall times are estimated from posture, since they have no frame labels.
- Slow chair slides and forward falls are the weakest cases; more recordings are needed.
- Only one camera angle has been tested; ceiling-mounted CCTV angles are untested.
- Live Pi camera performance, long multi-person sessions and the SMS path on the Pi still need to be verified.
- Someone who lies down slowly or is already on the floor is not alarmed: the model detects the falling motion.
  A long-lie rule exists in `MLFallDetector(long_lie_s=...)` but is off, because in live tests the pose model often
  lost people lying on the floor at low camera heights (future work: higher camera mount, pose model for lying people).
- A person-detector gate (EfficientDet-Lite0) was tested to block fake skeletons and removed: it missed people
  mid-fall and lying down (17 instead of 19 own falls) and cost 73-90 ms per call.

## Acknowledgments

UR Fall Detection Dataset (University of Rzeszów), Le2i Fall Detection Dataset, CAUCAFall, and Google MediaPipe.
