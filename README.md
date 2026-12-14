# Elderly Fall Detection System

A real-time, camera-based fall detection system for elderly care that runs on a **Raspberry Pi 5**. It combines
**MediaPipe pose estimation** with a small **temporal convolutional network (TCN)** to recognise the moment a person
falls and while they stay on the ground. No wearable is needed. A confirmed fall raises a local alarm, can send an SMS
to caregivers, and saves a short video clip.

> **Safety notice:** This is a university final-year prototype, not a medical device or a substitute for
> supervision. It can miss falls and produce false alarms. Do not rely on it as the sole means of protection.

---

## Why This Matters

| The problem | The impact |
|---|---|
| About **842,000** people die from falls worldwide each year (WHO, 2023 estimate) | Falls are the **second-leading cause of unintentional injury deaths**, after road injuries |
| About **71%** of fall deaths are among adults **aged 60 and over** | Older people living alone may not be able to call for help after a fall |
| Many more falls need medical attention and cause lasting disability | The sooner help arrives, the better the outcome |

Source: [WHO fact sheet: Falls](https://www.who.int/news-room/fact-sheets/detail/falls) (accessed 14 December 2026).

This system watches a room with an ordinary camera and raises an alarm automatically, so help can be called even when
the person cannot do it themselves.

---

## How It Works

```mermaid
flowchart LR
    A[Camera<br/>Pi camera or USB] --> B[MediaPipe Pose Lite<br/>33 landmarks per person]
    B --> C[Person tracking<br/>P1, P2, ...]
    C --> D[Person check<br/>real body? torso visible,<br/>plausible proportions]
    D --> E[46 features per frame<br/>resampled to 20 Hz]
    E --> F[Hard-negative TCN<br/>32-frame window, 1.6 s<br/>ONNX, 0.14 ms]
    F --> G[Smoothing + confirmation<br/>EMA 0.65, p >= 0.92, 8 frames]
    G --> H{State}
    H -->|NORMAL| I[Monitoring]
    H -->|FALLING / FALLEN| J[Alarm, SMS countdown,<br/>event clip, dashboard]
```

1. **Pose:** MediaPipe Pose Landmarker Lite finds each person's 33 body landmarks.
2. **Tracking:** each skeleton is matched to a person id, so every person has their own detector.
3. **Person check:** a skeleton may only start an alarm if both shoulders and both hips are visible, limb lengths are
   humanly possible, and this holds in 6 of the last 10 frames. This is meant to stop fake skeletons fitted to a hand
   near the lens or a chair.
4. **Features:** 46 numbers per frame (below), resampled to 20 frames per second.
5. **Sequence model:** the TCN reads the last 32 frames (1.6 s) and outputs probabilities for NORMAL, FALLING, FALLEN.
6. **Confirmation:** the fall probability is smoothed; when it stays at or above 0.92 long enough to fill an 8-frame
   counter, the person enters FALLING and the alarm starts. FALLEN follows while they stay down.

### The 46 Extracted Features

| Group | Features | Count |
|---|---|---:|
| Joint positions | Nose, shoulders, elbows, wrists, hips, knees, ankles: x and y relative to the hip centre, scaled by torso length | 26 |
| Joint visibility | One flag per joint: was it reliably detected? | 13 |
| Hip height | Hip centre height in the image (0 top, 1 bottom) | 1 |
| Body angle | Hip-to-head angle from vertical (0 upright, 0.5 horizontal) | 1 |
| Hip drop | How far the hips dropped over the last second | 1 |
| Vertical speed | Hip speed up or down, per second | 1 |
| Width / height ratio | Body box shape (lying people are wide) | 1 |
| Hips above feet | Hip height above the ankles relative to leg length (about 1 standing, 0 lying) | 1 |
| Legs visible | Flag: knees and ankles detected | 1 |

### Feature Visualization: Normal vs Falling vs Fallen

![Posture feature distributions by state](docs/images/feature_distributions.png)

Fallen people have lower hips, a larger body angle, a wider body box and hips close to foot level. Normal activity
sits clearly apart on body angle and hips-above-feet, which is why these features carry most of the signal.

---

## Demo Results

Frames taken directly from the dashboard's own saved event clips (`experiments/runs/*/clips/`) during a live test
with a USB webcam on 14 December 2026.

### Person on the ground (FALLEN)

![FALLEN: lying on the floor next to the stool](docs/images/demo_fallen_1.jpg)

The person is lying on the floor: the orange skeleton and label mark FALLEN, and the SMS countdown has started
("press I'm OK" cancels it).

### A second fall (FALLEN)

![FALLEN: lying on the side](docs/images/demo_fallen_2.jpg)

In these runs the detector went from NORMAL straight to FALLEN once the person was lying still on the floor (the
sustained-FALLEN path), so no red FALLING frame was saved.

### No false alarm: sitting (NORMAL)

![NORMAL while sitting on a stool](docs/images/demo_normal_sitting.jpg)

Sitting stays NORMAL (green).

---

## Model Performance

### Overall Metrics

**Public held-out test set** (149 clips from UR Fall, Le2i and CAUCAFall, never used for training or tuning):

| Detector | Falls caught | Normal clips with a false alarm |
|---|---:|---:|
| Rule-based (previous version) | 79 / 88 (89.8%) | 7 / 61 (11.5%) |
| TCN, tuned | 79 / 88 (89.8%) | 3 / 61 (4.9%) |
| **Hard-negative TCN, tuned (default)** | **82 / 88 (93.2%)** | **1 / 61 (1.6%)** |

![Detector comparison on the public test set](docs/images/detector_comparison.png)

**Window level** (default model, 6,292 windows of the public test clips, before smoothing and confirmation):

| Metric | Value |
|---|---:|
| Accuracy | 88.7% |
| Macro F1 | 0.765 |
| ROC AUC, fall vs normal | 0.940 |
| ROC AUC, FALLEN | 0.962 |

**Own recordings** (13 videos, 27 falls, 7.9 minutes of normal activity; each video scored by a model that never saw it):

| Detector | Falls caught | False alarms per minute |
|---|---:|---:|
| Rule-based | 21 / 27 | 2.15 |
| TCN, untuned | 26 / 27 | 5.68 |
| **Hard-negative TCN, tuned (default)** | **20 / 27** | **1.39** |

The own clips also helped choose the thresholds, so these are validation results, not an independent test.

### Per-Class Performance

| Class | Precision | Recall | F1 | Windows |
|---|---:|---:|---:|---:|
| NORMAL | 0.932 | 0.943 | 0.937 | 4,463 |
| FALLING | 0.491 | 0.557 | 0.522 | 413 |
| FALLEN | 0.872 | 0.804 | 0.837 | 1,416 |

![Per-class precision, recall and F1](docs/images/per_class_metrics.png)

FALLING is the hardest class: it lasts under a second, and its exact start and end are hard to label. In practice this
matters less, because an alarm needs FALLING or FALLEN, and FALLEN is recognised well.

### Confusion Matrix

![Confusion matrix](docs/images/confusion_matrix.png)

### ROC Curves

![ROC curves](docs/images/roc_curves.png)

### Training Progress

![Training curves](docs/images/training_curves.png)

Loss and validation scores per epoch for the two training stages (re-run on CV fold 0 with the default model's
settings, on CPU, so the numbers differ slightly from the Colab run). Stage 2 repeats the "hard negatives" (normal windows that stage 1 mistook for falls) four times.

### Raspberry Pi 5 Performance

Measured on a Raspberry Pi 5 with `scripts/benchmark_pi5.py` on a recorded 720p video looped for 10 minutes
(a live Pi camera run has not been measured yet).

![Raspberry Pi 5 latency per stage](docs/images/pi5_latency.png)

| Measure | Result |
|---|---:|
| End-to-end frame rate | 17.4 FPS (17.8 first minute, 17.0 last minute) |
| Time per frame | 57.5 ms mean, 84.9 ms p95 |
| CPU | 157% for the process, 40% system-wide |
| RAM | 284 MB |
| Temperature | 56.9 °C average, 60.1 °C peak, no throttling |

Pose estimation takes about 95% of each frame; the TCN adds about 1 ms.

---

## Three Detection States

| State | Colour | Meaning | Action |
|---|---|---|---|
| **NORMAL** | Green | Standing, walking, sitting, bending | Monitoring |
| **FALLING** | Red | A fall is in progress | Alarm starts; SMS countdown (cancel with **I'm OK**) |
| **FALLEN** | Orange | Person is on the ground | Alarm continues with a timer; event clip saved |

---

## Tech Stack

| Component | Technology |
|---|---|
| Pose estimation | MediaPipe Pose Landmarker Lite |
| Sequence model | PyTorch TCN, exported to ONNX |
| Inference | ONNX Runtime (CPU, 2 threads) |
| Video | OpenCV, picamera2 on the Pi |
| Dashboard | Flask |
| SMS | TextBee Android gateway |
| Training | Google Colab (T4 GPU) |
| Hardware | Raspberry Pi 5 + Pi camera, or any PC with a USB webcam |

### Architecture Details

| | Hard-negative TCN (default) |
|---|---|
| Input | 32 frames x 46 features (1.6 s at 20 Hz) |
| Layers | 1x1 input convolution, 3 causal residual blocks (dilation 1, 2, 4, kernel 3), 2-layer head |
| Parameters | 34,843 |
| File | `models/fall_tcn_hn.onnx`, 151 KB |
| Speed | 0.136 ms per window |
| Loss | Focal loss (gamma 1.5) with class weights |
| Optimiser | AdamW, cosine learning rate, 30 epochs |
| Augmentation | Mirroring, ±10% scale, ±7° rotation, ±15% speed, noise, joint drop-out |
| Hard negatives | Second training stage with false-alarm look-alikes repeated 4x; fall class weights x0.85 |

---

## Dataset

| Dataset | Clips | Labels |
|---|---:|---|
| [UR Fall Detection](https://fenix.ur.edu.pl/mkepski/ds/uf.html) | 70 | Fall or daily activity per clip |
| Le2i Fall Detection | 127 | Annotated fall start and end frames |
| CAUCAFall | 100 | Fall or activity per clip |
| Own recordings | 13 videos (27 falls) | Marked fall times |

- **Public test:** 149 clips, the same set as the rule-based baseline, used only for final scoring.
- **Validation:** 5 folds. Each fold validates on 30 public-val clips plus a fold of own videos, split by video
  (StratifiedGroupKFold), so no recording appears in both training and validation.
- **Leakage checks** (`evaluation/verify_ml.py`) all pass: no clip is shared between splits and no training window is
  identical to a validation or test window.

---

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Zohaib-2005/elderly-fall-detection-tcn.git
cd elderly-fall-detection-tcn

# Install dependencies (Python 3.12 or newer)
python -m pip install -r requirements.txt
```

### Run the Dashboard

```bash
python app/dashboard/app.py
```

Open `http://localhost:5000` (or the address it prints from another device on the same Wi-Fi). On the **Live** page
choose **Pi camera** or **USB webcam** and press **Start**. The dashboard has no login: keep it on a private network.

### Options

| Where | Option | Values |
|---|---|---|
| Settings page | Fall detector | ML model (default) or Rule-based (fallback) |
| Settings page | Sensitivity | Low (0.95 / 10 frames), Medium (0.92 / 8, default), High (0.86 / 8) |
| Settings page | Room name, caregiver phones, camera index | |
| Command line | `python scripts/run_detector.py [--detector rule]` | Simple window; Q stop, O "I'm OK", P pause alerts |
| Command line | `python scripts/benchmark_pi5.py --camera-type pi --duration 600` | Pi 5 speed test |
| Command line | `python scripts/record_raw.py --name <label> --seconds 30` | Record raw test clips |

For SMS, copy `.env.example` to `.env` and set `TEXTBEE_API_KEY` and `ALERT_TO`. Without them, alerts run in dry-run mode.

### Output

Each run writes to `experiments/runs/run_YYYYMMDD_HHMMSS/`:

```text
alerts.json        # every alert, SMS status and "I'm OK" cancellations
fall_events.json   # one entry per detected fall: person, frame, time, confidence, reason
clips.json         # saved clips
clips/clip_*.webm  # a few seconds of video around each fall
```

### Reproducing the Models

```bash
python scripts/prepare_sequences.py      # pose tracks and labelled windows (needs the raw videos)
python scripts/train_models.py --archs TCN --hard-negatives 4 --pos-weight-scale 0.85 --tag hn \
    --folds-from models/cv_results_run2.json
python scripts/tune_ml_thresholds.py --grid recovery --oof models/oof_logits_hn.npz --archs TCN_HN --tag recovery
python evaluation/evaluate_ml.py --model models/fall_tcn_hn.onnx --preset models/tuned_presets_recovery.json
python evaluation/make_readme_figures.py # the charts in this README
```

---

## Project Structure

```text
elderly-fall-detection/
├── app/dashboard/            # Flask dashboard: live view, history, results, settings
├── core/
│   ├── pose.py               # MediaPipe Pose Landmarker
│   ├── person_tracker.py     # per-person ids
│   ├── person_monitor.py     # one detector per tracked person
│   ├── person_validity.py    # person check (fake skeletons)
│   ├── features.py           # posture features
│   ├── ml_features.py        # 46-feature vector
│   ├── ml_fall_detector.py   # ONNX TCN + smoothing + state machine (default)
│   ├── fall_detector.py      # rule-based detector (fallback)
│   ├── alerts.py             # alarm, SMS, "I'm OK"
│   ├── clip_recorder.py      # event clips
│   └── session.py            # shared detection loop
├── scripts/
│   ├── run_detector.py       # command-line entry point
│   ├── prepare_sequences.py  # tracks + labelled windows
│   ├── train_models.py       # TCN/GRU training, cross-validation, hard negatives, ONNX export
│   ├── tune_ml_thresholds.py # threshold tuning on validation folds only
│   ├── benchmark_pi5.py      # Raspberry Pi 5 speed test
│   └── record_raw.py         # raw clip recorder
├── evaluation/               # replay evaluators, leakage checks, audits, results/
├── models/                   # fall_tcn_hn.onnx (default), other models, CV results, tuned presets
├── experiments/              # diagnostics and benchmarks
├── tests/                    # 14 modules, 219 tests
├── datasets/                 # splits and annotations (raw videos are not committed)
└── docs/images/              # README figures
```

---

## Key Features

- **No wearable device needed:** works with a Pi camera or any USB webcam.
- **Multi-person tracking:** every person gets their own id and their own fall detector.
- **Three-state detection:** NORMAL, FALLING (in progress) and FALLEN (on the ground).
- **Fake-skeleton filter:** skeletons without a visible torso or with impossible proportions (e.g. fitted to a hand
  or a chair) cannot start an alarm. It cost no falls in testing; it has not yet been tested on recorded hand/chair footage.
- **Runs on a Raspberry Pi 5:** 17.4 FPS end to end; the TCN takes about 1 ms.
- **Low false alarms:** 1 of 61 normal public test clips; everyday movement such as sitting and bending stays NORMAL.
- **Caregiver alerts:** local alarm, SMS with an "I'm OK" cancel window, and saved event clips.
- **Web dashboard:** live view, history, results and settings from any device on the same Wi-Fi.
- **Rule-based fallback:** the original detector can be selected in Settings.
- **Tested:** 219 tests across 14 modules, plus leakage and model-loading checks.

---

## Testing

```bash
python tests/core/test_ml_fall_detector.py   # every test module runs on its own
python evaluation/verify_ml.py               # leakage + ONNX loading checks
```

All 14 test modules (219 tests) pass. They use fakes, so no camera, model download, web server or SMS is needed.

---

## Using Existing CCTV Cameras

Most DVRs and NVRs stream each camera over the network as an RTSP link. A Pi on the same network can read a camera's
**sub-stream** (lower resolution, lighter for the Pi) while the CCTV keeps recording. One Pi 5 handles about **one
camera** in real time. RTSP input is not built into the app yet, and high ceiling-corner camera angles are untested.

---

## Limitations & Future Work

### Current Limitations

- **Small own dataset:** 13 videos, 27 falls and 7.9 minutes of normal activity; false alarms per hour of real home
  use are unknown.
- **Slow falls:** slow chair slides and forward falls are the weakest cases (most of the 7 missed own falls).
- **Lying already on the floor:** the model detects the falling motion, so lying down slowly is not alarmed; with a
  low camera, the pose model can also lose a person lying on the floor.
- **Camera angle:** trained mostly on side views at about chest height; ceiling-mounted angles are untested.
- **Dataset caveats:** CAUCAFall subjects appear in both training and test (different videos), and URFD/CAUCAFall
  fall times are estimated, since those datasets have no frame labels.
- **Pi deployment:** live Pi camera performance, long multi-person sessions and the SMS path on the Pi still need testing.

### Future Improvements

- Record more slow and forward falls, and longer normal-activity sessions at home.
- A long-lie alert for someone who stays on the floor (implemented in `MLFallDetector(long_lie_s=...)`, off until
  validated).
- A pose model that handles lying people better, and a recommended camera mount (1.5–2 m high, angled down).
- RTSP input for existing CCTV cameras.

---

## Acknowledgments

- [UR Fall Detection Dataset](https://fenix.ur.edu.pl/mkepski/ds/uf.html), University of Rzeszów
- Le2i Fall Detection Dataset
- CAUCAFall dataset
- [Google MediaPipe](https://developers.google.com/mediapipe)
