# Code map

Paths and line references reflect the feature-oriented repository layout. Read `PROGRESS.md` first for status, limitations, and next steps. Large model/data/run artifacts are intentionally excluded from this map.

## Runtime flow

```text
scripts/run_detector.py ───────────────┐
                                       ├─> core.session.DetectionSession.step()
app/dashboard/app.py -> runner.py ─────┘     camera -> pose -> quality/features
                                                  -> PersonMonitor / PersonTracker
                                                  -> FallDetector per person
                                                  -> AlertManager + ClipRecorder
                                                  -> visualization / event records
```

Both front ends share the same per-frame pipeline; the CLI adds OpenCV controls and the dashboard adds Flask routes, MJPEG streaming, and settings/history pages.

## Core (`core/`)

- `config.py`: shared camera/model/tracker constants and repository/model/output paths.
- `camera.py`: `PiCamera` (17), `pi_camera_available()` (39), `open_camera()` (43); USB or optional `picamera2`.
- `pose.py`: `ensure_model()` (17), `create_landmarker()` (52), MediaPipe image conversion (73).
- `landmark_quality.py`: landmark validity helpers (16–50), `assess_pose()` (74).
- `features.py`: `RealtimeFeatureCalculator` (11); tracks hip history and produces normalized body angle, per-frame velocity, hip drop, aspect ratio, hips-above-feet, and quality.
- `person_tracker.py`: `skeleton_box()` (42), `suppress_duplicates()` (58), `PersonTracker` (120); greedy association, short-gap relinking, stable internal IDs, user-facing labels.
- `person_monitor.py`: `PersonMonitor` (60), `update()` (87); per-person features and detector state; exposes current labels and down states.
- `fall_detector.py`: `FallState` (76), `FallDetector` (83), `process_frame()` (167), `tune_sensitivity()` (379); NORMAL/FALLING/FALLEN transitions. Current detector thresholds and rule history are documented in the module; evaluation evidence is in `evaluation/results/`.
- `alerts.py`: `AlertManager` (92); per-person alert transitions, cancellation/got-up handling, pause, alarm, SMS send/status, and JSON log. `load_env()` (70) reads the ignored `.env` only when explicitly called by runtime entry points.
- `clip_recorder.py`: `ClipRecorder` (35); bounded-duration pre/post-roll fall clips with a background writer.
- `visualization.py`: pose labels, fall banner, HUD, and status tags (19–99).
- `session.py`: `DetectionSession` (69), `open()` (89), `step()` (109), `close()` (225), `run_session()` (261); shared camera-to-output pipeline and safe shutdown.

## Application and tools

- `app/dashboard/app.py`: `create_app()` (59) serves Live, History, Results, Settings, MJPEG, clips, and JSON APIs; `main()` (196) starts the unauthenticated development server on `0.0.0.0:5000`.
- `app/dashboard/runner.py`: `DetectorRunner` (37) owns the detection thread and passes frames/status to the Flask app.
- `app/dashboard/store.py`: settings validation/persistence (42–79), history aggregation (88), results loading (122).
- `scripts/run_detector.py`: developer CLI around `DetectionSession`; Q/ESC stop, O cancels a pending SMS, P pauses alerts.
- `scripts/pose_viewer.py`: pose/framing-only camera viewer.
- `scripts/download_*.py`, `scripts/augment_own.py`: dataset acquisition and offline augmentation; Le2i argument parsing is contained in `main()`.
- `evaluation/prepare_dataset.py`: replays clips through the live pose/monitor pipeline into per-frame CSVs.
- `evaluation/evaluate.py`: split management, pipeline replay, clip scoring, threshold sweep, and report generation.
- `evaluation/evaluate_own.py`, `evaluation/evaluate_got_up.py`: own-recording and SMS-cancellation replays.
- `evaluation/results/`: dataset, own-clip, and got-up evaluation reports.

## Tests

Self-running plain-function test modules are grouped under `tests/core/`, `tests/dashboard/`, and `tests/evaluation/`. Run a module directly from the repository root; the tests use fakes/temp directories and do not require a live camera, model download, SMS, or dashboard server.

## Known limitations

- Dataset results are clip-level and do not establish event-time accuracy or false alarms per hour. The report discloses that the held-out split was viewed once during rule selection.
- Camera angle and framing affect normalized image-space features; own-camera false alarms remain too frequent for unattended use.
- Pi performance, multi-person real-world behavior, SMS delivery reliability, and VP80 playback on the Pi are not verified.
- Dashboard has no authentication; expose it only to a trusted private network.

## ML detector additions (2026-12-13)

- `core/ml_features.py`: 46-feature vector per frame (13 joints relative to hip + visibility, 7 posture values), resampling to 20 Hz.
- `core/ml_fall_detector.py`: `MLFallDetector` (ONNX, rolling buffer, EMA, NORMAL/FALLING/FALLEN state machine, `alarm_on`, `recovery_check`); `DEFAULT_ONNX_PATH` = `models/fall_tcn_hn.onnx`; `ML_TUNED_PRESETS` by sensitivity.
- `core/person_monitor.py`: `PersonMonitor(detector_type='ml'|'rule')`, default `ml` with the tuned preset; falls back to rule if the model file is missing.
- `app/dashboard/store.py`: `detector` setting (`ml` default, `rule` fallback) used by `runner.py` and `scripts/run_detector.py`.
- `scripts/prepare_sequences.py` (tracks + windows), `scripts/train_models.py` (TCN/GRU CV, hard negatives, ONNX export), `scripts/tune_ml_thresholds.py` (validation-only threshold sweep), `scripts/benchmark_pi5.py` (end-to-end FPS/latency/temperature).
- `evaluation/evaluate_ml.py` (public test + own vs rule, `--model`/`--preset`), `evaluation/verify_ml.py` (leakage + ONNX loading checks), `evaluation/own_fall_peaks.py` (per-fall out-of-fold probabilities).
