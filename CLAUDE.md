# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Final Year Project: a camera-based fall detector for elderly people. A webcam feeds MediaPipe Pose Landmarker, posture features go into a rule-based state machine, and a confirmed fall should raise an alarm and an SMS/WhatsApp alert. Development happens on a Windows laptop; the final target is a Raspberry Pi 5, so keep the per-frame pipeline light and check FPS after pipeline changes.

## Session rules

- **Start of every session:** read `PROGRESS.md` (phase status, known issues, next steps, task log) and `CODEGRAPH.md` (code map with functions, imports and known defects) first, instead of exploring the folder. Then open only the files the task needs.
- **Never read** `.venv*/`, `.dist/`, `*.task` (MediaPipe weights), `datasets/raw/`, `experiments/runs/`, `*.mp4` videos or large CSVs such as `phase1_mediapipe_pose/outputs/pose_diagnostics.csv` (16 MB).
- **After every task:** update `PROGRESS.md` (phase status, known issues, next steps, and a dated line in the task log). If code changed, refresh the affected sections of `CODEGRAPH.md` (files, line numbers, imports, defects).
- Ask before deleting anything or pushing.

## Coding guidelines (Karpathy)

These bias toward caution over speed; use judgment on trivial tasks.

1. **Think before coding.** Don't assume, don't hide confusion, surface tradeoffs. State assumptions explicitly and ask when uncertain. If several interpretations exist, present them instead of picking silently. If a simpler approach exists, say so and push back when warranted. If something is unclear, stop, name what is confusing and ask.
2. **Simplicity first.** Write the minimum code that solves the problem, nothing speculative: no features beyond the request, no abstractions for single-use code, no unrequested configurability, no error handling for impossible cases. If 200 lines could be 50, rewrite it. Would a senior engineer call it overcomplicated? Then simplify.
3. **Surgical changes.** Touch only what you must and clean up only your own mess. Don't "improve" adjacent code, comments or formatting, don't refactor what isn't broken, and match the existing style. Mention unrelated dead code instead of deleting it. Remove imports, variables or functions that your own change made unused, but leave pre-existing dead code unless asked. Every changed line should trace to the request.
4. **Goal-driven execution.** Turn tasks into verifiable goals ("fix the bug" → write a test that reproduces it, then make it pass; "refactor X" → tests pass before and after). For multi-step tasks, state a brief plan where each step has a `verify:` check, and loop until the checks pass.

## Commands

Run everything from the project root (`C:\Users\faaaaast\elderly_falldetection_system`). Entry scripts insert the project root into `sys.path`; modules use absolute imports such as `from phase1_mediapipe_pose.config import ...`. There are no `__init__.py` files (namespace packages).

Use the system `python` (3.14, with cv2 and mediapipe installed). There is no venv yet. `requirements.txt` pins the working versions.

```bash
python phase7_dashboard\app.py                                     # web dashboard (no login; private WiFi only), opens on http://<LAN IP>:5000
python phase5_fall_detection_system\main.py                        # developer CLI: live webcam + fall detection + alerts. Q/ESC stop, O "I'm OK", P pause
python phase1_mediapipe_pose\main.py                               # pose-only viewer (framing check)
python phase5_fall_detection_system\tests\test_fall_classifier.py  # detector tests on simulated values, no camera
# other tests (fakes only, no camera/model/server/SMS): phase5_fall_detection_system\tests\test_{alert_system,clip_recorder,detection_session,person_monitor,person_tracker,feature_engineering}.py,
# phase7_dashboard\tests\test_{app,runner,store}.py, phase4_model_training\tests\test_{evaluate,evaluate_own,evaluate_got_up}.py
python phase5_fall_detection_system\fall_classifier.py             # detector smoke test
python phase2_feature_extraction\feature_engineering.py            # feature calculator self-test with mock landmarks
python -m phase5_fall_detection_system.alert_system                # one test alert (reads .env; dry-run without TEXTBEE_API_KEY / ALERT_TO)
```

Tests are plain functions with asserts called from `main()`; there is no pytest config. To run one test: `python -c "import sys; sys.path.insert(0,'phase5_fall_detection_system/tests'); import test_fall_classifier as t; t.test_rapid_fall()"`.

Each live run writes to `experiments/runs/run_YYYYMMDD_HHMMSS/`: `alerts.json`, `fall_events.json`, `clips.json` and short fall clips `clips/clip_*.webm` (no full-run video). Camera index, resolution, model path and output root are constants in `phase1_mediapipe_pose/config.py` (`MODEL_PATH` → `phase1_mediapipe_pose/models/pose_landmarker_lite.task`, auto-downloaded if missing).

## Layout

Folder phase numbers follow the planned project structure, not the roadmap numbers in `PROGRESS.md`.

- `phase1_mediapipe_pose/`: `config.py` (shared constants), `camera.py`, `pose_detector.py` (model + landmarker), `pose_diagnostics.py` (landmark quality), pose-only `main.py`, `models/`, `outputs/`.
- `phase2_feature_extraction/`: `feature_engineering.py` (live features).
- `phase3_dataset_preparation/prepare_dataset.py` (dataset clips → per-frame CSVs), `phase4_model_training/` (`evaluate.py`, `evaluate_own.py`, `evaluate_got_up.py`, `results/`, `tests/`). `phase6_raspberry_pi/` does not exist yet.
- `phase5_fall_detection_system/`: `detection_session.py` (per-frame loop), `main.py` (CLI), `drawing.py`, `clip_recorder.py`, `person_tracker.py`, `person_monitor.py`, `fall_classifier.py`, `alert_system.py`, `tests/`.
- `phase7_dashboard/`: Flask web dashboard — `app.py` (routes), `runner.py` (detection thread), `store.py` (settings/history files), `templates/`, `static/`, `results.json`, `settings.json` (git-ignored), `tests/`.
- `datasets/` (download/augment scripts, `raw/`, `processed/`, `splits/`), `docs/` (`PROJECT_HISTORY.md`: what was tried, what failed, results; specs/plans), `experiments/runs/`, `tasks/`.

## Architecture

The live path is `DetectionSession` + `run_session` in `phase5_fall_detection_system/detection_session.py`; `main.py` (CLI: OpenCV window, Q/O/P keys) and `phase7_dashboard/runner.py` (background thread for the web dashboard) are thin drivers. Camera, sensitivity, room name and phones come from `phase7_dashboard/settings.json` for both. Per frame `DetectionSession.step()`:

1. reads the camera (`phase1_mediapipe_pose/camera.py`), runs MediaPipe (`pose_detector.py`) and grades landmark quality (`pose_diagnostics.py`);
2. turns landmarks into **normalized 0-1 features** with `RealtimeFeatureCalculator` (`phase2_feature_extraction/feature_engineering.py`): `body_angle` (0 upright, 0.5 horizontal), `vertical_velocity` (positive = downward, per frame, so it scales with FPS), `body_aspect_ratio` and `hip_drop` (hip below its highest point in the last ~1 s; the detector's descent signal, time-based, kept across short detection gaps). If the nose is not VALID the angle uses the shoulders;
3. feeds them to `FallDetector` (`phase5_fall_detection_system/fall_classifier.py`), the NORMAL → FALLING → FALLEN state machine. `process_frame(...)` returns `(state, confidence, reason)`, accepts an optional `timestamp` (otherwise an internal clock at `fps`), and has a post-recovery cooldown and `tune_sensitivity("low"|"medium"|"high")` presets. Read the module docstring for the current rules and thresholds; they were reworked on 2026-11-27 after real runs detected 0 falls;
4. passes the state to `AlertManager` (`alert_system.py`: alarm now, SMS after a 10 s "I'm OK" window; 2 s standing cancels it as "got_up"), draws the skeleton, banner and HUD (`drawing.py`) and hands the frame to `ClipRecorder` (encodes on its own thread).

Thresholds are on the normalized scale, not pixels or degrees.

## Constraints for upcoming phases

- Alerts (alarm + SMS via the textbee Android app and cloud API, which needs internet; Twilio was dropped because its trial is unavailable in Pakistan, and capcom6 local mode was removed on 2026-11-28): `TEXTBEE_API_KEY` and `ALERT_TO` live in the git-ignored `.env` (loaded by `load_env()` in `main.py`). Never put them in code, and never read or print `.env`.
- Tune thresholds from real labelled clips (stand, sit, walk, bend, lie, simulated falls), not from made-up values; the simulated tests passing has not meant real falls are detected.
- Code must eventually run on a Raspberry Pi 5 (Linux, Pi camera), so avoid Windows-only assumptions beyond the existing `cv2.CAP_DSHOW` fallback in `camera.py`.
