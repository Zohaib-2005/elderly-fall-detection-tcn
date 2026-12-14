# Repository guide

This is a final-year project for camera-based elderly fall detection. MediaPipe Pose produces landmarks; normalized posture features feed an ONNX hard-negative TCN (`models/fall_tcn_hn.onnx`, default) or the rule-based state machine (fallback); a confirmed event can trigger a local alarm, SMS, and a short video clip. The Raspberry Pi 5 is the intended target, but Pi performance and end-to-end operation are not yet verified.

## Start each task

- Read `docs/PROGRESS.md` for current status, known issues, next steps, and the task log.
- Read `docs/CODEGRAPH.md` for the module map and import flow before exploring.
- Never read `.venv*/`, `.dist/`, `*.task`, `datasets/raw/`, `experiments/runs/`, video files, or large generated CSV files.
- After a task, update `docs/PROGRESS.md`; when code changes, refresh the affected `docs/CODEGRAPH.md` entries and line references.
- Ask before deleting user data or pushing changes.

## Layout

- `core/`: shared camera, pose, feature, tracking, detection, alert, clip, and session code.
- `app/dashboard/`: Flask app, runner, templates, static files, local settings, and measured dashboard results.
- `evaluation/`: dataset replay/preparation tools and reports.
- `scripts/`: CLI entry points and dataset utilities.
- `tests/`: plain-function test modules grouped by core, dashboard, and evaluation.
- `datasets/`: small annotations/split metadata; raw data and generated CSVs are excluded.
- `docs/`: project history, research, archived designs, and visual assets.

Run commands from the repository root. Packages use absolute imports such as `from core.session import DetectionSession`; entry scripts add the root to `sys.path`.

## Common commands

```bash
python app/dashboard/app.py
python scripts/run_detector.py
python scripts/pose_viewer.py
python tests/core/test_fall_detector.py
```

Tests are plain Python functions called by each module's `main()`; there is no pytest configuration. Other test modules are in `tests/core/`, `tests/dashboard/`, and `tests/evaluation/`. They use fakes and do not require a live camera, model, web server, or SMS.

Each detection run writes alerts, fall events, clip metadata, and short fall clips under `experiments/runs/run_YYYYMMDD_HHMMSS/`. The model path is `core/models/pose_landmarker_lite.task`; it downloads automatically if missing.

## Engineering constraints

- Keep the frame loop lightweight and measure FPS after pipeline changes.
- Preserve detector behavior unless the task specifically changes it; tune thresholds only against labelled real clips and report the limitations.
- Do not put credentials in source or logs. `TEXTBEE_API_KEY` and `ALERT_TO` belong in the ignored `.env`; never read or print that file.
- The dashboard has no login and binds to `0.0.0.0:5000`. Keep it on a trusted private network; never expose or port-forward it.
- Prefer portable code that can run on Linux/Raspberry Pi. The USB camera backend's Windows fallback is intentional.
