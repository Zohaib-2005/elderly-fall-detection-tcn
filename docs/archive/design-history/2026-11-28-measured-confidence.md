# Measured Confidence (UR Fall) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract our live-pipeline features from the 70 UR Fall clips, tune the detector thresholds on half of them, measure each rule path's hit rate as its confidence, and report honest results on the other half.

**Architecture:** A one-off extractor runs MediaPipe + `PersonMonitor` over each clip and writes one CSV. An evaluator replays fresh `FallDetector`s over the CSV (no MediaPipe), sweeps thresholds on the tuning split, computes per-path confidence and writes a Markdown report. The chosen values become `FallDetector` defaults.

**Tech Stack:** Python 3.14 (system `python`), OpenCV, MediaPipe Tasks, stdlib `csv`/`json`/`random`. Tests are plain functions with asserts called from `main()` (no pytest).

**Spec:** `docs/superpowers/specs/2026-11-28-measured-confidence-design.md`

## Global Constraints
- Same pipeline as live: `create_landmarker(ensure_model())` (lite, `NUM_POSES = 5`) and `PersonMonitor().update(poses, capture_ms, width, height)`.
- Timestamps from the clip: `capture_ms = frame_index * 1000 / clip_fps` (fps from `cv2.CAP_PROP_FPS`); MediaPipe ts = `int(capture_ms)`, strictly increasing.
- Labels from file names: `fall-*` → `fall`, `adl-*` → `adl`.
- Split: fixed seed 0, stratified, 15 fall + 20 adl in `tune`, the rest in `test`; written once to `datasets/splits/urfd_split.json`, never regenerated if it exists.
- Thresholds and confidences are chosen from the `tune` split only; `test` is used only for the final report.
- Selection rule: most falls caught, then fewest false alarms, then smallest change from current defaults.
- No new logic in the live per-frame path; `fall_classifier.py` changes are default values plus returning the stored path confidence.
- Not a git repo: no commit steps. Never read `datasets/raw/` contents beyond listing names, or the large CSV beyond `head`.
- Run from the project root; scripts insert the root into `sys.path` like existing entry scripts.

## Review Focus
- A clip where MediaPipe never finds a person (no CSV rows) → still listed; a fall clip counts as missed, an adl clip as no alarm. (Task 2 test `test_clip_without_rows`.)
- Empty CSV cells (feature was `None`) → replay passes `None`, not `0.0` or a crash. (Task 2 test `test_none_features_round_trip`.)
- A clip with several track IDs (phantom/fragment skeletons) → a clip triggers if any track triggers; each track gets its own fresh detector. (Task 2 test `test_any_track_triggers`.)
- A rule path that never fires on the tune split → keep its current confidence and mark it "not observed" in the report. (Task 2 test `test_unobserved_path_keeps_default`.)
- A clip that cannot be opened or reports fps 0 → extractor stops with the clip name in the error (Task 1 step 3).

---

### Task 1: Extractor (`prepare_dataset.py`)

**Files:**
- Modify (replace stub): `phase3_dataset_preparation/prepare_dataset.py`
- Output: `datasets/processed/urfd_frames.csv`

**Interfaces:**
- Produces: CSV with header exactly
  `clip,label,frame,t,track_id,quality,body_angle,hip_drop,vertical_velocity,body_aspect_ratio,landmark_quality,state,confidence,reason`
  (`quality` = `assessment["status"]`, `landmark_quality` = `features["landmark_quality"]`, `state` = `FallState.value`, `None` → empty cell, floats with 5 decimals).
- `extract_clip(path: Path, landmarker) -> list[dict]` (rows for one clip; a fresh `PersonMonitor` per clip).
- CLI: `python phase3_dataset_preparation\prepare_dataset.py [clip_stem ...]` — no args = all `datasets/raw/urfd/*.mp4`; with args = only those (e.g. `fall-01-cam0`), for spot checks.

- [ ] **Step 1: Implement `extract_clip` and `main()`.** One landmarker per clip (VIDEO mode needs increasing timestamps; a new clip restarts at 0). Print one progress line per clip: name, frames, rows, seconds taken.
- [ ] **Step 2: Spot-check one clip.**
  Run: `python phase3_dataset_preparation\prepare_dataset.py fall-01-cam0`
  Expected: one progress line; CSV `head` shows header + rows with `label=fall`; some row has `state` FALLING or FALLEN (if not, note it — that is a finding, not a bug).
- [ ] **Step 3: Unreadable input.** If `cap.isOpened()` is false or fps ≤ 0, raise `RuntimeError(f"cannot read {path.name}")`.
  Verify: `python -c "import sys; sys.path.insert(0,'.'); from pathlib import Path; from phase3_dataset_preparation.prepare_dataset import extract_clip; extract_clip(Path('nope.mp4'), None)"` → RuntimeError naming `nope.mp4`.
- [ ] **Step 4: Full run (background, several minutes).**
  Run: `python phase3_dataset_preparation\prepare_dataset.py`
  Expected: 70 progress lines; `python -c "import csv; r=list(csv.DictReader(open('datasets/processed/urfd_frames.csv'))); print(len(r), len({x['clip'] for x in r}))"` prints rows and ≤ 70 clips (clips with no person have no rows; list them).

### Task 2: Evaluator core (`evaluate.py`) with tests

**Files:**
- Modify (replace stub): `phase4_model_training/evaluate.py`
- Create: `phase4_model_training/tests/test_evaluate.py`

**Interfaces:**
- Consumes: Task 1 CSV; `FallDetector(**params).process_frame(body_angle, vertical_velocity, body_aspect_ratio, landmark_quality, timestamp, hip_drop)`.
- Produces:
  - `load_rows(csv_path) -> dict[str, list[dict]]` keyed by clip; numbers parsed to float, empty → `None`, `track_id` int.
  - `all_clips(raw_dir) -> dict[str, str]` clip stem → label, from file names (so clips without rows are included).
  - `load_or_make_split(path, clips: dict[str,str], seed=0) -> dict[str, list[str]]` → `{"tune": [...], "test": [...]}`.
  - `replay_clip(rows, params: dict) -> set[str]` — fresh detector per track, rows in frame order; returns the trigger paths seen: `"fall_detected"` (entered FALLING), `"confirmed_fallen"`, `"sustained_horizontal"` (reason prefix before `|`).
  - `score(clips: list[str], labels, rows_by_clip, params) -> dict` with `caught`, `missed`, `false_alarms`, `per_clip` (clip → paths).
  - `path_confidence(per_clip, labels) -> dict[str, float | None]` = for each path, fall clips where it fired / all clips where it fired; `None` if never fired.

- [ ] **Step 1: Write the failing tests** in `test_evaluate.py` using hand-built rows (no CSV file needed except where noted):
  - `test_synthetic_fall_triggers`: rows (`landmark_quality` = `FULL_BODY_VALID`) for a synthetic fall (hip_drop 0.0 → 0.2 while angle 0.1 → 0.5, then angle 0.5 for 2 s, 0.05 s steps) → `replay_clip(rows, {})` contains `"fall_detected"`.
  - `test_upright_clip_no_trigger`: angle 0.05, hip_drop 0.0 for 3 s → empty set.
  - `test_any_track_triggers`: track 1 upright, track 2 the synthetic fall, interleaved → contains `"fall_detected"`; and track 1's rows alone → empty (proves separate detectors).
  - `test_none_features_round_trip`: write a 2-row CSV to a temp file with empty `hip_drop` → `load_rows` gives `None` for it and `replay_clip` runs.
  - `test_clip_without_rows`: `score(["fall-99","adl-99"], {"fall-99":"fall","adl-99":"adl"}, {}, {})` → `missed == 1`, `false_alarms == 0`.
  - `test_split_is_stratified_and_stable`: 30 fall + 40 adl names → tune has 15 fall + 20 adl, no overlap with test; second call with the existing file returns the same split.
  - `test_unobserved_path_keeps_default`: `path_confidence({"fall-1": {"fall_detected"}, "adl-1": {"fall_detected"}}, labels)` → `fall_detected == 0.5`, `sustained_horizontal is None`.
- [ ] **Step 2: Run, expect failures.**
  Run: `python phase4_model_training\tests\test_evaluate.py` → ImportError / AssertionError.
- [ ] **Step 3: Implement the functions** in `evaluate.py`.
- [ ] **Step 4: Run, expect all pass.**
  Run: `python phase4_model_training\tests\test_evaluate.py` → `7/7 passed`.
- [ ] **Step 5: Reproduction check on real data.** Add `check_reproduces(rows_by_clip)` used by `main()`: replaying with `{}` gives the same per-row `state` as stored for every row; print the mismatch count.
  Verified in Task 3 step 4 (`main()` prints `0 mismatches`).

### Task 3: Sweep, confidence and report

**Files:**
- Modify: `phase4_model_training/evaluate.py` (add `sweep`, `clip_summary`, `write_report`, `main`)
- Output: `datasets/splits/urfd_split.json`, `phase4_model_training/results/urfd_results.md`

**Interfaces:**
- Consumes: Task 2 functions.
- Produces: `sweep(tune_clips, labels, rows_by_clip) -> (best_params: dict, table: list)`; `main()` CLI `python phase4_model_training\evaluate.py`.

- [ ] **Step 1: Grid** (all combinations; skip any where `exit_angle_threshold >= body_angle_threshold`):
  `hip_drop_threshold` 0.04–0.16 step 0.02; `body_angle_threshold` 0.30–0.45 step 0.05; `lying_angle_threshold` 0.38–0.46 step 0.04; `sustained_horizontal_s` 1.5, 2.0, 3.0. Others stay default. Pick by the Global selection rule (distance = sum of relative changes from defaults).
- [ ] **Step 2: `clip_summary`**: per clip peak `hip_drop`, peak `body_angle`, longest run (s) with `body_angle >= 0.42`; report median and min/max for fall vs adl (tune split).
- [ ] **Step 3: `write_report`** to `urfd_results.md`: date, clip counts (and clips with no person), feature summary table, chosen params vs defaults, **test-split** results for defaults and chosen params (caught / missed / false alarms), path confidence table (from tune split, `None` → "not observed, kept default"), the per-clip list of misses and false alarms on test, and the known limits from the spec (different camera; 35 tuning clips → coarse confidences).
- [ ] **Step 4: Run.**
  Run: `python phase4_model_training\evaluate.py`
  Expected: prints `0 mismatches`, best params, test results; report and split file exist. Re-running prints identical numbers (split stable).

### Task 4: Apply to the detector

**Files:**
- Modify: `phase5_fall_detection_system/fall_classifier.py` (defaults in `__init__` L74–89; returns at L234, L246, L253, L261, L278; docstring "Changes" list)
- Modify: `phase5_fall_detection_system/tests/test_fall_classifier.py` only where an assertion depends on a changed default
- Test: all files in `phase5_fall_detection_system/tests/`

**Interfaces:**
- Consumes: `best_params` and path confidences from the Task 3 report.
- Produces: `FallDetector.PATH_CONFIDENCE: dict[str, float]` keys `"fall_detected"`, `"confirmed_fallen"`, `"sustained_horizontal"`; `self.event_confidence` set on entering FALLING/FALLEN.

- [ ] **Step 1: Failing test** `test_path_confidence_returned` in `test_fall_classifier.py`: drive the existing rapid-fall sequence; on the frame that enters FALLING, `confidence == FallDetector.PATH_CONFIDENCE["fall_detected"]`; while FALLEN, `confidence == PATH_CONFIDENCE[<path that entered FALLEN>]`.
- [ ] **Step 2: Run** `python phase5_fall_detection_system\tests\test_fall_classifier.py` → that test fails.
- [ ] **Step 3: Implement**: class-level `PATH_CONFIDENCE` with the measured values (unobserved paths keep 0.85 / 0.95); entering FALLING / FALLEN stores and returns `event_confidence`; `active_fall`, `transition_to_fallen`, `on_ground_*` return `event_confidence`. Candidate/watch/monitoring numbers unchanged. Set the chosen threshold defaults; add a "Changes (2026-11-28, UR Fall tuning)" entry to the docstring pointing to `urfd_results.md`.
- [ ] **Step 4: Run all tests.**
  Run each: `test_fall_classifier.py`, `test_feature_engineering.py`, `test_person_tracker.py`, `test_person_monitor.py`, `test_alert_system.py` → all pass. If a simulated test fails only because a threshold moved, adjust that test's input values, not the threshold, and note it.
- [ ] **Step 5: Re-run evaluator** `python phase4_model_training\evaluate.py` → "chosen" test numbers now equal the "defaults" row (defaults updated).
- [ ] **Step 6: Live FPS check** (user at the camera, ~60 s): `python phase5_fall_detection_system\main.py` → FPS in the same range as before (~12–16 with one person), no errors.
- [ ] **Step 7: Docs.** Update `PROGRESS.md` (phase 5 status, known issues, next steps incl. own-clips check, dated task-log line) and `CODEGRAPH.md` (entry points, the two filled stubs, new outputs, fall_classifier defaults/line numbers).
