# Measured confidence and data-tuned thresholds (UR Fall) — design

Date: 2026-11-28. Roadmap phase 5 (laptop testing). Status: awaiting approval.

## Why
`FallDetector` returns fixed confidence numbers per state (0.85 on entering FALLING,
0.95 on FALLEN), so the number says which rule step fired, not how likely the fall is
real. Its thresholds (`hip_drop > 0.10`, angle > 0.40, ...) came from two of the user's
own runs. The user wants a confidence score that tells whether a fall is real, without
training a model (MediaPipe stays the only learned component).

## Goals
- Run the 70 UR Fall clips (30 `fall-*`, 40 `adl-*`, in `datasets/raw/urfd/`) through
  the **same live pipeline** (MediaPipe lite, `NUM_POSES = 5`, `PersonMonitor`) and save
  the per-frame features.
- Compare falls against normal activities; pick thresholds from the tuning half only.
- Report honest results on the held-out test half: falls caught, falls missed, false
  alarms (ADL clips that triggered), before vs after.
- Replace the fixed confidence numbers with the measured hit rate of each rule path.

## Non-goals
- Training any model; using the attached YOLO+LSTM project.
- Le2i, the user's own clips (follow-up: check the new thresholds hold on the real camera).
- Frame-level fall labels (UR Fall publishes them separately); clip labels are enough here.
- Changing alert logic, tracking, or the live loop.

## Anti-goals
- Tuning on test clips (the attached project's 97% came from that mistake).
- Making the per-frame live pipeline slower (Pi 5 target).

## Approaches considered
- **A. UR Fall, half to tune / half to test (chosen by the user).** Data already on disk,
  labels from file names, honest numbers.
- B. A + Le2i: more variety, 9.4 GB download; later if 35 tuning clips are too few.
- C. Own recordings only: matches the real camera but needs dozens of acted falls.

## Design
1. **Extract** — `phase3_dataset_preparation/prepare_dataset.py` (fills the existing stub).
   For each clip: open with OpenCV, timestamp = frame_index / clip FPS, run the landmarker
   in VIDEO mode and `PersonMonitor.update`. One CSV row per person per frame in
   `datasets/processed/urfd_frames.csv`: clip, label, frame, t, track_id, quality status,
   every input `FallDetector.process_frame` takes (body_angle, hip_drop, vertical_velocity,
   body_aspect_ratio, quality), and the current detector's state/confidence/reason.
   Runs once (slow part); everything after works on the CSV.
2. **Split** — `datasets/splits/urfd_split.json`, fixed seed, stratified:
   15 fall + 20 ADL for tuning, the rest for testing. Written once, never changed.
3. **Analyse and evaluate** — `phase4_model_training/evaluate.py` (fills the stub).
   Replays a fresh `FallDetector` over the CSV features (no MediaPipe, seconds per run),
   so thresholds can be swept.
   - Per clip: peak hip_drop, peak angle, time lying; fall vs ADL summary.
   - Clip result: a fall clip is *caught* if any track reaches FALLING/FALLEN; an ADL clip
     is a *false alarm* if any track does.
   - Sweep the main thresholds on the tuning half; pick the setting that catches the most
     falls, then has the fewest false alarms (missing a fall is worse than a false alarm
     for an elderly user — my call).
   - Confidence per rule path (the `reason` tag, e.g. drop+tilt, sustained lying) =
     share of that path's triggers on the tuning half that were in fall clips.
   - Results to `phase4_model_training/results/urfd_results.md`: features table,
     chosen thresholds, before/after on the test half, confidence table.
4. **Apply** — set the chosen thresholds and the measured confidence table in
   `fall_classifier.py` (defaults only; no new logic). Update tests that assert old values.

## Constraints and known limits
- UR Fall's camera height and distance differ from the user's; `hip_drop` is in frame
  heights, so values may not transfer exactly. Hence the own-clips follow-up.
- 35 tuning clips give coarse confidences (steps of a few %); stated in the results.
- `vertical_velocity` is per frame and UR Fall is 30 FPS vs ~15 FPS live; hip_drop
  (time-based) is the main descent signal, so this mainly affects the fallback.

## Verify
- Extraction: CSV row count ≈ frames × people; every clip present; spot-check one fall.
- Evaluation: replaying with the current defaults reproduces the states stored in the CSV.
- After applying: all existing test files pass; one live run with `main.py` still ~same FPS.

## Left to the builder
CSV column names, sweep ranges and step sizes, how reason tags are grouped into paths.

## Amendment (2026-11-28, user: "now B. A + Le2i")
- Le2i added (approach B). Already on disk at `E:/fall_datasets/le2i` (17 GB, downloaded
  2026-11-27). Only the 4 rooms with annotation files are used (Coffee_room_01/02,
  Home_01/02): 127 clips, 96 fall / 31 adl (annotation start/end `0 0` = adl). Lecture_room
  and Office (no annotations) and 3 annotation files without the start/end header are skipped.
- Le2i frames go to `datasets/processed/le2i_frames.csv`; the split becomes
  `datasets/splits/split.json`, stratified by dataset and label; the report becomes
  `phase4_model_training/results/dataset_results.md` with results per dataset and combined.
