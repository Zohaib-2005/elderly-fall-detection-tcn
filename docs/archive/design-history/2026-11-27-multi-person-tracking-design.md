# Multi-person tracking for the live fall detector: design

Date: 2026-11-27. Status: waiting for approval.

## Why
The system will run in hospital wards, old-age homes and private homes. A room often holds several people (patients/residents, nurses, carers, visitors). Today the live loop only uses the first skeleton MediaPipe returns, so in a shared room it may watch the wrong person, and a second faller is invisible.

## Goals
- Watch up to 5 people per camera, each with an anonymous ID (P1, P2, ...) drawn on screen.
- Detect falls per person; two or more people falling at the same time are each detected and reported.
- Alerts say where (camera/room name), who (IDs) and how many people are down.
- Stay light enough for a Raspberry Pi 5 (no new heavy dependencies).

## Non-goals
- Re-identification: a person who leaves and comes back may get a new ID (agreed).
- Face or identity recognition (privacy in hospitals/care homes).
- Retuning the fall thresholds (separate work, needs labelled clips).

## Anti-goals
- A fall missed because the person's ID switched mid-fall (the tracker must survive the tall→wide box change).
- One person's motion leaking into another's features (velocity computed across two different people = false alarm).

## Approaches considered
- **A. MediaPipe `num_poses=5` + own light tracker (chosen).** No new libraries, keeps all existing feature/threshold work. Weakness: MediaPipe can miss heavily overlapping people.
- B. YOLO11-pose + BoT-SORT. Better in crowds, but measured 5 FPS on the laptop CPU, needs torch, different keypoints. Rejected for the Pi.
- C. Separate person detector + single-pose MediaPipe per crop. Better with overlaps, two models, slower with many people. Kept as the upgrade path if A misses close-together people; the tracker and per-person detectors would stay the same.

## Design
1. **Config** (`phase1_mediapipe_pose/config.py`): `NUM_POSES = 5`; new `CAMERA_NAME` (used in alerts, e.g. "Ward 3"); tracker constants (`TRACK_MAX_LOST_S = 1.0`, match distance limit).
2. **Tracker** (new `phase5_fall_detection_system/person_tracker.py`): input = list of skeletons per frame; for each, a box and centre from visible landmarks. Match to existing tracks by **centre distance divided by body size** (greedy, closest pair first), not by box overlap alone, so a falling person keeps their ID. Unmatched skeletons start a new ID (incrementing, never reused). Tracks unseen for more than `TRACK_MAX_LOST_S` are dropped. Pure Python, no new dependency.
3. **Per-person state**: each track owns its own `RealtimeFeatureCalculator` and `FallDetector` (created on new ID, discarded when the track is dropped). A fallen person who is briefly not detected keeps their state for the lost window.
4. **Timing**: pass the real capture timestamp into `FallDetector.process_frame(timestamp=...)`, since FPS will drop as people are added.
5. **Alerts** (`alert_system.py`): one shared `AlertManager`, cooldown **per ID**; message includes camera name, the ID(s) that fell and how many people are currently down (e.g. "Ward 3: P2 fell, 2 people down"). Dry-run behaviour unchanged.
6. **Display** (`main.py`): each skeleton coloured by its own state with an "P2 FALLING" label at the box; HUD shows people count, how many down, FPS. Banner when anyone is FALLING/FALLEN.
7. **Logs**: `fall_events.json` records the track ID; the planned per-frame features CSV (separate task) gets a `track_id` column.

## Verification
- Unit tests (no camera) for the tracker: stable IDs while people move, ID kept through a simulated tall→wide fall, new ID after the lost window, two people crossing.
- Test that two simulated people falling in the same frames produce two FALLING states and an alert listing both.
- Existing 6 detector tests still pass.
- Live run with 1 person and with 2+ people: note FPS for 1, 2, 3 people on the laptop.

## Left to the builder
Exact distance limit and colours; whether the greedy matcher needs Hungarian matching (only if crossings fail tests).

## Known risk
`vertical_velocity` is per frame, so lower FPS with more people makes it larger per frame (more sensitive). Measure FPS per person count and record it; fixing velocity to per-second is a separate threshold task.
