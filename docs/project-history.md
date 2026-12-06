# Project history: elderly fall detection system (FYP)

This is the story of the project in order: what we built, what we tried, what did not work, what results we got, and what we decided because of them. Numbers come from the task log in `PROGRESS.md` and the reports in `evaluation/results/`. For the current status and next steps, read `PROGRESS.md`. For the code map, read `CODEGRAPH.md`.

Folder names inside the dated narrative describe the layout at that point in the project; the current feature-oriented layout is documented in `README.md` and `CODEGRAPH.md`.

---

## Stage 0: Idea and setup (around 2026-11-17)

**Goal.** Build a camera-based fall detector for elderly people. A webcam watches the room, a pose model finds the body, and a confirmed fall raises an alarm and sends an SMS to a family member. We develop on a Windows laptop. The final system runs on a Raspberry Pi 5.

**Done.** We installed Python, OpenCV and MediaPipe and confirmed webcam access.

**Choice: MediaPipe instead of YOLO.** MediaPipe Pose Landmarker gives 33 body points, and its "lite" model is small enough for a Raspberry Pi. That was the reason we picked it.

**Didn't work.** We made two virtual environments (`.venv`, `.venv-1`), but neither ever had OpenCV (`cv2`) installed, so the scripts were always run with the system Python 3.14. Both venvs were removed in the 2026-11-29 cleanup. `requirements.txt` pins the working versions so a fresh venv can be built later.

---

## Stage 1: Seeing the body (pose diagnostics v1 → v4)

**v1** (`pose_diagnostics_v1.py`, 387 lines): the first webcam script. It ran MediaPipe on each frame, drew the skeleton and wrote raw landmarks to a CSV.

**v4** (`pose_diagnostics_v4.py`, 877 lines) added:
- a **framing check**: an on-screen warning when the knees or ankles are out of the picture;
- a **valid-only skeleton**: joints with low confidence are drawn as grey dots and never connected;
- **landmark quality grading** (VALID / PARTIAL / INSUFFICIENT);
- an MP4 recording timed against the real capture clock, so the video length matches wall time.

**Result.** Pose tracking worked reliably at about 28 FPS on the laptop. This became roadmap phases 1 and 2 (done). The quality-grading code now lives in `core/landmark_quality.py`.

**Leftover.** v4 wrote a 16 MB raw landmark CSV (`phase1_mediapipe_pose/outputs/pose_diagnostics.csv`). Nothing ever used it again, so it was removed in the cleanup.

---

## Stage 2: First fall detector (v5, 2026-11-20 to 11-21)

**Plan.** The old planning notes (`IMPLEMENTATION_ROADMAP.md`, `PHASE2_PHASE3_PLAN.md`) compared two options:
- **Option A, rules:** fast to build and easy to explain, and it needs no training data.
- **Option B, a trained model:** needs labelled data, which we did not have.

We chose **Option A**.

**Built.**
- An offline feature extractor (`extract_features.py`): landmark CSV → features CSV. Its output (`fall_features.csv`) stayed **empty**, because we never had labelled data to feed it.
- A rule-based `FallDetector` with three states: NORMAL → FALLING → FALLEN.
- A live feature calculator (`feature_calculator.py`).
- `pose_diagnostics_v5_with_falldetection.py`: v4 plus the detector, colour-coded alerts and a `fall_events.json` log.

**Didn't work.** Real falls in front of the webcam were **not detected** (runs of 2026-11-21).

**Why (found in `BUG_ANALYSIS.md`, after reading another project's code).**
1. The torso angle used the **shoulder→hip** vector without flipping the image's y axis. It measured side-to-side lean, so a standing person and a lying person could both read 0°.
2. Velocity was in **pixels per second** (values around 150) while the thresholds expected small normalised values.
3. The angle ignored the head, which matters most in a fall.

**Fix.** The new calculator (`feature_calculator_fixed.py`, now `core/features.py`) measures the angle **hip→nose** with y flipped, and puts every feature on a 0–1 scale that does not depend on the camera resolution: `body_angle` 0 = upright, 0.5 = horizontal. The old `feature_calculator.py` was kept as a dead copy and removed in the cleanup.

---

## Stage 3: Looking at another project (2026-11-21 and 11-27)

**What it was.** We studied `fall-detection-vison-main`: YOLO11n-pose + BoT-SORT tracking + an LSTM, trained on URFD and Le2i, claiming 97–98 % accuracy (`INTEGRATION_PLAN.md`).

**What we found.**
- Its 97–98 % was **inflated**. It split the data into random windows *after* augmentation, so the same clips appeared in both training and testing.
- Its augmentation clipped negative velocity to 0.
- When a hip was missing it used a default centre-of-gravity value of 0.5, which created fake velocity spikes.

**Test on our own recordings.** We ran its ONNX model on our 5 runs (outputs were in `experiments/their_model_test/`). It reported **15 falls, and none of them was a real fall**. The false ones were face or upper-body close-ups, standing people stuck in a "FALLEN" state, and dark frames. It also ran at only **3–5 FPS** on the laptop CPU, which is too slow for a Pi.

**Decision.** We kept MediaPipe and the rule-based detector. We borrowed three ideas: a hip-height (centre-of-gravity) signal, "stay FALLEN until clearly standing", and later testing on URFD and Le2i ourselves. The test outputs (143 MB) were removed in the cleanup, because these findings are all that mattered from them.

---

## Stage 4: Restructure and first alerts (2026-11-27)

**Restructure.** The old folders `phase1/`, `phase2/` and `phase4/` held the 614-line v5 monolith. We split it into the current layout:
- `phase1_mediapipe_pose/`: camera, model, landmark quality, `config.py`;
- `phase2_feature_extraction/`: features;
- `phase5_fall_detection_system/`: the live `main.py`, the detector and the alerts;
- `datasets/`, `experiments/` and `documentation/`;
- empty placeholder ("stub") files for phases 3, 4 and 6.

The behaviour stayed the same (6/6 tests, 300-frame live run at about 28 FPS).

**Bug found.** The fall banner crashed because it used `cv2.FONT_HERSHEY_BOLD`, which does not exist. We replaced it with `FONT_HERSHEY_DUPLEX`.

**90-second live run with no fall:** state stayed NORMAL, 0 false alarms. This shows the detector stays quiet when nothing happens, not that it catches falls.

**A missed real fall analysed (run_20261127_173138).** The torso angle did reach 0.43–0.50. But the velocity stayed around 0, against a threshold of 0.08 per frame at about 28 FPS. The aspect ratio was 0.04–0.14, while "lying" needed more than 0.25. So only one signal fired, and the counter never reached 10. *Lesson: a per-frame velocity threshold depends on FPS and is too noisy to trust.* (The video of that run turned out unreadable, because the MP4 was missing its index, and it was removed in the cleanup.)

**First alert manager (Twilio SMS/WhatsApp).** It worked in dry-run, but **Twilio's trial is not available in Pakistan**, so it was dropped.

---

## Stage 5: Multi-person tracking and input fixes (2026-11-27)

**Built.** Two new modules, so several people can be watched at once (up to 5):
- `person_tracker.py`: gives each skeleton an ID;
- `person_monitor.py`: runs one feature calculator and one detector per ID.

A code review found a critical bug: two people crossing swapped IDs. It was fixed with constant-velocity prediction.

**Cost.** Speed dropped from about 28 FPS (1 pose) to about 10–14 FPS with 1–2 people.

**150-second diagnostic run (run_20261127_225528).** The problems we saw:
- **ID churn**: 27 IDs for a few people;
- tracking lost mid-fall, so the fall continued under a new ID;
- 26 % of frames had too few landmarks;
- the nose was required, so many frames failed;
- velocity noise about as large as the threshold;
- FALLING flickering on and off.

**Fixes.**
- IDs are kept 3 s after a person vanishes, plus a relink pass.
- A new time-based **`hip_drop`** signal: how far the hips are below their highest point in the last 1 s, kept across short gaps. It replaced velocity as the descent signal.
- Angle fallback to the shoulders when the nose is not visible.
- Hysteresis: FALLING starts above 0.40 and clears only below 0.30.
- A 5 s FALLING timeout, and a 0.5 s "upright" clear.

**Result.** IDs went 27 → 12.

**Phantom second skeleton.** MediaPipe sometimes returned **two skeletons for one body**, and one of them reached FALLEN while the user was alone. Fix: `suppress_duplicates` keeps only one skeleton when one box is at least 60 % inside the other.

**Check run (run_20261127_231327):** 3 falls performed, **3/3 detected, 0 false alarms**, 6 IDs.

---

## Stage 6: SMS gateway search (2026-11-27 to 11-28)

| Tried | Result | Decision |
|---|---|---|
| Twilio | Trial not available in Pakistan | Dropped |
| Telegram bot | User rejected it (family members use SMS) | Not built |
| capcom6 android-sms-gateway (local mode, no internet) | First 401 (password typed with `< >`), then a missing SEND_SMS permission on the sideloaded app; after fixing, SMS arrived but **not when the internet was off** | Removed 2026-11-28 |
| **textbee** (Android app + cloud API) | Works, real SMS confirmed | **Kept as the only provider** |

The credentials (`TEXTBEE_API_KEY`, `ALERT_TO`) live in the git-ignored `.env`. `load_env()` reads that file, so code never contains them. Offline backup idea for the Pi: a 4G GSM module (A7670/SIM7600).

---

## Why we use datasets

We use datasets to **test and tune** the rule-based fall detector, not to train an AI model.

**1. To prove it works on real falls, not only on made-up numbers.** At first we only had simulated tests, where we typed in numbers like "the angle goes from 0 to 0.5". They all passed, yet the first real fall in front of the camera was caught **0 times** (Stage 2). Simulated tests only show the code does what we think it does, not that it catches real falls. Real videos of real falls are the only honest test.

**2. To count both kinds of mistakes.** A fall detector can fail in two ways:
- **Missed fall:** someone falls and no alarm goes off. This is dangerous.
- **False alarm:** someone sits, kneels or bends and the family gets an SMS. This is annoying, and people stop trusting the system.

Datasets have both falls *and* normal activities (walk, sit, kneel, pick something up), so we can count both. That is how we got numbers like **79/88 falls caught (90 %), 7/61 false alarms**.

**3. To choose the thresholds from evidence instead of guessing.** The detector uses rules such as "hips dropped more than 0.12" or "lying for more than 1.5 s". Those numbers were first guessed. With the datasets we tried 189 combinations and kept the ones that caught the most falls with the fewest false alarms. To keep the result honest, we split the clips into two groups:
- **148 tuning clips:** used to pick the numbers.
- **149 test clips:** kept aside and checked only at the end, like an exam the detector has not seen.

**4. To find *why* it fails.** The 9 missed falls showed three patterns:
- the skeleton was lost on the floor;
- the person was too far from the camera;
- the person fell straight toward or away from the camera.

The CAUCAFall false alarms showed that kneeling and sitting dip the hips before the body tilts. That finding led to Rule A, which removed 5 false alarms.

**5. To get a confidence number that means something.** The "0.84 confidence" on an alarm is not invented. It is how often that alarm type was a real fall in the datasets.

**6. Why our own recordings matter most.** The public datasets were filmed with other cameras in other rooms. CAUCAFall's camera is high in a ceiling corner, so a person walking underneath it looks upside down. Our own videos match the **real setup**: our camera, our room, our movements, and prayer-like postures. They showed what the public data did not, like bending and kneeling causing about 2 false alerts per minute, which led to Fix 12 and the P (pause) key.

| Dataset | Clips | What it adds |
|---|---|---|
| UR Fall | 70 | Clean falls and normal activities, filmed side-on |
| Le2i | 127 | Real rooms (coffee room, home), different lighting |
| CAUCAFall | 100 | Hard normal activities (kneel, sit, pick up, hop) that look like falls |
| Own recordings | 13 + 91 augmented copies | Our camera and our room. The copies test dark, far, blurry, tilted and low-resolution versions of the same clips |

**In one line:** the datasets turn "we built a fall detector" into "we built it, measured it on 297 public clips and our own recordings, and it catches 90 % of falls with a known false-alarm rate".

---

## Stage 7: Testing on public datasets (2026-11-28)

**Why.** Simulated tests passing never proved that real falls are caught, so we measured the detector on real labelled videos.

**Datasets.**
- **UR Fall**: 70 clips, in `datasets/raw/urfd/`.
- **Le2i**: 127 annotated clips, about 9.4 GB, stored on drive E:. The first download filled C: (`Errno 28`); we cleared about 23 GB of Kaggle cache and moved the download to E:.
- **CAUCAFall**: 100 clips, stored on E:.
- In total, 297 clips.

**Method.**
- `prepare_dataset.py` runs the exact live pipeline over each clip and saves per-frame CSVs to `datasets/processed/`.
- `evaluate.py` replays those CSVs through the detector and checks that the replay matches the live results exactly (0 mismatches).
- The clips are split 148 for tuning and 149 held out for testing. Thresholds are chosen by a sweep on the tuning clips only.

**Changes and results on the held-out clips.**

| Step | Falls caught | False alarms on normal clips |
|---|---|---|
| hip_drop 0.12, sustained lying 1.5 s (UR Fall + Le2i only) | 57/63 | 5/36 |
| + CAUCAFall added | 81/88 | 15/61 |
| **Rule A** (hips must still be low when the torso tilts) | **79/88 (90 %)** | **10/61** |

**What Rule A fixed.** CAUCAFall's kneel, sit and pick-up clips fired because the hips dip and come back up *before* the torso tilts. Rule A removed 5 false alarms and lost 2 falls.

**Why 90 % and not 98–99 %.** The 9 missed falls fall into three groups:
- the skeleton was lost on the floor (4);
- the person was too far away, so hip_drop stayed under the threshold (3);
- the fall went straight toward or away from the camera, so the angle barely changed (2).

**Tried: the MediaPipe "full" model on those 9.** It rescued only 1 of them, and was slower (45 vs 40 ms per frame). **We kept the lite model.**

**Lesson about camera placement.** CAUCAFall's camera is high in a ceiling corner, so a person walking right under it looks "upside down" (angle 0.9–1.0 while upright). *Mount the real camera at about chest height with a side view.*

**Confidence.** Each alarm path now reports its measured hit rate: 0.84 / 0.86 / 0.71. These numbers are close together, so treat them as a ranking of the paths, not as a probability.

Full report: `evaluation/results/dataset_results.md`.

---

## Stage 8: Our own recordings and the alert flow (2026-11-28 to 11-29)

**Own clips.**
- 13 original recordings: 27 falls and 7.9 minutes of normal activity. Stored on `E:/fall_datasets/own/original/` (originals also on the Desktop in `Fyp videos dataset`). They were briefly copied into the project on 2026-11-29 and moved out again, because the live system needs no videos and the CSVs in `datasets/processed/` are enough to reproduce the results. The approximate fall times are in `datasets/own_fall_times.json`.
- 91 augmented copies made with `augment_own.py` (mirror, dark, far, low-res, 15 FPS, tilt, blur).
- Report: `evaluation/results/own_results.md`.

**First result on own clips:** 20/27 falls reached FALLEN, but there were **19 false alarms** on the normal clips (bend 9, kneel 5).

**Alert flow built step by step.**
1. The alarm sounds at once, and the SMS waits 10 s. **O key = "I'm OK"** cancels it.
2. Trigger compared by replay. *FALLEN only*: 20/27 falls, 19 false alarms. *First of FALLING/FALLEN*: 21/27 falls, 23 false alarms. On the datasets, first-of caught 141/165 falls vs 116/165. **Chose first-of.** The 10 s cancel window is what stops false alarms from becoming SMS.
3. **Fix 12** (legs under the hips = not lying), for bending at the waist and kneeling while leaning.
   - Own clips: falls 21/27 (same), false alerts **23 → 17**.
   - Held-out public clips: falls 79/88 (same), false alarms **10/61 → 7/61**.
   - A first single-frame version lost 2 falls (one noisy frame restarted the timer), so it was replaced with a 1 s window.
4. **P key = pause alerts for 15 minutes**, for prayer: forehead-to-floor prostration looks like the curled position several simulated falls end in. A fall that is still ongoing when the pause ends is alerted at once.

**Tried and not adopted.**
- **Two-stage alert**: a soft warning at FALLING, and the siren + SMS at FALLEN or after T seconds. It gave no better trade-off: T 10 s on own clips meant 2 fewer false alerts, but on the augmented copies it lost 6 falls.
- **`sustained_horizontal_s` 3.0 instead of 1.5**: fewer false alerts, but tuned on clips that were not held out. Wait for more own recordings before adopting it.
- **Grace period** ("not recovered within 1–3 s"): lost 4–8 falls, because the detector itself flips back to NORMAL in the middle of a fall. That is why the "I'm OK" cancel is manual.
- **Tighter `legs_under_threshold`** to catch the remaining 5 bend alerts: 0.2 removes 4 false alerts but loses 6 falls, because a person sitting on the floor after a fall reads the same as a crouch. Kept 0.7.

**End-to-end proof (2026-11-29, run_20261129_134340).** A live fall → FALLEN with confidence 0.84 → alarm → SMS sent after the 10 s window (textbee HTTP 200), and the user received it. A second real fall was also caught. **2/2 falls alerted, 0 false.**

---

## Stage 9: Clean-up (2026-11-29)

The folder was tidied, and this history was written before anything was removed. Removed (moved to the Windows Recycle Bin, so it can be restored from there):

| Removed | What it was | Why it was safe to remove |
|---|---|---|
| `.venv/`, `.venv-1/` | Virtual environments without OpenCV | Never usable; system Python is used. Rebuild one from `requirements.txt` |
| `.dist/`, `__pycache__/` | Empty build folder, Python cache | Regenerated automatically |
| `.superpowers/` | Work ledger of the finished multi-person task | Results recorded in `PROGRESS.md` (2026-11-27) |
| `documentation/` (6 files) | Old plans: BUG_ANALYSIS, IMPLEMENTATION_ROADMAP, INTEGRATION_PLAN, PHASE2_PHASE3_PLAN, PHASE3_QUICKSTART, PHASE_3_4_5_SUMMARY | Quoted pixel/degree thresholds and file names that no longer exist; their content is summarised in Stages 2–4 above |
| `experiments/legacy/` | v1, v4, v5 scripts and the old feature calculator | Superseded by the current modules (Stages 1–2) |
| `experiments/their_model_test/` | Other project's model outputs on our runs | Findings in Stage 3 |
| `phase1_mediapipe_pose/outputs/` | 16 MB raw landmark CSV from v4 | Not used by any code |
| `phase2_feature_extraction/extract_features.py` + `outputs/` | Offline extractor and its empty CSV | Replaced by `phase3_dataset_preparation/prepare_dataset.py` |
| Stub files (2–6 lines each): `preprocess.py`, `create_splits.py`, `dataset_analysis.py`, `train.py`, `predict.py`, empty `phase4_model_training/models/`, `temporal_analyzer.py`, `fall_confirmation.py`, all of `phase6_raspberry_pi/` | Placeholders with only a TODO line | Splits and evaluation are done in `evaluate.py`; temporal logic and confirmation live inside `FallDetector`; no model was trained (rules won). Phase 6 files will be written when the Pi work starts |
| 3 runs in `experiments/runs/`: `run_20261121_150023`, `run_20261127_225456`, `run_20261127_173138` | Empty or unreadable recordings | No events, or a broken MP4 |

---

## Where things stand

- **Working:** live multi-person detection, alarm, 10 s "I'm OK" window, SMS through textbee, prayer pause.
- **Measured:** 90 % of held-out public falls caught with 7/61 false alarms; 21/27 own falls caught; about 2 false alerts per minute during deliberate bending and kneeling on our camera.
- **Not done yet:**
  - running on the Raspberry Pi 5;
  - physical "I'm OK" and pause buttons;
  - a long normal-activity session to count false alarms per hour;
  - falls that end lying flat;
  - an offline SMS backup.

See `PROGRESS.md` → Next steps.
