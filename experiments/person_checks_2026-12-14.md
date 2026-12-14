# Fake skeletons and missed lying: fixes and measurements (2026-12-14)

The default detector (models/fall_tcn_hn.onnx, tuned preset) is unchanged. Three new options exist, all off by default:
dashboard Settings -> "Person check", "Person detector", "Long-lie alert".

## What the error videos show

The 8 videos in `OneDrive\Pictures\Error videos of pi` are phone recordings of the dashboard screen, so they cannot be
replayed through the pipeline. They show: a skeleton fitted to a standing person's hands/upper body; FALLING raised while
crouching or sitting on the floor next to a chair; and lying on the floor next to the chair staying NORMAL.

## Root causes

- **Fake skeletons:** MediaPipe Pose fits a whole-body template to anything its detector accepts (a hand near the lens,
  a chair with clothes on it). The ML detector accepted any skeleton with one hip plus a nose or shoulder, so a fake
  hip moving down looked like a fall.
- **Lying not detected:** the TCN alarms on the falling motion. Lying down calmly is labelled NORMAL in training
  (own `adl_lie` clip and dataset lie-down clips), and there was no rule for "on the floor for a long time".

## Options added

| Option | What it does | Cost |
|---|---|---|
| Person check | A track may only start an alarm if both shoulders and both hips are visible, limb lengths are humanly possible (bounds from the 99.5th percentile of 86k real frames), and this holds in 6 of the last 10 frames | ~0 ms |
| Person detector | EfficientDet-Lite0 (MediaPipe ObjectDetector, person class) every 10th frame; a track must have been confirmed as a person within the last 10 s to start an alarm | 73–90 ms per call on this laptop (about 8 ms per frame on average); not yet measured on the Pi |
| Long-lie alert | FALLEN if a (valid) person stays horizontal and low (body angle >= 63 degrees and hips near feet height) for 15/30/60/120 s | ~0 ms |

## Measurements

Validation folds (out-of-fold, same data as the threshold experiment; public test not used):

| Setting | Own falls | Public-val falls | Own false alarms / min | Public-val normal alarmed |
|---|---:|---:|---:|---:|
| Default | 20/27 | 72/90 | 1.39 | 6/60 |
| + person check | 20/27 | 72/90 | 1.39 | 6/60 |
| + long lie 30 s | 20/27 | 72/90 | 1.39 | 6/60 |
| + person check + long lie 30 s | 20/27 | 72/90 | 1.39 | 6/60 |

A first person check that also required a knee or ankle cost 5 own falls (a leg is hidden in 22% of frames around real
falls), so that requirement was removed.

Full pipeline on the 13 own videos (pose run fresh; the default model was trained on these clips, so absolute numbers are
optimistic, the comparison is what matters):

| Setting | Falls caught | Extra alarms in fall videos | Alarms in 7.9 min of normal videos |
|---|---:|---:|---:|
| Default | 19/27 | 4 | 0 |
| + person check | 19/27 | 4 | 0 |
| + person check + person detector, every frame must be confirmed | 9/27 | 0 | 0 |
| + person check + person detector, 10 s confirmation memory | 17/27 | 2 | 0 |

The person detector misses many people mid-fall or lying (especially falling backward), so requiring it costs falls.

## Status and what is needed

- Person check and long-lie alert: no measurable cost on validation or on the own videos. Their benefit for hands,
  chairs and long lies cannot be measured yet because there is no raw footage of those cases.
- Person detector: cuts extra alarms but costs 2 of 19 falls even with the 10 s memory; keep it off for now.
- Needed: raw camera clips from the Pi (`python scripts/record_raw.py --name <label> --seconds 30`):
  hand close to the camera (2-3 clips), an empty chair / chair with clothes (2), lying on the floor in several ways (5-6,
  stay down at least 40 s), lying on a bed or sofa (2), and normal walking/sitting (2). Then
  `python evaluation/person_gate_replay.py --videos experiments/recordings/*.mp4` compares all settings.
## Update (same day): simplified

Per the user: the person check is now always on (part of `ML_TUNED_PRESETS`) and has no setting. The person detector was removed (code, setting and the EfficientDet model file). The long-lie alert was removed from Settings; `MLFallDetector(long_lie_s=...)` remains, off, as future work.
