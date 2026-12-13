# Tuned vs untuned ML detector vs rule baseline (2026-12-13)

Thresholds were tuned with `scripts/tune_ml_thresholds.py` on the 5 cross-validation folds only (public-val clips
plus out-of-fold own clips). The 149-clip public test split was not used for tuning; it was replayed once per
model afterwards with `evaluation/evaluate_ml.py --preset models/tuned_presets.json`. No model is selected.

Tuned presets (`models/tuned_presets.json`):
- TCN: alarm on FALLING, enter probability >= 0.92, EMA 0.45, 8 confirm frames
- GRU: alarm on FALLEN only, enter probability >= 0.92, FALLEN probability >= 0.65 for 0.35 s, EMA 0.25, 2 confirm frames

| Detector | Public test falls caught | Public test normal clips alarmed | Own falls caught (out-of-fold) | Own false alarms / min (out-of-fold) |
|---|---:|---:|---:|---:|
| Rule baseline | 79/88 (89.8%) | 7/61 (11.5%) | 21/27 | 2.15 |
| TCN, untuned | 87/88 (98.9%) | 29/61 (47.5%) | 26/27 | 5.68 |
| TCN, tuned | 79/88 (89.8%) | 3/61 (4.9%) | 18/27 * | 1.39 * |
| GRU, untuned | 87/88 (98.9%) | 32/61 (52.5%) | 26/27 | 4.93 |
| GRU, tuned | 69/88 (78.4%) | 4/61 (6.6%) | 16/27 * | 1.01 * |

\* The own clips were part of the tuning data, so tuned own numbers are validation results, not an independent
test. Untuned own numbers come from the second CV run (the same fold models the tuning used).

Public test by dataset (tuned):

| Dataset | Rule falls | Rule normal alarmed | TCN tuned falls | TCN tuned normal alarmed | GRU tuned falls | GRU tuned normal alarmed |
|---|---:|---:|---:|---:|---:|---:|
| URFD | 12/15 | 3/20 | 13/15 | 0/20 | 9/15 | 1/20 |
| Le2i | 44/48 | 0/16 | 42/48 | 0/16 | 37/48 | 0/16 |
| CAUCAFall | 23/25 | 4/25 | 24/25 | 3/25 | 23/25 | 3/25 |

Reading:
- Tuned TCN matches the rule baseline's recall on the public test (79/88) with less than half its false-alarm
  clips (3/61 vs 7/61). On own clips it catches fewer falls than the rules (18 vs 21 of 27) at fewer false
  alarms (1.39 vs 2.15 per minute).
- Tuned GRU cuts false alarms too but loses more recall (69/88 public, 16/27 own), below the rule baseline.
- Tuning for F1 under the rule baseline's false-alarm limits trades a lot of recall: the untuned models caught
  87/88 but alarmed on about half of normal clips. Settings between the two (e.g. lower enter probability) sit
  on the same curve; `evaluation/results/ml_threshold_tuning.md` lists the top settings with their own trade-offs.
- Latency numbers printed by `evaluate_ml.py` in this run (TCN 3.8 ms, GRU 17.8 ms per frame) were taken while
  another job was using all CPU cores and are not reliable; the clean single-window ONNX numbers are 0.13 ms
  (TCN) and 0.19 ms (GRU).

Tuned missed public-test falls: TCN 9 (cauca_S6_Fall_left, fall-29/30-cam0, five Le2i Home/Coffee room clips),
GRU 19. Tuned false alarms: TCN cauca_S10_Walk, cauca_S1_Kneel, cauca_S3_Pick_up_object; GRU adl-11-cam0,
cauca_S10_Walk, cauca_S6_Pick_up_object, cauca_S7_Hop.
