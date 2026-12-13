# Hard-negative TCN + recovery check (2026-12-13)

Same 5 video-grouped folds as before (`models/cv_results_run2.json`). Thresholds tuned on validation folds only
(`scripts/tune_ml_thresholds.py --grid recovery`, 343 settings per model); the public test was scored once afterwards.

Training change: per fold, a stage-1 TCN picks hard negatives (NORMAL windows from normal clips with
P(fall) >= 0.5: 11–117 per fold, 71 for the final model), then stage 2 retrains with each one repeated 4x and
the fall class weights x0.85. Model: `models/fall_tcn_hn.onnx` (34,843 parameters, 151 KB, 0.136 ms/window).

## Result

| Detector | Public test falls caught | Public test normal clips alarmed | Own falls (out-of-fold) * | Own false alarms / min * |
|---|---:|---:|---:|---:|
| Rule baseline | 79/88 (89.8%) | 7/61 (11.5%) | 21/27 | 2.15 |
| TCN, tuned (enter 0.92, EMA 0.45, 8 frames) | 79/88 (89.8%) | 3/61 (4.9%) | 18/27 | 1.39 |
| **Hard-negative TCN, tuned (enter 0.92, EMA 0.65, 8 frames)** | **82/88 (93.2%)** | **1/61 (1.6%)** | **20/27** | **1.39** |

\* Own clips were part of the tuning data, so these are validation numbers. Untuned, the hard-negative TCN
caught 24/27 own falls at 5.18 false alarms/min (TCN: 26/27 at 5.68).

Hard-negative TCN, public test by dataset: URFD 14/15 falls, 0/20 normal alarmed; Le2i 44/48, 0/16;
CAUCAFall 24/25, 1/25. Missed: cauca_S6_Fall_right, fall-29-cam0, le2i_Home_01_11, le2i_Home_01_5,
le2i_Home_02_33, le2i_Home_02_35. False alarm: cauca_S10_Walk.

## Lower thresholds (0.75–0.86), validation folds

Alarm on FALLING; own = 27 out-of-fold falls / 7.9 normal minutes; public-val = 90 fall and 60 normal clip
replays (30 clips x 5 fold models). None met both limits (own < 2.15/min and public-val alarmed < 11.5%, i.e.
at most 6/60): own recall comes back (21–24/27), but public-val alarms rise to 7–13 of 60.

| Model | Enter | EMA | Confirm frames | Own falls | Own FA/min | Public-val falls | Public-val normal alarmed |
|---|---:|---:|---:|---:|---:|---:|---:|
| TCN | 0.78 | 0.45 | 8 | 23/27 | 1.89 | 79/90 | 10/60 |
| TCN | 0.80 | 0.45 | 8 | 23/27 | 1.77 | 79/90 | 10/60 |
| TCN | 0.86 | 0.45 | 8 | 22/27 | 1.52 | 76/90 | 9/60 |
| Hard-negative TCN | 0.78 | 0.65 | 4 | 24/27 | 2.40 | 81/90 | 13/60 |
| Hard-negative TCN | 0.80 | 0.65 | 4 | 24/27 | 2.15 | 79/90 | 11/60 |
| Hard-negative TCN | 0.78 | 0.45 | 8 | 22/27 | 1.89 | 77/90 | 9/60 |
| Hard-negative TCN | 0.86 | 0.65 | 8 | 21/27 | 1.64 | 75/90 | 7/60 |

## Recovery check

With `alarm_on="fallen"`, turning the recovery check on gave the same or slightly worse validation results at
every setting tried (e.g. hard-negative TCN, enter 0.92: 15/27 own falls, 4 false alarms, 1/60 public-val, with
or without it). The alarm-on-FALLEN settings already suppress most brief spikes, but they also miss more own falls
(13–16/27), so the best settings for both models alarm on FALLING.
