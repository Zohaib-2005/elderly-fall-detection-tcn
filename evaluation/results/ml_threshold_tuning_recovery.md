# ML detector threshold tuning (validation folds only)

Tuned on out-of-fold predictions of the 5 CV fold models: public-val clips (30, scored by all 5 fold
models) plus each own clip scored by the fold model that never saw it. The public test split was not used.
Constraints: own false alarms < 2.15/min and public-val normal clips alarmed
< 11.5% (rule baseline). Objective: event F1. Because own clips were used to tune,
the tuned own numbers below are validation numbers, not an independent test.

## TCN

Chosen: **alarm on FALLING, enter p>=0.92, EMA 0.45, 8 confirm frames**
289 of 343 settings met both limits.

| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| alarm on FALLING, enter p>=0.92, EMA 0.45, 8 confirm frames | 0.796 | 76.9% | 82.6% | 18/27 | 11 (1.39/min) | 72/90 | 6/60 (10.0%) | yes |
| untuned (medium preset, alarm on FALLING) | 0.730 | 99.1% | 57.7% | 26/27 | 45 (5.68/min) | 90/90 | 27/60 (45.0%) | no |

Top 10 feasible settings by F1 (TCN):

| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| alarm on FALLING, enter p>=0.92, EMA 0.45, 8 confirm frames | 0.796 | 76.9% | 82.6% | 18/27 | 11 (1.39/min) | 72/90 | 6/60 (10.0%) | yes |
| alarm on FALLEN, enter p>=0.86, fallen p>=0.65 for 0.35s, EMA 0.65, 2 confirm frames | 0.790 | 69.2% | 92.0% | 14/27 | 3 (0.38/min) | 67/90 | 3/60 (5.0%) | yes |
| alarm on FALLEN, enter p>=0.86, fallen p>=0.65 for 0.35s, recovery check, EMA 0.65, 2 confirm frames | 0.786 | 69.2% | 91.0% | 14/27 | 4 (0.51/min) | 67/90 | 3/60 (5.0%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.45, 4 confirm frames | 0.785 | 70.1% | 89.1% | 14/27 | 5 (0.63/min) | 68/90 | 4/60 (6.7%) | yes |
| alarm on FALLEN, enter p>=0.86, fallen p>=0.65 for 0.35s, EMA 0.25, 2 confirm frames | 0.785 | 70.1% | 89.1% | 14/27 | 5 (0.63/min) | 68/90 | 4/60 (6.7%) | yes |
| alarm on FALLEN, enter p>=0.86, fallen p>=0.65 for 0.35s, EMA 0.45, 2 confirm frames | 0.785 | 70.1% | 89.1% | 14/27 | 5 (0.63/min) | 68/90 | 4/60 (6.7%) | yes |
| alarm on FALLEN, enter p>=0.7, fallen p>=0.75 for 0.35s, EMA 0.65, 2 confirm frames | 0.784 | 66.7% | 95.1% | 13/27 | 2 (0.25/min) | 65/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.7, fallen p>=0.75 for 0.35s, EMA 0.65, 4 confirm frames | 0.784 | 66.7% | 95.1% | 13/27 | 2 (0.25/min) | 65/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.75, fallen p>=0.75 for 0.35s, EMA 0.65, 2 confirm frames | 0.784 | 66.7% | 95.1% | 13/27 | 2 (0.25/min) | 65/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.75, fallen p>=0.75 for 0.35s, EMA 0.65, 4 confirm frames | 0.784 | 66.7% | 95.1% | 13/27 | 2 (0.25/min) | 65/90 | 2/60 (3.3%) | yes |

## TCN_HN

Chosen: **alarm on FALLING, enter p>=0.92, EMA 0.65, 8 confirm frames**
290 of 343 settings met both limits.

| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| alarm on FALLING, enter p>=0.92, EMA 0.65, 8 confirm frames | 0.811 | 78.6% | 83.6% | 20/27 | 11 (1.39/min) | 72/90 | 6/60 (10.0%) | yes |
| untuned (medium preset, alarm on FALLING) | 0.752 | 97.4% | 61.3% | 24/27 | 41 (5.18/min) | 90/90 | 22/60 (36.7%) | no |

Top 10 feasible settings by F1 (TCN_HN):

| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| alarm on FALLING, enter p>=0.92, EMA 0.65, 8 confirm frames | 0.811 | 78.6% | 83.6% | 20/27 | 11 (1.39/min) | 72/90 | 6/60 (10.0%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.25, 2 confirm frames | 0.810 | 70.9% | 94.3% | 15/27 | 4 (0.51/min) | 68/90 | 1/60 (1.7%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.25, 4 confirm frames | 0.810 | 70.9% | 94.3% | 15/27 | 4 (0.51/min) | 68/90 | 1/60 (1.7%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, recovery check, EMA 0.25, 2 confirm frames | 0.810 | 70.9% | 94.3% | 15/27 | 4 (0.51/min) | 68/90 | 1/60 (1.7%) | yes |
| alarm on FALLEN, enter p>=0.75, fallen p>=0.65 for 0.35s, EMA 0.65, 4 confirm frames | 0.808 | 73.5% | 89.6% | 15/27 | 7 (0.88/min) | 71/90 | 3/60 (5.0%) | yes |
| alarm on FALLEN, enter p>=0.78, fallen p>=0.65 for 0.35s, EMA 0.65, 2 confirm frames | 0.808 | 73.5% | 89.6% | 15/27 | 7 (0.88/min) | 71/90 | 3/60 (5.0%) | yes |
| alarm on FALLEN, enter p>=0.75, fallen p>=0.65 for 0.35s, EMA 0.25, 4 confirm frames | 0.806 | 72.6% | 90.4% | 16/27 | 7 (0.88/min) | 69/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.78, fallen p>=0.65 for 0.35s, EMA 0.45, 4 confirm frames | 0.806 | 72.6% | 90.4% | 15/27 | 6 (0.76/min) | 70/90 | 3/60 (5.0%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.65, 2 confirm frames | 0.806 | 72.6% | 90.4% | 14/27 | 6 (0.76/min) | 71/90 | 3/60 (5.0%) | yes |
| alarm on FALLEN, enter p>=0.86, fallen p>=0.65 for 0.35s, EMA 0.65, 2 confirm frames | 0.806 | 72.6% | 90.4% | 14/27 | 6 (0.76/min) | 71/90 | 3/60 (5.0%) | yes |
