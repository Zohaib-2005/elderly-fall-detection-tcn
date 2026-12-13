# ML detector threshold tuning (validation folds only)

Tuned on out-of-fold predictions of the 5 CV fold models: public-val clips (30, scored by all 5 fold
models) plus each own clip scored by the fold model that never saw it. The public test split was not used.
Constraints: own false alarms < 2.15/min and public-val normal clips alarmed
< 11.5% (rule baseline). Objective: event F1. Because own clips were used to tune,
the tuned own numbers below are validation numbers, not an independent test.

## GRU

Chosen: **alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.25, 2 confirm frames**
210 of 289 settings met both limits.

| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.25, 2 confirm frames | 0.774 | 70.1% | 86.3% | 16/27 | 8 (1.01/min) | 66/90 | 5/60 (8.3%) | yes |
| untuned (medium preset, alarm on FALLING) | 0.742 | 98.3% | 59.6% | 26/27 | 39 (4.93/min) | 89/90 | 33/60 (55.0%) | no |

Top 10 feasible settings by F1 (GRU):

| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.25, 2 confirm frames | 0.774 | 70.1% | 86.3% | 16/27 | 8 (1.01/min) | 66/90 | 5/60 (8.3%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.25, 4 confirm frames | 0.774 | 70.1% | 86.3% | 16/27 | 8 (1.01/min) | 66/90 | 5/60 (8.3%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.25, 2 confirm frames | 0.772 | 70.9% | 84.7% | 16/27 | 9 (1.14/min) | 67/90 | 6/60 (10.0%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.25, 4 confirm frames | 0.772 | 70.9% | 84.7% | 16/27 | 9 (1.14/min) | 67/90 | 6/60 (10.0%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.45, 2 confirm frames | 0.768 | 69.2% | 86.2% | 16/27 | 8 (1.01/min) | 65/90 | 5/60 (8.3%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.45, 4 confirm frames | 0.768 | 69.2% | 86.2% | 16/27 | 8 (1.01/min) | 65/90 | 5/60 (8.3%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.75 for 0.35s, EMA 0.65, 4 confirm frames | 0.762 | 65.8% | 90.6% | 14/27 | 6 (0.76/min) | 63/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.65, 2 confirm frames | 0.762 | 68.4% | 86.0% | 15/27 | 8 (1.01/min) | 65/90 | 5/60 (8.3%) | yes |
| alarm on FALLEN, enter p>=0.92, fallen p>=0.65 for 0.35s, EMA 0.65, 4 confirm frames | 0.762 | 68.4% | 86.0% | 15/27 | 8 (1.01/min) | 65/90 | 5/60 (8.3%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.65, 2 confirm frames | 0.757 | 69.2% | 83.5% | 15/27 | 10 (1.26/min) | 66/90 | 6/60 (10.0%) | yes |

## TCN

Chosen: **alarm on FALLING, enter p>=0.92, EMA 0.45, 8 confirm frames**
217 of 289 settings met both limits.

| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| alarm on FALLING, enter p>=0.92, EMA 0.45, 8 confirm frames | 0.796 | 76.9% | 82.6% | 18/27 | 11 (1.39/min) | 72/90 | 6/60 (10.0%) | yes |
| untuned (medium preset, alarm on FALLING) | 0.730 | 99.1% | 57.7% | 26/27 | 45 (5.68/min) | 90/90 | 27/60 (45.0%) | no |

Top 10 feasible settings by F1 (TCN):

| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| alarm on FALLING, enter p>=0.92, EMA 0.45, 8 confirm frames | 0.796 | 76.9% | 82.6% | 18/27 | 11 (1.39/min) | 72/90 | 6/60 (10.0%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.45, 4 confirm frames | 0.785 | 70.1% | 89.1% | 14/27 | 5 (0.63/min) | 68/90 | 4/60 (6.7%) | yes |
| alarm on FALLEN, enter p>=0.65, fallen p>=0.75 for 0.35s, EMA 0.65, 2 confirm frames | 0.784 | 66.7% | 95.1% | 13/27 | 2 (0.25/min) | 65/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.65, fallen p>=0.75 for 0.35s, EMA 0.65, 4 confirm frames | 0.784 | 66.7% | 95.1% | 13/27 | 2 (0.25/min) | 65/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.75 for 0.35s, EMA 0.65, 2 confirm frames | 0.784 | 66.7% | 95.1% | 13/27 | 2 (0.25/min) | 65/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.75 for 0.35s, EMA 0.65, 4 confirm frames | 0.784 | 66.7% | 95.1% | 13/27 | 2 (0.25/min) | 65/90 | 2/60 (3.3%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.65, 4 confirm frames | 0.783 | 69.2% | 90.0% | 14/27 | 5 (0.63/min) | 67/90 | 3/60 (5.0%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.25, 2 confirm frames | 0.781 | 70.1% | 88.2% | 14/27 | 6 (0.76/min) | 68/90 | 4/60 (6.7%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.25, 4 confirm frames | 0.781 | 70.1% | 88.2% | 14/27 | 6 (0.76/min) | 68/90 | 4/60 (6.7%) | yes |
| alarm on FALLEN, enter p>=0.8, fallen p>=0.65 for 0.35s, EMA 0.45, 2 confirm frames | 0.781 | 70.1% | 88.2% | 14/27 | 6 (0.76/min) | 68/90 | 4/60 (6.7%) | yes |
