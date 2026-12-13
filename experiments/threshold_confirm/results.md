# Threshold / confirmation experiment (hard-negative TCN, validation folds only)

All settings: alarm on FALLING, EMA 0.65. Same out-of-fold predictions and evaluation logic for every row.
Own: 27 falls, 7.9 normal minutes. Public-val: 30 clips x 5 fold models = 90 fall and 60 normal replays.

| Setting | Fall recall | Own falls | Public-val falls | Own false alarms / min | Public-val normal alarmed | F1 | Delay own (median) | Delay Le2i (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: 0.92 / 8 frames (current default = Medium) | 78.6% | 20/27 | 72/90 | 1.39 (11) | 6/60 (10.0%) | 0.811 | -0.29s (n=20) | +0.68s (n=47) |
| B: 0.92 / 6 frames | 80.3% | 20/27 | 74/90 | 1.52 (12) | 7/60 (11.7%) | 0.810 | -0.32s (n=20) | +0.60s (n=47) |
| C: 0.92 / 5 frames | 80.3% | 20/27 | 74/90 | 1.52 (12) | 8/60 (13.3%) | 0.803 | -0.34s (n=20) | +0.56s (n=47) |
| D: 0.90 / 8 frames | 80.3% | 21/27 | 73/90 | 1.39 (11) | 7/60 (11.7%) | 0.814 | -0.30s (n=21) | +0.64s (n=47) |
| High: 0.86 / 8 frames | 82.1% | 21/27 | 75/90 | 1.64 (13) | 7/60 (11.7%) | 0.814 | -0.45s (n=21) | +0.60s (n=47) |
| Low: 0.95 / 10 frames | 76.1% | 18/27 | 71/90 | 1.39 (11) | 4/60 (6.7%) | 0.805 | -0.26s (n=18) | +0.80s (n=47) |

Delay = first alarm minus the marked fall time (own) or annotated fall start (Le2i); negative means the alarm came before the marked time (the marks are approximate).