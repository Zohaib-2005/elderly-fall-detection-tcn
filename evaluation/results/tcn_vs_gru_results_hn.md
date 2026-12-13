# TCN vs GRU (5-fold, video-grouped validation)

Training device: cuda. Validation = public-val clips + one own fold (StratifiedGroupKFold by video,
stratified fall/normal). Detector thresholds are the `MLFallDetector` medium preset in every fold (no tuning
on validation). False alarms count alarms in normal clips only. No model is selected here.

## Per fold

| Fold | Own clips held out | Model | Best epoch | Macro F1 | Fall F1 | Falls caught | False alarms | Normal min | FA / min |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | adl_bend_1, adl_sit_2, fall_right_1 | TCN | 16 | 0.703 | 0.771 | 23/23 | 16 | 4.3 | 3.74 |
| 1 | adl_close_1, adl_walk_1, fall_slide_chair_1 | TCN | 18 | 0.743 | 0.827 | 24/24 | 20 | 3.8 | 5.23 |
| 2 | adl_kneel_1, fall_backward_1 | TCN | 17 | 0.753 | 0.805 | 23/23 | 11 | 3.2 | 3.47 |
| 3 | adl_lie_1, fall_forward_1, fall_slide_chair_2 | TCN | 6 | 0.687 | 0.725 | 22/24 | 18 | 3.8 | 4.72 |
| 4 | adl_sit_1, fall_left_1 | TCN | 15 | 0.772 | 0.878 | 22/23 | 7 | 2.8 | 2.54 |

## Averages and own out-of-fold totals

| Model | Params | ONNX size | Macro F1 (mean) | Fall F1 (mean) | Fall recall (pooled) | FA / min (pooled) | Own falls caught (OOF) | Own false alarms (OOF) | ONNX latency / window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TCN | 34,843 | 151 KB | 0.731 | 0.801 | 97.4% | 4.04 | 24/27 | 41 in 7.9 min (5.18/min) | 0.136 ms |

Latency: ONNX Runtime, CPU, 2 threads, batch 1, median of 300 runs on the machine that ran this script. The Raspberry Pi 5 will be slower.

Rule-based baseline for reference: 79/88 public test falls (89.8%), own 21/27 falls with 17 false alerts in 7.9 min (2.15/min).
