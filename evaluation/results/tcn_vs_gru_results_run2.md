# TCN vs GRU (5-fold, video-grouped validation)

Training device: cuda. Validation = public-val clips + one own fold (StratifiedGroupKFold by video,
stratified fall/normal). Detector thresholds are the `MLFallDetector` medium preset in every fold (no tuning
on validation). False alarms count alarms in normal clips only. No model is selected here.

## Per fold

| Fold | Own clips held out | Model | Best epoch | Macro F1 | Fall F1 | Falls caught | False alarms | Normal min | FA / min |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | adl_bend_1, adl_sit_2, fall_right_1 | TCN | 25 | 0.697 | 0.740 | 23/23 | 23 | 4.3 | 5.38 |
| 0 | adl_bend_1, adl_sit_2, fall_right_1 | GRU | 19 | 0.707 | 0.741 | 22/23 | 20 | 4.3 | 4.68 |
| 1 | adl_close_1, adl_walk_1, fall_slide_chair_1 | TCN | 24 | 0.751 | 0.807 | 24/24 | 24 | 3.8 | 6.27 |
| 1 | adl_close_1, adl_walk_1, fall_slide_chair_1 | GRU | 13 | 0.717 | 0.822 | 23/24 | 16 | 3.8 | 4.18 |
| 2 | adl_kneel_1, fall_backward_1 | TCN | 8 | 0.732 | 0.811 | 23/23 | 5 | 3.2 | 1.58 |
| 2 | adl_kneel_1, fall_backward_1 | GRU | 13 | 0.735 | 0.811 | 23/23 | 13 | 3.2 | 4.10 |
| 3 | adl_lie_1, fall_forward_1, fall_slide_chair_2 | TCN | 5 | 0.695 | 0.743 | 23/24 | 15 | 3.8 | 3.94 |
| 3 | adl_lie_1, fall_forward_1, fall_slide_chair_2 | GRU | 21 | 0.669 | 0.692 | 24/24 | 17 | 3.8 | 4.46 |
| 4 | adl_sit_1, fall_left_1 | TCN | 14 | 0.709 | 0.788 | 23/23 | 18 | 2.8 | 6.54 |
| 4 | adl_sit_1, fall_left_1 | GRU | 4 | 0.746 | 0.823 | 23/23 | 12 | 2.8 | 4.36 |

## Averages and own out-of-fold totals

| Model | Params | ONNX size | Macro F1 (mean) | Fall F1 (mean) | Fall recall (pooled) | FA / min (pooled) | Own falls caught (OOF) | Own false alarms (OOF) | ONNX latency / window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TCN | 34,843 | 151 KB | 0.717 | 0.778 | 99.1% | 4.77 | 26/27 | 45 in 7.9 min (5.68/min) | 0.134 ms |
| GRU | 29,695 | 120 KB | 0.715 | 0.778 | 98.3% | 4.37 | 26/27 | 39 in 7.9 min (4.93/min) | 0.173 ms |

Latency: ONNX Runtime, CPU, 2 threads, batch 1, median of 300 runs on the machine that ran this script. The Raspberry Pi 5 will be slower.

Rule-based baseline for reference: 79/88 public test falls (89.8%), own 21/27 falls with 17 false alerts in 7.9 min (2.15/min).
