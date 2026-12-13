# TCN vs GRU vs rule-based baseline: full report (2026-12-13)

No model has been selected. The rule-based detector is still the default; the ML models run only with
`python scripts/run_detector.py --detector ml` and a model path. The Random Forest baseline (outside this repo)
was not touched.

## Setup

- Input: 46 features per frame (13 joints relative to hip centre and scaled by torso length, plus visibility
  flags, plus 7 posture features), resampled to 20 Hz, windows of 32 frames (1.6 s).
- Labels: NORMAL / FALLING / FALLEN at the last frame of each window. Le2i uses annotated fall frames, own
  clips use marked impact times, URFD and CAUCAFall use an estimated fall time (no frame labels exist).
- Models: TCN with 3 dilated causal residual blocks (34,843 parameters, 151 KB ONNX); 2-layer GRU (29,695
  parameters, 120 KB ONNX). Both: focal loss (gamma 1.5) with class weights favouring FALLING, AdamW,
  30 epochs, best epoch chosen on validation window score, training-only augmentation (mirror, ±10% scale,
  ±7° rotation, ±15% speed, small noise and joint dropout).
- Validation: 5 folds. Each fold validates on the public-val clips (30) plus one fold of own clips. Own clips
  are split with StratifiedGroupKFold by video (13 originals, 27 falls). Every own fall is scored by a model
  that never saw its video ("out-of-fold").
- Detector thresholds: the `MLFallDetector` medium preset everywhere, not tuned.
- Training ran on Google Colab (Tesla T4) in 33 minutes. Latency below is measured separately.

## 1. Cross-validation, per fold

| Fold | Own clips held out | Model | Best epoch | Macro F1 | Fall F1 | Falls caught | False alarms | Normal min | FA / min |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | adl_bend_1, adl_sit_2, fall_right_1 | TCN | 7 | 0.694 | 0.749 | 23/23 | 25 | 4.3 | 5.85 |
| 0 | adl_bend_1, adl_sit_2, fall_right_1 | GRU | 19 | 0.707 | 0.741 | 22/23 | 20 | 4.3 | 4.68 |
| 1 | adl_close_1, adl_walk_1, fall_slide_chair_1 | TCN | 19 | 0.741 | 0.810 | 24/24 | 20 | 3.8 | 5.23 |
| 1 | adl_close_1, adl_walk_1, fall_slide_chair_1 | GRU | 13 | 0.717 | 0.822 | 23/24 | 16 | 3.8 | 4.18 |
| 2 | adl_kneel_1, fall_backward_1 | TCN | 7 | 0.726 | 0.808 | 23/23 | 8 | 3.2 | 2.52 |
| 2 | adl_kneel_1, fall_backward_1 | GRU | 13 | 0.735 | 0.811 | 23/23 | 13 | 3.2 | 4.10 |
| 3 | adl_lie_1, fall_forward_1, fall_slide_chair_2 | TCN | 5 | 0.691 | 0.727 | 23/24 | 16 | 3.8 | 4.20 |
| 3 | adl_lie_1, fall_forward_1, fall_slide_chair_2 | GRU | 21 | 0.669 | 0.692 | 24/24 | 17 | 3.8 | 4.46 |
| 4 | adl_sit_1, fall_left_1 | TCN | 11 | 0.733 | 0.813 | 23/23 | 13 | 2.8 | 4.73 |
| 4 | adl_sit_1, fall_left_1 | GRU | 4 | 0.746 | 0.823 | 23/23 | 12 | 2.8 | 4.36 |

## 2. Cross-validation averages

| Model | Params | ONNX size | Macro F1 | Fall F1 | Fall recall (pooled) | FA / min (pooled) | Own falls caught (OOF) | Own false alarms (OOF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TCN | 34,843 | 151 KB | 0.717 | 0.782 | 99.1% | 4.60 | 26/27 | 43 in 7.9 min (5.43/min) |
| GRU | 29,695 | 120 KB | 0.715 | 0.778 | 98.3% | 4.37 | 26/27 | 39 in 7.9 min (4.93/min) |
| Rule baseline | – | – | – | – | – | – | 21/27 | 17 in 7.9 min (2.15/min) |

## 3. Public held-out test (149 clips, never used for training or model choice)

Final models were retrained on public-train + all 13 own clips. A clip counts as a false alarm if the detector
enters FALLING or FALLEN anywhere in a normal clip.

| Dataset | Rule: falls caught | Rule: false-alarm clips | TCN: falls caught | TCN: false-alarm clips | GRU: falls caught | GRU: false-alarm clips |
|---|---:|---:|---:|---:|---:|---:|
| URFD | 12/15 (80.0%) | 3/20 (15.0%) | 15/15 (100%) | 12/20 (60.0%) | 15/15 (100%) | 11/20 (55.0%) |
| Le2i | 44/48 (91.7%) | 0/16 (0.0%) | 47/48 (97.9%) | 1/16 (6.2%) | 47/48 (97.9%) | 5/16 (31.2%) |
| CAUCAFall | 23/25 (92.0%) | 4/25 (16.0%) | 25/25 (100%) | 16/25 (64.0%) | 25/25 (100%) | 16/25 (64.0%) |
| **All** | **79/88 (89.8%)** | **7/61 (11.5%)** | **87/88 (98.9%)** | **29/61 (47.5%)** | **87/88 (98.9%)** | **32/61 (52.5%)** |

Both ML models missed only `le2i_Home_01_5`. Most ML false alarms are on hops, kneeling, sitting down,
picking up objects and URFD daily activities.

## 4. Latency

| Measure | TCN | GRU | Rule |
|---|---:|---:|---:|
| ONNX model only, one 32-frame window (Colab CPU, 2 threads, median of 300) | 0.134 ms | 0.187 ms | – |
| Whole classifier per frame incl. buffer + resampling (this laptop, CPU busy with another job) | 4.77 ms | 2.47 ms | ~0.04 ms |

The classifier cost is small next to MediaPipe pose (tens of ms per frame), so either model should fit the
Pi 5 budget, but this has not been measured on the Pi. The per-frame numbers were taken while another job
was using all CPU cores, so they are pessimistic.

## 5. Checks

`python evaluation/verify_ml.py` — all checks passed:
- Public train (118 clips), val (30) and test (149) share no clip.
- The 5 own folds cover all 13 own originals exactly once; every fold holds out a fall and a normal clip;
  no augmented copies are used.
- In every fold, own train and own val share no video, and no training window is byte-identical to any
  validation or public-test window.
- `fall_tcn.onnx` and `fall_gru.onnx`: `MLFallDetector` ran each file on a real track and its logits match a
  direct onnxruntime call on the same window. `PersonMonitor(detector_type="ml", model_path=...)` builds
  `MLFallDetector` with that file. The default `PersonMonitor` still uses the rule-based `FallDetector`.

## 6. What the numbers say (no selection made)

- Both ML models catch far more falls than the rule baseline: 87–88 of 88 public test falls vs 79, and 26 of 27
  own falls vs 21.
- Both raise far more false alarms at the untuned medium preset: about half of public normal clips vs 11.5%,
  and 4.9–5.4 per minute on own normal activity vs 2.15 for the rules.
- TCN and GRU are close. TCN: slightly higher recall in CV and fewer false-alarm clips on the public test
  (29 vs 32). GRU: slightly fewer false alarms per minute in CV and on own clips, smaller file, lower
  per-frame cost here.
- The false-alarm gap is the main issue. The detector thresholds (enter probability, confirm frames,
  smoothing) were never tuned; tuning them on the validation split, or requiring FALLEN to persist before an
  alert, is the next lever and could trade some recall for far fewer alarms.

## 7. Limitations

- Own data is small (13 videos, 27 falls, 7.9 normal minutes); false alarms per hour cannot be estimated well.
- CAUCAFall subjects appear in train and test (different videos), so CAUCAFall results may be optimistic.
- URFD and CAUCAFall fall timing is estimated from the same features the models use.
- Colab's scikit-learn put own clips into different folds than the earlier local run; the folds used are the
  ones listed above (also in `models/cv_results.json`).
- Pi 5 latency and end-to-end FPS are not measured.

## Files

- `models/fall_tcn.onnx`, `models/fall_gru.onnx` (+ `.pt`, `_meta.json`), `models/cv_results.json`,
  `models/models_train.log`
- `evaluation/results/tcn_vs_gru_results.md` (CV tables), `ml_vs_rule_fall_tcn.md`, `ml_vs_rule_fall_gru.md`
- Scripts: `scripts/train_models.py`, `evaluation/evaluate_ml.py --model ...`, `evaluation/verify_ml.py`
