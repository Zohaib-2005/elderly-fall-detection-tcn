# Hard-negative TCN: missed-fall audit, threshold experiment, sensitivity audit (2026-12-13)

The default detector was not changed. All numbers come from the saved out-of-fold predictions of the 5 CV fold
models (`models/oof_logits_hn.npz`): public-val clips plus own clips, each scored by a model that never saw its
video. The 149-clip public test set was not used.

## 1. The seven missed own falls

Produced by `evaluation/audit_missed_falls.py`; per-frame traces in `experiments/missed_fall_audit/*.csv`.
Own videos run at about 30 fps, so 8 confirmation frames = about 0.26 s.

How an alarm is confirmed (`MLFallDetector`, alarm on FALLING): each frame, the smoothed probability
EMA = 0.65 x raw + 0.35 x previous is compared with 0.92. Above it, a counter goes up by 1; below it, the counter
goes down by 1 (it is not reset). FALLING (the alarm) starts when the counter reaches 8. A track whose frames stop
for more than 0.5 s restarts its smoothing, and a person picked up again as a new track starts a new detector.

"Held 8 frames" in the earlier tables (`evaluation/own_fall_peaks.py`) meant: the highest value that a re-computed
smoothed probability stayed at or above for 8 consecutive detector frames inside the window. It approximates
the confirmation rule but is not identical: the real counter does not need the 8 frames to be consecutive, and the
earlier metric mixed tracks. The table below uses the real detector.

| Fall | Raw peak | Raw frames >= thr (longest run) | EMA peak | EMA frames >= thr (longest run) | Counter peak / needed | Track ids in window | Pose gaps > 0.25 s | Cause |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| fall_right_1 #4 | 0.780 | 0 | 0.678 | 0 | 8/8 | 2 | 0 (longest 0.00s) | an alarm fired 3.6s before the marked fall time, just outside the match window (counted as a false alarm), and the person was still FALLING/FALLEN |
| fall_slide_chair_1 #3 | 0.873 | 0 | 0.785 | 0 | 0/8 | 3 | 7 (longest 0.69s) | model never reached 0.92 (raw peak 0.873) |
| fall_slide_chair_1 #5 | 0.998 | 4 | 0.984 | 2 | 2/8 | 3 | 5 (longest 0.33s) | EMA >= 0.92 for at most 2 consecutive frame(s); the confirmation counter peaked at 2 of 8 |
| fall_slide_chair_1 #6 | 0.930 | 1 | 0.811 | 0 | 0/8 | 2 | 0 (longest 0.00s) | raw probability reached 0.92 for 1 frame(s), but smoothing kept the EMA below it (EMA peak 0.811) |
| fall_forward_1 #3 | 0.843 | 0 | 0.830 | 0 | 0/8 | 2 | 0 (longest 0.00s) | model never reached 0.92 (raw peak 0.843) |
| fall_forward_1 #4 | 0.936 | 2 | 0.929 | 2 | 2/8 | 1 | 1 (longest 0.69s) | EMA >= 0.92 for at most 2 consecutive frame(s); the confirmation counter peaked at 2 of 8 |
| fall_left_1 #1 | 0.885 | 0 | 0.874 | 0 | 0/8 | 2 | 4 (longest 1.42s) | model never reached 0.92 (raw peak 0.885) |

Root causes:
- **Model not confident enough (4 falls):** slide_chair_1 #3 (raw peak 0.873), forward_1 #3 (0.843), fall_left_1 #1 (0.885),
  and slide_chair_1 #6, where the raw value touched 0.930 for a single frame and smoothing kept the EMA at 0.811.
  slide_chair_1 #3 and fall_left_1 #1 also had several pose drop-outs (up to 0.69 s and 1.42 s) and the person was split
  across 2–3 track ids, which restarts the detector.
- **Confidence too brief (2 falls):** slide_chair_1 #5 (EMA 0.984) and forward_1 #4 (EMA 0.929) were above 0.92 for only 2
  consecutive frames, so the counter reached 2 of 8. slide_chair_1 #5 had 5 pose gaps and 3 track ids in the window.
- **Timing, not a miss of the event (1 fall):** fall_right_1 #4 raised an alarm 3.6 s before its marked time, just
  outside the 3 s match window. That alarm counts as a false alarm, and the fall as missed. The marked time may be late.
- **Smoothing:** decisive only for slide_chair_1 #6 (one raw frame above 0.92). For the others the raw probability
  itself was below 0.92, or the EMA also crossed 0.92 but too briefly.

## 2. Threshold / confirmation experiment (validation folds only)

Script `evaluation/threshold_experiment.py`; results in `experiments/threshold_confirm/`.

| Setting | Fall recall | Own falls | Public-val falls | Own false alarms / min | Public-val normal alarmed | F1 | Delay own (median) | Delay Le2i (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: 0.92 / 8 frames (current default = Medium) | 78.6% | 20/27 | 72/90 | 1.39 (11) | 6/60 (10.0%) | 0.811 | -0.29s (n=20) | +0.68s (n=47) |
| B: 0.92 / 6 frames | 80.3% | 20/27 | 74/90 | 1.52 (12) | 7/60 (11.7%) | 0.810 | -0.32s (n=20) | +0.60s (n=47) |
| C: 0.92 / 5 frames | 80.3% | 20/27 | 74/90 | 1.52 (12) | 8/60 (13.3%) | 0.803 | -0.34s (n=20) | +0.56s (n=47) |
| D: 0.90 / 8 frames | 80.3% | 21/27 | 73/90 | 1.39 (11) | 7/60 (11.7%) | 0.814 | -0.30s (n=21) | +0.64s (n=47) |
| High: 0.86 / 8 frames | 82.1% | 21/27 | 75/90 | 1.64 (13) | 7/60 (11.7%) | 0.814 | -0.45s (n=21) | +0.60s (n=47) |
| Low: 0.95 / 10 frames | 76.1% | 18/27 | 71/90 | 1.39 (11) | 4/60 (6.7%) | 0.805 | -0.26s (n=18) | +0.80s (n=47) |

Delay = first alarm minus the marked fall time (own) or annotated fall start (Le2i); negative means the alarm came before the marked time (the marks are approximate).

- Row A reproduces the tuning result exactly (20/27, 1.39/min, 6/60), so the replay is consistent.
- 6 or 5 frames (B, C) add 2 public-val falls but no own falls, and raise public-val normal alarms to 7–8 of 60.
- 0.90 / 8 (D) adds 1 own fall (21/27) at the same own false-alarm rate, but public-val normal alarms go from 6 to 7 of 60
  (11.7%, just above the rule baseline's 11.5%).
- Detection delay changes by under 0.15 s between settings.

## 3. Sensitivity settings

Checked in code: Low, Medium and High all load `fall_tcn_hn.onnx` with alarm on FALLING and EMA 0.65; enter
probability / confirm frames are 0.95/10, 0.92/8 and 0.86/8. Validation (same rows as above):

| Setting | Own falls | Own false alarms / min | Public-val normal alarmed | F1 |
|---|---:|---:|---:|---:|
| Low (0.95 / 10) | 18/27 | 1.39 | 4/60 (6.7%) | 0.805 |
| Medium (0.92 / 8, default) | 20/27 | 1.39 | 6/60 (10.0%) | 0.811 |
| High (0.86 / 8) | 21/27 | 1.64 | 7/60 (11.7%) | 0.814 |

Low has now been measured on validation data only; it has not been run on the public test or on new recordings.

## 4. Raspberry Pi 5

Not run: the Pi is not reachable from this session. `scripts/benchmark_pi5.py` now also logs system and process CPU %,
process RSS and system RAM, CPU clock, temperature and throttle flags, and `--duration` gives a sustained run with
first- vs last-minute FPS. `onnxruntime==1.29.0` was added to `requirements.txt` (needed by the default detector).
No Pi numbers exist yet; the laptop smoke test (20.7 FPS) is not a Pi measurement.