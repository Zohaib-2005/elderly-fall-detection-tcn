# Project status

## Goal

Camera-based elderly fall detection: MediaPipe Pose → posture features → per-person rule-based detector → local alarm, optional caregiver SMS, and short event clips. Raspberry Pi 5 is the deployment target.

## Roadmap

| Area | Status |
|---|---|
| Camera and pose pipeline | Implemented with MediaPipe Pose Lite; USB and picamera2 camera paths exist |
| Feature extraction and fall state machine | Implemented; thresholds were tuned against public and own recorded clips |
| Dataset replay and reporting | Implemented; reports and split metadata are checked in |
| Alerts and event clips | Implemented; SMS uses TextBee and needs an Android gateway plus internet |
| Web dashboard and CLI | Implemented; both drive the same `DetectionSession` pipeline |
| Raspberry Pi 5 validation | Not complete; camera, FPS, clip codec, and end-to-end alert path remain unverified |

## Current measured results

- Public held-out split: 79/88 fall clips caught and 7/61 normal clips with a false alarm. The test split was viewed once during selection; see `evaluation/results/dataset_results.md`.
- Own original clips: 21/27 falls caught and 17 false alerts across 7.9 minutes of normal activity, using the first FALLING/FALLEN trigger; see `evaluation/results/own_results.md`.
- Laptop multi-person pipeline has run around 10–14 FPS with one or two people in earlier checks. Current performance should be re-measured after relevant changes.
- User confirmed a real SMS was received during a prior laptop live test. Dashboard has no authentication and is intended only for a trusted private Wi-Fi.

## Known issues and limits

- Own recordings show too many false alerts for unattended use; a longer normal-activity recording and additional labelled falls are needed.
- Camera angle strongly affects image-based body angle and hip-drop features. Mount near chest height with a side view and keep the full body in frame.
- Clip-level scores do not measure event-time accuracy or false alarms per hour. Dataset camera views and activity distributions differ from home use.
- Multi-person tracking has not been validated with multiple real people and real falls. FPS may decrease with each tracked pose.
- Raspberry Pi 5 runtime, Pi camera operation, and VP80/WebM playback have not been tested end-to-end.
- Dashboard is unauthenticated on `0.0.0.0:5000`; do not expose it beyond a trusted private network.
- TextBee needs a configured phone and internet; SMS delivery is not guaranteed.

## Next steps

1. Record a 30–60 minute normal session plus more labelled falls from the target camera angle; measure false alarms per hour and missed falls.
2. Inspect missed/false clips and revise thresholds only with a documented tune/test split.
3. Test two or more people, real falls, and recovery behavior while recording FPS.
4. Validate the dashboard, Pi camera, clip playback, and SMS path on the Raspberry Pi 5.
5. Add authentication or another access-control boundary before using the dashboard outside an isolated trusted network.

## Task log

- 2026-12-06: Completed the feature-oriented repository migration, updated project guides and README, added dashboard screenshots and an architecture diagram, removed confirmed unused feature/config outputs, fixed dataset downloader import-time argument parsing, and corrected the moved dashboard-results fixture path. All 210 tests passed across 13 modules after migration.
- 2026-12-12/13: Added ML sequence models alongside the rule detector (rule stays the default; `--detector ml` opts in). New `scripts/train_models.py` trains a 34.8k-param TCN and a 29.7k-param GRU with 5-fold video-grouped CV (own clips via StratifiedGroupKFold) and exports `models/fall_tcn.onnx` and `models/fall_gru.onnx`; trained on Colab T4. Public test: both 87/88 falls vs rule 79/88, but 29/61 (TCN) and 32/61 (GRU) normal clips with a false alarm vs rule 7/61; own out-of-fold 26/27 falls vs 21/27 with ~5 false alarms/min vs 2.15. `evaluation/verify_ml.py` leakage + ONNX-loading checks all pass. No model selected yet; detector thresholds still untuned. Full report: `evaluation/results/tcn_gru_full_report.md`.
- 2026-12-13: Threshold tuning on validation folds only (`scripts/tune_ml_thresholds.py`, new `MLFallDetector(alarm_on='fallen')` option). Public test: tuned TCN 79/88 falls with 3/61 normal clips alarmed (rule 79/88, 7/61); tuned GRU 69/88, 4/61. Own out-of-fold (validation): TCN 18/27 at 1.39 FA/min, GRU 16/27 at 1.01 vs rule 21/27 at 2.15. See `evaluation/results/ml_tuned_comparison.md`. No model selected; rule detector still default.
- 2026-12-13: Hard-negative TCN (`models/fall_tcn_hn.onnx`, `train_models.py --hard-negatives 4 --pos-weight-scale 0.85`), tuned on validation: public test 82/88 falls with 1/61 normal clips alarmed (rule 79/88, 7/61); own out-of-fold 20/27 at 1.39 false alarms/min (validation). Post-fall recovery check (`MLFallDetector(recovery_check=True)`) added but gave no measurable gain. See `evaluation/results/tcn_hard_negatives_report.md`. Rule detector remains the app default.
- 2026-12-13: The hard-negative TCN (`models/fall_tcn_hn.onnx`, tuned preset) is now the default detector for the dashboard and CLI; the rule-based detector stays selectable in Settings. Added `scripts/benchmark_pi5.py` for Pi 5 end-to-end FPS. All tests and `evaluation/verify_ml.py` pass. Pi 5 benchmark still to be run on the device.
