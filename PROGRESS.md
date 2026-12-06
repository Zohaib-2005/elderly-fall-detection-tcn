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
