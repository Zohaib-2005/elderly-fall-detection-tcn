"""Live fall-detection developer CLI.

Webcam -> MediaPipe pose -> normalized features -> ML sequence model (default:
models/fall_tcn_hn.onnx, tuned preset) or the rule-based state machine (Settings or --detector rule)
-> on-screen alert + alarm/SMS.

The per-frame work lives in core.session.DetectionSession (shared with
the dashboard); this script only adds the OpenCV window and the keys.

Run from the project root:
    python scripts/run_detector.py
Press Q or ESC to stop, O for "I'm OK", P to pause alerts for 15 min.
Stopping while an SMS is still counting down sends it right away.
Camera, sensitivity, room name and phones come from the dashboard's
app/dashboard/settings.json (defaults + .env ALERT_TO if it is missing).

Each run writes to experiments/runs/run_YYYYMMDD_HHMMSS/: alerts.json,
fall_events.json, clips.json and clips/clip_*.webm (short fall clips only,
no full-run video).
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import cv2

from core.config import OUTPUT_ROOT
from core.alerts import load_env
from core.session import DetectionSession, run_session
from app.dashboard.store import load_settings

SETTINGS_PATH = Path(__file__).resolve().parents[1] / "app" / "dashboard" / "settings.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=("ml", "rule"), default=None,
                    help="override the dashboard setting: ml = hard-negative TCN (default), rule = rule-based")
    args = ap.parse_args()
    recording_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"run_{recording_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== ELDERLY FALL DETECTION ==========")
    print("Model: MediaPipe Pose Landmarker Lite")
    print(f"Output folder: {run_dir}")
    print("Press Q or ESC to stop. Press O for \"I'm OK\" (cancels a pending SMS).")
    print("Press P to pause alerts for 15 min (e.g. prayer), P again to resume.\n")

    load_env()  # before load_settings: ALERT_TO is the default for alert_to
    settings = load_settings(SETTINGS_PATH)
    session = DetectionSession(run_dir, camera_index=settings["camera_index"],
                               camera_type=settings["camera_type"],
                               sensitivity=settings["sensitivity"],
                               location=settings["room_name"], recipients=settings["alert_to"],
                               detector_type=args.detector or settings["detector"],
                               person_check=settings["person_check"],
                               person_detector=settings["person_detector"],
                               long_lie_s=settings["long_lie_s"])
    print(f"Fall classifier: {args.detector or settings['detector']}")

    def on_frame(r):
        cv2.imshow("Elderly Fall Detection", r.annotated)
        if session.frame_idx % 30 == 0:
            print(f"Frame {session.frame_idx} | FPS {r.fps:.1f} | Fall state: {r.state.value}")
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return False
        if key == ord("o"):
            session.alerts.cancel()
        if key == ord("p"):
            session.alerts.toggle_pause()
        return True

    try:
        reason = run_session(session, on_frame)
    finally:
        cv2.destroyAllWindows()

    print("\n========== SESSION COMPLETE ==========")
    if reason == "camera_lost":
        print("Camera lost: no frame for 5 s.")
    print(f"Fall events logged: {run_dir / 'fall_events.json'}")
    print(f"Clips: {run_dir / 'clips'} ({len(session.recorder.clips)} saved)")
    print(f"Total falls detected: {len(session.fall_events)}")


if __name__ == "__main__":
    main()
