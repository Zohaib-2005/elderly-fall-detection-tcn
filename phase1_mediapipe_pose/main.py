"""Phase 1: live pose tracking only (no fall detection).

Shows the skeleton and the landmark-quality status, useful for checking
camera framing and lighting. For the full fall-detection system run
phase5_fall_detection_system/main.py instead.

Run from the project root:
    python phase1_mediapipe_pose\\main.py
Press Q or ESC to stop.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import cv2

from phase1_mediapipe_pose.camera import open_camera
from phase1_mediapipe_pose.config import LABEL_INDICES, SHOW_LABELS
from phase1_mediapipe_pose.pose_detector import (
    create_landmarker,
    ensure_model,
    get_connections,
    to_mp_image,
)
from phase1_mediapipe_pose.pose_diagnostics import assess_pose, landmark_state


def draw_skeleton(frame, landmarks, states, connections):
    h, w = frame.shape[:2]
    for edge in connections:
        a, b = edge.start, edge.end
        if states[a] == "VALID" and states[b] == "VALID":
            p1 = (int(float(landmarks[a].x) * w), int(float(landmarks[a].y) * h))
            p2 = (int(float(landmarks[b].x) * w), int(float(landmarks[b].y) * h))
            cv2.line(frame, p1, p2, (0, 220, 0), 2, cv2.LINE_AA)
    for i, point in enumerate(landmarks):
        if states[i] == "VALID":
            x, y = int(float(point.x) * w), int(float(point.y) * h)
            cv2.circle(frame, (x, y), 4, (0, 80, 255), -1, cv2.LINE_AA)
            if SHOW_LABELS and i in LABEL_INDICES:
                cv2.putText(frame, str(i), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    landmarker = create_landmarker(ensure_model())
    connections = get_connections()
    camera = open_camera()
    origin_ns = time.perf_counter_ns()
    previous_ts = -1
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            ts = max(int((time.perf_counter_ns() - origin_ns) / 1e6), previous_ts + 1)
            previous_ts = ts
            result = landmarker.detect_for_video(to_mp_image(frame), ts)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                states = [landmark_state(p) for p in landmarks]
                a = assess_pose(landmarks, states)
                draw_skeleton(frame, landmarks, states, connections)
                text = f"{a['status']} | critical {a['critical_valid']}/8"
            else:
                text = "NO POSE"
            cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Phase 1 - Pose", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        landmarker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
