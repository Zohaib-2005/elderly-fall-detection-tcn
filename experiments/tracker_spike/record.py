"""Throwaway spike (2026-12-01): record a webcam video for the tracker comparison.

python experiments\tracker_spike\record.py [name]   -> experiments/tracker_spike/<name>.avi (+ _times.csv)
Q or ESC stops. Close the dashboard first (it holds the camera).
"""

import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root
from phase1_mediapipe_pose.camera import open_camera

name = sys.argv[1] if len(sys.argv) > 1 else "test"
out_dir = Path(__file__).resolve().parent
video_path = out_dir / f"{name}.avi"

cam = open_camera()
ok, frame = cam.read()
if not ok:
    raise SystemExit("Camera gave no frame")
h, w = frame.shape[:2]
writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (w, h))
times = []
start = time.time()
while True:
    ok, frame = cam.read()
    if not ok:
        continue
    now = time.time() - start
    writer.write(frame)
    times.append(now)
    preview = frame.copy()
    cv2.putText(preview, f"REC {now:5.1f} s   Q = stop", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow("Tracker test recording", preview)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break
writer.release()
cam.release()
cv2.destroyAllWindows()
(out_dir / f"{name}_times.csv").write_text("t\n" + "\n".join(f"{t:.4f}" for t in times) + "\n")
print(f"Saved {video_path} ({len(times)} frames, {times[-1]:.1f} s, {len(times) / max(times[-1], 1e-6):.1f} FPS)")
