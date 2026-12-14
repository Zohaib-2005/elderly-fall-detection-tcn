"""Find clean README demo frames in the own fall videos (real pipeline + overlay, no alerts).

Keeps frames where exactly one person is tracked and:
  FALLING candidates: state FALLING, body clearly tilting (body angle >= 0.25)
  FALLEN candidates:  state FALLEN, person lying (body angle >= 0.40 and, if legs visible, hips near foot level)
At most a few candidates per fall event (spaced >= 0.5 s). Writes experiments/demo_candidates/*.jpg and a contact sheet.

Usage (from the project root):
    python evaluation/find_demo_candidates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.fall_detector import FallState
from core.person_monitor import PersonMonitor
from core.pose import create_landmarker, ensure_model, get_connections, to_mp_image
from core.visualization import draw_fall_alert, draw_hud, draw_person_label, draw_pose_with_fall_state

OWN = Path("E:/fall_datasets/own/original")
OUT = ROOT / "experiments" / "demo_candidates"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    conns = get_connections()
    saved = []
    for video in sorted(OWN.glob("own_fall_*.mp4")):
        lm = create_landmarker(ensure_model())
        mon = PersonMonitor()
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        i, last = 0, {"falling": -9.0, "fallen": -9.0}
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            i += 1
            h, w = frame.shape[:2]
            res = lm.detect_for_video(to_mp_image(frame), int(t * 1000))
            people = mon.update(res.pose_landmarks or [], t * 1000, w, h)
            if len(people) != 1:
                continue
            p = people[0]
            f = p.features
            angle, haf = f["body_angle"], f["hips_above_feet"]
            kind = None
            if p.state == FallState.FALLING and angle is not None and angle >= 0.25:
                kind = "falling"
            elif (p.state == FallState.FALLEN and angle is not None and angle >= 0.40
                  and (haf is None or haf < 0.35)):
                kind = "fallen"
            if kind is None or t - last[kind] < 0.5:
                continue
            last[kind] = t
            draw_pose_with_fall_state(frame, p.landmarks, p.states, conns, p.state)
            draw_fall_alert(frame, p.state, p.confidence, p.fallen_duration, mon.down_labels())
            frame = draw_hud(frame, p.assessment, p.state, p.fallen_duration, fps, people_count=1,
                             down_ids=mon.down_labels())
            draw_person_label(frame, p.box, p.label, p.state)
            name = f"{kind}_{video.stem.replace('own_fall_', '')}_{t:05.1f}s.jpg"
            cv2.imwrite(str(OUT / name), cv2.resize(frame, (960, int(h * 960 / w))), [cv2.IMWRITE_JPEG_QUALITY, 85])
            saved.append(name)
        cap.release()
        lm.close()
        print(video.name, "done", flush=True)
    print(len(saved), "candidates")


if __name__ == "__main__":
    main()
