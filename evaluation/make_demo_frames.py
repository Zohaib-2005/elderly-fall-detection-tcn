"""Render README demo frames from own recordings with the real pipeline and overlay (no alerts or SMS).

For each video it runs MediaPipe Pose + PersonMonitor (default ML detector) and draws the same overlay as the
dashboard, then saves the first FALLING frame, a FALLEN frame about 2 s later, and a NORMAL frame.

Usage (from the project root):
    python evaluation/make_demo_frames.py
Writes docs/images/demo_*.jpg.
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
OUT = ROOT / "docs" / "images"
SEVERITY = {FallState.NORMAL: 0, FallState.FALLING: 1, FallState.FALLEN: 2}


def render(video: Path, want: dict[str, float], max_s: float | None = None):
    """want: {"falling": t_after_s, ...}; returns {key: frame}."""
    lm = create_landmarker(ensure_model())
    mon = PersonMonitor()
    conns = get_connections()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    got, i, falling_at = {}, 0, None
    while True:
        ok, frame = cap.read()
        if not ok or (max_s and i / fps > max_s):
            break
        t = i / fps
        h, w = frame.shape[:2]
        res = lm.detect_for_video(to_mp_image(frame), int(t * 1000))
        people = mon.update(res.pose_landmarks or [], t * 1000, w, h)
        worst = max(people, key=lambda p: (SEVERITY[p.state], p.fallen_duration), default=None)
        state = worst.state if worst else FallState.NORMAL
        for p in people:
            draw_pose_with_fall_state(frame, p.landmarks, p.states, conns, p.state)
        draw_fall_alert(frame, state, worst.confidence if worst else 0.0,
                        max((p.fallen_duration for p in people), default=0.0), mon.down_labels())
        frame = draw_hud(frame, worst.assessment if worst else None, state,
                         max((p.fallen_duration for p in people), default=0.0), fps,
                         people_count=len(people), down_ids=mon.down_labels())
        for p in people:
            draw_person_label(frame, p.box, p.label, p.state)
        if "falling" in want and "falling" not in got and state == FallState.FALLING:
            got["falling"], falling_at = frame.copy(), t
        if "fallen" in want and "fallen" not in got and state == FallState.FALLEN and falling_at is not None \
                and t - falling_at >= want["fallen"]:
            got["fallen"] = frame.copy()
        if "normal" in want and "normal" not in got and t >= want["normal"] and people and state == FallState.NORMAL:
            got["normal"] = frame.copy()
        if len(got) == len(want):
            break
        i += 1
    cap.release()
    lm.close()
    return got


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    falls = render(OWN / "own_fall_left_1.mp4", {"falling": 0, "fallen": 2.0})
    sit = render(OWN / "own_adl_sit_1.mp4", {"normal": 8.0})
    bend = render(OWN / "own_adl_bend_1.mp4", {"normal": 12.0})
    for name, frame in (("demo_falling", falls.get("falling")), ("demo_fallen", falls.get("fallen")),
                        ("demo_normal_sitting", sit.get("normal")), ("demo_normal_bending", bend.get("normal"))):
        if frame is not None:
            scale = 960 / frame.shape[1]
            cv2.imwrite(str(OUT / f"{name}.jpg"), cv2.resize(frame, (960, int(frame.shape[0] * scale))),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            print("saved", name)
        else:
            print("not found", name)


if __name__ == "__main__":
    main()
