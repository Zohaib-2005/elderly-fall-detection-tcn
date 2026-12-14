"""Full-pipeline replay of video files with and without the person checks (pose run once per frame).

Runs MediaPipe Pose on every frame and feeds three PersonMonitors side by side:
  baseline        hard-negative TCN, default preset
  skeleton        + skeleton check (person_gate)
  skeleton+det    + skeleton check + EfficientDet-Lite0 person confirmation (every 10th frame)
Own fall clips are scored with evaluate_own.match against fall_times.json; other clips report alarm counts.
Also reports the person detector's time per call.

Note: the default model was trained on all 13 own clips, so own-clip numbers are optimistic in absolute
terms; the point here is the difference between the three columns.

Usage (from the project root):
    python evaluation/person_gate_replay.py                 # all 13 own originals (E:/fall_datasets/own/original)
    python evaluation/person_gate_replay.py --videos a.mp4 b.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.fall_detector import FallState
from core.person_monitor import PersonMonitor
from core.person_validity import PersonDetectorGate
from core.pose import create_landmarker, ensure_model, to_mp_image
from evaluation.evaluate_own import MERGE_S, match

OWN_DIR = Path("E:/fall_datasets/own/original")
DOWN = (FallState.FALLING, FallState.FALLEN)


def replay(path: Path, gate: PersonDetectorGate):
    monitors = {
        "baseline": PersonMonitor(),
        "skeleton": PersonMonitor(ml_options={"person_gate": True}),
        "skeleton+det": PersonMonitor(ml_options={"person_gate": True}, person_detector=gate),
    }
    alarms = {k: [] for k in monitors}
    prev = {k: False for k in monitors}
    landmarker = create_landmarker(ensure_model())
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    gate._frame = 0
    det_ms, i = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            t_ms = i * 1000.0 / fps
            img = to_mp_image(frame)
            res = landmarker.detect_for_video(img, int(t_ms))
            due = gate._frame % gate.interval == 0
            gate.update(img, w, h)
            if due:
                det_ms.append(gate.last_ms)
            for k, m in monitors.items():
                m.update(res.pose_landmarks or [], t_ms, w, h)
                down = bool(m.people_down())
                if down and not prev[k] and (not alarms[k] or t_ms / 1000 - alarms[k][-1] >= MERGE_S):
                    alarms[k].append(t_ms / 1000)
                prev[k] = down
            i += 1
    finally:
        cap.release()
        landmarker.close()
    return alarms, det_ms, i / fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=None)
    args = ap.parse_args()
    videos = [Path(v) for v in args.videos] if args.videos else sorted(OWN_DIR.glob("*.mp4"))
    truth = {k: v for k, v in json.loads((ROOT / "datasets/annotations/fall_times.json").read_text()).items()
             if not k.startswith("_")}
    gate = PersonDetectorGate()
    rows, all_ms = [], []
    totals = {k: {"caught": 0, "falls": 0, "fa": 0, "normal_min": 0.0} for k in ("baseline", "skeleton", "skeleton+det")}
    for v in videos:
        alarms, det_ms, dur = replay(v, gate)
        all_ms += det_ms
        row = {"video": v.name, "seconds": round(dur, 1)}
        for k, a in alarms.items():
            if v.stem in truth:
                hits, extra = match(a, truth[v.stem])
                totals[k]["caught"] += int(sum(hits)); totals[k]["falls"] += len(hits)
                row[k] = f"{int(sum(hits))}/{len(hits)} falls, {extra} extra"
            else:
                totals[k]["fa"] += len(a); totals[k]["normal_min"] += dur / 60
                row[k] = f"{len(a)} alarms"
        rows.append(row)
        print(row, flush=True)
    out = ROOT / "experiments" / "person_gate"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"rows": rows, "totals": totals,
               "detector_ms": {"median": float(np.median(all_ms)), "mean": float(np.mean(all_ms)), "n": len(all_ms)}}
    (out / "replay.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["totals"], indent=1))
    print("person detector ms per call:", summary["detector_ms"])


if __name__ == "__main__":
    main()
