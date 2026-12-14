"""Record raw camera video (no overlays) for building test cases, e.g. on the Raspberry Pi.

Saves exactly what the detector sees, so the clip can later be replayed through the pipeline with
evaluation/person_gate_replay.py --videos <file>.

Usage (from the project root):
    python scripts/record_raw.py --name hand_close --seconds 20             # camera from dashboard settings
    python scripts/record_raw.py --name lie_floor_1 --seconds 40 --camera-type pi
Files: experiments/recordings/<name>_<time>.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.camera import open_camera

OUT_DIR = ROOT / "experiments" / "recordings"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="short label, e.g. hand_close, chair_empty, lie_floor_1")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--camera-index", type=int, default=None)
    ap.add_argument("--camera-type", choices=("pi", "usb"), default=None)
    ap.add_argument("--countdown", type=int, default=3)
    args = ap.parse_args()

    kw = {}
    if args.camera_index is not None:
        kw["index"] = args.camera_index
    if args.camera_type:
        kw["camera_type"] = args.camera_type
    cam = open_camera(**kw)
    ok, frame = cam.read()
    if not ok:
        sys.exit("camera read failed")
    h, w = frame.shape[:2]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    # measure the real frame rate first, then write frames as they arrive (no buffering in RAM)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 2.0:
        n += cam.read()[0]
    fps = max(n / (time.perf_counter() - t0), 1.0)
    for i in range(args.countdown, 0, -1):
        print(f"recording in {i}...", flush=True)
        time.sleep(1)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    count, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < args.seconds:
        ok, frame = cam.read()
        if ok:
            writer.write(frame)
            count += 1
    writer.release()
    cam.release()
    fps = count / max(time.perf_counter() - t0, 1e-6)
    frames = range(count)
    print(f"Saved {path} ({len(frames)} frames, {fps:.1f} fps, {w}x{h})")


if __name__ == "__main__":
    main()
