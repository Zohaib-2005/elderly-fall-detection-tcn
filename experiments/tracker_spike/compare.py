"""Throwaway spike (2026-12-01): compare person trackers on a recorded video.

Run with the Norfair venv (system Python + norfair, see PROGRESS.md):
  <nfenv>\\Scripts\\python experiments\\tracker_spike\\compare.py solo

Trackers, all fed the same MediaPipe skeletons (after suppress_duplicates):
  A "today"    PersonTracker as used live
  B "ours+cmc" PersonTracker, stored boxes moved by the camera motion first
  C "norfair"  Norfair on body keypoints + its optical-flow MotionEstimator
Each also gets a "shown" number: 1..N in arrival order, closing up when someone is dropped.
Writes <name>_compare.avi (3 panels), <name>_labels.csv and prints a summary.
"""

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from norfair import Detection, Tracker
from norfair.camera_motion import MotionEstimator, TranslationTransformationGetter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root
from phase1_mediapipe_pose.pose_detector import create_landmarker, ensure_model, to_mp_image
from phase5_fall_detection_system.person_tracker import PersonTracker, skeleton_box, suppress_duplicates

BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]  # shoulders, arms, hips, legs
LOST_S = 3.0  # same as TRACK_MAX_LOST_S


class ShownNumbers:
    """Raw IDs -> 1..N in arrival order; a dropped ID frees its slot and later people move up."""

    def __init__(self):
        self.order = []

    def update(self, alive_ids):
        alive = set(alive_ids)
        self.order = [i for i in self.order if i in alive]
        self.order += sorted(alive - set(self.order))
        return {raw: n + 1 for n, raw in enumerate(self.order)}


def camera_motion(prev_gray, gray, boxes_px):
    """2x3 affine from prev frame to this one, from background corners (people masked out)."""
    mask = np.full(gray.shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes_px:
        mask[max(int(y1), 0):int(y2), max(int(x1), 0):int(x2)] = 0
    pts = cv2.goodFeaturesToTrack(prev_gray, 200, 0.01, 15, mask=mask)
    if pts is None or len(pts) < 8:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
    good = st.ravel() == 1
    if good.sum() < 8:
        return None
    m, _ = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC)
    return m


def move_box(box, m, w, h):
    corners = np.array([[box[0] * w, box[1] * h], [box[2] * w, box[1] * h],
                        [box[0] * w, box[3] * h], [box[2] * w, box[3] * h]])
    moved = corners @ m[:, :2].T + m[:, 2]
    return (moved[:, 0].min() / w, moved[:, 1].min() / h, moved[:, 0].max() / w, moved[:, 1].max() / h)


def keypoint_distance(detection, tracked):
    """Mean body-keypoint distance in body sizes (points both see with visibility >= 0.5)."""
    both = (detection.scores > 0.5) & (tracked.last_detection.scores > 0.5)
    if both.sum() < 3:
        both = np.ones_like(both, bool)
    d = np.linalg.norm(detection.points[both] - tracked.estimate[both], axis=1).mean()
    return d / detection.data["size"]


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "solo"
    here = Path(__file__).resolve().parent
    if not (here / f"{name}.avi").exists():
        raise SystemExit(f"No recording {here / f'{name}.avi'}: run record.py {name} first")
    cap = cv2.VideoCapture(str(here / f"{name}.avi"))
    times_file = here / f"{name}_times.csv"
    times = [float(x) for x in times_file.read_text().split()[1:]] if times_file.exists() else None
    fps = 15.0 if not times else (len(times) - 1) / max(times[-1] - times[0], 1e-6)

    landmarker = create_landmarker(ensure_model())
    today, cmc = PersonTracker(), PersonTracker()
    nf = Tracker(distance_function=keypoint_distance, distance_threshold=1.0,
                 hit_counter_max=max(int(LOST_S * fps), 2), initialization_delay=3)
    motion = MotionEstimator(transformations_getter=TranslationTransformationGetter())
    shown = {k: ShownNumbers() for k in ("today", "ours+cmc", "norfair")}
    raw_seen = {k: set() for k in shown}
    ms = {k: [] for k in ("mediapipe", "today", "cmc_motion", "ours+cmc", "norfair")}
    rows, writer, prev_gray = [], None, None

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = times[i] if times and i < len(times) else i / fps
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        t0 = time.perf_counter()
        result = landmarker.detect_for_video(to_mp_image(frame), int(t * 1000))
        ms["mediapipe"].append((time.perf_counter() - t0) * 1000)
        poses = result.pose_landmarks or []
        boxes = [skeleton_box(lms) for lms in poses]
        vis = [sum((p.visibility or 0) for p in lms) / max(len(lms), 1) for lms in poses]
        boxes = suppress_duplicates(boxes, vis)
        keep = [k for k, b in enumerate(boxes) if b is not None]
        boxes_px = [(boxes[k][0] * w, boxes[k][1] * h, boxes[k][2] * w, boxes[k][3] * h) for k in keep]

        out = {}
        t0 = time.perf_counter()
        ids = today.update(boxes, t)
        ms["today"].append((time.perf_counter() - t0) * 1000)
        out["today"] = ({ids[k]: boxes[k] for k in keep}, today.active_ids)

        t0 = time.perf_counter()
        m = camera_motion(prev_gray, gray, boxes_px) if prev_gray is not None else None
        ms["cmc_motion"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        if m is not None:
            for tr in cmc._tracks.values():
                tr.box = move_box(tr.box, m, w, h)
        ids = cmc.update(boxes, t)
        ms["ours+cmc"].append((time.perf_counter() - t0) * 1000)
        out["ours+cmc"] = ({ids[k]: boxes[k] for k in keep}, cmc.active_ids)

        t0 = time.perf_counter()
        mask = np.ones((h, w), frame.dtype)
        for x1, y1, x2, y2 in boxes_px:
            mask[max(int(y1), 0):int(y2), max(int(x1), 0):int(x2)] = 0
        transform = motion.update(frame, mask)
        dets = []
        for k in keep:
            lms = poses[k]
            pts = np.array([[lms[j].x * w, lms[j].y * h] for j in BODY])
            sc = np.array([lms[j].visibility or 0 for j in BODY])
            size = max(boxes_px[keep.index(k)][2] - boxes_px[keep.index(k)][0],
                       boxes_px[keep.index(k)][3] - boxes_px[keep.index(k)][1], 1.0)
            dets.append(Detection(points=pts, scores=sc, data={"k": k, "size": size}))
        tracked = nf.update(dets, coord_transformations=transform)
        ms["norfair"].append((time.perf_counter() - t0) * 1000)
        nf_boxes = {o.id: boxes[o.last_detection.data["k"]] for o in tracked
                    if o.last_detection in dets}
        out["norfair"] = (nf_boxes, [o.id for o in nf.tracked_objects if o.id is not None])

        panels, row = [], {"frame": i, "t": round(t, 2), "people_seen": len(keep)}
        for key, (seen, alive) in out.items():
            raw_seen[key].update(seen)
            numbers = shown[key].update(alive)
            panel = frame.copy()
            labels = []
            for raw, b in sorted(seen.items()):
                n = numbers.get(raw, "?")
                labels.append(f"P{n}(id{raw})")
                x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
                cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(panel, f"P{n}", (x1, max(y1 - 8, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
                cv2.putText(panel, f"id{raw}", (x1, max(y1 - 8, 30) + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            row[key] = " ".join(labels)
            cv2.putText(panel, f"{key}  t={t:5.1f}s", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            panels.append(cv2.resize(panel, (w // 2, h // 2)))
        rows.append(row)
        strip = np.hstack(panels)
        if writer is None:
            writer = cv2.VideoWriter(str(here / f"{name}_compare.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                     fps, (strip.shape[1], strip.shape[0]))
        writer.write(strip)
        prev_gray = gray
        i += 1

    writer.release()
    with open(here / f"{name}_labels.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"{name}: {i} frames, {fps:.1f} FPS recorded, frames with 0/1/2+ people: "
          f"{sum(r['people_seen'] == 0 for r in rows)}/{sum(r['people_seen'] == 1 for r in rows)}/"
          f"{sum(r['people_seen'] >= 2 for r in rows)}")
    for key in shown:
        shown_used = sorted({lab.split('(')[0] for r in rows for lab in r[key].split()})
        changes = sum(1 for a, b in zip(rows, rows[1:]) if a[key] and b[key] and a[key] != b[key])
        print(f"  {key:9s} raw IDs used {len(raw_seen[key]):3d} | shown labels used {shown_used} | label changes {changes}")
    for key, v in ms.items():
        print(f"  {key:10s} {np.mean(v):6.2f} ms/frame (p95 {np.percentile(v, 95):6.2f})")


if __name__ == "__main__":
    main()
