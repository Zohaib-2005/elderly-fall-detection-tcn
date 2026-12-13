"""Extract per-person 46-channel pose+kinematic sequences and build leak-free TCN windows.

1. Creates a leak-free, video-grouped train/val/test split in datasets/splits/ml_split.json:
   - Public test split from datasets/splits/split.json (149 clips) is kept untouched
     for exact comparison with the rule-based baseline.
   - Public tune split (148 clips) is stratified 80/20 by (dataset, label) into train/val.
   - Own original recordings (13 clips) are split strictly by video into train (8),
     val (2), and test (3), with augmented copies excluded from val/test.

2. Runs MediaPipe Pose Landmarker Lite + PersonTracker + RealtimeFeatureCalculator
   + extract_ml_frame_features() over all labelled clips (caching per-clip tracks in
   datasets/processed/ml_tracks_cache.npz for fast re-windowing and benchmarking).

3. Labels each frame as NORMAL (0), FALLING (1), or FALLEN (2), resamples tracks to
   a uniform 20 Hz (dt=0.05 s) grid, and slices causal 32-frame (1.6 s) windows into
   datasets/processed/sequences.npz.

Usage (from the project root):
    python scripts/prepare_sequences.py
    python scripts/prepare_sequences.py --recompute-windows   # reuse cached tracks
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features import RealtimeFeatureCalculator
from core.landmark_quality import assess_pose, landmark_state
from core.ml_features import (
    ML_DT,
    ML_NUM_FEATURES,
    ML_WINDOW_SIZE,
    extract_ml_frame_features,
    resample_features_to_grid,
)
from core.person_tracker import PersonTracker, skeleton_box, suppress_duplicates
from core.pose import create_landmarker, ensure_model, to_mp_image
from evaluation.evaluate import SPLIT_JSON, dataset_of
from evaluation.prepare_dataset import (
    CAUCA_DIR,
    LE2I_DIR,
    LE2I_ROOMS,
    OWN_DIR,
    RAW_DIR as URFD_RAW_DIR,
    cauca_clips,
    le2i_clips,
    urfd_clips,
)

TRUTH_JSON = ROOT / "datasets" / "annotations" / "fall_times.json"
ML_SPLIT_JSON = ROOT / "datasets" / "splits" / "ml_split.json"
PROCESSED_DIR = ROOT / "datasets" / "processed"
TRACKS_CACHE_NPZ = PROCESSED_DIR / "ml_tracks_cache.npz"
SEQUENCES_NPZ = PROCESSED_DIR / "sequences.npz"

STATE_NORMAL = 0
STATE_FALLING = 1
STATE_FALLEN = 2
CLASS_NAMES = ("NORMAL", "FALLING", "FALLEN")

OWN_SPLIT = {
    "train": [
        "own_fall_backward_1",
        "own_fall_left_1",
        "own_fall_right_1",
        "own_fall_slide_chair_1",
        "own_adl_close_1",
        "own_adl_lie_1",
        "own_adl_sit_1",
        "own_adl_walk_1",
    ],
    "val": [
        "own_fall_slide_chair_2",
        "own_adl_sit_2",
    ],
    "test": [
        "own_fall_forward_1",
        "own_adl_bend_1",
        "own_adl_kneel_1",
    ],
}


def build_ml_split(public_split_path: Path = SPLIT_JSON, out_path: Path = ML_SPLIT_JSON, seed: int = 42) -> dict:
    """Create a video-grouped train/val/test split preserving the public held-out test set."""
    pub = json.loads(public_split_path.read_text(encoding="utf-8"))
    all_pub_clips = {c: lab for c, lab, _, _ in urfd_clips() + le2i_clips() + cauca_clips()}

    # Only include clips whose videos are actually present on disk.
    pub_test = sorted(c for c in pub["test"] if c in all_pub_clips)
    pub_tune = [c for c in pub["tune"] if c in all_pub_clips]

    rng = random.Random(seed)
    pub_train, pub_val = [], []
    groups = sorted({(dataset_of(c), all_pub_clips[c]) for c in pub_tune})
    for group in groups:
        names = sorted(c for c in pub_tune if (dataset_of(c), all_pub_clips[c]) == group)
        rng.shuffle(names)
        n_val = max(1, round(len(names) * 0.20))
        pub_val.extend(names[:n_val])
        pub_train.extend(names[n_val:])

    split = {
        "train": sorted(pub_train) + sorted(OWN_SPLIT["train"]),
        "val": sorted(pub_val) + sorted(OWN_SPLIT["val"]),
        "test": sorted(pub_test) + sorted(OWN_SPLIT["test"]),
        "public_test": sorted(pub_test),
        "own_train": sorted(OWN_SPLIT["train"]),
        "own_val": sorted(OWN_SPLIT["val"]),
        "own_test": sorted(OWN_SPLIT["test"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def le2i_fall_bounds(root: Path = LE2I_DIR) -> dict[str, tuple[int, int]]:
    """Return {clip_name: (fall_start_frame, fall_end_frame)} for Le2i fall clips."""
    bounds: dict[str, tuple[int, int]] = {}
    for room in LE2I_ROOMS:
        base = root / room / room
        ann_dir = next(base.glob("Annot*"))
        for video in sorted((base / "Videos").glob("*.avi")):
            ann = ann_dir / f"{video.stem}.txt"
            if not ann.exists():
                continue
            head = [line.strip() for line in ann.read_text().splitlines()[:2]]
            if len(head) < 2 or not all(h.isdigit() for h in head):
                continue
            s, e = int(head[0]), int(head[1])
            if s != 0 or e != 0:
                number = video.stem.split("(")[1].rstrip(")")
                bounds[f"le2i_{room}_{number}"] = (s, e)
    return bounds


def own_original_clips(root: Path = OWN_DIR):
    """(clip, label, path, right_half) for own original recordings only."""
    out = []
    for v in sorted((root / "original").glob("*.mp4")):
        label = "fall" if v.stem.startswith("own_fall_") else "adl"
        out.append((v.stem, label, v, False))
    return out


def extract_clip_tracks(path: Path, landmarker, right_half: bool) -> dict[int, dict]:
    """Run MediaPipe Lite + PersonTracker + 46-ch ML feature extraction on one clip."""
    if path.suffix.lower() == ".avi" and sys.platform == "win32":
        cap = cv2.VideoCapture(str(path), cv2.CAP_MSMF)
    else:
        cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    if not cap.isOpened() or fps <= 0:
        cap.release()
        raise RuntimeError(f"cannot read {path}")

    tracker = PersonTracker()
    calcs: dict[int, RealtimeFeatureCalculator] = {}
    prev_seen: dict[int, float] = {}
    prev_hip_y: dict[int, float | None] = {}
    tracks: dict[int, dict[str, list]] = {}

    frame_idx = 0
    last_ts = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = frame[:, frame.shape[1] // 2:] if right_half else frame
            h, w = rgb.shape[:2]
            capture_ms = frame_idx * 1000.0 / fps
            t_s = capture_ms / 1000.0
            ts = max(int(capture_ms), last_ts + 1)
            last_ts = ts

            res = landmarker.detect_for_video(to_mp_image(rgb), ts)
            poses = list(res.pose_landmarks or [])
            boxes = [skeleton_box(lms) for lms in poses]
            vis = [
                sum((getattr(p, "visibility", 0.0) or 0.0) for p in lms) / max(len(lms), 1)
                for lms in poses
            ]
            boxes = suppress_duplicates(boxes, vis)
            ids = tracker.update(boxes, t_s)

            for landmarks, tid in zip(poses, ids):
                if tid is None:
                    continue
                if tid not in calcs:
                    calcs[tid] = RealtimeFeatureCalculator()
                    tracks[tid] = {
                        "frames": [],
                        "times": [],
                        "feats": [],
                        "body_angle": [],
                        "hip_drop": [],
                        "vertical_velocity": [],
                        "body_aspect_ratio": [],
                        "hips_above_feet": [],
                        "landmark_quality": [],
                    }
                    prev_hip_y[tid] = None

                dt = None
                if tid in prev_seen:
                    dt = t_s - prev_seen[tid]
                    if dt > 0.25:
                        calcs[tid].reset_velocity()
                        prev_hip_y[tid] = None
                prev_seen[tid] = t_s

                states = [landmark_state(p) for p in landmarks]
                _ = assess_pose(landmarks, states)
                fdict = calcs[tid].calculate_features(landmarks, states, capture_ms, w, h)
                vec, cur_hip = extract_ml_frame_features(
                    landmarks, states, fdict, w, h, prev_hip_y=prev_hip_y[tid], dt=dt
                )
                prev_hip_y[tid] = cur_hip

                tr = tracks[tid]
                tr["frames"].append(frame_idx)
                tr["times"].append(t_s)
                tr["feats"].append(vec)
                tr["body_angle"].append(np.nan if fdict["body_angle"] is None else fdict["body_angle"])
                tr["hip_drop"].append(np.nan if fdict["hip_drop"] is None else fdict["hip_drop"])
                tr["vertical_velocity"].append(
                    np.nan if fdict["vertical_velocity"] is None else fdict["vertical_velocity"]
                )
                tr["body_aspect_ratio"].append(
                    np.nan if fdict["body_aspect_ratio"] is None else fdict["body_aspect_ratio"]
                )
                tr["hips_above_feet"].append(
                    np.nan if fdict["hips_above_feet"] is None else fdict["hips_above_feet"]
                )
                tr["landmark_quality"].append(fdict["landmark_quality"])

            frame_idx += 1
    finally:
        cap.release()

    out = {}
    for tid, tr in tracks.items():
        if not tr["times"]:
            continue
        out[tid] = {
            "frames": np.asarray(tr["frames"], dtype=np.int32),
            "times": np.asarray(tr["times"], dtype=np.float64),
            "feats": np.asarray(tr["feats"], dtype=np.float32),
            "body_angle": np.asarray(tr["body_angle"], dtype=np.float32),
            "hip_drop": np.asarray(tr["hip_drop"], dtype=np.float32),
            "vertical_velocity": np.asarray(tr["vertical_velocity"], dtype=np.float32),
            "body_aspect_ratio": np.asarray(tr["body_aspect_ratio"], dtype=np.float32),
            "hips_above_feet": np.asarray(tr["hips_above_feet"], dtype=np.float32),
            "landmark_quality": np.asarray(tr["landmark_quality"]),
        }
    return out


def _is_upright_recovery(angle: float, haf: float) -> bool:
    if np.isnan(angle) or angle >= 0.32:
        return False
    if not np.isnan(haf) and haf < 0.65:
        return False
    return True


def _locate_peak_descent(times: np.ndarray, feats: np.ndarray, t_lo: float, t_hi: float) -> tuple[float, float]:
    """Find (t_onset, t_impact) for a fall event inside [t_lo, t_hi]."""
    mask = (times >= t_lo) & (times <= t_hi)
    if not np.any(mask):
        mid = 0.5 * (t_lo + t_hi)
        return mid - 0.8, mid + 0.2

    idxs = np.where(mask)[0]
    hip_drop = feats[idxs, 41]
    body_angle = feats[idxs, 40]
    vel_s = feats[idxs, 42]

    # Score combining hip drop, downward speed, and torso tilt transition.
    score = hip_drop * 2.0 + np.clip(vel_s, 0.0, 2.0) * 0.5 + np.clip(body_angle - 0.25, 0.0, 0.6)
    peak_local = int(np.argmax(score))
    t_peak = float(times[idxs[peak_local]])

    # Impact is near first lying/high angle right around or slightly after descent peak.
    post_mask = (times >= t_peak - 0.2) & (times <= min(t_hi + 0.8, t_peak + 1.5))
    post_idxs = np.where(post_mask)[0]
    lying_hits = [i for i in post_idxs if feats[i, 40] >= 0.40 or feats[i, 43] > 0.45]
    t_impact = float(times[lying_hits[0]]) if lying_hits else min(t_hi, t_peak + 0.35)
    t_onset = max(t_lo, min(t_peak - 0.45, t_impact - 0.85))
    if t_impact <= t_onset:
        t_impact = t_onset + 0.6
    return t_onset, t_impact


def label_track_frames(
    clip: str,
    clip_label: str,
    tr: dict,
    le2i_bounds: dict[str, tuple[int, int]],
    own_truth: dict[str, list[float]],
) -> np.ndarray:
    """Assign frame-level labels 0=NORMAL, 1=FALLING, 2=FALLEN for one track."""
    times = tr["times"]
    frames = tr["frames"]
    feats = tr["feats"]
    n = len(times)
    y = np.zeros(n, dtype=np.int64)
    if clip_label != "fall" or n == 0:
        return y

    if clip in le2i_bounds:
        f_start, f_end = le2i_bounds[clip]
        recovered_streak = 0
        for i in range(n):
            f = int(frames[i])
            if f < f_start:
                y[i] = STATE_NORMAL
            elif f <= f_end:
                y[i] = STATE_FALLING
            else:
                if _is_upright_recovery(float(tr["body_angle"][i]), float(tr["hips_above_feet"][i])):
                    recovered_streak += 1
                else:
                    recovered_streak = 0
                y[i] = STATE_NORMAL if recovered_streak >= 15 else STATE_FALLEN
        return y

    if clip.startswith("own_fall_"):
        impacts = own_truth.get(clip, [])
        for t_imp in impacts:
            t_onset, t_hit = _locate_peak_descent(times, feats, t_imp - 2.5, t_imp + 1.5)
            # Keep FALLING tightly around descent/impact and FALLEN for up to 4s until upright.
            t_fall_end = max(t_hit + 0.4, t_onset + 0.8)
            y[(times >= t_onset) & (times <= t_fall_end)] = STATE_FALLING
            # Post-impact FALLEN until recovery or 4.0s (clamped before next fall).
            next_impacts = [x for x in impacts if x > t_imp + 1.0]
            t_max_fallen = min(t_fall_end + 4.0, next_impacts[0] - 2.5) if next_impacts else t_fall_end + 4.0
            upright_run = 0
            for i in range(n):
                t = float(times[i])
                if t <= t_fall_end or t > t_max_fallen:
                    continue
                if _is_upright_recovery(float(tr["body_angle"][i]), float(tr["hips_above_feet"][i])):
                    upright_run += 1
                    if upright_run >= 8:
                        break
                else:
                    upright_run = 0
                    y[i] = STATE_FALLEN
        return y

    # CAUCAFall and URFD fall clips: single fall event in the clip, no frame annotations.
    t0, t1 = float(times[0]), float(times[-1])
    t_onset, t_impact = _locate_peak_descent(times, feats, t0, t1)
    y[(times >= t_onset) & (times <= t_impact)] = STATE_FALLING
    upright_run = 0
    for i in range(n):
        if float(times[i]) <= t_impact:
            continue
        if _is_upright_recovery(float(tr["body_angle"][i]), float(tr["hips_above_feet"][i])):
            upright_run += 1
            if upright_run >= 12:
                y[i] = STATE_NORMAL
            else:
                y[i] = STATE_FALLEN
        else:
            upright_run = 0
            y[i] = STATE_FALLEN
    return y


def _resample_labels(times_s: np.ndarray, labels: np.ndarray, grid_t: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(times_s, grid_t, side="left")
    idx = np.clip(idx, 0, len(times_s) - 1)
    prev_idx = np.clip(idx - 1, 0, len(times_s) - 1)
    choose_prev = np.abs(grid_t - times_s[prev_idx]) <= np.abs(times_s[idx] - grid_t)
    return labels[np.where(choose_prev, prev_idx, idx)]


def slice_track_windows(
    times_s: np.ndarray,
    feats: np.ndarray,
    labels: np.ndarray,
    stride: int,
    oversample_events: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample one track onto 20 Hz and slice causal (32, 46) windows."""
    if len(times_s) < 4:
        return np.empty((0, ML_WINDOW_SIZE, ML_NUM_FEATURES), dtype=np.float32), np.empty((0,), dtype=np.int64)

    grid_t = np.arange(float(times_s[0]), float(times_s[-1]) + 1e-6, ML_DT)
    if len(grid_t) < 4:
        return np.empty((0, ML_WINDOW_SIZE, ML_NUM_FEATURES), dtype=np.float32), np.empty((0,), dtype=np.int64)

    r_feats = resample_features_to_grid(times_s, feats, grid_t)
    r_labels = _resample_labels(times_s, labels, grid_t)

    # Left-pad short clip beginnings up to ML_WINDOW_SIZE - 1 so early falls (~1s in) are captured.
    pad_len = ML_WINDOW_SIZE - 1
    padded_feats = np.concatenate([np.repeat(r_feats[:1], pad_len, axis=0), r_feats], axis=0)
    padded_labels = np.concatenate([np.repeat(r_labels[:1], pad_len, axis=0), r_labels], axis=0)

    windows, win_labels = [], []
    # Start sliding once at least 6 real frames have elapsed (~0.3 s).
    start_end_idx = pad_len + min(5, len(r_feats) - 1)
    end_idx = start_end_idx
    total = len(padded_feats)
    while end_idx < total:
        w = padded_feats[end_idx - ML_WINDOW_SIZE + 1 : end_idx + 1]
        # Causal target: label at the current (final) frame, smoothed by last 3 frames.
        tail = padded_labels[end_idx - 2 : end_idx + 1]
        if tail[-1] == STATE_FALLING:
            y = STATE_FALLING
        else:
            vals, counts = np.unique(tail, return_counts=True)
            y = int(vals[np.argmax(counts)])
        windows.append(w)
        win_labels.append(y)

        step = 1 if (oversample_events and y == STATE_FALLING) else (2 if (oversample_events and y == STATE_FALLEN) else stride)
        end_idx += step

    if not windows:
        return np.empty((0, ML_WINDOW_SIZE, ML_NUM_FEATURES), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.asarray(windows, dtype=np.float32), np.asarray(win_labels, dtype=np.int64)


def _extract_worker(task):
    clip, label, path_str, right_half, model_path_str = task
    landmarker = create_landmarker(Path(model_path_str))
    try:
        tracks = extract_clip_tracks(Path(path_str), landmarker, right_half=right_half)
    finally:
        landmarker.close()
    return clip, label, tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute-windows", action="store_true", help="Reuse cached tracks if available")
    ap.add_argument("--stride", type=int, default=4, help="Sliding window stride on 20 Hz grid")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes for MediaPipe")
    args = ap.parse_args()

    split = build_ml_split()
    print(
        f"Leak-free split: train={len(split['train'])} clips, "
        f"val={len(split['val'])} clips, test={len(split['test'])} clips"
    )

    all_clips = urfd_clips() + le2i_clips() + cauca_clips() + own_original_clips()
    clip_meta = {clip: (label, path, right_half) for clip, label, path, right_half in all_clips}

    if args.recompute_windows and TRACKS_CACHE_NPZ.exists():
        print(f"Loading cached tracks from {TRACKS_CACHE_NPZ}...")
        cache = np.load(TRACKS_CACHE_NPZ, allow_pickle=True)
        tracks_by_clip = cache["tracks_by_clip"].item()
    else:
        model_path = ensure_model()
        tracks_by_clip = {}
        t0 = time.perf_counter()
        tasks = [
            (clip, label, str(path), right_half, str(model_path))
            for clip, label, path, right_half in all_clips
        ]
        if args.workers <= 1:
            for idx, task in enumerate(tasks, 1):
                clip, label, tracks = _extract_worker(task)
                tracks_by_clip[clip] = tracks
                if idx % 25 == 0 or idx == len(tasks):
                    print(
                        f"[{idx}/{len(tasks)}] {clip} ({label}): "
                        f"{len(tracks)} track(s), elapsed {time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                for idx, (clip, label, tracks) in enumerate(pool.map(_extract_worker, tasks), 1):
                    tracks_by_clip[clip] = tracks
                    if idx % 25 == 0 or idx == len(tasks):
                        print(
                            f"[{idx}/{len(tasks)}] {clip} ({label}): "
                            f"{len(tracks)} track(s), elapsed {time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TRACKS_CACHE_NPZ, tracks_by_clip=np.array(tracks_by_clip, dtype=object))
        print(f"Saved track cache: {TRACKS_CACHE_NPZ}")

    le2i_bounds = le2i_fall_bounds(LE2I_DIR)
    own_truth = {
        k: v for k, v in json.loads(TRUTH_JSON.read_text(encoding="utf-8")).items() if not k.startswith("_")
    }

    split_arrays = {}
    for split_name in ("train", "val", "test"):
        xs, ys, metas = [], [], []
        oversample = split_name == "train"
        for clip in split[split_name]:
            if clip not in clip_meta or clip not in tracks_by_clip:
                continue
            clip_label = clip_meta[clip][0]
            tracks = tracks_by_clip[clip]
            if not tracks:
                continue
            # Use primary (longest) track in labelled single-person dataset clips to avoid noisy ghost fragments.
            main_tid = max(tracks, key=lambda t: len(tracks[t]["times"]))
            tr = tracks[main_tid]
            frame_y = label_track_frames(clip, clip_label, tr, le2i_bounds, own_truth)
            xw, yw = slice_track_windows(
                tr["times"], tr["feats"], frame_y, stride=args.stride, oversample_events=oversample
            )
            if len(xw) == 0:
                continue
            xs.append(xw)
            ys.append(yw)
            metas.extend([(clip, clip_label, int(main_tid))] * len(xw))

        X = np.concatenate(xs, axis=0) if xs else np.empty((0, ML_WINDOW_SIZE, ML_NUM_FEATURES), dtype=np.float32)
        y = np.concatenate(ys, axis=0) if ys else np.empty((0,), dtype=np.int64)
        counts = {CLASS_NAMES[c]: int((y == c).sum()) for c in range(3)}
        print(f"{split_name}: X={X.shape}, class_counts={counts}")
        split_arrays[f"X_{split_name}"] = X
        split_arrays[f"y_{split_name}"] = y
        split_arrays[f"meta_{split_name}"] = np.asarray(metas, dtype=object)

    np.savez_compressed(SEQUENCES_NPZ, **split_arrays)
    print(f"Saved sequences dataset: {SEQUENCES_NPZ}")


if __name__ == "__main__":
    main()
