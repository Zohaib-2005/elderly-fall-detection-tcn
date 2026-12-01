"""Run the live pipeline (MediaPipe lite + PersonMonitor) over labelled fall clips and
write per-frame features to datasets/processed/<dataset>_frames.csv.

- urfd: datasets/raw/urfd/*.mp4, label from the name (fall-*/adl-*). Frames are 640x240:
  depth on the left, RGB on the right; only the RGB half goes to MediaPipe.
- le2i: E:/fall_datasets/le2i, rooms with annotation files only (Coffee_room_01/02,
  Home_01/02). An annotation whose first two lines (fall start/end frame) are 0 and 0
  is a non-fall clip. Lecture_room and Office have no annotations and are skipped.
- cauca: E:/fall_datasets/caucafall/<Subject.N>/<activity>/*.avi (datasets/download_caucafall.py),
  100 clips, 720x480 at 20 FPS. Activities starting with "Fall" are falls, the rest adl.
- own: our own recordings, E:/fall_datasets/own/original/own_<fall|adl>_*.mp4 (1280x720,
  30 FPS, several falls per fall clip), plus copies made by datasets/augment_own.py in
  E:/fall_datasets/own/aug/<variant>/ (clip name own_..._<variant>).

Usage (from the project root):
    python phase3_dataset_preparation/prepare_dataset.py                    # all UR Fall clips
    python phase3_dataset_preparation/prepare_dataset.py urfd fall-01-cam0  # only these
    python phase3_dataset_preparation/prepare_dataset.py le2i               # all Le2i clips
    python phase3_dataset_preparation/prepare_dataset.py cauca              # all CAUCAFall clips
    python phase3_dataset_preparation/prepare_dataset.py own                # own clips + augmented copies
    python phase3_dataset_preparation/prepare_dataset.py le2i --full le2i_Home_01_5  # full model, one clip
  Clip names after the dataset limit the run to those clips. --full uses the MediaPipe
  "full" pose model and writes <dataset>_frames_full.csv instead.
"""

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

from phase1_mediapipe_pose.config import MODELS_DIR
from phase1_mediapipe_pose.pose_detector import create_landmarker, ensure_model, to_mp_image
from phase5_fall_detection_system.person_monitor import PersonMonitor

RAW_DIR = ROOT / "datasets" / "raw" / "urfd"
LE2I_DIR = Path("E:/fall_datasets/le2i")
LE2I_ROOMS = ("Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02")
CAUCA_DIR = Path("E:/fall_datasets/caucafall")
OWN_DIR = Path("E:/fall_datasets/own")
PROCESSED = ROOT / "datasets" / "processed"
COLUMNS = [
    "clip", "label", "frame", "t", "track_id", "quality", "body_angle", "hip_drop",
    "vertical_velocity", "body_aspect_ratio", "hips_above_feet", "landmark_quality", "state",
    "confidence", "reason",
]
FEATURES = ("body_angle", "hip_drop", "vertical_velocity", "body_aspect_ratio",
            "hips_above_feet")


def _num(value):
    return "" if value is None else f"{value:.5f}"


def urfd_clips(names=None):
    """(clip, label, path, right_half) for UR Fall."""
    paths = ([RAW_DIR / f"{n}.mp4" for n in names] if names
             else sorted(RAW_DIR.glob("*.mp4")))
    return [(p.stem, "fall" if p.stem.startswith("fall") else "adl", p, True)
            for p in paths]


def le2i_label(annotation: Path):
    """'fall' / 'adl', or None when the file lacks the start/end header (3 files)."""
    head = [line.strip() for line in annotation.read_text().splitlines()[:2]]
    if len(head) < 2 or not all(h.isdigit() for h in head):
        return None
    return "adl" if head == ["0", "0"] else "fall"


def le2i_clips(root=LE2I_DIR):
    """(clip, label, path, right_half) for every Le2i video that has an annotation."""
    clips = []
    for room in LE2I_ROOMS:
        base = root / room / room
        ann_dir = next(base.glob("Annot*"))  # "Annotation_files" or "Annotations_files"
        for video in sorted((base / "Videos").glob("*.avi")):
            ann = ann_dir / f"{video.stem}.txt"
            label = le2i_label(ann) if ann.exists() else None
            if label is None:
                continue
            number = video.stem.split("(")[1].rstrip(")")
            clips.append((f"le2i_{room}_{number}", label, video, False))
    return clips


def cauca_clips(root=CAUCA_DIR):
    """(clip, label, path, right_half) for CAUCAFall, e.g. cauca_S3_Fall_left."""
    clips = []
    for video in sorted(root.glob("Subject.*/*/*.avi")):
        activity = video.parent.name
        subject = video.parent.parent.name.split(".")[1]
        label = "fall" if activity.startswith("Fall") else "adl"
        clips.append((f"cauca_S{subject}_{activity.replace(' ', '_')}", label, video, False))
    return clips


def own_clips(root=OWN_DIR):
    """(clip, label, path, right_half) for own recordings and their augmented copies."""
    videos = [(v.stem, v) for v in sorted((root / "original").glob("*.mp4"))]
    videos += [(f"{v.stem}_{v.parent.name}", v) for v in sorted((root / "aug").glob("*/*.mp4"))]
    return [(clip, "fall" if clip.startswith("own_fall_") else "adl", path, False)
            for clip, path in videos]


def extract_clip(path: Path, landmarker, clip=None, label=None, right_half=True):
    if path.suffix.lower() == ".avi" and sys.platform == "win32":
        # OpenCV's FFMPEG backend crashes (access violation) on the Le2i AVIs; MSMF reads them.
        cap = cv2.VideoCapture(str(path), cv2.CAP_MSMF)
    else:
        cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    if not cap.isOpened() or fps <= 0:
        cap.release()
        raise RuntimeError(f"cannot read {path.name}")

    clip = clip or path.stem
    label = label or ("fall" if clip.startswith("fall") else "adl")
    monitor = PersonMonitor()
    rows = []
    frame_idx = 0
    last_ts = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = frame[:, frame.shape[1] // 2:] if right_half else frame
            height, width = rgb.shape[:2]
            capture_ms = frame_idx * 1000.0 / fps
            ts = max(int(capture_ms), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(to_mp_image(rgb), ts)
            for r in monitor.update(result.pose_landmarks, capture_ms, width, height):
                row = {
                    "clip": clip, "label": label, "frame": frame_idx,
                    "t": repr(capture_ms / 1000.0),  # full precision: replay must match live
                    "track_id": r.track_id,
                    "quality": r.assessment["status"],
                    "landmark_quality": r.features["landmark_quality"],
                    "state": r.state.value, "confidence": f"{r.confidence:.3f}",
                    "reason": r.reason,
                }
                for name in FEATURES:
                    row[name] = _num(r.features[name])
                rows.append(row)
            frame_idx += 1
    finally:
        cap.release()
    return rows, frame_idx


def main(argv):
    full = "--full" in argv
    argv = [a for a in argv if a != "--full"]
    datasets = ("urfd", "le2i", "cauca", "own")
    dataset = argv[0] if argv and argv[0] in datasets else "urfd"
    names = argv[1:] if argv and argv[0] in datasets else argv
    clips = {"le2i": le2i_clips, "cauca": cauca_clips, "urfd": urfd_clips,
             "own": own_clips}[dataset]()
    if names:
        clips = [c for c in clips if c[0] in names]
    out_csv = PROCESSED / f"{dataset}_frames{'_full' if full else ''}.csv"
    model_path = MODELS_DIR / "pose_landmarker_full.task" if full else ensure_model()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for clip, label, path, right_half in clips:
            start = time.perf_counter()
            landmarker = create_landmarker(model_path)  # VIDEO mode: timestamps restart per clip
            try:
                rows, frames = extract_clip(path, landmarker, clip, label, right_half)
            finally:
                landmarker.close()
            writer.writerows(rows)
            print(f"{clip} ({label}): {frames} frames, {len(rows)} rows, "
                  f"{time.perf_counter() - start:.1f} s", flush=True)
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main(sys.argv[1:])
