"""Checks that a pose skeleton belongs to a real person before it may raise a fall alarm.

MediaPipe Pose fits a full-body template to whatever its detector accepts, so a hand close to the lens or a
chair can come back as a "skeleton" whose hips move like a falling body. Two independent gates:

1. Skeleton check (cheap, every frame, works from the 46-value ML feature vector so offline replay and
   live use behave identically):
   - both shoulders and both hips visible (a knee/ankle requirement is optional, off by default);
   - limb lengths in torso units inside generous anatomical bounds (from 86k real frames of the training
     data, the 99.5th percentiles are: upper arm 1.75, forearm 1.69, thigh 1.54, shin 1.70, shoulder width 3.08);
   - persistence: valid in at least `min_valid` of the last `window` frames.
2. Person detector (optional, MediaPipe ObjectDetector with EfficientDet-Lite0, person class only), run every
   `interval` frames: a skeleton counts as confirmed only if most of its box lies inside a detected person box.

Both only decide whether a track may *start* an alarm; they do not change what the model sees.
"""

from __future__ import annotations

import math
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np

from core.config import PROJECT_ROOT

# slots in core.ml_features.ML_KEYPOINTS
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = range(13)
SEGMENT_MAX = {  # torso units
    (L_SH, L_EL): 2.0, (R_SH, R_EL): 2.0, (L_EL, L_WR): 2.0, (R_EL, R_WR): 2.0,
    (L_HIP, L_KN): 2.0, (R_HIP, R_KN): 2.0, (L_KN, L_AN): 2.0, (R_KN, R_AN): 2.0,
    (L_SH, R_SH): 3.5, (L_HIP, R_HIP): 2.0,
}


def _valid(vec, slot):
    return vec[slot * 3 + 2] >= 0.5


def _xy(vec, slot):
    return float(vec[slot * 3]), float(vec[slot * 3 + 1])


def skeleton_check(vec: np.ndarray, require_legs: bool = False) -> tuple[bool, str]:
    """(ok, reason) for one frame's 46-value feature vector.

    require_legs is off by default: during real falls a knee/ankle is hidden in 22% of frames
    (own recordings), and requiring legs cost 5 of 27 own falls on validation."""
    if not all(_valid(vec, s) for s in (L_SH, R_SH, L_HIP, R_HIP)):
        return False, "torso_incomplete"
    if require_legs and not any(_valid(vec, s) for s in (L_KN, R_KN, L_AN, R_AN)):
        return False, "no_legs"
    for (a, b), limit in SEGMENT_MAX.items():
        if _valid(vec, a) and _valid(vec, b):
            (xa, ya), (xb, yb) = _xy(vec, a), _xy(vec, b)
            if math.hypot(xa - xb, ya - yb) > limit:
                return False, "implausible_proportions"
    return True, "ok"


class SkeletonGate:
    """Per-track persistence of skeleton_check: valid in >= min_valid of the last `window` frames."""

    def __init__(self, window: int = 10, min_valid: int = 6):
        self.window, self.min_valid = window, min_valid
        self._hist: deque[bool] = deque(maxlen=window)
        self.last_reason = "none"

    def update(self, vec: np.ndarray) -> bool:
        ok, self.last_reason = skeleton_check(vec)
        self._hist.append(ok)
        return sum(self._hist) >= self.min_valid

    def reset(self):
        self._hist.clear()


DETECTOR_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
                "efficientdet_lite0/int8/1/efficientdet_lite0.tflite")
DETECTOR_PATH = PROJECT_ROOT / "core" / "models" / "efficientdet_lite0.tflite"


class PersonDetectorGate:
    """Confirms skeletons with an object detector (person class), run every `interval` frames."""

    def __init__(self, interval: int = 10, score: float = 0.4, min_inside: float = 0.5,
                 model_path: Path = DETECTOR_PATH):
        import mediapipe as mp

        model_path = Path(model_path)
        if not model_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(DETECTOR_URL, model_path)
        opts = mp.tasks.vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            score_threshold=score, category_allowlist=["person"], max_results=5)
        self._det = mp.tasks.vision.ObjectDetector.create_from_options(opts)
        self.interval, self.min_inside = interval, min_inside
        self._frame = 0
        self.person_boxes: list[tuple[float, float, float, float]] = []  # normalized x0, y0, x1, y1
        self.last_ms = 0.0

    def update(self, mp_image, width: int, height: int):
        """Run the detector on this frame if it is due; keeps the last boxes otherwise."""
        import time
        if self._frame % self.interval == 0:
            t0 = time.perf_counter()
            res = self._det.detect(mp_image)
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            self.person_boxes = [
                (d.bounding_box.origin_x / width, d.bounding_box.origin_y / height,
                 (d.bounding_box.origin_x + d.bounding_box.width) / width,
                 (d.bounding_box.origin_y + d.bounding_box.height) / height)
                for d in res.detections
            ]
        self._frame += 1

    def confirms(self, skeleton_box) -> bool:
        """skeleton_box: normalized (x0, y0, x1, y1). True if >= min_inside of it lies in a person box."""
        x0, y0, x1, y1 = skeleton_box
        area = max(x1 - x0, 1e-6) * max(y1 - y0, 1e-6)
        for px0, py0, px1, py1 in self.person_boxes:
            ix = max(0.0, min(x1, px1) - max(x0, px0))
            iy = max(0.0, min(y1, py1) - max(y0, py0))
            if ix * iy / area >= self.min_inside:
                return True
        return False

    def close(self):
        self._det.close()
