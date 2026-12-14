"""Checks that a pose skeleton belongs to a real person before it may raise a fall alarm.

MediaPipe Pose fits a full-body template to whatever its detector accepts, so a hand close to the lens or a
chair can come back as a "skeleton" whose hips move like a falling body. The skeleton check below is always
on in the ML pipeline (MLFallDetector(person_gate=True) via ML_TUNED_PRESETS). It is cheap, runs every frame,
and works from the 46-value ML feature vector, so offline replay and live use behave identically:
   - both shoulders and both hips visible (a knee/ankle requirement is optional, off by default);
   - limb lengths in torso units inside generous anatomical bounds (from 86k real frames of the training
     data, the 99.5th percentiles are: upper arm 1.75, forearm 1.69, thigh 1.54, shin 1.70, shoulder width 3.08);
   - persistence: valid in at least `min_valid` of the last `window` frames.
It only decides whether a track may *start* an alarm; it does not change what the model sees.
Validation: no change in falls caught or false alarms on the 5 CV folds or on the 13 own videos.
(A person-detector gate, EfficientDet-Lite0, was tried and removed: it missed people mid-fall and lying,
catching 17 instead of 19 own falls even with a 10 s memory, at 73-90 ms per call.)
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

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
