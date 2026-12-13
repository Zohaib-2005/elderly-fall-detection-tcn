"""Shared 46-channel posture + keypoint feature vector for the 1D TCN fall detector.

Used identically during offline dataset preparation (scripts/prepare_sequences.py)
and live / replay inference (core/ml_fall_detector.py), ensuring zero train/serve
feature skew.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

# 13 core body joints (MediaPipe Pose indices, also compatible with COCO-17):
# 0: nose, 11-12: shoulders, 13-14: elbows, 15-16: wrists,
# 23-24: hips, 25-26: knees, 27-28: ankles.
ML_KEYPOINTS: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)

# Index pairs inside ML_KEYPOINTS to swap when horizontally mirroring.
ML_FLIP_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2),    # left/right shoulder
    (3, 4),    # left/right elbow
    (5, 6),    # left/right wrist
    (7, 8),    # left/right hip
    (9, 10),   # left/right knee
    (11, 12),  # left/right ankle
)

ML_SAMPLE_RATE_HZ = 20.0
ML_DT = 1.0 / ML_SAMPLE_RATE_HZ  # 0.05 s
ML_WINDOW_SIZE = 32              # 1.6 s context window
ML_NUM_KEYPOINTS = len(ML_KEYPOINTS)
ML_NUM_ENGINEERED = 7
ML_NUM_FEATURES = ML_NUM_KEYPOINTS * 3 + ML_NUM_ENGINEERED  # 46

GAP_RESET_S = 0.25

FEATURE_NAMES: tuple[str, ...] = (
    *(f"kp{idx}_{axis}" for idx in ML_KEYPOINTS for axis in ("dx", "dy", "valid")),
    "hip_mid_y",
    "body_angle",
    "hip_drop",
    "vertical_velocity_s",
    "body_aspect_ratio",
    "hips_above_feet",
    "legs_valid",
)

# Indices in the 46-d vector that hold binary validity flags (nearest-neighbor on resample).
_VALID_FLAG_INDICES: tuple[int, ...] = tuple(range(2, ML_NUM_KEYPOINTS * 3, 3)) + (45,)
_CONTINUOUS_INDICES: tuple[int, ...] = tuple(
    i for i in range(ML_NUM_FEATURES) if i not in _VALID_FLAG_INDICES
)


def _valid_midpoint(landmarks, states: list[str], indices: Iterable[int]):
    pts = [
        (float(landmarks[i].x), float(landmarks[i].y))
        for i in indices
        if states[i] == "VALID"
        and math.isfinite(float(landmarks[i].x))
        and math.isfinite(float(landmarks[i].y))
    ]
    if not pts:
        return None
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def extract_ml_frame_features(
    landmarks,
    states: list[str],
    features_dict: dict,
    width: int,
    height: int,
    prev_hip_y: float | None = None,
    dt: float | None = None,
) -> tuple[np.ndarray, float | None]:
    """Build a 46-float feature vector for one frame of one tracked person.

    Returns (vec_46, current_hip_y) where current_hip_y can be passed back as
    prev_hip_y on the next frame to compute time-normalized vertical velocity.
    """
    vec = np.zeros(ML_NUM_FEATURES, dtype=np.float32)
    width = max(int(width), 1)
    height = max(int(height), 1)

    hip_mid = _valid_midpoint(landmarks, states, (23, 24))
    shoulder_mid = _valid_midpoint(landmarks, states, (11, 12))

    # Fallback centre if both hips are occluded so upper-body joints still stay relative.
    centre = hip_mid or shoulder_mid or _valid_midpoint(landmarks, states, ML_KEYPOINTS)

    if hip_mid is not None and shoulder_mid is not None:
        torso_px = math.hypot(
            (shoulder_mid[0] - hip_mid[0]) * width,
            (shoulder_mid[1] - hip_mid[1]) * height,
        )
    else:
        valid_ys = [
            float(landmarks[i].y) * height
            for i in ML_KEYPOINTS
            if states[i] == "VALID" and math.isfinite(float(landmarks[i].y))
        ]
        torso_px = (max(valid_ys) - min(valid_ys)) * 0.35 if len(valid_ys) >= 2 else 0.0
    torso_scale = max(torso_px, 0.05 * height)

    if centre is not None:
        cx, cy = centre
        for slot, lm_idx in enumerate(ML_KEYPOINTS):
            if states[lm_idx] != "VALID":
                continue
            x = float(landmarks[lm_idx].x)
            y = float(landmarks[lm_idx].y)
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            dx = ((x - cx) * width) / torso_scale
            dy = ((y - cy) * height) / torso_scale
            base = slot * 3
            vec[base] = float(np.clip(dx, -5.0, 5.0))
            vec[base + 1] = float(np.clip(dy, -5.0, 5.0))
            vec[base + 2] = 1.0

    current_hip_y: float | None = None
    if hip_mid is not None:
        current_hip_y = float(np.clip(hip_mid[1], 0.0, 1.0))
        vec[39] = current_hip_y
    elif centre is not None:
        vec[39] = float(np.clip(centre[1], 0.0, 1.0))

    body_angle = features_dict.get("body_angle")
    hip_drop = features_dict.get("hip_drop")
    aspect = features_dict.get("body_aspect_ratio")
    haf = features_dict.get("hips_above_feet")

    vec[40] = float(np.clip(body_angle, 0.0, 1.0)) if body_angle is not None else 0.0
    vec[41] = float(np.clip(hip_drop, 0.0, 1.0)) if hip_drop is not None else 0.0

    if (
        current_hip_y is not None
        and prev_hip_y is not None
        and dt is not None
        and 1e-3 < dt <= GAP_RESET_S
    ):
        vel_s = (current_hip_y - prev_hip_y) / dt
        vec[42] = float(np.clip(vel_s, -3.0, 3.0))
    else:
        vec[42] = 0.0

    vec[43] = float(np.clip(aspect, 0.0, 1.0)) if aspect is not None else 0.0
    if haf is not None and math.isfinite(float(haf)):
        vec[44] = float(np.clip(haf, -1.5, 1.5))
        vec[45] = 1.0
    else:
        vec[44] = 0.0
        vec[45] = 0.0

    return vec, current_hip_y


def resample_features_to_grid(
    times_s: np.ndarray,
    feats: np.ndarray,
    target_times_s: np.ndarray,
) -> np.ndarray:
    """Resample (T, 46) features at `times_s` onto `target_times_s`."""
    if len(times_s) == 0:
        return np.zeros((len(target_times_s), ML_NUM_FEATURES), dtype=np.float32)
    if len(times_s) == 1:
        return np.repeat(feats[:1], len(target_times_s), axis=0).astype(np.float32)

    out = np.empty((len(target_times_s), ML_NUM_FEATURES), dtype=np.float32)
    for col in _CONTINUOUS_INDICES:
        out[:, col] = np.interp(target_times_s, times_s, feats[:, col])

    # Nearest-neighbor for binary validity indicators
    idx = np.searchsorted(times_s, target_times_s, side="left")
    idx = np.clip(idx, 0, len(times_s) - 1)
    prev_idx = np.clip(idx - 1, 0, len(times_s) - 1)
    choose_prev = np.abs(target_times_s - times_s[prev_idx]) <= np.abs(times_s[idx] - target_times_s)
    nn_idx = np.where(choose_prev, prev_idx, idx)
    for col in _VALID_FLAG_INDICES:
        out[:, col] = (feats[nn_idx, col] >= 0.5).astype(np.float32)

    return out
