"""Tests for 46-channel ML feature extraction and MLFallDetector state transitions."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from core.fall_detector import FallState
from core.ml_fall_detector import MLFallDetector
from core.ml_features import (
    ML_NUM_FEATURES,
    ML_WINDOW_SIZE,
    extract_ml_frame_features,
    resample_features_to_grid,
)


class _Lm:
    def __init__(self, x, y, v=0.95):
        self.x, self.y, self.visibility, self.presence = x, y, v, v


def _upright_lms():
    pts = [_Lm(0.5, 0.55) for _ in range(33)]
    pts[0] = _Lm(0.5, 0.20)
    pts[11], pts[12] = _Lm(0.45, 0.35), _Lm(0.55, 0.35)
    pts[13], pts[14] = _Lm(0.42, 0.48), _Lm(0.58, 0.48)
    pts[15], pts[16] = _Lm(0.40, 0.58), _Lm(0.60, 0.58)
    pts[23], pts[24] = _Lm(0.45, 0.55), _Lm(0.55, 0.55)
    pts[25], pts[26] = _Lm(0.45, 0.72), _Lm(0.55, 0.72)
    pts[27], pts[28] = _Lm(0.45, 0.90), _Lm(0.55, 0.90)
    return pts


def test_extract_ml_frame_features_shape_and_normalization():
    lms = _upright_lms()
    states = ["VALID"] * 33
    fdict = {
        "body_angle": 0.02,
        "hip_drop": 0.0,
        "body_aspect_ratio": 0.15,
        "hips_above_feet": 0.95,
    }
    vec, hip_y = extract_ml_frame_features(lms, states, fdict, 640, 480, prev_hip_y=0.50, dt=0.05)
    assert vec.shape == (ML_NUM_FEATURES,) and vec.dtype == np.float32
    assert abs(hip_y - 0.55) < 1e-5
    assert abs(vec[39] - 0.55) < 1e-5
    assert abs(vec[42] - 1.0) < 1e-4  # (0.55 - 0.50) / 0.05 = 1.0
    assert vec[45] == 1.0  # legs_valid
    # Invalid joint gets zeroed coordinates and valid=0
    states[15] = "LOW_CONFIDENCE"
    vec2, _ = extract_ml_frame_features(lms, states, fdict, 640, 480)
    assert vec2[5 * 3 + 2] == 0.0 and vec2[5 * 3] == 0.0 and vec2[5 * 3 + 1] == 0.0


def test_resample_features_preserves_binary_flags():
    times = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    feats = np.zeros((3, ML_NUM_FEATURES), dtype=np.float32)
    feats[:, 39] = [0.2, 0.5, 0.8]
    feats[:, 2] = [1.0, 0.0, 1.0]
    grid = np.array([0.0, 0.05, 0.1, 0.15, 0.2], dtype=np.float64)
    out = resample_features_to_grid(times, feats, grid)
    assert out.shape == (5, ML_NUM_FEATURES)
    assert np.allclose(out[:, 39], [0.2, 0.35, 0.5, 0.65, 0.8], atol=1e-5)
    assert set(np.unique(out[:, 2])).issubset({0.0, 1.0})


def test_ml_detector_transitions_and_recovery():
    # Fake infer_fn driven by the trailing frame's body_angle (col 40) & hip_drop (col 41)
    def fake_infer(batch):
        assert batch.shape == (1, ML_WINDOW_SIZE, ML_NUM_FEATURES)
        last = batch[0, -1]
        if last[41] > 0.15:
            return np.array([[-2.0, 3.0, 0.5]], dtype=np.float32)   # FALLING
        if last[40] > 0.40:
            return np.array([[-2.0, 0.2, 3.2]], dtype=np.float32)   # FALLEN
        return np.array([[3.5, -1.5, -2.0]], dtype=np.float32)      # NORMAL

    det = MLFallDetector(infer_fn=fake_infer, ema_alpha=0.8, sensitivity="medium")
    t = 0.0
    # Standing
    for _ in range(10):
        t += 0.05
        st, _, _ = det.process_frame(body_angle=0.05, hip_drop=0.0, timestamp=t)
        assert st == FallState.NORMAL

    # Falling
    seen_falling = False
    for _ in range(5):
        t += 0.05
        st, conf, _ = det.process_frame(body_angle=0.45, hip_drop=0.25, timestamp=t)
        if st == FallState.FALLING:
            seen_falling = True
            assert conf > 0.5
    assert seen_falling

    # Fallen
    for _ in range(12):
        t += 0.05
        st, _, _ = det.process_frame(body_angle=0.55, hip_drop=0.0, timestamp=t)
    assert st == FallState.FALLEN

    # Recovery back to NORMAL
    for _ in range(15):
        t += 0.05
        st, _, _ = det.process_frame(body_angle=0.05, hip_drop=0.0, timestamp=t)
    assert st == FallState.NORMAL


def test_ml_detector_alarm_on_fallen_hides_brief_falling():
    falling = np.array([[-2.0, 3.0, 0.5]], dtype=np.float32)
    fallen = np.array([[-2.0, 0.2, 3.2]], dtype=np.float32)
    normal = np.array([[3.5, -1.5, -2.0]], dtype=np.float32)
    script = []
    det = MLFallDetector(infer_fn=lambda b: script.pop(0), ema_alpha=0.8, alarm_on="fallen")
    t = 0.0
    # A brief FALLING spike (e.g. sitting down fast) followed by normal: never reported.
    script += [falling] * 4 + [normal] * 20
    for _ in range(24):
        t += 0.05
        st, _, _ = det.process_frame(timestamp=t)
        assert st == FallState.NORMAL and det.current_state == FallState.NORMAL
    # A real fall: FALLING then lying still -> reported only once FALLEN is confirmed.
    script += [falling] * 4 + [fallen] * 20
    states = []
    for _ in range(24):
        t += 0.05
        st, _, _ = det.process_frame(timestamp=t)
        states.append(st)
    assert FallState.FALLING not in states and states[-1] == FallState.FALLEN
    assert det.current_state == FallState.FALLEN and det.detection_count == 1


def _vec(angle, haf=None):
    v = np.zeros(ML_NUM_FEATURES, dtype=np.float32)
    v[40] = angle
    if haf is not None:
        v[44], v[45] = haf, 1.0
    return v


def test_ml_detector_recovery_check_cancels_quick_bend():
    falling = np.array([[-2.0, 3.0, 0.5]], dtype=np.float32)
    fallen = np.array([[-2.0, 0.2, 3.2]], dtype=np.float32)
    script = []
    kw = dict(ema_alpha=0.8, alarm_on="fallen", recovery_check=True, enter_fall_prob=0.78)
    det = MLFallDetector(infer_fn=lambda b: script.pop(0), **kw)
    t = 0.0
    # Model says FALLING then FALLEN, but the body is upright again within 1.5 s (a bend / hop):
    # cancelled, never reported.
    script += [falling] * 4 + [fallen] * 20
    posture = [_vec(0.5, 0.2)] * 4 + [_vec(0.05, 0.95)] * 20
    for v in posture:
        t += 0.05
        st, _, _ = det.process_frame(timestamp=t, ml_vec=v)
        assert st == FallState.NORMAL
    assert det.detection_count == 0
    # Same model output while the person stays low and horizontal: FALLEN is confirmed.
    det = MLFallDetector(infer_fn=lambda b: script.pop(0), **kw)
    script += [falling] * 4 + [fallen] * 20
    states = []
    for v in [_vec(0.6, 0.1)] * 24:
        t += 0.05
        states.append(det.process_frame(timestamp=t, ml_vec=v)[0])
    assert states[-1] == FallState.FALLEN and det.detection_count == 1


def test_ml_detector_person_gate_blocks_fake_skeleton_and_long_lie_alerts():
    falling = np.array([[-2.0, 3.0, 0.5]], dtype=np.float32)
    normal = np.array([[3.5, -1.5, -2.0]], dtype=np.float32)
    # A "skeleton" with no valid hips (e.g. fitted to a hand) cannot start an alarm, however confident.
    det = MLFallDetector(infer_fn=lambda b: falling, ema_alpha=0.8, person_gate=True)
    no_torso = np.zeros(ML_NUM_FEATURES, dtype=np.float32)
    t = 0.0
    for _ in range(30):
        t += 0.05
        st, _, _ = det.process_frame(timestamp=t, ml_vec=no_torso)
        assert st == FallState.NORMAL
    # A full torso passes the gate and the same output raises FALLING.
    body = np.zeros(ML_NUM_FEATURES, dtype=np.float32)
    for slot, (x, y) in {1: (-0.3, -1.0), 2: (0.3, -1.0), 7: (-0.15, 0.0), 8: (0.15, 0.0)}.items():
        body[slot * 3:slot * 3 + 3] = (x, y, 1.0)
    det = MLFallDetector(infer_fn=lambda b: falling, ema_alpha=0.8, person_gate=True)
    states = []
    for _ in range(30):
        t += 0.05
        states.append(det.process_frame(timestamp=t, ml_vec=body)[0])
    assert FallState.FALLING in states
    # Long lie: model says NORMAL, but the person stays horizontal on the floor -> FALLEN after long_lie_s.
    lying = body.copy()
    lying[40], lying[44], lying[45] = 0.5, 0.1, 1.0
    det = MLFallDetector(infer_fn=lambda b: normal, long_lie_s=2.0)
    states = []
    for _ in range(60):
        t += 0.05
        states.append(det.process_frame(timestamp=t, ml_vec=lying)[0])
    assert states[30] == FallState.NORMAL and states[-1] == FallState.FALLEN


def test_ml_detector_sensitivity_presets_and_low_quality():
    det = MLFallDetector(infer_fn=lambda b: np.array([[3.0, -1.0, -1.0]], dtype=np.float32))
    det.tune_sensitivity("high")
    assert det.exit_angle_threshold == 0.24
    det.tune_sensitivity("low")
    assert det.exit_angle_threshold == 0.35

    # Low quality frame during NORMAL returns NORMAL with 0 conf
    st, conf, reason = det.process_frame(landmark_quality="INSUFFICIENT", timestamp=0.1)
    assert st == FallState.NORMAL and conf == 0.0 and reason == "insufficient_pose_quality"


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)}/{len(tests)} ML fall detector tests passed")


if __name__ == "__main__":
    main()
