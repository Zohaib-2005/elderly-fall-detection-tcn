"""ONNX-backed sequence fall detector (TCN or GRU, whichever scripts/train_models.py
exported) with a per-person rolling buffer and EMA probability smoothing.

Exposes the same state lifecycle (NORMAL -> FALLING -> FALLEN -> NORMAL) and
attributes expected by PersonMonitor, DetectionSession, app/dashboard, and
scripts/run_detector.py.
"""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from core.config import PROJECT_ROOT
from core.fall_detector import FallState
from core.ml_features import (
    ML_DT,
    ML_NUM_FEATURES,
    ML_WINDOW_SIZE,
    resample_features_to_grid,
)

DEFAULT_ONNX_PATH = PROJECT_ROOT / "models" / "fall_tcn_hn.onnx"  # default ML model: hard-negative TCN

# Operating presets for the default model, by dashboard sensitivity. "medium" is the setting tuned on the
# validation folds (scripts/tune_ml_thresholds.py -> models/tuned_presets_recovery.json, TCN_HN):
# public test 82/88 falls, 1/61 normal clips alarmed. "high" (enter 0.86) was also inside the validation
# sweep (own 21/27 falls, 1.64 false alarms/min, 7/60 public-val normal clips alarmed). "low" is stricter
# and has not been evaluated.
ML_TUNED_PRESETS = {
    "low": {"alarm_on": "falling", "enter_fall_prob": 0.95, "ema_alpha": 0.65, "confirm_frames": 10,
            "person_gate": True},
    "medium": {"alarm_on": "falling", "enter_fall_prob": 0.92, "ema_alpha": 0.65, "confirm_frames": 8,
               "person_gate": True},
    "high": {"alarm_on": "falling", "enter_fall_prob": 0.86, "ema_alpha": 0.65, "confirm_frames": 8,
             "person_gate": True},
}

_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: dict[str, object] = {}


def _get_ort_session(model_path: Path):
    key = str(Path(model_path).resolve())
    with _SESSION_LOCK:
        sess = _SESSION_CACHE.get(key)
        if sess is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
            _SESSION_CACHE[key] = sess
        return sess


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class MLFallDetector:
    """Rolling-buffer 1D TCN fall detector backed by ONNX Runtime."""

    SENSITIVITY_PRESETS = {
        "low": {
            "enter_fall_prob": 0.65,
            "fallen_prob": 0.65,
            "exit_normal_prob": 0.55,
            "confirm_frames": 3,
            "fallen_confirm_s": 0.5,
            "sustained_fallen_s": 1.2,
            "exit_angle_threshold": 0.35,
        },
        "medium": {
            "enter_fall_prob": 0.50,
            "fallen_prob": 0.52,
            "exit_normal_prob": 0.62,
            "confirm_frames": 2,
            "fallen_confirm_s": 0.35,
            "sustained_fallen_s": 0.8,
            "exit_angle_threshold": 0.30,
        },
        "high": {
            "enter_fall_prob": 0.38,
            "fallen_prob": 0.42,
            "exit_normal_prob": 0.68,
            "confirm_frames": 1,
            "fallen_confirm_s": 0.25,
            "sustained_fallen_s": 0.6,
            "exit_angle_threshold": 0.24,
        },
    }

    def __init__(
        self,
        model_path: Path | str = DEFAULT_ONNX_PATH,
        infer_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        sensitivity: str = "medium",
        ema_alpha: float = 0.45,
        enter_fall_prob: Optional[float] = None,
        fallen_prob: Optional[float] = None,
        exit_normal_prob: Optional[float] = None,
        confirm_frames: Optional[int] = None,
        fallen_confirm_s: Optional[float] = None,
        sustained_fallen_s: Optional[float] = None,
        falling_timeout_s: float = 5.0,
        falling_clear_s: float = 0.5,
        recover_clear_s: float = 0.4,
        gap_s: float = 0.5,
        cooldown_period: int = 0,
        fps: float = 20.0,
        legs_under_threshold: Optional[float] = 0.7,
        alarm_on: str = "falling",
        recovery_check: bool = False,
        recovery_window_s: float = 1.5,
        upright_angle: float = 0.32,
        upright_hips_above_feet: float = 0.65,
        recovery_frames: int = 3,
        person_gate: bool = False,
        long_lie_s: float = 0.0,
    ):
        if alarm_on not in ("falling", "fallen"):
            raise ValueError("alarm_on must be 'falling' or 'fallen'")
        # "falling": FALLING is reported as soon as it is detected (the original behaviour).
        # "fallen": FALLING is tracked internally but reported as NORMAL; the person is only
        # reported (and alerted on) once FALLEN is confirmed, so brief FALLING spikes while
        # sitting, kneeling or bending never raise an alarm.
        self.alarm_on = alarm_on
        # Post-fall recovery check (off by default). A frame is "upright" when the torso is near
        # vertical (body_angle < upright_angle) and, when the legs are visible, the hips are still
        # well above the feet (hips_above_feet >= upright_hips_above_feet), the same test the
        # training labels use for recovery. If the person is upright for recovery_frames frames
        # within recovery_window_s of FALLING starting, the FALLING is cancelled; and FALLEN is
        # never confirmed while upright. Pair with alarm_on="fallen" so a cancelled FALLING
        # never reaches the alarm.
        self.recovery_check = recovery_check
        self.recovery_window_s = recovery_window_s
        self.upright_angle = upright_angle
        self.upright_hips_above_feet = upright_hips_above_feet
        self.recovery_frames = recovery_frames
        # Person gate (off by default): a track may only START an alarm while its skeleton passes
        # core.person_validity (torso + a leg visible, plausible limb lengths, persistent), and is not
        # contradicted by the optional person detector (person_confirmed=False passed per frame).
        self.person_gate = person_gate
        # Long-lie alert (off when 0; not exposed in Settings): enter FALLEN if a (valid) person stays
        # horizontal and low for this many seconds without a detected fall. Future work: in live tests the
        # pose model often lost people lying on the floor, so it is not validated and stays off.
        self.long_lie_s = long_lie_s
        self.model_path = Path(model_path)
        self._infer_fn = infer_fn
        self.ema_alpha = ema_alpha
        self.falling_timeout_s = falling_timeout_s
        self.falling_clear_s = falling_clear_s
        self.recover_clear_s = recover_clear_s
        self.gap_s = gap_s
        self.cooldown_period = cooldown_period
        self.fps = fps
        self.legs_under_threshold = legs_under_threshold

        self.detection_count = 0
        self.last_detection_time = None
        self.tune_sensitivity(sensitivity)

        if enter_fall_prob is not None:
            self.enter_fall_prob = enter_fall_prob
        if fallen_prob is not None:
            self.fallen_prob = fallen_prob
        if exit_normal_prob is not None:
            self.exit_normal_prob = exit_normal_prob
        if confirm_frames is not None:
            self.confirm_frames = confirm_frames
        if fallen_confirm_s is not None:
            self.fallen_confirm_s = fallen_confirm_s
        if sustained_fallen_s is not None:
            self.sustained_fallen_s = sustained_fallen_s

        self.reset()

    @property
    def current_state(self) -> FallState:
        """State seen by PersonMonitor, alerts and evaluation (FALLING hidden when alarm_on='fallen')."""
        if self.alarm_on == "fallen" and self._state == FallState.FALLING:
            return FallState.NORMAL
        return self._state

    @current_state.setter
    def current_state(self, value: FallState):
        self._state = value

    def tune_sensitivity(self, sensitivity: str):
        if sensitivity not in self.SENSITIVITY_PRESETS:
            raise ValueError("Sensitivity must be 'low', 'medium', or 'high'")
        self.sensitivity = sensitivity
        for key, val in self.SENSITIVITY_PRESETS[sensitivity].items():
            setattr(self, key, val)

    def reset(self):
        self._state = FallState.NORMAL
        self.fall_candidate_frames = 0
        self.cooldown_frames = 0
        self.fall_start_time = None
        self.falling_since = None
        self.fallen_since = None
        self.upright_since = None
        self.fallen_duration = 0.0
        self.event_confidence = 0.0
        self.last_frame_time = None
        self._sim_clock = 0.0
        self._now = 0.0
        self._buffer: deque[tuple[float, np.ndarray]] = deque()
        self._ema_probs: Optional[np.ndarray] = None
        self._last_probs: np.ndarray = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self._upright_run = 0  # consecutive upright frames (recovery check)
        self._eligible = True  # person gate result for the current frame
        self._lying_since = None  # long-lie timer
        if getattr(self, "person_gate", False):
            from core.person_validity import SkeletonGate
            self._skel = SkeletonGate()

    def _run_model(self, window: np.ndarray) -> np.ndarray:
        """Run (1, 32, 46) sequence through ONNX (or injected infer_fn) -> (3,) logits."""
        batch = window[np.newaxis, :, :].astype(np.float32, copy=False)
        if self._infer_fn is not None:
            logits = np.asarray(self._infer_fn(batch), dtype=np.float32)
        else:
            sess = _get_ort_session(self.model_path)
            logits = sess.run(["logits"], {"sequence": batch})[0]
        return logits[0]

    def _build_window(self, now: float) -> np.ndarray:
        times = np.fromiter((t for t, _ in self._buffer), dtype=np.float64, count=len(self._buffer))
        feats = np.stack([v for _, v in self._buffer], axis=0)
        grid = now - np.arange(ML_WINDOW_SIZE - 1, -1, -1, dtype=np.float64) * ML_DT
        return resample_features_to_grid(times, feats, grid)

    def process_frame(self, *args, **kwargs) -> Tuple[FallState, float, str]:
        state, conf, reason = self._process_frame(*args, **kwargs)
        if self.alarm_on == "fallen" and state == FallState.FALLING:
            return FallState.NORMAL, conf, f"{reason}|awaiting_fallen"
        return state, conf, reason

    def _process_frame(
        self,
        body_angle: Optional[float] = None,
        vertical_velocity: Optional[float] = None,
        body_aspect_ratio: Optional[float] = None,
        landmark_quality: str = "FULL_BODY_VALID",
        timestamp: Optional[float] = None,
        hip_drop: Optional[float] = None,
        hips_above_feet: Optional[float] = None,
        ml_vec: Optional[np.ndarray] = None,
        person_confirmed: Optional[bool] = None,
    ) -> Tuple[FallState, float, str]:
        if timestamp is None:
            self._sim_clock += 1.0 / self.fps
            now = self._sim_clock
        else:
            now = float(timestamp)
        self._now = now
        after_gap = self.last_frame_time is not None and (now - self.last_frame_time) > self.gap_s
        self.last_frame_time = now

        if self.cooldown_frames > 0:
            self.cooldown_frames -= 1
            return self._state, 0.0, "cooldown"

        if landmark_quality not in ("FULL_BODY_VALID", "PARTIAL"):
            if self._falling_timed_out():
                self._clear_falling()
                return FallState.NORMAL, 0.5, "falling_timeout"
            if self._state == FallState.FALLEN:
                self._update_fallen_duration()
                return self._state, self.event_confidence, "maintaining_fallen_state"
            if self._state == FallState.FALLING:
                return FallState.NORMAL, self.event_confidence, "insufficient_pose_quality"
            return FallState.NORMAL, 0.0, "insufficient_pose_quality"

        if ml_vec is None:
            ml_vec = np.zeros(ML_NUM_FEATURES, dtype=np.float32)
            ml_vec[40] = 0.0 if body_angle is None else float(body_angle)
            ml_vec[41] = 0.0 if hip_drop is None else float(hip_drop)
            ml_vec[42] = 0.0 if vertical_velocity is None else float(vertical_velocity) * self.fps
            ml_vec[43] = 0.0 if body_aspect_ratio is None else float(body_aspect_ratio)
            if hips_above_feet is not None:
                ml_vec[44] = float(hips_above_feet)
                ml_vec[45] = 1.0
        else:
            ml_vec = np.asarray(ml_vec, dtype=np.float32)

        self._buffer.append((now, ml_vec))
        if self.person_gate:
            self._eligible = self._skel.update(ml_vec) and person_confirmed is not False
        if self.long_lie_s > 0:
            legs_valid = float(ml_vec[45]) >= 0.5
            horizontal = float(ml_vec[40]) >= 0.35 and (not legs_valid or float(ml_vec[44]) < 0.35)
            if horizontal and self._eligible:
                if self._lying_since is None or after_gap:
                    self._lying_since = now
            else:
                self._lying_since = None
        if self.recovery_check:
            angle, haf, haf_valid = float(ml_vec[40]), float(ml_vec[44]), float(ml_vec[45]) >= 0.5
            upright = angle < self.upright_angle and (not haf_valid or haf >= self.upright_hips_above_feet)
            self._upright_run = self._upright_run + 1 if upright else 0
        horizon = now - (ML_WINDOW_SIZE * ML_DT + 0.6)
        while len(self._buffer) > 2 and self._buffer[0][0] < horizon:
            self._buffer.popleft()

        window = self._build_window(now)
        raw_probs = _softmax(self._run_model(window))
        if self._ema_probs is None or after_gap:
            self._ema_probs = raw_probs
        else:
            self._ema_probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * self._ema_probs
        self._last_probs = self._ema_probs

        p_norm, p_falling, p_fallen = (
            float(self._ema_probs[0]),
            float(self._ema_probs[1]),
            float(self._ema_probs[2]),
        )
        p_down = p_falling + p_fallen
        return self._update_state_machine(p_norm, p_falling, p_fallen, p_down)

    def _falling_timed_out(self) -> bool:
        return (
            self._state == FallState.FALLING
            and self.falling_since is not None
            and (self._now - self.falling_since) > self.falling_timeout_s
        )

    def _clear_falling(self):
        self._state = FallState.NORMAL
        self.fall_candidate_frames = 0
        self.falling_since = None

    def _update_fallen_duration(self):
        if self.fall_start_time is not None:
            self.fallen_duration = self._now - self.fall_start_time

    def _enter_fallen(self, conf: float, reason: str) -> Tuple[FallState, float, str]:
        self._state = FallState.FALLEN
        self.falling_since = None
        self.fall_start_time = self._now
        self.fallen_duration = 0.0
        self.detection_count += 1
        self.last_detection_time = self._now
        self.event_confidence = conf
        return FallState.FALLEN, conf, reason

    def _update_state_machine(
        self, p_norm: float, p_falling: float, p_fallen: float, p_down: float
    ) -> Tuple[FallState, float, str]:
        now = self._now

        if p_fallen >= self.fallen_prob:
            if self.fallen_since is None:
                self.fallen_since = now
            fallen_for = now - self.fallen_since
        else:
            self.fallen_since = None
            fallen_for = 0.0

        if p_norm >= self.exit_normal_prob:
            if self.upright_since is None:
                self.upright_since = now
            normal_for = now - self.upright_since
        else:
            self.upright_since = None
            normal_for = 0.0

        # === FALLEN: remain down until clearly normal ===
        if self._state == FallState.FALLEN:
            if normal_for >= self.recover_clear_s:
                self._state = FallState.NORMAL
                self.fall_candidate_frames = 0
                self.cooldown_frames = self.cooldown_period
                return FallState.NORMAL, p_norm, f"ml_recovered|p_norm={p_norm:.2f}"
            self._update_fallen_duration()
            conf = max(self.event_confidence, p_down)
            return FallState.FALLEN, conf, f"ml_on_ground_{self.fallen_duration:.1f}s|p_down={p_down:.2f}"

        upright = self.recovery_check and self._upright_run >= self.recovery_frames

        # === Long lie: on the floor for long_lie_s, with or without a detected fall ===
        if (self.long_lie_s > 0 and self._lying_since is not None
                and now - self._lying_since >= self.long_lie_s):
            return self._enter_fallen(max(p_down, 0.5), f"ml_long_lie_{now - self._lying_since:.0f}s")

        # === Sustained FALLEN directly (never while the person is upright) ===
        if fallen_for >= self.sustained_fallen_s and not upright and self._eligible:
            return self._enter_fallen(p_down, f"ml_sustained_fallen|p_fallen={p_fallen:.2f}")

        # === FALLING: confirm FALLEN or clear ===
        if self._state == FallState.FALLING:
            if upright and (now - self.falling_since) <= self.recovery_window_s:
                self._clear_falling()
                return FallState.NORMAL, p_norm, f"ml_recovered_upright|p_down={p_down:.2f}"
            if fallen_for >= self.fallen_confirm_s and not upright:
                return self._enter_fallen(p_down, f"ml_confirmed_fallen|p_fallen={p_fallen:.2f}")
            if self._falling_timed_out():
                self._clear_falling()
                return FallState.NORMAL, 0.5, "falling_timeout"
            if normal_for >= self.falling_clear_s:
                self._clear_falling()
                return FallState.NORMAL, p_norm, f"ml_false_alarm_cleared|p_norm={p_norm:.2f}"
            return FallState.FALLING, max(self.event_confidence, p_down), f"ml_active_fall|p_down={p_down:.2f}"

        # === NORMAL: look for FALLING or high-confidence down sequence ===
        if p_down >= self.enter_fall_prob and self._eligible:
            self.fall_candidate_frames += 1
            if self.fall_candidate_frames >= self.confirm_frames:
                self._state = FallState.FALLING
                self.falling_since = now
                self.event_confidence = p_down
                return FallState.FALLING, p_down, f"ml_fall_detected|p_down={p_down:.2f}"
            return FallState.NORMAL, p_down, f"ml_fall_candidate|p_down={p_down:.2f}"

        self.fall_candidate_frames = max(0, self.fall_candidate_frames - 1)
        return FallState.NORMAL, 0.0, f"ml_monitoring|p_norm={p_norm:.2f}"

    def get_state_summary(self) -> dict:
        return {
            "state": self._state.value,
            "fall_candidate_frames": self.fall_candidate_frames,
            "fallen_duration": self.fallen_duration,
            "cooldown_frames": self.cooldown_frames,
            "total_detections": self.detection_count,
            "probs": [round(float(p), 3) for p in self._last_probs],
        }
