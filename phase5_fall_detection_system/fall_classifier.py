"""
Rule-based fall detector for elderly fall detection system.

Uses physiological thresholds to detect falls in real-time without ML training.
Detects three states: NORMAL, FALLING, FALLEN

Changes (2026-11-27, after first live test where FALLEN was unreachable):
  Fix 1  Drop threshold lowered to 0.03 per frame (webcam runs ~28 FPS, the
         old 0.08 almost never fired).
  Fix 2  A drop counts if it happened anywhere in the last ~1 s
         (drop_window_s), not only in the same frame as the tilt.
  Fix 3  "Lying" no longer depends on aspect ratio alone (it read 0.04-0.14
         whether standing or lying, because the calculator divided w/h by 5).
         The calculator now divides by 2 (standing ~0.1-0.35, lying sideways
         > 0.5) and the aspect threshold is 0.45. Lying = body angle >=
         lying_angle_threshold OR aspect > aspect_ratio_threshold.
  Fix 4  If the body stays lying for ~2 s (sustained_horizontal_s), go to
         FALLEN even when no drop was seen.

Changes (2026-11-27, after the 150 s live run run_20261127_225528):
  Fix 5  Descent = hip_drop > hip_drop_threshold (0.10 of frame height in the
         last ~1 s, from the feature calculator) when hip_drop is passed.
         Per-frame velocity noise was +-0.03, equal to its threshold, so a
         "drop" was seen almost all the time. The velocity rule stays as a
         fallback when hip_drop is None.
  Fix 6  Hysteresis: enter "horizontal" at body_angle > 0.40, leave FALLING /
         FALLEN only once body_angle < exit_angle_threshold (0.30). An angle
         wobbling around 0.35 flipped FALLING on and off 7 times.
  Fix 7  FALLING that has not become FALLEN after falling_timeout_s (5 s)
         returns to NORMAL, also through low-quality frames (it once stayed
         FALLING for 12 s while the pose was unusable).
  Fix 8  FALLING clears only after the torso has been upright for
         falling_clear_s (0.5 s), not after 3 frames: a 0.4 s upright misread
         mid-fall cleared FALLING and re-fired a second fall event.

Changes (2026-11-28, tuned on UR Fall + Le2i, confidences re-measured with CAUCAFall; see
phase4_model_training/results/dataset_results.md):
  Fix 9  hip_drop_threshold 0.10 -> 0.12 and sustained_horizontal_s 2.0 -> 1.5: on the
         98 tuning clips at least as many falls caught with fewer false alarms; held-out
         99 clips: no worse (57/63 falls caught, false alarms 6/36 -> 5/36, one clip).
  Fix 10 Confidence = measured share of real falls for the rule path that raised the
         alarm (PATH_CONFIDENCE), instead of fixed 0.85 / 0.9 / 0.95. FALLING and FALLEN
         frames report the confidence of the path that entered that state.
  Fix 11 (rule A) FALLING starts only while the hips are still low: hip_drop >=
         trigger_drop_ratio x hip_drop_threshold (0.75 x 0.12 = 0.09) on the candidate
         frames. Kneeling / picking up / sitting dip the hips and come back up before the
         torso tilts; the 1 s drop window then fired a fall. Held-out clips: false alarms
         15/61 -> 10/61, falls 81/88 -> 79/88. No effect on the velocity fallback.
         Exempt: a drop first seen right after a detection gap (> gap_s without frames),
         because hip_drop compares with the pre-gap hip position for one frame only.

Changes (2026-11-29, own clips: 19 false FALLEN in 7.9 normal minutes, bend 9, kneel 5):
  Fix 12 Not lying while the legs are still under the hips: hips_above_feet (hip height
         above the ankle / leg length, from the feature calculator) >=
         legs_under_threshold. body_angle only sees the torso, so bending over at the
         waist (7 of 9 bend alerts, via sustained_horizontal with no drop) and kneeling
         while leaning over (kneel alerts) looked like lying. Only "lying" is gated, so
         FALLING (drop + tilt) still starts early; FALLEN, which raises the alert, needs
         the legs down too. Without a fully visible leg (None) the old rule applies.
         None for legs_under_threshold switches it off.
         The legs must be visible now and under the hips on every leg reading of the last
         legs_under_window_s (1 s): gating single frames let one noisy reading restart the
         lying timer and lost 2 public tune falls. Known limit: a body lying towards a high
         camera can read 0.73-0.77 (feet below the hips in the image, le2i_Home_01_1); it
         is kept only because some readings in each second are lower. Chosen on the public tune split +
         own originals (2026-11-29): no fall lost there; own false alerts 23 -> 17 (first of
         FALLING/FALLEN) and 19 -> 10 (FALLEN only); public tune false alarms unchanged.
"""

import time
from collections import deque
from enum import Enum
from typing import Optional, Tuple


class FallState(Enum):
    """Three possible states for a person."""
    NORMAL = "NORMAL"
    FALLING = "FALLING"
    FALLEN = "FALLEN"


class FallDetector:
    """
    Rule-based fall detector using biomechanical thresholds.

    Detection Logic:
    - FALLING: a drop in the last drop_window_s + horizontal torso,
               held for confirmation_frames frames
    - FALLEN:  from FALLING, lying for fallen_confirm_s seconds; or from
               anywhere, lying for sustained_horizontal_s seconds (no drop needed).
               Lying = flat torso (or wide box) and legs not under the hips (Fix 12)
    - Recovery: FALLEN -> NORMAL once the torso is upright again
               (body_angle < exit_angle_threshold) and not lying
    - Timeout: FALLING -> NORMAL after falling_timeout_s without FALLEN
    """

    # Fix 10: share of clips where this path fired that were real falls (tune split).
    PATH_CONFIDENCE = {
        "fall_detected": 0.84,         # drop + tilt -> FALLING
        "confirmed_fallen": 0.86,      # FALLING, then lying -> FALLEN
        "sustained_horizontal": 0.71,  # lying long enough, no drop seen -> FALLEN
    }

    def __init__(
        self,
        body_angle_threshold: float = 0.40,         # Fix 6: enter horizontal, ~72 deg
        exit_angle_threshold: float = 0.30,         # Fix 6: upright again below ~54 deg
        vertical_velocity_threshold: float = 0.03,  # Fix 1: per frame (fallback only)
        hip_drop_threshold: float = 0.12,           # Fix 5/9: hip fell 12% of frame height in ~1 s
        trigger_drop_ratio: float = 0.75,           # Fix 11: hips still this share of it low at tilt
        gap_s: float = 0.25,                        # Fix 11: no frame this long = detection gap
        aspect_ratio_threshold: float = 0.45,       # Fix 3: w/h/2 scale, lying > 0.45
        lying_angle_threshold: float = 0.42,        # Fix 3: ~76 deg = lying
        confirmation_frames: int = 3,               # frames of drop+tilt for FALLING
        drop_window_s: float = 1.0,                 # Fix 2: how long a drop "counts"
        fallen_confirm_s: float = 1.0,              # FALLING -> FALLEN after lying this long
        sustained_horizontal_s: float = 1.5,        # Fix 4/9: lying this long = FALLEN
        falling_timeout_s: float = 5.0,             # Fix 7: FALLING without FALLEN this long -> NORMAL
        falling_clear_s: float = 0.5,               # Fix 8: upright this long clears FALLING
        legs_under_threshold: Optional[float] = 0.7,  # Fix 12: hips_above_feet this high = not lying
        legs_under_window_s: float = 1.0,           # Fix 12: ...on every reading this long (0 = this frame)
        cooldown_period: int = 100,                 # frames after recovery
        fps: float = 28.0,                          # used only when no timestamp is passed
    ):
        self.body_angle_threshold = body_angle_threshold
        self.exit_angle_threshold = exit_angle_threshold
        self.vertical_velocity_threshold = vertical_velocity_threshold
        self.hip_drop_threshold = hip_drop_threshold
        self.trigger_drop_ratio = trigger_drop_ratio
        self.gap_s = gap_s
        self.aspect_ratio_threshold = aspect_ratio_threshold
        self.lying_angle_threshold = lying_angle_threshold
        self.confirmation_frames = confirmation_frames
        self.drop_window_s = drop_window_s
        self.fallen_confirm_s = fallen_confirm_s
        self.sustained_horizontal_s = sustained_horizontal_s
        self.falling_timeout_s = falling_timeout_s
        self.falling_clear_s = falling_clear_s
        self.legs_under_threshold = legs_under_threshold
        self.legs_under_window_s = legs_under_window_s
        self.cooldown_period = cooldown_period
        self.fps = fps

        self.detection_count = 0
        self.last_detection_time = None
        self.reset()

    def reset(self):
        """Reset detector state (use when starting new video/person)."""
        self.current_state = FallState.NORMAL
        self.fall_candidate_frames = 0
        self.cooldown_frames = 0
        self.fall_start_time = None
        self.falling_since = None    # Fix 7: when FALLING began
        self.upright_since = None    # Fix 8: start of the current upright spell
        self.fallen_duration = 0.0
        self.event_confidence = 0.0  # Fix 10: confidence of the path that raised the alarm
        self.last_drop_time = None   # Fix 2: time of the most recent drop
        self.lying_since = None      # Fix 4: when the current lying spell began
        self.last_frame_time = None  # Fix 11: to spot detection gaps
        self.gap_drop_time = None    # Fix 11: drop first seen right after a gap
        self.legs_history = deque()  # Fix 12: (time, hips_above_feet) of recent leg readings
        self._sim_clock = 0.0        # internal clock when no timestamp is given
        self._now = 0.0

    def process_frame(
        self,
        body_angle: Optional[float],
        vertical_velocity: Optional[float],
        body_aspect_ratio: Optional[float],
        landmark_quality: str,
        timestamp: Optional[float] = None,
        hip_drop: Optional[float] = None,
        hips_above_feet: Optional[float] = None,
    ) -> Tuple[FallState, float, str]:
        """
        Process one frame and return (state, confidence, reason).

        Args:
            body_angle: 0=upright, 0.5=horizontal, 1=inverted
            vertical_velocity: hip y change per frame (positive = downward)
            body_aspect_ratio: bbox width/height / 2 (capped at 1)
            landmark_quality: "FULL_BODY_VALID", "PARTIAL", or "INSUFFICIENT"
            timestamp: seconds (e.g. time.time()). If None, an internal clock
                       advances 1/fps per call (used by the unit tests).
            hip_drop: hip below its highest point of the last ~1 s (0-1). If
                      given, it replaces vertical_velocity as the descent signal.
            hips_above_feet: hip height above the ankle / leg length (~1 legs under
                      the body, ~0 lying), None if no leg is fully visible (Fix 12).
        """
        if timestamp is None:
            self._sim_clock += 1.0 / self.fps
            now = self._sim_clock
        else:
            now = timestamp
        self._now = now
        after_gap = (self.last_frame_time is not None
                     and now - self.last_frame_time > self.gap_s)
        self.last_frame_time = now

        if self.cooldown_frames > 0:
            self.cooldown_frames -= 1
            return self.current_state, 0.0, "cooldown"

        if landmark_quality not in ["FULL_BODY_VALID", "PARTIAL"]:
            if self._falling_timed_out():
                self._clear_falling()
                return FallState.NORMAL, 0.5, "falling_timeout"
            if self.current_state == FallState.FALLEN:
                self._update_fallen_duration()
                return self.current_state, self.event_confidence, "maintaining_fallen_state"
            if self.current_state == FallState.FALLING:
                return FallState.NORMAL, self.event_confidence, "insufficient_pose_quality"
            return FallState.NORMAL, 0.0, "insufficient_pose_quality"

        indicators = []

        # Fix 1 + 2 + 5: remember when the last drop happened
        if hip_drop is not None:
            dropping = hip_drop > self.hip_drop_threshold
        else:
            dropping = (vertical_velocity is not None
                        and vertical_velocity > self.vertical_velocity_threshold)
        if dropping:
            self.last_drop_time = now
            if after_gap:
                self.gap_drop_time = now
            indicators.append("rapid_descent")
        recent_drop = (
            self.last_drop_time is not None
            and now - self.last_drop_time <= self.drop_window_s
        )
        if recent_drop and "rapid_descent" not in indicators:
            indicators.append("recent_drop")

        horizontal_body = body_angle is not None and body_angle > self.body_angle_threshold
        upright = body_angle is not None and body_angle < self.exit_angle_threshold  # Fix 6
        if upright:
            if self.upright_since is None:
                self.upright_since = now
        else:
            self.upright_since = None
        if horizontal_body:
            indicators.append("horizontal_body")

        # Fix 3: lying from angle, aspect is only a supporting signal
        lying_by_angle = body_angle is not None and body_angle >= self.lying_angle_threshold
        lying_by_aspect = (
            body_aspect_ratio is not None and body_aspect_ratio > self.aspect_ratio_threshold
        )
        # Fix 12: a flat torso over legs that stay under the hips (bend, kneel) is not lying.
        # The legs must be visible now and under the hips on every reading of the last
        # legs_under_window_s, so one noisy reading does not restart the lying timer.
        if hips_above_feet is not None:
            self.legs_history.append((now, hips_above_feet))
        while self.legs_history and now - self.legs_history[0][0] > self.legs_under_window_s:
            self.legs_history.popleft()
        legs_under = (self.legs_under_threshold is not None and hips_above_feet is not None
                      and min(v for _, v in self.legs_history) >= self.legs_under_threshold)
        lying = (lying_by_angle or lying_by_aspect) and not legs_under
        if lying:
            indicators.append("lying_posture")

        # Fix 4: track how long the person has been lying
        if lying:
            if self.lying_since is None:
                self.lying_since = now
            lying_for = now - self.lying_since
        else:
            self.lying_since = None
            lying_for = 0.0

        # Fix 11: the hips must still be low when the tilt comes (not dipped and back up)
        # A drop seen right after a detection gap (person lost mid-fall) is exempt: hip_drop
        # only compares with the pre-gap position on the first frame back.
        gap_drop = (self.gap_drop_time is not None
                    and now - self.gap_drop_time <= self.drop_window_s)
        still_low = (hip_drop is None or gap_drop
                     or hip_drop >= self.trigger_drop_ratio * self.hip_drop_threshold)

        return self._update_state_machine(
            recent_drop and still_low, horizontal_body, upright, lying, lying_for, indicators
        )

    def _falling_timed_out(self) -> bool:
        return (self.current_state == FallState.FALLING
                and self.falling_since is not None
                and self._now - self.falling_since > self.falling_timeout_s)

    def _clear_falling(self):
        self.current_state = FallState.NORMAL
        self.fall_candidate_frames = 0
        self.falling_since = None

    def _update_state_machine(
        self,
        recent_drop: bool,
        horizontal_body: bool,
        upright: bool,
        lying: bool,
        lying_for: float,
        indicators: list,
    ) -> Tuple[FallState, float, str]:
        tag = "+".join(indicators)

        # === FALLEN: wait for recovery ===
        if self.current_state == FallState.FALLEN:
            if upright and not lying:
                self.current_state = FallState.NORMAL
                self.fall_candidate_frames = 0
                self.cooldown_frames = self.cooldown_period
                return FallState.NORMAL, 0.9, "recovered_from_fall"
            self._update_fallen_duration()
            return FallState.FALLEN, self.event_confidence, f"on_ground_{self.fallen_duration:.1f}s"

        # === Fix 4: lying long enough = FALLEN, drop or not ===
        if lying and lying_for >= self.sustained_horizontal_s:
            return self._enter_fallen(f"sustained_horizontal|{tag}")

        # === FALLING: confirm or clear ===
        if self.current_state == FallState.FALLING:
            if lying and lying_for >= self.fallen_confirm_s:
                return self._enter_fallen(f"confirmed_fallen|{tag}")
            if lying:
                return FallState.FALLING, self.event_confidence, "transition_to_fallen"
            if self._falling_timed_out():
                self._clear_falling()
                return FallState.NORMAL, 0.5, "falling_timeout"
            if upright and self._now - self.upright_since >= self.falling_clear_s:
                self._clear_falling()
                return FallState.NORMAL, 0.5, "false_alarm_cleared"
            return FallState.FALLING, self.event_confidence, f"active_fall|{tag}"

        # === NORMAL: look for drop (last ~1 s) + tilt ===
        if recent_drop and horizontal_body:
            self.fall_candidate_frames += 1
            if self.fall_candidate_frames >= self.confirmation_frames:
                self.current_state = FallState.FALLING
                self.falling_since = self._now
                self.event_confidence = self.PATH_CONFIDENCE["fall_detected"]
                return FallState.FALLING, self.event_confidence, f"fall_detected|{tag}"
            progress = self.fall_candidate_frames / self.confirmation_frames
            return FallState.NORMAL, 0.4 + 0.3 * progress, f"fall_candidate|{tag}"

        self.fall_candidate_frames = max(0, self.fall_candidate_frames - 1)
        if lying:
            progress = lying_for / self.sustained_horizontal_s
            return FallState.NORMAL, 0.3 + 0.3 * progress, f"lying_watch_{lying_for:.1f}s"
        return FallState.NORMAL, 0.0, "monitoring"

    def _enter_fallen(self, reason: str) -> Tuple[FallState, float, str]:
        self.current_state = FallState.FALLEN
        self.falling_since = None
        self.fall_start_time = self._now
        self.fallen_duration = 0.0
        self.detection_count += 1
        self.last_detection_time = self._now
        self.event_confidence = self.PATH_CONFIDENCE[reason.split("|")[0]]
        return FallState.FALLEN, self.event_confidence, reason

    def _update_fallen_duration(self):
        """Update how long person has been fallen (same clock as process_frame)."""
        if self.fall_start_time is not None:
            self.fallen_duration = self._now - self.fall_start_time

    def get_state_summary(self) -> dict:
        """Get current detector state for debugging/logging."""
        return {
            "state": self.current_state.value,
            "fall_candidate_frames": self.fall_candidate_frames,
            "fallen_duration": self.fallen_duration,
            "cooldown_frames": self.cooldown_frames,
            "last_drop_time": self.last_drop_time,
            "lying_since": self.lying_since,
            "total_detections": self.detection_count,
        }

    def tune_sensitivity(self, sensitivity: str):
        """
        Adjust detector sensitivity: "low" (fewer false alarms), "medium",
        "high" (catch more falls, more false positives).
        """
        if sensitivity == "low":
            self.body_angle_threshold = 0.45
            self.exit_angle_threshold = 0.35
            self.hip_drop_threshold = 0.14
            self.lying_angle_threshold = 0.46
            self.vertical_velocity_threshold = 0.045
            self.aspect_ratio_threshold = 0.48
            self.confirmation_frames = 5
        elif sensitivity == "medium":
            self.body_angle_threshold = 0.40
            self.exit_angle_threshold = 0.30
            self.hip_drop_threshold = 0.12
            self.sustained_horizontal_s = 1.5
            self.lying_angle_threshold = 0.42
            self.vertical_velocity_threshold = 0.03
            self.aspect_ratio_threshold = 0.45
            self.confirmation_frames = 3
        elif sensitivity == "high":
            self.body_angle_threshold = 0.32
            self.exit_angle_threshold = 0.24
            self.hip_drop_threshold = 0.07
            self.lying_angle_threshold = 0.38
            self.vertical_velocity_threshold = 0.02
            self.aspect_ratio_threshold = 0.40
            self.confirmation_frames = 2
        else:
            raise ValueError("Sensitivity must be 'low', 'medium', or 'high'")


if __name__ == "__main__":
    detector = FallDetector()

    state, conf, reason = detector.process_frame(
        vertical_velocity=0.0, body_angle=0.03, body_aspect_ratio=0.12,
        landmark_quality="FULL_BODY_VALID",
    )
    print(f"Normal standing: {state.value} (confidence: {conf:.2f}) - {reason}")

    # Short drop (3 frames) then lying still with low aspect, like the live test
    last = None
    for i in range(60):
        state, conf, reason = detector.process_frame(
            vertical_velocity=0.05 if i < 3 else 0.0,
            body_angle=0.5, body_aspect_ratio=0.08,
            landmark_quality="FULL_BODY_VALID",
        )
        if state != last:
            print(f"Frame {i}: {state.value} (confidence: {conf:.2f}) - {reason}")
            last = state

    print(f"\nFinal state: {detector.get_state_summary()}")
