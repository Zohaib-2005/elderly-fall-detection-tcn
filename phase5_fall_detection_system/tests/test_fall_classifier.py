"""
Quick test script for fall detector without camera.

Tests the fall detection logic with simulated data.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from phase5_fall_detection_system.fall_classifier import FallDetector, FallState


def test_normal_standing():
    """Test that normal standing doesn't trigger false alarms."""
    print("\n" + "="*60)
    print("TEST 1: Normal Standing (30 frames)")
    print("="*60)

    detector = FallDetector()

    for frame in range(30):
        state, confidence, reason = detector.process_frame(
            vertical_velocity=0.0,      # Minimal movement
            body_angle=0.03,            # Upright
            body_aspect_ratio=0.12,     # Tall/narrow
            landmark_quality="FULL_BODY_VALID"
        )

        if frame % 10 == 0:
            print(f"Frame {frame:3d}: {state.value:10s} | Confidence: {confidence:.2f} | {reason}")

    assert state == FallState.NORMAL, "Should remain NORMAL during standing"
    print("[PASS] Normal standing does not trigger fall detection")


def test_rapid_fall():
    """Test that a rapid fall is detected."""
    print("\n" + "="*60)
    print("TEST 2: Rapid Fall (40 frames)")
    print("="*60)

    detector = FallDetector()
    fall_detected = False

    for frame in range(40):
        # Simulate rapid descent + horizontal torso
        state, confidence, reason = detector.process_frame(
            vertical_velocity=0.2,      # Rapid downward
            body_angle=0.5,             # Horizontal
            body_aspect_ratio=0.5,      # Wide/flat
            landmark_quality="FULL_BODY_VALID"
        )

        if state != FallState.NORMAL:
            print(f"Frame {frame:3d}: {state.value:10s} | Confidence: {confidence:.2f} | {reason}")
            if state == FallState.FALLING:
                fall_detected = True

    assert fall_detected, "Should detect fall"
    print("[PASS] Rapid fall detected successfully")


def test_fallen_persistence():
    """Test that FALLEN state persists."""
    print("\n" + "="*60)
    print("TEST 3: Person Stays Fallen (60 frames)")
    print("="*60)

    detector = FallDetector()

    # Trigger fall
    for frame in range(20):
        detector.process_frame(
            vertical_velocity=0.2,
            body_angle=0.5,
            body_aspect_ratio=0.5,
            landmark_quality="FULL_BODY_VALID"
        )

    # Now person stays on ground
    fallen_frames = 0
    for frame in range(60):
        state, confidence, reason = detector.process_frame(
            vertical_velocity=0.0,      # Not moving
            body_angle=0.5,             # Still horizontal
            body_aspect_ratio=0.5,      # Still flat
            landmark_quality="FULL_BODY_VALID"
        )

        if state == FallState.FALLEN:
            fallen_frames += 1

        if frame % 20 == 0:
            print(f"Frame {frame:3d}: {state.value:10s} | Duration: {detector.fallen_duration:.1f}s | {reason}")

    assert fallen_frames > 30, "Should stay FALLEN while on ground"
    print("[PASS] FALLEN state persists correctly")


def test_recovery():
    """Test that person standing up clears FALLEN state."""
    print("\n" + "="*60)
    print("TEST 4: Recovery from Fall")
    print("="*60)

    detector = FallDetector()

    # Trigger fall and stay fallen
    for frame in range(40):
        detector.process_frame(
            vertical_velocity=0.2 if frame < 20 else 0.0,
            body_angle=0.5,
            body_aspect_ratio=0.5,
            landmark_quality="FULL_BODY_VALID"
        )

    print("Person is now FALLEN...")

    # Person stands back up
    for frame in range(10):
        state, confidence, reason = detector.process_frame(
            vertical_velocity=0.0,      # Standing still
            body_angle=0.03,            # Upright
            body_aspect_ratio=0.12,     # Tall
            landmark_quality="FULL_BODY_VALID"
        )

        if frame % 3 == 0:
            print(f"Recovery frame {frame}: {state.value:10s} | {reason}")

    assert state == FallState.NORMAL, "Should return to NORMAL after standing up"
    print("[PASS] Recovery detected successfully")


def test_false_positive_bending():
    """Test that bending over doesn't trigger false alarm."""
    print("\n" + "="*60)
    print("TEST 5: Bending Over (No False Alarm)")
    print("="*60)

    detector = FallDetector()

    # Simulate bending over (horizontal torso but not falling)
    for frame in range(30):
        state, confidence, reason = detector.process_frame(
            vertical_velocity=0.0,      # Slow movement
            body_angle=0.39,            # Bent over
            body_aspect_ratio=0.16,     # Still somewhat upright
            landmark_quality="FULL_BODY_VALID"
        )

        if frame % 10 == 0:
            print(f"Frame {frame:3d}: {state.value:10s} | Confidence: {confidence:.2f} | {reason}")

    # Should not reach FALLEN (might briefly be FALLING but should clear)
    assert state != FallState.FALLEN, "Bending should not trigger FALLEN"
    print("[PASS] Bending does not cause false alarm")


def test_sensitivity_tuning():
    """Test sensitivity adjustment."""
    print("\n" + "="*60)
    print("TEST 6: Sensitivity Tuning")
    print("="*60)

    for sensitivity in ["low", "medium", "high"]:
        detector = FallDetector()
        detector.tune_sensitivity(sensitivity)

        print(f"\nSensitivity: {sensitivity.upper()}")
        print(f"  Vertical velocity threshold: {detector.vertical_velocity_threshold}")
        print(f"  Body angle threshold: {detector.body_angle_threshold}")
        print(f"  Confirmation frames: {detector.confirmation_frames}")

    print("\n[PASS] Sensitivity tuning works")


def _frames(det, n, angle, hip_drop=0.0, aspect=0.15, quality="FULL_BODY_VALID", fps=20.0,
            legs=None):
    """Feed n frames with the time-based hip_drop signal; return list of states.
    legs: hips_above_feet (None = legs not visible)."""
    out = []
    for _ in range(n):
        det._t = getattr(det, "_t", 0.0) + 1.0 / fps
        det.process_frame(body_angle=angle, vertical_velocity=0.0, body_aspect_ratio=aspect,
                          landmark_quality=quality, timestamp=det._t, hip_drop=hip_drop,
                          hips_above_feet=legs)
        out.append(det.current_state)
    return out


def test_hip_drop_fall():
    """2026-11-27: windowed hip drop + horizontal torso -> FALLING, then FALLEN."""
    det = FallDetector()
    assert set(_frames(det, 20, 0.03)) == {FallState.NORMAL}
    states = _frames(det, 5, 0.5, hip_drop=0.3)
    assert FallState.FALLING in states, states
    assert _frames(det, 25, 0.5)[-1] == FallState.FALLEN
    print("[PASS] hip-drop fall detected")


def test_small_hip_drop_ignored():
    det = FallDetector()
    states = _frames(det, 40, 0.5, hip_drop=0.06)  # jitter-sized drop while lying
    assert FallState.FALLING not in states, states
    print("[PASS] small hip drop ignored")


def test_borderline_angle_no_flicker():
    """Live run P11: angle 0.31-0.39 with jitter must not enter FALLING."""
    det = FallDetector()
    angles = [0.31, 0.36, 0.39, 0.33, 0.38, 0.35] * 10
    states = [_frames(det, 1, a, hip_drop=0.12)[0] for a in angles]
    assert FallState.FALLING not in states, states
    print("[PASS] borderline angle does not enter FALLING")


def test_falling_hysteresis():
    """Once FALLING, an angle between exit (0.30) and enter (0.40) keeps FALLING."""
    det = FallDetector()
    _frames(det, 5, 0.5, hip_drop=0.3)
    assert det.current_state == FallState.FALLING
    assert set(_frames(det, 10, 0.35)) == {FallState.FALLING}
    assert _frames(det, 15, 0.1)[-1] == FallState.NORMAL  # 0.75 s upright
    print("[PASS] FALLING hysteresis")


def test_brief_upright_glitch_keeps_falling():
    """Live run 2: angle read upright for 0.4 s mid-fall; must not clear and re-fire."""
    det = FallDetector()
    _frames(det, 5, 0.5, hip_drop=0.3)
    assert set(_frames(det, 8, 0.1)) == {FallState.FALLING}      # 0.4 s glitch
    assert _frames(det, 12, 0.1)[-1] == FallState.NORMAL         # >0.5 s upright clears
    print("[PASS] brief upright glitch keeps FALLING")


def test_falling_timeout():
    """FALLING that never becomes FALLEN clears after falling_timeout_s."""
    det = FallDetector()
    _frames(det, 5, 0.5, hip_drop=0.3)
    states = _frames(det, 120, 0.36)                 # 6 s half-tilted, not lying
    assert states[0] == FallState.FALLING and states[-1] == FallState.NORMAL, states[-1]
    det2 = FallDetector()
    _frames(det2, 5, 0.5, hip_drop=0.3)
    states = _frames(det2, 120, None, quality="INSUFFICIENT")  # 6 s no usable pose
    assert states[-1] == FallState.NORMAL
    print("[PASS] FALLING times out")


def test_path_confidence_returned():
    """Entering FALLING/FALLEN returns that rule path's measured confidence (UR Fall)."""
    det = FallDetector()
    conf = FallDetector.PATH_CONFIDENCE
    entered_falling = entered_fallen = None
    for frame in range(80):
        state, confidence, reason = det.process_frame(
            body_angle=0.5, vertical_velocity=0.0, body_aspect_ratio=0.5,
            landmark_quality="FULL_BODY_VALID", hip_drop=0.3)
        if state == FallState.FALLING and entered_falling is None:
            entered_falling = confidence
            assert reason.startswith("fall_detected"), reason
        if state == FallState.FALLING:
            assert confidence == conf["fall_detected"], (reason, confidence)
        if state == FallState.FALLEN:
            if entered_fallen is None:
                entered_fallen = reason.split("|")[0]
            assert confidence == conf[entered_fallen], (reason, confidence)
    assert entered_falling == conf["fall_detected"]
    assert entered_fallen in conf
    print("[PASS] Path confidence returned")


def test_medium_preset_matches_defaults():
    """tune_sensitivity("medium") must not bring back the pre-tuning thresholds."""
    det, ref = FallDetector(), FallDetector()
    det.tune_sensitivity("medium")
    for name in ("hip_drop_threshold", "sustained_horizontal_s", "body_angle_threshold",
                 "lying_angle_threshold"):
        assert getattr(det, name) == getattr(ref, name), name
    print("[PASS] Medium preset matches defaults")


def test_falling_low_quality_keeps_confidence():
    """A blurry frame during FALLING reports the fall's confidence, not 0."""
    det = FallDetector()
    states = _frames(det, 5, 0.5, hip_drop=0.3, aspect=0.15)
    assert det.current_state == FallState.FALLING, states
    det._t += 0.05
    _, confidence, _ = det.process_frame(
        body_angle=None, vertical_velocity=None, body_aspect_ratio=None,
        landmark_quality="INSUFFICIENT", timestamp=det._t, hip_drop=None)
    assert det.current_state == FallState.FALLING
    assert confidence == FallDetector.PATH_CONFIDENCE["fall_detected"], confidence
    print("[PASS] Low-quality FALLING frame keeps confidence")


def test_kneel_dip_then_tilt_is_not_a_fall():
    """Rule A: hips dip, come back up, then the torso tilts within 1 s (kneel / pick up).
    FALLING needs the hips still low; with the rule off (ratio 0) the old behaviour fires."""
    def kneel(det):
        _frames(det, 20, 0.05)                    # 1 s upright
        _frames(det, 6, 0.10, hip_drop=0.20)      # 0.3 s hips dip
        return _frames(det, 10, 0.50, hip_drop=0.0)  # hips back up, torso tilted
    assert FallState.FALLING not in kneel(FallDetector())
    assert FallState.FALLING in kneel(FallDetector(trigger_drop_ratio=0.0))
    det = FallDetector()                          # real fall: hips still low at the tilt
    states = _frames(det, 20, 0.05) + _frames(det, 10, 0.50, hip_drop=0.20)
    assert FallState.FALLING in states
    print("[PASS] Kneel dip then tilt is not a fall")


def test_bent_over_with_legs_under_is_not_fallen():
    """Fix 12: torso flat but legs straight under the hips (bend at the waist) is not lying.
    Own clips: 7 of 9 bend alerts came from 1.5 s of torso angle 0.5-0.8 with no drop."""
    def bend(det, legs):
        return _frames(det, 20, 0.05, legs=1.0) + _frames(det, 60, 0.75, legs=legs)
    assert FallState.FALLEN not in bend(FallDetector(), legs=0.95)
    assert FallState.FALLEN in bend(FallDetector(), legs=None)            # legs not visible
    assert FallState.FALLEN in bend(FallDetector(legs_under_threshold=None), legs=0.95)  # off
    print("[PASS] Bent over with legs under the body is not FALLEN")


def test_kneel_lean_with_legs_under_is_not_fallen():
    """Fix 12: kneeling drops the hips and leaning over tilts the torso (FALLING), but the
    legs stay under the body, so it must not become FALLEN (the alert state)."""
    det = FallDetector()
    states = (_frames(det, 20, 0.05, legs=1.0)
              + _frames(det, 10, 0.70, hip_drop=0.20, legs=0.80)
              + _frames(det, 50, 0.70, legs=0.80))
    assert FallState.FALLEN not in states, states
    print("[PASS] Kneel + lean with legs under the body is not FALLEN")


def test_fall_with_legs_coming_down_is_fallen():
    """Fix 12: legs are still under the hips when FALLING starts, then come down."""
    det = FallDetector()
    states = (_frames(det, 20, 0.05, legs=1.0)
              + _frames(det, 6, 0.60, hip_drop=0.25, legs=0.90)
              + _frames(det, 50, 0.50, legs=0.10))
    assert FallState.FALLING in states and states[-1] == FallState.FALLEN, states
    print("[PASS] Fall with legs coming down reaches FALLEN")


def test_noisy_leg_frame_does_not_restart_lying():
    """Fix 12 (1 s window): lying with the legs down, but every 10th frame a noisy leg
    reading says "under the hips". Gating single frames restarted the lying timer each
    time and lost real falls (tune clips cauca_S1_Fall_forward, le2i_Home_01_30)."""
    det = FallDetector()
    _frames(det, 20, 0.05, legs=1.0)
    states = []
    for i in range(60):
        states += _frames(det, 1, 0.50, legs=0.95 if i % 10 == 9 else 0.10)
    assert states[-1] == FallState.FALLEN, states
    print("[PASS] Noisy leg frame does not restart lying")


def test_legs_out_of_view_now_do_not_gate():
    """Fix 12: legs under the hips a moment ago but not visible now -> the old rule applies
    (a fall often hides the legs right after standing)."""
    det = FallDetector()
    states = _frames(det, 20, 0.05, legs=1.0) + _frames(det, 40, 0.50, legs=None)
    assert states[-1] == FallState.FALLEN, states
    print("[PASS] Legs out of view now do not gate lying")


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print(" FALL DETECTOR UNIT TESTS")
    print("="*70)

    try:
        test_normal_standing()
        test_rapid_fall()
        test_fallen_persistence()
        test_recovery()
        test_false_positive_bending()
        test_sensitivity_tuning()
        test_hip_drop_fall()
        test_small_hip_drop_ignored()
        test_borderline_angle_no_flicker()
        test_falling_hysteresis()
        test_falling_timeout()
        test_brief_upright_glitch_keeps_falling()
        test_path_confidence_returned()
        test_medium_preset_matches_defaults()
        test_falling_low_quality_keeps_confidence()
        test_kneel_dip_then_tilt_is_not_a_fall()
        test_bent_over_with_legs_under_is_not_fallen()
        test_kneel_lean_with_legs_under_is_not_fallen()
        test_fall_with_legs_coming_down_is_fallen()
        test_noisy_leg_frame_does_not_restart_lying()
        test_legs_out_of_view_now_do_not_gate()

        print("\n" + "="*70)
        print(" [SUCCESS] ALL TESTS PASSED!")
        print("="*70)
        print("\nFall detector is ready for camera testing.")
        print("Run: python phase5_fall_detection_system\\main.py")

    except AssertionError as e:
        print(f"\n[FAILED] TEST FAILED: {e}")
        return 1

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
