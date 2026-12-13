"""Tests for PersonMonitor (per-person features + fall detector) without a camera.

Synthetic skeletons: upright = nose y .20, hips .55, ankles .90. Lying = body
horizontal near the floor (hips y ~.85, nose 0.2 to the side). A fall moves
t from 0 to 1 over 6 frames at 20 fps (hip drop ~0.05 per frame), which is
a hip drop of 0.3 in 0.3 s, above the detector's 0.10 hip_drop threshold.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from core.fall_detector import FallState
from core.person_monitor import PersonMonitor

FPS = 20.0


class MockLandmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.z = 0.0
        self.visibility = 0.95
        self.presence = 0.95


# (dx, y) for upright and lying poses, per landmark index; others copy the hip centre.
UPRIGHT = {0: (0, .20), 11: (-.05, .35), 12: (.05, .35), 23: (-.05, .55), 24: (.05, .55),
           25: (-.05, .72), 26: (.05, .72), 27: (-.05, .90), 28: (.05, .90)}
LYING = {0: (-.20, .82), 11: (-.12, .81), 12: (-.12, .85), 23: (0, .84), 24: (0, .87),
         25: (.10, .85), 26: (.10, .88), 27: (.20, .86), 28: (.20, .89)}


def skeleton(cx, t):
    """33 landmarks for a person centred at cx; t=0 upright, t=1 lying."""
    def point(i):
        (ux, uy), (lx, ly) = UPRIGHT.get(i, (0, .55)), LYING.get(i, (0, .855))
        return MockLandmark(cx + ux + (lx - ux) * t, uy + (ly - uy) * t)
    return [point(i) for i in range(33)]


def run(monitor, frames, start_frame=0):
    """frames: list of pose lists. Returns {track_id: [PersonResult, ...]}."""
    history = {}
    for k, poses in enumerate(frames):
        ms = (start_frame + k) * 1000.0 / FPS
        for r in monitor.update(poses, ms, 640, 480):
            history.setdefault(r.track_id, []).append(r)
    return history


def fall_frames(cx_fall, cx_stand=None, both=False):
    frames = []
    ts = [0] * 20 + [i / 6 for i in range(1, 7)] + [1] * 40
    for t in ts:
        poses = [skeleton(cx_fall, t)]
        if cx_stand is not None:
            poses.append(skeleton(cx_stand, t if both else 0))
        frames.append(poses)
    return frames


def test_independent_people_get_own_detectors():
    m = PersonMonitor(detector_type="rule")
    r = m.update([skeleton(.25, 0), skeleton(.75, 0)], 0.0, 640, 480)
    assert [p.track_id for p in r] == [1, 2] and m.active_count == 2
    assert m._people[1].detector is not m._people[2].detector
    assert m._people[1].calculator is not m._people[2].calculator


def test_standing_people_stay_normal():
    m = PersonMonitor(detector_type="rule")
    hist = run(m, [[skeleton(.25, 0), skeleton(.75, 0)]] * 60)
    assert all(r.state == FallState.NORMAL for rs in hist.values() for r in rs)
    assert m.people_down() == []


def test_one_falls_other_stands():
    m = PersonMonitor(detector_type="rule")
    hist = run(m, fall_frames(.25, .75))
    assert m.people_down() == [1], [r.state for r in hist[1]][-5:]
    assert any(r.entered_falling for r in hist[1])
    assert not any(r.entered_falling for r in hist[2])
    assert sum(r.entered_falling for r in hist[1]) == 1
    return m


def test_two_people_fall_together():
    m = PersonMonitor(detector_type="rule")
    hist = run(m, fall_frames(.25, .75, both=True))
    assert m.people_down() == [1, 2]
    assert any(r.entered_falling for r in hist[1]) and any(r.entered_falling for r in hist[2])


def test_lost_fallen_person_still_counted_down():
    """Review I4: a fallen person hidden for several seconds still counts as down."""
    m = test_one_falls_other_stands()  # 66 frames so far, P1 down, P2 standing
    run(m, [[skeleton(.75, 0)]] * 100, start_frame=66)  # P1 not detected for 5 s
    assert 1 in m.people_down()
    run(m, [[skeleton(.75, 0)]] * 220, start_frame=166)  # now > 15 s
    assert 1 not in m.people_down() and 1 not in m._people


def test_lost_standing_person_dropped_after_3s():
    m = PersonMonitor(detector_type="rule")
    run(m, [[skeleton(.25, 0), skeleton(.75, 0)]] * 5)
    run(m, [[skeleton(.75, 0)]] * 65, start_frame=5)  # P1 gone 3.25 s
    assert 1 not in m._people and m.active_count == 1


def test_gap_resets_velocity():
    """Review I1: hidden 0.5 s then seen lower must not look like a one-frame drop."""
    m = PersonMonitor(detector_type="rule")
    run(m, [[skeleton(.5, 0)]] * 20)
    run(m, [[]] * 10, start_frame=20)  # 0.5 s not detected
    r = m.update([skeleton(.5, .6)], 30 * 1000.0 / FPS, 640, 480)[0]
    assert r.track_id == 1 and r.features["vertical_velocity"] == 0.0, r.features


def test_fall_with_detection_gap_detected():
    """Live run 2026-11-27: person lost 1.5 s mid-fall, back lying; same ID, FALLING fires."""
    m = PersonMonitor(detector_type="rule")
    run(m, [[skeleton(.5, 0)]] * 20)                         # standing 1 s
    run(m, [[]] * 30, start_frame=20)                         # not detected 1.5 s
    hist = run(m, [[skeleton(.5, 1)]] * 10, start_frame=50)  # back, lying, 0.5 s
    assert list(hist) == [1], list(hist)
    assert any(r.entered_falling for r in hist[1]), [r.reason for r in hist[1]]


def test_duplicate_skeleton_gives_one_person():
    """Live run: a second skeleton on the same body must not become a second person."""
    m = PersonMonitor(detector_type="rule")
    dup = skeleton(.51, 0.1)                     # second skeleton on the same body
    for p in dup:
        p.visibility = 0.6
    hist = run(m, [[skeleton(.5, 0), dup]] * 60)
    assert list(hist) == [1] and m.active_count == 1, list(hist)
    assert m.people_down() == []


def test_low_quality_frame_does_not_refire_fall():
    """Review I2: one bad frame while FALLING must not create a second fall event."""
    m = PersonMonitor(detector_type="rule")
    frames = fall_frames(.5)
    hist = run(m, frames[:30])  # FALLING starts at frame 27
    assert any(r.entered_falling for r in hist[1])
    bad = skeleton(.5, 1)
    for p in bad:
        p.visibility = 0.1
    r_bad = m.update([bad], 30 * 1000.0 / FPS, 640, 480)[0]
    assert 1 in m.people_down() and r_bad.state != FallState.NORMAL
    hist2 = run(m, frames[31:], start_frame=31)
    assert not any(r.entered_falling for r in hist2[1])


# Bent over at the waist: legs straight under the hips, torso flat to the side.
BENT = {0: (.30, .60), 11: (.20, .54), 12: (.20, .58), 23: (-.03, .55), 24: (.03, .55),
        25: (-.03, .72), 26: (.03, .72), 27: (-.03, .90), 28: (.03, .90)}


def test_bending_over_with_legs_under_is_not_fallen():
    """Fix 12 end to end: 3 s bent over (torso angle ~0.55, legs under the hips) must not
    reach FALLEN; the monitor passes hips_above_feet from the features to the detector."""
    bent = lambda: [MockLandmark(.5 + dx, y) for dx, y in
                    (BENT.get(i, (0, .55)) for i in range(33))]
    frames = [[skeleton(.5, 0)]] * 20 + [[bent()] for _ in range(60)]
    hist = run(PersonMonitor(detector_type="rule"), frames)
    assert hist[1][-1].features["body_angle"] >= .42, hist[1][-1].features
    assert all(r.state != FallState.FALLEN for r in hist[1]), [r.reason for r in hist[1]]


def test_standing_true_when_upright_with_legs_under():
    r = PersonMonitor(detector_type="rule").update([skeleton(.5, 0)], 0.0, 640, 480)
    assert r[0].standing is True, r[0].features


def test_standing_false_without_legs():
    pose = skeleton(.5, 0)
    for i in (25, 26, 27, 28):  # knees and ankles not visible
        pose[i].visibility = pose[i].presence = 0.05
    r = PersonMonitor(detector_type="rule").update([pose], 0.0, 640, 480)
    assert r[0].standing is False, r[0].features


def test_standing_false_when_lying():
    r = PersonMonitor(detector_type="rule").update([skeleton(.5, 1)], 0.0, 640, 480)
    assert r[0].standing is False, r[0].features


def test_sensitivity_applied_to_new_detectors():
    m = PersonMonitor(sensitivity="high", detector_type="rule")
    m.update([skeleton(.5, 0)], 0.0, 640, 480)
    assert m._people[1].detector.exit_angle_threshold == 0.24


def test_states_includes_hidden_down_person():
    m = PersonMonitor(detector_type="rule")
    run(m, fall_frames(.5)[:30])  # FALLING from frame 27
    assert m.states()[1] in (FallState.FALLING, FallState.FALLEN)
    m.update([], 30 * 1000.0 / FPS, 640, 480)  # not detected this frame
    assert m.states()[1] in (FallState.FALLING, FallState.FALLEN), m.states()


def test_results_carry_shown_numbers():
    m = PersonMonitor(detector_type="rule")
    r = m.update([skeleton(.25, 0), skeleton(.75, 0)], 0.0, 640, 480)
    assert [p.label for p in r] == [1, 2]
    assert m.labels() == {1: 1, 2: 2} and m.down_labels() == []


def test_down_labels_are_shown_numbers():
    m = PersonMonitor(detector_type="rule")
    m.update([skeleton(.5, 0)], 0.0, 640, 480)
    m.update([], 4000.0, 640, 480)  # id 1 dropped after > 3 s
    run(m, fall_frames(.5)[:30], start_frame=81)  # same place again -> id 2, falls
    assert m.people_down() == [2] and m.down_labels() == [1]


def test_default_detector_is_hard_negative_tcn():
    from core.ml_fall_detector import DEFAULT_ONNX_PATH, MLFallDetector
    from core.person_monitor import _Person
    m = PersonMonitor()
    assert m.detector_type == ("ml" if DEFAULT_ONNX_PATH.exists() else "rule")
    if DEFAULT_ONNX_PATH.exists():
        p = _Person(m.sensitivity, detector_type=m.detector_type, model_path=m.model_path)
        assert isinstance(p.detector, MLFallDetector) and p.detector.enter_fall_prob == 0.92


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)}/{len(tests)} monitor tests passed")


if __name__ == "__main__":
    main()
