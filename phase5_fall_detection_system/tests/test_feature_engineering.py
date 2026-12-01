"""Tests for RealtimeFeatureCalculator: windowed hip drop and nose fallback."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from phase2_feature_extraction.feature_engineering import RealtimeFeatureCalculator

FPS = 20.0


class L:
    def __init__(self, x, y):
        self.x, self.y, self.visibility = x, y, 0.95


def body(hip_y, lying=False):
    """33 landmarks; upright body with hips at hip_y, or lying at that height."""
    pts = [L(.5, hip_y) for _ in range(33)]
    if lying:
        spec = {0: (.25, hip_y), 11: (.33, hip_y - .02), 12: (.33, hip_y + .02),
                23: (.5, hip_y - .02), 24: (.5, hip_y + .02), 25: (.62, hip_y - .02),
                26: (.62, hip_y + .02), 27: (.75, hip_y - .02), 28: (.75, hip_y + .02)}
    else:
        spec = {0: (.5, hip_y - .35), 11: (.45, hip_y - .2), 12: (.55, hip_y - .2),
                23: (.45, hip_y), 24: (.55, hip_y), 25: (.45, hip_y + .17),
                26: (.55, hip_y + .17), 27: (.45, hip_y + .35), 28: (.55, hip_y + .35)}
    for i, (x, y) in spec.items():
        pts[i] = L(x, y)
    return pts


VALID = ["VALID"] * 33


def feed(calc, hips, start=0):
    """hips: list of hip y (or None for a skipped frame). Returns list of features."""
    out = []
    for k, y in enumerate(hips):
        if y is not None:
            out.append(calc.calculate_features(body(y), VALID, (start + k) * 1000 / FPS, 640, 480))
    return out


def test_standing_still_has_no_drop():
    f = feed(RealtimeFeatureCalculator(), [.55] * 30)
    assert all(abs(x["hip_drop"]) < 1e-9 for x in f), [x["hip_drop"] for x in f]


def test_fall_gives_large_drop():
    hips = [.55] * 20 + [.55 + .05 * i for i in range(1, 7)] + [.85] * 5
    f = feed(RealtimeFeatureCalculator(), hips)
    assert max(x["hip_drop"] for x in f) >= .25, [round(x["hip_drop"], 3) for x in f]


def test_single_frame_spike_ignored():
    """Live run: hip landmark jumped 0.15 for one frame; must not look like a drop."""
    hips = [.55] * 10 + [.40] + [.55] * 10
    f = feed(RealtimeFeatureCalculator(), hips)
    assert max(x["hip_drop"] for x in f) < .05, [round(x["hip_drop"], 3) for x in f]


def test_drop_seen_across_short_gap():
    """Lost for 1.5 s while falling, back lying lower: the drop still counts."""
    calc = RealtimeFeatureCalculator()
    feed(calc, [.55] * 20)                       # t = 0 .. 0.95 s
    calc.reset_velocity()
    f = calc.calculate_features(body(.85, lying=True), VALID, 2500, 640, 480)
    assert f["hip_drop"] >= .25 and f["vertical_velocity"] == 0.0, f


def test_drop_forgotten_after_long_gap():
    calc = RealtimeFeatureCalculator()
    feed(calc, [.55] * 20)
    calc.reset_velocity()
    f = calc.calculate_features(body(.85, lying=True), VALID, 5000, 640, 480)
    assert f["hip_drop"] == 0.0, f


def test_angle_uses_shoulders_without_nose():
    calc = RealtimeFeatureCalculator()
    states = ["VALID"] * 33
    states[0] = "LOW_CONFIDENCE"
    up = calc.calculate_features(body(.55), states, 0, 640, 480)
    down = calc.calculate_features(body(.85, lying=True), states, 50, 640, 480)
    assert up["landmark_quality"] != "INSUFFICIENT" and up["body_angle"] < .1, up
    assert .4 < down["body_angle"] <= .6, down


def test_no_hips_is_insufficient():
    states = ["VALID"] * 33
    states[23] = states[24] = "LOW_CONFIDENCE"
    f = RealtimeFeatureCalculator().calculate_features(body(.55), states, 0, 640, 480)
    assert f["landmark_quality"] == "INSUFFICIENT" and f["hip_drop"] is None, f


def test_hips_above_feet_standing_vs_lying():
    """2026-11-29: hip height above the ankles / leg length: ~1 standing, ~0 lying."""
    calc = RealtimeFeatureCalculator()
    up = calc.calculate_features(body(.55), VALID, 0, 640, 480)
    down = calc.calculate_features(body(.85, lying=True), VALID, 50, 640, 480)
    assert up["hips_above_feet"] > .9, up
    assert abs(down["hips_above_feet"]) < .1, down


def test_hips_above_feet_needs_one_valid_leg():
    """Only legs whose hip, knee and ankle are all VALID count; none -> None."""
    states = ["VALID"] * 33
    states[25] = states[27] = "LOW_CONFIDENCE"        # left knee + ankle unsure
    one = RealtimeFeatureCalculator().calculate_features(body(.55), states, 0, 640, 480)
    assert one["hips_above_feet"] > .9, one
    states[26] = "OUT_OF_FRAME"                        # right knee gone too
    none = RealtimeFeatureCalculator().calculate_features(body(.55), states, 0, 640, 480)
    assert none["hips_above_feet"] is None, none


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)}/{len(tests)} feature tests passed")


if __name__ == "__main__":
    main()
