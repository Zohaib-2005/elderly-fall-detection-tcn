"""Tests for the got-up cancel replay: SMS times through a real AlertManager."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from phase4_model_training.evaluate_got_up import sms_times
from phase4_model_training.tests.test_evaluate import STEP, fall_rows, row


def _then(rows, seconds, angle, hips_above_feet):
    """rows followed by `seconds` of frames with this angle and hips_above_feet."""
    rows = [dict(r) for r in rows]
    t = rows[-1]["t"]
    for _ in range(round(seconds / STEP)):
        t += STEP
        r = row(t, angle, 0.0)
        r["hips_above_feet"] = hips_above_feet
        rows.append(r)
    return rows


def test_fall_then_lying_sends():
    rows = _then(fall_rows(), 5.0, 0.5, 0.2)
    for got_up in (True, False):
        times = sms_times(rows, got_up)
        assert len(times) == 1 and 1.0 <= times[0] <= 1.6, (got_up, times)


def test_fall_then_stand_2s_no_sms():
    rows = _then(fall_rows(), 3.0, 0.05, 0.9)
    assert sms_times(rows, got_up=True) == []
    assert len(sms_times(rows, got_up=False)) == 1


def test_stand_with_legs_missing_sends():
    rows = _then(fall_rows(), 3.0, 0.05, None)
    assert len(sms_times(rows, got_up=True)) == 1


def test_refall_after_got_up_alerts_again():
    rows = _then(fall_rows(), 23.0, 0.05, 0.9)          # fall, get up, stand ~20 s
    start = rows[-1]["t"] + STEP
    rows += [dict(r, t=r["t"] + start) for r in fall_rows()]  # fall again
    rows = _then(rows, 5.0, 0.5, 0.2)                    # stay down
    times = sms_times(rows, got_up=True)                 # got up -> cooldown cleared
    assert len(times) == 1 and times[0] > start, times


def main():
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")


if __name__ == "__main__":
    main()
