"""Tests for the own-recordings evaluator: names, alarm extraction and fall matching."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from phase4_model_training.evaluate_own import (
    ALERT_STATES, EVENT_STATES, EXTRACTION_PARAMS, alarm_times, match, replay_mismatches,
    split_name,
)
from phase4_model_training.tests.test_evaluate import STEP, fall_rows, row, upright_rows
from phase5_fall_detection_system.fall_classifier import FallDetector


def test_split_name():
    assert split_name("own_fall_left_1") == ("own_fall_left_1", "original")
    assert split_name("own_fall_left_1_dark") == ("own_fall_left_1", "dark")
    assert split_name("own_adl_sit_2_fps15") == ("own_adl_sit_2", "fps15")


def test_alarm_times_one_fall_one_alarm():
    alarms = alarm_times(fall_rows(), states=EVENT_STATES)
    assert len(alarms) == 1 and 1.0 <= alarms[0] <= 1.6, alarms


def test_alarm_times_upright_none():
    assert alarm_times(upright_rows()) == []


def test_alarm_times_fallen_only_starts_later():
    events = alarm_times(fall_rows(), states=EVENT_STATES)
    alerts = alarm_times(fall_rows(), states=ALERT_STATES)
    assert len(alerts) == 1 and alerts[0] > events[0], (events, alerts)


def test_alarm_times_falling_that_clears_is_no_alert():
    rows = fall_rows()[:35]                      # stop 0.25 s after the drop: FALLING only
    rows += [row(rows[-1]["t"] + (i + 1) * STEP, 0.05, 0.0) for i in range(40)]  # back up
    assert alarm_times(rows, states=EVENT_STATES)
    assert alarm_times(rows, states=ALERT_STATES) == []


def test_replay_check_uses_own_extraction_params():
    """own_frames.csv was extracted while Fix 12 gated single frames at 0.6."""
    rows = [row(i * STEP, 0.05 if i < 20 else 0.5, 0.0) for i in range(80)]
    det = FallDetector(**EXTRACTION_PARAMS)
    for r in rows:
        r["hips_above_feet"] = 0.65
        det.process_frame(r["body_angle"], 0.0, r["body_aspect_ratio"], r["landmark_quality"],
                          timestamp=r["t"], hip_drop=r["hip_drop"], hips_above_feet=0.65)
        r["state"] = det.current_state.value
    assert replay_mismatches({"own_adl_bend_1": rows}) == 0


def test_match_windows_and_extras():
    caught, extra = match([4.0, 20.0, 31.0], [5, 17, 40])
    assert caught == [True, True, False]   # 20 is within 17+4; 31 too late for 17, early for 40
    assert extra == 1


def test_match_one_alarm_per_fall():
    caught, extra = match([10.0], [9, 11])
    assert caught == [True, False] and extra == 0


def main():
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")


if __name__ == "__main__":
    main()
