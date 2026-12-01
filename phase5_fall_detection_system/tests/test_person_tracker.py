"""Tests for PersonTracker (multi-person IDs) without a camera."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from phase5_fall_detection_system.person_tracker import (
    PersonTracker, skeleton_box, suppress_duplicates,
)


def box(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def test_new_people_get_increasing_ids():
    t = PersonTracker()
    assert t.update([box(.2, .5, .1, .4), box(.7, .5, .1, .4)], 0.0) == [1, 2]


def test_ids_stable_while_walking():
    t = PersonTracker()
    t.update([box(.2, .5, .1, .4), box(.7, .5, .1, .4)], 0.0)
    for i in range(1, 20):
        ids = t.update([box(.7 - .005 * i, .5, .1, .4), box(.2 + .005 * i, .5, .1, .4)], i * 0.05)
        assert ids == [2, 1], ids  # input order swapped, IDs follow the people


def test_id_kept_through_fall():
    """Tall box turns into a wide box near the floor within 0.4 s."""
    t = PersonTracker()
    t.update([box(.5, .5, .12, .45)], 0.0)
    steps = [(.55, .2, .35), (.62, .3, .25), (.7, .42, .15), (.74, .45, .12)]
    for i, (cy, w, h) in enumerate(steps, 1):
        assert t.update([box(.5, cy, w, h)], i * 0.1) == [1]


def test_short_gap_keeps_id():
    t = PersonTracker()
    t.update([box(.5, .5, .1, .4)], 0.0)
    assert t.update([], 0.5) == [] and t.active_ids == [1]
    assert t.update([box(.52, .5, .1, .4)], 0.9) == [1]


def test_long_gap_gives_new_id():
    t = PersonTracker()
    t.update([box(.5, .5, .1, .4)], 0.0)
    t.update([], 3.2)
    assert t.dropped == [1] and t.active_ids == []
    assert t.update([box(.5, .5, .1, .4)], 3.3) == [2]


def test_gap_during_fall_keeps_id():
    """Live run 2026-11-27: person lost ~1.5 s mid-fall, back lying elsewhere; same ID."""
    t = PersonTracker()
    t.update([box(.4, .45, .12, .5)], 0.0)
    assert t.update([], 1.0) == [] and t.active_ids == [1]
    assert t.update([box(.75, .85, .45, .12)], 1.5) == [1]


def test_box_shape_jump_keeps_id():
    """Live run: box changes from full body to upper body in one frame; same ID."""
    t = PersonTracker()
    t.update([box(.5, .5, .15, .7)], 0.0)
    assert t.update([box(.5, .2, .3, .15)], 0.07) == [1]


def test_two_people_crossing_keep_ids():
    t = PersonTracker()
    t.update([box(.3, .5, .1, .4), box(.7, .5, .1, .4)], 0.0)
    for i in range(1, 8):  # move toward each other, stop 0.12 apart
        ids = t.update([box(.3 + .02 * i, .5, .1, .4), box(.7 - .02 * i, .5, .1, .4)], i * 0.05)
        assert ids == [1, 2], ids


def test_two_people_really_cross_keep_ids():
    """Review C1: people walking THROUGH each other must not swap IDs."""
    for step in (.01, .015, .02):
        t = PersonTracker()
        t.update([box(.3, .5, .1, .4), box(.7, .5, .1, .4)], 0.0)
        n = int(.4 / step) * 2  # far enough to fully pass each other
        for i in range(1, n + 1):
            ids = t.update([box(.3 + step * i, .5, .1, .4), box(.7 - step * i, .5, .1, .4)], i / 20)
        assert ids == [1, 2], (step, ids)


def test_down_track_held_longer():
    """Review I4: a person marked down is kept while hidden for longer than max_lost_s."""
    t = PersonTracker()
    t.update([box(.3, .8, .4, .1), box(.7, .5, .1, .4)], 0.0)
    t.update([], 5.0, hold_ids={1})
    assert t.active_ids == [1] and t.dropped == [2]
    assert t.update([box(.31, .8, .4, .1)], 5.5, hold_ids={1}) == [1]


def feed(t, xs, start, end, hold_ids=()):
    """Same people (at x positions xs) seen every 0.1 s from start to end."""
    s = start
    while s <= end + 1e-9:
        t.update([box(x, .5, .1, .4) for x in xs], s, hold_ids=hold_ids)
        s = round(s + 0.1, 3)


def test_shown_numbers_start_at_1_in_arrival_order():
    t = PersonTracker()
    t.update([box(.1, .5, .1, .4), box(.5, .5, .1, .4)], 0.0)
    assert t.shown_numbers() == {1: 1, 2: 2}


def test_shown_numbers_close_up_when_someone_leaves():
    t = PersonTracker()
    t.update([box(x, .5, .1, .4) for x in (.1, .3, .5, .7)], 0.0)
    feed(t, (.1, .5, .7), 0.1, 3.5)  # id 2 (x .3) gone > 3 s
    assert t.shown_numbers() == {1: 1, 3: 2, 4: 3}
    return t


def test_newcomer_gets_next_number():
    t = test_shown_numbers_close_up_when_someone_leaves()
    ids = t.update([box(x, .5, .1, .4) for x in (.1, .5, .7, .9)], 3.6)
    assert ids == [1, 3, 4, 5]
    assert t.shown_numbers() == {1: 1, 3: 2, 4: 3, 5: 4}


def test_lone_person_back_after_long_gap_is_p1():
    t = PersonTracker()
    t.update([box(.2, .5, .1, .4)], 0.0)
    t.update([], 4.0)
    assert t.update([box(.8, .5, .1, .4)], 4.1) == [2]
    assert t.shown_numbers() == {2: 1}


def test_numbers_frozen_while_someone_down():
    t = PersonTracker()
    t.update([box(x, .5, .1, .4) for x in (.1, .4, .7)], 0.0)
    feed(t, (.1, .7), 0.1, 3.5, hold_ids={3})  # id 2 leaves while id 3 is down
    assert t.active_ids == [1, 3]
    assert t.shown_numbers() == {1: 1, 3: 3}  # P3 keeps its number during the alert
    assert t.update([box(x, .5, .1, .4) for x in (.1, .7, .95)], 3.6, hold_ids={3}) == [1, 3, 4]
    assert t.shown_numbers() == {1: 1, 3: 3, 4: 4}  # newcomer goes to the end
    t.update([box(x, .5, .1, .4) for x in (.1, .7, .95)], 3.7)  # nobody down any more
    assert t.shown_numbers() == {1: 1, 3: 2, 4: 3}


def test_far_jump_is_new_person():
    t = PersonTracker()
    t.update([box(.1, .5, .1, .4)], 0.0)
    assert t.update([box(.1, .5, .1, .4), box(.9, .5, .1, .4)], 0.05) == [1, 2]


def test_duplicate_skeleton_suppressed():
    """Live run 2026-11-27: MediaPipe gave 2 skeletons for one bent-over person
    (one box 75-99% inside the other). Keep the better-visible one."""
    big, small = (.36, .74, .54, .95), (.42, .73, .52, .94)
    assert suppress_duplicates([big, small], [.77, .70]) == [big, None]
    assert suppress_duplicates([big, small], [.60, .70]) == [None, small]


def test_side_by_side_people_kept():
    a, b = box(.3, .5, .12, .45), box(.42, .5, .12, .45)   # touching, little overlap
    assert suppress_duplicates([a, b], [.9, .9]) == [a, b]
    assert suppress_duplicates([a, None], [.9, 0]) == [a, None]


def test_skeleton_box_fallbacks():
    def lm(x, y, v):
        return type("L", (), {"x": x, "y": y, "visibility": v})()

    assert skeleton_box([]) is None
    b = skeleton_box([lm(.2, .3, .1), lm(.4, .8, .1), lm(.3, .5, .1)])  # all low visibility
    assert b == (.2, .3, .4, .8), b
    assert PersonTracker().update([None], 0.0) == [None]


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tracker tests passed")


if __name__ == "__main__":
    main()
