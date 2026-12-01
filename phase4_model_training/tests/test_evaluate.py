"""Tests for the UR Fall evaluator: replay, scoring, split and path confidence."""

import csv
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from phase4_model_training.evaluate import (
    EXTRACTION_PARAMS, _replay, check_reproduces, load_or_make_split, load_rows, path_confidence,
    replay_clip, score,
)
from phase5_fall_detection_system.fall_classifier import FallDetector

STEP = 0.05  # 20 FPS


def row(t, angle, drop, track=1):
    return {"t": t, "track_id": track, "body_angle": angle, "hip_drop": drop,
            "vertical_velocity": 0.0, "body_aspect_ratio": 0.2,
            "landmark_quality": "FULL_BODY_VALID"}


def fall_rows(track=1):
    rows, t = [], 0.0
    for _ in range(20):                       # 1 s upright
        rows.append(row(t, 0.1, 0.0, track)); t += STEP
    for i in range(10):                       # 0.5 s fall
        k = (i + 1) / 10
        rows.append(row(t, 0.1 + 0.4 * k, 0.2 * k, track)); t += STEP
    for _ in range(40):                       # 2 s on the floor
        rows.append(row(t, 0.5, 0.2, track)); t += STEP
    return rows


def upright_rows(track=1):
    return [row(i * STEP, 0.05, 0.0, track) for i in range(60)]


def test_synthetic_fall_triggers():
    assert "fall_detected" in replay_clip(fall_rows(), {})


def test_upright_clip_no_trigger():
    assert replay_clip(upright_rows(), {}) == set()


def test_any_track_triggers():
    mixed = sorted(upright_rows(1) + fall_rows(2), key=lambda r: (r["t"], r["track_id"]))
    assert "fall_detected" in replay_clip(mixed, {})
    assert replay_clip([r for r in mixed if r["track_id"] == 1], {}) == set()


def test_none_features_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "f.csv"
        cols = ["clip", "label", "frame", "t", "track_id", "quality", "body_angle",
                "hip_drop", "vertical_velocity", "body_aspect_ratio",
                "landmark_quality", "state", "confidence", "reason"]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for f in (0, 1):
                w.writerow({"clip": "adl-01-cam0", "label": "adl", "frame": f,
                            "t": f / 30, "track_id": 1, "quality": "PARTIAL_BODY",
                            "body_angle": "0.1", "hip_drop": "",
                            "vertical_velocity": "", "body_aspect_ratio": "0.2",
                            "landmark_quality": "PARTIAL", "state": "NORMAL",
                            "confidence": "0", "reason": "monitoring"})
        rows = load_rows(path)["adl-01-cam0"]
        assert rows[0]["hip_drop"] is None and rows[0]["body_angle"] == 0.1, rows[0]
        assert rows[0]["hips_above_feet"] is None, rows[0]  # CSV made before the column
        assert rows[1]["track_id"] == 1
        assert replay_clip(rows, {}) == set()


def test_replay_passes_hips_above_feet():
    """Fix 12: bent over with the legs under the hips must not replay as sustained lying."""
    def bend(legs):
        rows = [row(i * STEP, 0.05, 0.0) for i in range(20)]
        rows += [row(1.0 + i * STEP, 0.75, 0.0) for i in range(60)]
        for r in rows:
            r["hips_above_feet"] = legs
        return rows
    assert replay_clip(bend(0.95), {}) == set()
    assert replay_clip(bend(None), {}) == {"sustained_horizontal"}


def test_clip_without_rows():
    labels = {"fall-99": "fall", "adl-99": "adl"}
    res = score(["fall-99", "adl-99"], labels, {}, {})
    assert res["missed"] == 1 and res["caught"] == 0 and res["false_alarms"] == 0, res


def test_split_is_stratified_and_stable():
    labels = {f"fall-{i:02d}": "fall" for i in range(30)}
    labels.update({f"adl-{i:02d}": "adl" for i in range(40)})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "split.json"
        split = load_or_make_split(path, labels)
        tune, test = split["tune"], split["test"]
        assert sum(labels[c] == "fall" for c in tune) == 15
        assert sum(labels[c] == "adl" for c in tune) == 20
        assert not set(tune) & set(test) and len(tune) + len(test) == 70
        assert load_or_make_split(path, labels) == split
        assert json.loads(path.read_text()) == split


def test_split_stratified_by_dataset():
    labels = {f"fall-{i:02d}": "fall" for i in range(30)}
    labels.update({f"adl-{i:02d}": "adl" for i in range(40)})
    labels.update({f"le2i_Home_01_{i}": "fall" for i in range(96)})
    labels.update({f"le2i_Home_02_{i}": "adl" for i in range(31)})
    with tempfile.TemporaryDirectory() as tmp:
        tune = load_or_make_split(Path(tmp) / "split.json", labels)["tune"]
    count = lambda prefix: sum(c.startswith(prefix) for c in tune)
    assert (count("fall-"), count("adl-"), count("le2i_Home_01"), count("le2i_Home_02")) \
        == (15, 20, 48, 15)


def test_replay_check_uses_extraction_params():
    """Stored states came from the extraction-time detector, not the current defaults.
    2026-11-29 CSVs: Fix 12 gated single frames at 0.6; today it needs 0.7 for 1 s."""
    rows = [row(i * STEP, 0.05 if i < 20 else 0.5, 0.0) for i in range(80)]
    for r in rows:
        r["hips_above_feet"] = 0.65   # legs "under" at 0.6, not at 0.7
    det = FallDetector(**EXTRACTION_PARAMS["urfd"])
    for r in rows:
        det.process_frame(r["body_angle"], r["vertical_velocity"], r["body_aspect_ratio"],
                          r["landmark_quality"], timestamp=r["t"], hip_drop=r["hip_drop"],
                          hips_above_feet=r["hips_above_feet"])
        r["state"] = det.current_state.value
    assert check_reproduces({"fall-01-cam0": rows}) == 0
    # Today's defaults replay the same rows differently.
    assert any(st.value != r["state"] for r, st, _, _ in _replay(rows, {}))


def test_split_extends_without_moving_clips():
    labels = {f"fall-{i:02d}": "fall" for i in range(30)}
    labels.update({f"adl-{i:02d}": "adl" for i in range(40)})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "split.json"
        old = load_or_make_split(path, labels)
        more = dict(labels)
        more.update({f"cauca_S{i}_Fall_left": "fall" for i in range(10)})
        more.update({f"cauca_S{i}_Walk": "adl" for i in range(10)})
        new = load_or_make_split(path, more)
        assert set(old["tune"]) <= set(new["tune"]) and set(old["test"]) <= set(new["test"])
        assert set(new["tune"]) | set(new["test"]) == set(more)
        cauca_tune = [c for c in new["tune"] if c.startswith("cauca_")]
        assert len(cauca_tune) == 10 and sum("Fall" in c for c in cauca_tune) == 5
        assert json.loads(path.read_text()) == new


def test_unobserved_path_keeps_default():
    labels = {"fall-1": "fall", "adl-1": "adl"}
    conf = path_confidence({"fall-1": {"fall_detected"}, "adl-1": {"fall_detected"}}, labels)
    assert conf["fall_detected"] == 0.5
    assert conf["sustained_horizontal"] is None


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)}/{len(tests)} evaluate tests passed")


if __name__ == "__main__":
    main()
