"""Tests for dashboard settings, history and results files (temp dirs only)."""

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from core.config import CAMERA_INDEX, CAMERA_NAME
from app.dashboard.store import (
    DEFAULTS,
    load_history,
    load_results,
    load_settings,
    save_settings,
    validate_settings,
)

RESULTS_PATH = Path(__file__).resolve().parents[2] / "app" / "dashboard" / "results.json"


def form(**kw):
    base = {"sensitivity": "medium", "room_name": "Room 1",
            "alert_to": "+923001234567", "camera_index": "0"}
    base.update(kw)
    return base


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def ts(iso):
    return datetime.fromisoformat(iso).timestamp()


def test_defaults_when_missing():
    os.environ["ALERT_TO"] = "+923001111111, +923002222222"
    with tempfile.TemporaryDirectory() as d:
        s = load_settings(Path(d) / "settings.json")
    assert s == {"sensitivity": "medium", "detector": "ml", "person_check": False, "person_detector": False, "long_lie_s": 0, "room_name": CAMERA_NAME,
                 "alert_to": ["+923001111111", "+923002222222"],
                 "camera_index": CAMERA_INDEX, "camera_type": DEFAULTS["camera_type"]}, s
    assert DEFAULTS["camera_type"] in ("pi", "usb")


def test_saved_settings_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "settings.json"
        settings, errors = validate_settings(form(sensitivity="high", room_name="Ward 3",
                                                  camera_index="2"))
        assert errors == [], errors
        save_settings(path, settings)
        assert load_settings(path) == dict(settings, camera_type=DEFAULTS["camera_type"])
        assert settings == {"sensitivity": "high", "detector": "ml", "person_check": False, "person_detector": False, "long_lie_s": 0, "room_name": "Ward 3",
                            "alert_to": ["+923001234567"], "camera_index": 2}


def test_bad_phone_rejected():
    for bad in ("03001234567", "+92300", "+92 300 1234567", "", "+923001234567,abc"):
        settings, errors = validate_settings(form(alert_to=bad))
        assert errors, bad
    for field, value in (("sensitivity", "max"), ("room_name", ""), ("room_name", "x" * 41),
                         ("camera_index", "10"), ("camera_index", "a")):
        settings, errors = validate_settings(form(**{field: value}))
        assert errors, (field, value)


def test_non_ascii_digits_rejected():
    settings, errors = validate_settings(form(alert_to="+۹۲۳۰۰۱۲۳۴۵۶۷"))
    assert errors, "Urdu digits accepted as a phone"
    settings, errors = validate_settings(form(camera_index="²"))  # superscript two
    assert errors, "superscript digit accepted as camera index"


def test_pakistan_phone_needs_10_digits_after_92():
    # 2026-12-01: a saved number one digit short passed the 8-15 digit check; textbee
    # queued it with HTTP 200 and the SMS silently never arrived.
    for bad in ("+92315554524", "+9231555452412"):
        settings, errors = validate_settings(form(alert_to=bad))
        assert errors, bad
    settings, errors = validate_settings(form(alert_to="+923155545241"))
    assert errors == [], errors


def test_bad_saved_camera_type_falls_back():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "settings.json"
        write_json(path, {"camera_type": "potato"})
        assert load_settings(path)["camera_type"] == DEFAULTS["camera_type"]
        write_json(path, {"camera_type": "usb"})
        assert load_settings(path)["camera_type"] == "usb"


def test_multiple_phones_ok():
    settings, errors = validate_settings(form(alert_to=" +923001234567 , +447700900123 "))
    assert errors == [], errors
    assert settings["alert_to"] == ["+923001234567", "+447700900123"]


def test_history_links_alert_to_clip():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        run = root / "run_20261130_120000"
        t = "2026-11-30T12:00:05"
        write_json(run / "alerts.json", [{"time": t, "track_id": 2, "status": "sent", "dry_run": False, "results": [{"to": ["+923001234567"], "status": 201}]}])
        write_json(run / "clips.json", [{"file": "clip_120002.webm", "start": ts(t) - 3,
                                         "end": ts(t) + 5, "start_iso": "2026-11-30T12:00:02",
                                         "track_ids": [2]}])
        rows = load_history(root)
    assert rows == [{"kind": "alert", "time_iso": t, "track_ids": [2], "status": "sent",
                     "run": "run_20261130_120000", "clip_file": "clip_120002.webm"}], rows


def test_history_alert_just_before_clip_links():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        run = root / "run_20261130_120000"
        t = "2026-11-30T12:00:05"
        write_json(run / "alerts.json", [{"time": t, "track_id": 1, "status": "sent", "dry_run": False, "results": [{"to": ["+923001234567"], "status": 201}]}])
        write_json(run / "clips.json", [{"file": "clip_120005.webm", "start": ts(t) + 0.5,
                                         "end": ts(t) + 8, "start_iso": "2026-11-30T12:00:05",
                                         "track_ids": [1]}])
        rows = load_history(root)
    assert [(r["kind"], r["clip_file"]) for r in rows] == [("alert", "clip_120005.webm")], rows


def test_history_clip_without_alert_no_sms():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        run = root / "run_20261130_120000"
        t = "2026-11-30T12:00:05"
        write_json(run / "alerts.json", [{"time": t, "track_id": 1, "status": "cancelled"}])
        write_json(run / "clips.json", [
            {"file": "clip_120002.webm", "start": ts(t) - 3, "end": ts(t) + 5,
             "start_iso": "2026-11-30T12:00:02", "track_ids": [1]},
            {"file": "clip_120100.webm", "start": ts(t) + 55, "end": ts(t) + 65,
             "start_iso": "2026-11-30T12:01:00", "track_ids": [1, 3]},
        ])
        rows = load_history(root)
    assert [r["kind"] for r in rows] == ["clip", "alert"], rows  # newest first
    assert rows[0] == {"kind": "clip", "time_iso": "2026-11-30T12:01:00", "track_ids": [1, 3],
                       "status": "no_sms", "run": "run_20261130_120000",
                       "clip_file": "clip_120100.webm"}, rows[0]
    assert rows[1]["clip_file"] == "clip_120002.webm"


def test_history_old_run_without_clips():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_json(root / "run_20261101_090000" / "alerts.json",
                   [{"time": "2026-11-01T09:00:10", "track_id": 1, "status": "sent", "dry_run": False, "results": [{"to": ["+923001234567"], "status": 201}]}])
        write_json(root / "run_20261130_120000" / "alerts.json",
                   [{"time": "2026-11-30T12:00:05", "track_id": 4, "status": "got_up"}])
        (root / "run_20261102_090000").mkdir()  # no files at all
        bad = root / "run_20261103_090000"
        bad.mkdir()
        (bad / "alerts.json").write_text("{not json")
        (bad / "clips.json").write_text("[")
        rows = load_history(root)
    assert [(r["run"], r["status"], r["clip_file"]) for r in rows] == [
        ("run_20261130_120000", "got_up", None),
        ("run_20261101_090000", "sent", None),
    ], rows


def test_history_missing_root():
    assert load_history(Path(tempfile.gettempdir()) / "no_such_runs_dir_xyz") == []


def test_results_numbers():
    r = load_results(RESULTS_PATH)
    assert r == {"falls_total": 88, "falls_caught": 79, "normal_total": 61, "false_alarms": 7}, r


def test_history_shows_display_status():
    """History never says "sent" for an SMS that failed, was a dry run or is still sending."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_json(root / "run_20261130_120000" / "alerts.json", [
            {"time": "2026-11-30T12:00:01", "track_id": 1, "status": "sent", "dry_run": False,
             "results": [{"to": ["+923001234567"], "status": "error", "error": "timed out"}]},
            {"time": "2026-11-30T12:00:02", "track_id": 2, "status": "sent", "dry_run": True,
             "results": [{"to": None, "status": "dry_run"}]},
            {"time": "2026-11-30T12:00:03", "track_id": 3, "status": "sent", "dry_run": False,
             "results": []},
        ])
        rows = load_history(root)
    assert [r["status"] for r in rows] == ["sending", "not_sent", "failed"], rows


def test_history_uses_label_else_track_id():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        run = root / "run_20261201_120000"
        write_json(run / "alerts.json", [
            {"time": "2026-12-01T12:00:05", "track_id": 7, "label": 2, "status": "sent",
             "dry_run": False, "results": []},
            {"time": "2026-12-01T12:01:05", "track_id": 5, "status": "sent",  # old run: no label
             "dry_run": False, "results": []},
        ])
        rows = load_history(root)
    assert [r["track_ids"] for r in rows] == [[5], [2]], rows


def test_person_checks_and_long_lie_settings():
    settings, errors = validate_settings(form(person_check="on", person_detector="on", long_lie_s="30"))
    assert not errors and settings["person_check"] and settings["person_detector"] and settings["long_lie_s"] == 30
    settings, errors = validate_settings(form(long_lie_s="7"))
    assert any("Long-lie" in e for e in errors), errors
    settings, errors = validate_settings(form())
    assert not errors and not settings["person_check"] and not settings["person_detector"] and settings["long_lie_s"] == 0


def test_detector_setting_defaults_to_ml_and_accepts_rule():
    settings, errors = validate_settings(form(detector="rule"))
    assert not errors and settings["detector"] == "rule", (settings, errors)
    settings, errors = validate_settings(form(detector="gru"))
    assert any("Detector" in e for e in errors), errors
    settings, errors = validate_settings(form())  # older form without the field
    assert not errors and settings["detector"] == "ml"
    assert DEFAULTS["detector"] == "ml"


def main():
    tests = [test_defaults_when_missing, test_saved_settings_roundtrip, test_bad_phone_rejected,
             test_non_ascii_digits_rejected, test_pakistan_phone_needs_10_digits_after_92,
             test_bad_saved_camera_type_falls_back, test_multiple_phones_ok,
             test_history_links_alert_to_clip, test_history_alert_just_before_clip_links,
             test_history_clip_without_alert_no_sms, test_history_old_run_without_clips,
             test_history_missing_root, test_results_numbers, test_history_shows_display_status,
             test_history_uses_label_else_track_id,
             test_detector_setting_defaults_to_ml_and_accepts_rule, test_person_checks_and_long_lie_settings]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")


if __name__ == "__main__":
    main()
