"""Tests for DetectorRunner with a fake session (no real camera, model, network or SMS)."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

for _var in ("TEXTBEE_API_KEY", "ALERT_TO"):
    os.environ[_var] = ""  # load_env() uses setdefault, so the real .env never fills these in

from core import alerts as alert_system
from core.session import StepResult
from core.fall_detector import FallState
from app.dashboard import runner as runner_mod
from app.dashboard.runner import DetectorRunner

STATUS_KEYS = {"running", "state", "people", "down_ids", "alert", "fps", "camera_ok",
               "sms_configured", "internet_ok", "run_started", "ended_reason"}


class FakeAlerts:
    def __init__(self):
        self.cancels = 0

    def cancel(self):
        self.cancels += 1
        return 1


class FakeSession:
    """Records calls. mode: "frames" (a frame every 10 ms), "no_camera" (step -> None), "error"."""
    created = []
    mode = "frames"

    def __init__(self, run_dir, camera_index=0, sensitivity="medium", location="Room 1",
                 recipients=None, camera_type=None, detector_type="ml", person_check=False,
                 person_detector=False, long_lie_s=0):
        self.run_dir = Path(run_dir)
        self.kwargs = dict(camera_index=camera_index, camera_type=camera_type,
                           sensitivity=sensitivity,
                           location=location, recipients=recipients)
        self.alerts = None
        self.opened = self.closed = False
        self.steps = 0
        FakeSession.created.append(self)

    def open(self):
        self.opened = True
        self.alerts = FakeAlerts()

    def step(self):
        time.sleep(0.01)
        if FakeSession.mode == "no_camera":
            return None
        if FakeSession.mode == "error":
            raise RuntimeError("boom")
        self.steps += 1
        alert = {"down_ids": [2], "sms_in_s": 7, "last_status": "pending"}
        return StepResult(np.zeros((48, 64, 3), np.uint8), FallState.FALLEN, 2, [2], 12.5, alert)

    def close(self):
        self.closed = True


def make_runner(root, mode="frames", camera_timeout_s=0.2):
    FakeSession.created = []
    FakeSession.mode = mode
    return DetectorRunner(root / "runs", root / "settings.json", session_factory=FakeSession,
                          camera_timeout_s=camera_timeout_s, internet_check=lambda: True)


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_start_twice_runs_once():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d))
        assert r.start() is True
        assert r.start() is False
        assert wait_for(lambda: FakeSession.created[0].steps > 0)
        r.stop()
        assert len(FakeSession.created) == 1
        assert len(list((Path(d) / "runs").glob("run_*"))) == 1


def test_start_stop_start_makes_two_runs():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d))
        assert r.start()
        r.stop()
        assert r.start()
        r.stop()
        dirs = [s.run_dir for s in FakeSession.created]
        assert len(dirs) == 2 and dirs[0] != dirs[1], dirs
        assert all(p.parent == Path(d) / "runs" and p.name.startswith("run_") for p in dirs)


def test_stop_with_pending_sends():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d))
        r.start()
        assert wait_for(lambda: FakeSession.created[0].steps > 0)
        r.stop()
        s = FakeSession.created[0]
        assert s.opened and s.closed  # close() sends the pending SMS
        st = r.status()
        assert st["running"] is False and st["ended_reason"] == "stopped", st


def test_status_stopped_shape():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d))
        st = r.status()
    assert set(st) == STATUS_KEYS, set(st) ^ STATUS_KEYS
    assert st == {"running": False, "state": "STOPPED", "people": 0, "down_ids": [], "alert": None,
                  "fps": 0, "camera_ok": False, "sms_configured": False,
                  "internet_ok": st["internet_ok"], "run_started": None, "ended_reason": None}, st
    json.dumps(st)


def test_status_running_shape():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d))
        r.start()
        assert wait_for(lambda: r.status()["camera_ok"])
        st = r.status()
        assert wait_for(lambda: r.status()["internet_ok"] is True)
        r.stop()
    assert set(st) == STATUS_KEYS
    assert st["running"] is True and st["state"] == "FALLEN" and st["people"] == 2
    assert st["down_ids"] == [2] and st["fps"] == 12.5 and st["ended_reason"] is None
    assert st["alert"] == {"down_ids": [2], "sms_in_s": 7, "last_status": "pending"}
    assert st["run_started"] is not None
    json.dumps(st)


def test_camera_lost_reported():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d), mode="no_camera")
        r.start()
        assert wait_for(lambda: not r.status()["running"])
        st = r.status()
        assert st["ended_reason"] == "camera_lost" and st["state"] == "STOPPED", st
        assert FakeSession.created[0].closed
        assert r.start()  # can start again after the camera was lost
        r.stop()


def test_stop_while_camera_gives_no_frames():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d), mode="no_camera", camera_timeout_s=30.0)
        r.start()
        time.sleep(0.05)
        start = time.monotonic()
        r.stop()
        assert time.monotonic() - start < 1.0
        st = r.status()
        assert st["running"] is False and st["ended_reason"] == "stopped", st
        assert FakeSession.created[0].closed


def test_stop_timeout_when_close_hangs():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d))
        r.stop_join_s = 0.2
        r.start()
        assert wait_for(lambda: FakeSession.created[0].steps > 0)
        FakeSession.created[0].close = lambda: time.sleep(1.0)  # hung camera release
        start = time.monotonic()
        r.stop()
        assert time.monotonic() - start < 0.8
        assert r.status()["ended_reason"] == "stop_timeout", r.status()
        assert wait_for(lambda: not r.status()["running"])


def test_error_reported():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d), mode="error")
        r.start()
        assert wait_for(lambda: not r.status()["running"])
        assert r.status()["ended_reason"] == "error: boom", r.status()
        assert FakeSession.created[0].closed


def test_jpeg_only_with_watchers():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d))
        r.start()
        assert wait_for(lambda: FakeSession.created[0].steps > 2)
        assert r.latest_jpeg() is None  # nobody watching: nothing encoded
        r.add_watcher()
        assert wait_for(lambda: r.latest_jpeg() is not None)
        assert r.latest_jpeg()[:2] == b"\xff\xd8"
        r.remove_watcher()
        r.stop()
        assert r.latest_jpeg() is None


def test_cancel_uses_session_alerts():
    with tempfile.TemporaryDirectory() as d:
        r = make_runner(Path(d))
        assert r.cancel() == 0  # not running
        r.start()
        assert wait_for(lambda: FakeSession.created[0].steps > 0)
        assert r.cancel() == 1
        assert FakeSession.created[0].alerts.cancels == 1
        r.stop()


def test_settings_used_at_start():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "settings.json").write_text(json.dumps(
            {"sensitivity": "high", "room_name": "Ward 3", "alert_to": ["+923001234567"],
             "camera_index": 1, "camera_type": "pi"}))
        r = make_runner(root)
        assert r.status()["sms_configured"] is False  # no API key
        os.environ["TEXTBEE_API_KEY"] = "secret-key-123"
        try:
            st = r.status()
        finally:
            os.environ["TEXTBEE_API_KEY"] = ""
        assert st["sms_configured"] is True and "secret-key-123" not in json.dumps(st)
        r.start()
        r.stop()
    assert FakeSession.created[0].kwargs == dict(camera_index=1, camera_type="pi",
                                                 sensitivity="high",
                                                 location="Ward 3", recipients=["+923001234567"])


def test_test_alert_dry_run():
    sent = []
    manager_cls = alert_system.AlertManager
    orig_send, orig_alarm = manager_cls._send_all, manager_cls._start_alarm
    manager_cls._send_all = lambda self, text, record: sent.append((self, text))
    manager_cls._start_alarm = lambda self: None
    try:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "settings.json").write_text(json.dumps({"alert_to": ["+923001234567"]}))
            r = make_runner(root)
            live = r.test_alert()
            assert wait_for(lambda: sent)
    finally:
        manager_cls._send_all, manager_cls._start_alarm = orig_send, orig_alarm
    manager, text = sent[0]
    assert live is False and manager.dry_run  # no API key in env
    assert manager.recipients == ["+923001234567"] and manager.log_path is None
    assert text.startswith("TEST")


def test_jpeg_encoded_at_most_10_per_second():
    """The stream sends <= 10 fps, so frames closer than 0.1 s apart are not encoded."""
    encodes = []
    orig = runner_mod.cv2.imencode

    def counting(*a, **kw):
        encodes.append(time.monotonic())
        return orig(*a, **kw)
    runner_mod.cv2.imencode = counting
    try:
        with tempfile.TemporaryDirectory() as d:
            r = make_runner(Path(d))
            r.add_watcher()
            r.start()
            time.sleep(0.6)
            r.stop()
            steps = FakeSession.created[0].steps
    finally:
        runner_mod.cv2.imencode = orig
    assert steps > 20, steps
    assert 2 <= len(encodes) <= 8, (len(encodes), steps)
    gaps = [b - a for a, b in zip(encodes, encodes[1:])]
    assert min(gaps) >= 0.095, gaps


def main():
    tests = [test_start_twice_runs_once, test_start_stop_start_makes_two_runs,
             test_stop_with_pending_sends, test_status_stopped_shape, test_status_running_shape,
             test_camera_lost_reported, test_stop_while_camera_gives_no_frames,
             test_stop_timeout_when_close_hangs, test_error_reported, test_jpeg_only_with_watchers,
             test_cancel_uses_session_alerts, test_settings_used_at_start, test_test_alert_dry_run,
             test_jpeg_encoded_at_most_10_per_second]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")


if __name__ == "__main__":
    main()
