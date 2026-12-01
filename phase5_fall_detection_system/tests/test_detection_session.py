"""Tests for DetectionSession / run_session with a fake camera and landmarker (no real camera, model or SMS)."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

for _var in ("TEXTBEE_API_KEY", "ALERT_TO"):
    os.environ[_var] = ""  # load_env() uses setdefault, so the real .env never fills these in

from phase5_fall_detection_system.detection_session import DetectionSession, StepResult, run_session
from phase5_fall_detection_system.fall_classifier import FallState


class FakeCamera:
    """Returns `frames` black 640x480 frames, then (False, None) forever."""

    def __init__(self, frames):
        self.left = frames
        self.released = False

    def read(self):
        if self.left <= 0:
            return False, None
        self.left -= 1
        return True, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


class FakeLandmarker:
    def __init__(self):
        self.closed = False

    def detect_for_video(self, image, ts):
        return SimpleNamespace(pose_landmarks=[])

    def close(self):
        self.closed = True


class FakeClock:
    """Each call moves time on by `step` seconds."""

    def __init__(self, step=1.0):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def make_session(frames=3):
    run_dir = Path(tempfile.mkdtemp())
    camera, landmarker = FakeCamera(frames), FakeLandmarker()
    session = DetectionSession(run_dir, recipients=[], camera=camera, landmarker=landmarker)
    return session, camera, landmarker


def test_step_returns_annotated_frame_and_normal():
    session, _, _ = make_session()
    session.open()
    r = session.step()
    session.close()
    assert isinstance(r, StepResult)
    assert r.annotated.shape == (480, 640, 3)
    assert r.state == FallState.NORMAL
    assert r.people == 0 and r.down_ids == [] and r.alert is None


def test_step_returns_none_when_read_fails():
    session, _, _ = make_session(frames=0)
    session.open()
    assert session.step() is None
    session.close()


def test_camera_lost_ends_after_5s():
    session, camera, landmarker = make_session(frames=0)
    start = time.monotonic()
    reason = run_session(session, lambda r: True, camera_timeout_s=5.0, clock=FakeClock())
    assert reason == "camera_lost"
    assert camera.released and landmarker.closed  # close() ran
    assert time.monotonic() - start < 3.0  # fake clock, not a real 5 s wait


def test_should_stop_ends_while_camera_gives_no_frames():
    """Stop pressed while reads fail: "stopped" at once, not "camera_lost" after 5 s."""
    session, camera, landmarker = make_session(frames=0)
    start = time.monotonic()
    calls = []
    reason = run_session(session, lambda r: True, camera_timeout_s=5.0,
                         should_stop=lambda: calls.append(1) or len(calls) > 3)
    assert reason == "stopped", reason
    assert camera.released and landmarker.closed
    assert time.monotonic() - start < 1.0


def test_on_frame_false_stops():
    session, camera, _ = make_session(frames=10)
    seen = []
    reason = run_session(session, lambda r: seen.append(r) or len(seen) < 2, clock=FakeClock(0.0))
    assert reason == "stopped" and len(seen) == 2 and camera.released


def test_exception_in_on_frame_still_closes():
    session, camera, _ = make_session(frames=10)

    def boom(r):
        raise ValueError("x")
    try:
        run_session(session, boom)
    except ValueError:
        pass
    else:
        raise AssertionError("exception should propagate")
    assert camera.released


def test_close_sends_pending_sms():
    session, _, _ = make_session()
    session.open()
    assert session.alerts.dry_run
    now = time.time()
    session.alerts.alerts_sent.append({
        "time": "t", "track_id": 1, "people_down": [1], "confidence": 0.9, "reason": "x",
        "message": "test", "dry_run": True, "results": [],
        "status": "pending", "send_at": now + 100, "alert_at": now})
    session.close()
    assert session.alerts.alerts_sent[-1]["status"] == "sent"
    session.close()  # safe to call twice


def test_close_waits_for_pending_sms_send():
    """close() must not return before the send thread finishes (daemon threads die at exit)."""
    session, _, _ = make_session()
    session.open()

    def slow_send(text, record):
        time.sleep(0.3)
        record["results"].append({"to": None, "status": "dry_run"})
    session.alerts._send_all = slow_send
    now = time.time()
    session.alerts.alerts_sent.append({
        "time": "t", "track_id": 1, "people_down": [1], "confidence": 0.9, "reason": "x",
        "message": "test", "dry_run": True, "results": [],
        "status": "pending", "send_at": now + 100, "alert_at": now})
    session.close()
    assert session.alerts.alerts_sent[-1]["results"] == [{"to": None, "status": "dry_run"}]


def test_close_runs_every_step_when_one_fails():
    session, camera, landmarker = make_session()
    session.open()
    session.step()

    def boom(*a):
        raise RuntimeError("x")
    session.recorder.close = boom
    landmarker.close = boom
    session.close()
    assert (session.run_dir / "fall_events.json").exists()
    assert camera.released


def test_step_alert_shows_pending_sms():
    session, _, _ = make_session()
    session.open()
    now = time.time()
    session.alerts.alerts_sent.append({
        "time": "t", "track_id": 1, "people_down": [1], "confidence": 0.9, "reason": "x",
        "message": "test", "dry_run": True, "results": [],
        "status": "pending", "send_at": now + 8.4, "alert_at": now})
    r = session.step()
    session.alerts.cancel()
    session.close()
    assert r.alert == {"down_ids": [], "sms_in_s": 8, "last_status": "pending"}


def test_step_alert_with_person_down_and_no_record():
    """Someone down but no alert record yet (e.g. alerts paused): no crash, last_status None."""
    session, _, _ = make_session()
    session.open()
    session.monitor.people_down = lambda: [3]
    session.monitor.down_labels = lambda: [3]
    r = session.step()
    session.close()
    assert r.alert == {"down_ids": [3], "sms_in_s": None, "last_status": None}


def test_step_down_ids_are_shown_numbers():
    """Internal ID 7 shown as P1: the dashboard and banner get 1, not 7."""
    session, _, _ = make_session()
    session.open()
    session.monitor.people_down = lambda: [7]
    session.monitor.down_labels = lambda: [1]
    r = session.step()
    session.close()
    assert r.down_ids == [1] and r.alert["down_ids"] == [1], (r.down_ids, r.alert)


def test_close_writes_fall_events_json():
    session, _, _ = make_session()
    session.open()
    session.step()
    session.step()
    session.close()
    data = json.loads((session.run_dir / "fall_events.json").read_text())
    assert data["fall_events"] == []
    assert data["summary"] == {"total_falls": 0, "total_frames": 2}
    assert "recording_id" in data


def test_no_full_run_video_written():
    session, _, _ = make_session(frames=5)
    run_session(session, lambda r: True, clock=FakeClock())
    assert list(session.run_dir.rglob("*.mp4")) == []
    assert (session.run_dir / "fall_events.json").exists()


def test_recorder_error_does_not_stop_detection():
    session, _, _ = make_session()
    session.open()

    def boom(*a):
        raise PermissionError("clips.json locked")
    session.recorder.add = boom
    r = session.step()
    session.close()
    assert isinstance(r, StepResult)


def test_step_alert_shows_display_status():
    """last_status is the display status: a failed send is "failed", not "sent"."""
    session, _, _ = make_session()
    session.open()
    now = time.time()
    session.alerts.alerts_sent.append({
        "time": "t", "track_id": 1, "people_down": [1], "confidence": 0.9, "reason": "x",
        "message": "test", "dry_run": False, "results": [{"to": ["+92"], "status": "error"}],
        "status": "sent", "send_at": now - 1, "alert_at": now - 11})
    session.monitor.people_down = lambda: [1]
    r = session.step()
    session.close()
    assert r.alert["last_status"] == "failed", r.alert


def test_cli_main_uses_dashboard_settings():
    """main.py reads phase7_dashboard/settings.json like the dashboard runner does."""
    import importlib
    main_mod = importlib.import_module("phase5_fall_detection_system.main")
    root = Path(tempfile.mkdtemp())
    settings = root / "settings.json"
    settings.write_text(json.dumps({"sensitivity": "high", "room_name": "Ward 3",
                                    "alert_to": ["+923001234567"], "camera_index": 1,
                                    "camera_type": "pi"}))
    made = []

    class FakeSession:
        def __init__(self, run_dir, **kwargs):
            self.kwargs = kwargs
            self.recorder = SimpleNamespace(clips=[])
            self.fall_events = []
            made.append(self)

    saved = (main_mod.OUTPUT_ROOT, main_mod.SETTINGS_PATH, main_mod.DetectionSession,
             main_mod.run_session)
    main_mod.OUTPUT_ROOT, main_mod.SETTINGS_PATH = root / "runs", settings
    main_mod.DetectionSession = FakeSession
    main_mod.run_session = lambda session, on_frame: "stopped"
    try:
        main_mod.main()
    finally:
        (main_mod.OUTPUT_ROOT, main_mod.SETTINGS_PATH, main_mod.DetectionSession,
         main_mod.run_session) = saved
    assert made[0].kwargs == {"camera_index": 1, "camera_type": "pi", "sensitivity": "high",
                              "location": "Ward 3",
                              "recipients": ["+923001234567"]}, made[0].kwargs


def test_pi_camera_without_picamera2_gives_clear_error():
    from phase1_mediapipe_pose import camera
    real = camera.pi_camera_available
    camera.pi_camera_available = lambda: False
    try:
        camera.open_camera(camera_type="pi")
    except RuntimeError as exc:
        assert "picamera2" in str(exc), exc
    else:
        raise AssertionError("no error without picamera2")
    finally:
        camera.pi_camera_available = real


def test_session_passes_camera_type_to_open_camera():
    from phase5_fall_detection_system import detection_session as ds
    seen = []
    real = ds.open_camera
    ds.open_camera = lambda index, camera_type=None: seen.append((index, camera_type)) or SimpleNamespace(release=lambda: None)
    try:
        with tempfile.TemporaryDirectory() as d:
            s = DetectionSession(Path(d), camera_index=2, camera_type="pi",
                                 landmarker=SimpleNamespace(close=lambda: None))
            s.open()
            s.close()
    finally:
        ds.open_camera = real
    assert seen == [(2, "pi")], seen


def main():
    tests = [
        test_pi_camera_without_picamera2_gives_clear_error,
        test_session_passes_camera_type_to_open_camera,
        test_step_returns_annotated_frame_and_normal,
        test_step_returns_none_when_read_fails,
        test_camera_lost_ends_after_5s,
        test_should_stop_ends_while_camera_gives_no_frames,
        test_on_frame_false_stops,
        test_exception_in_on_frame_still_closes,
        test_close_sends_pending_sms,
        test_close_waits_for_pending_sms_send,
        test_close_runs_every_step_when_one_fails,
        test_step_alert_shows_pending_sms,
        test_step_alert_with_person_down_and_no_record,
        test_step_down_ids_are_shown_numbers,
        test_close_writes_fall_events_json,
        test_no_full_run_video_written,
        test_recorder_error_does_not_stop_detection,
        test_step_alert_shows_display_status,
        test_cli_main_uses_dashboard_settings,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} detection session tests passed.")


if __name__ == "__main__":
    main()
