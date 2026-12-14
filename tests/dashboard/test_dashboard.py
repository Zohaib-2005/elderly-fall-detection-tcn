"""Tests for the dashboard Flask app: Flask test client + a fake runner.

No camera, model, server or SMS: the runner is a stand-in object and every file
lives in a temp dir.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from app.dashboard.app import create_app
from app.dashboard.store import DEFAULTS

RESULTS_PATH = Path(__file__).resolve().parents[2] / "app" / "dashboard" / "results.json"
RUN = "run_20261130_120000"


class FakeRunner:
    def __init__(self):
        self.calls = []
        self.watchers = 0
        self.running = False
        self.alert = None

    def start(self):
        self.calls.append("start")
        self.running = True
        return True

    def stop(self):
        self.calls.append("stop")
        self.running = False

    def cancel(self):
        self.calls.append("cancel")
        return 1

    def test_alert(self):
        self.calls.append("test_alert")
        return False

    def add_watcher(self):
        self.watchers += 1

    def remove_watcher(self):
        self.watchers -= 1

    def latest_jpeg(self):
        return b"\xff\xd8fakejpeg\xff\xd9" if self.running else None

    def status(self):
        return {"running": self.running, "state": "NORMAL" if self.running else "STOPPED",
                "people": 1 if self.running else 0, "down_ids": [], "alert": self.alert,
                "fps": 12.3 if self.running else 0, "camera_ok": self.running,
                "sms_configured": True, "internet_ok": True,
                "run_started": "2026-11-30T12:00:00" if self.running else None,
                "ended_reason": None}


class Env:
    """Temp runs root, settings and a copy of results.json, plus an app and client."""

    def __enter__(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.runs_root = root / "runs"
        self.runs_root.mkdir()
        self.settings_path = root / "settings.json"
        self.results_path = root / "results.json"
        self.results_path.write_text(RESULTS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
        (root / ".env").write_text("TEXTBEE_API_KEY=should-never-leak\n", encoding="utf-8")
        self.runner = FakeRunner()
        self.app = create_app(self.runner, self.runs_root, self.settings_path,
                              self.results_path)
        self.app.testing = True
        self.client = self.app.test_client()
        return self

    def __exit__(self, *exc):
        self._tmp.cleanup()


def test_pages_open_without_login():
    """No login (user decision 2026-12-01): every page and the API answer directly."""
    with Env() as e:
        r = e.client.get("/")
        assert r.status_code == 200, r.status_code
        html = r.data.decode()
        assert "Start detecting" in html and "Send test alert" in html
        assert "Fall detection" in html and "Room 1" in html
        assert "/static/live.js" in html
        assert "Log out" not in html and "password" not in html.lower()
        for page in ["/history", "/results", "/settings"]:
            assert e.client.get(page).status_code == 200, page
        assert e.client.get("/api/status").status_code == 200
        assert e.client.get("/login").status_code == 404
        assert e.client.post("/logout").status_code == 404


def test_api_start_stop_ok_calls_runner():
    with Env() as e:
        assert e.client.post("/api/start").get_json() == {"ok": True}
        assert e.client.post("/api/ok").get_json() == {"cancelled": 1}
        assert e.client.post("/api/stop").get_json() == {"ok": True}
        assert e.client.post("/api/test_alert").get_json() == {"sent": False}
        assert e.runner.calls == ["start", "cancel", "stop", "test_alert"], e.runner.calls
        assert e.client.get("/api/start").status_code == 405  # POST only


def test_status_json_shape():
    with Env() as e:
        e.runner.running = True
        e.runner.alert = {"down_ids": [1, 3], "sms_in_s": 7, "last_status": "pending"}
        s = e.client.get("/api/status").get_json()
        assert set(s) == {"running", "state", "people", "down_ids", "alert", "fps", "camera_ok",
                          "sms_configured", "internet_ok", "run_started", "ended_reason"}, s
        assert s["alert"] == {"down_ids": [1, 3], "sms_in_s": 7, "last_status": "pending"}
        assert s["running"] is True and s["fps"] == 12.3


def test_video_feed_registers_watcher():
    with Env() as e:
        e.runner.running = True
        r = e.client.get("/video_feed", buffered=False)
        assert r.mimetype == "multipart/x-mixed-replace", r.mimetype
        assert "boundary=frame" in r.headers["Content-Type"]
        chunk = next(iter(r.response))
        assert b"--frame" in chunk and b"fakejpeg" in chunk, chunk[:80]
        assert e.runner.watchers == 1
        r.close()
        assert e.runner.watchers == 0, e.runner.watchers


def test_video_feed_camera_off_when_stopped():
    with Env() as e:
        r = e.client.get("/video_feed", buffered=False)
        chunk = next(iter(r.response))
        assert b"--frame" in chunk and b"\xff\xd8" in chunk  # a real "Camera off" JPEG
        r.close()
        assert e.runner.watchers == 0


def test_start_saves_camera_type_from_dropdown():
    with Env() as e:
        html = e.client.get("/").data.decode()
        assert 'id="camera-type"' in html and "Pi camera" in html and "USB webcam" in html
        r = e.client.post("/api/start", json={"camera_type": "potato"})
        assert r.status_code == 400 and e.runner.calls == []
        assert e.client.post("/api/start", json={"camera_type": "pi"}).get_json() == {"ok": True}
        saved = json.loads(e.settings_path.read_text(encoding="utf-8"))
        assert saved["camera_type"] == "pi" and e.runner.calls == ["start"], saved
        assert '<option value="pi" selected>' in e.client.get("/").data.decode()
        # saving the Settings form keeps the camera picked on the Live page
        e.client.post("/settings", data={"sensitivity": "high", "room_name": "Ward 3",
                                         "alert_to": "+923001234567", "camera_index": "0"})
        assert json.loads(e.settings_path.read_text(encoding="utf-8"))["camera_type"] == "pi"


def test_settings_invalid_phone_shows_error_and_not_saved():
    with Env() as e:
        r = e.client.post("/settings", data={"sensitivity": "high", "room_name": "Ward 3",
                                             "alert_to": "03001234567", "camera_index": "0"})
        assert r.status_code == 400, r.status_code
        html = r.data.decode()
        assert "must look like +923001234567" in html, html
        assert "Ward 3" in html  # the form keeps what was typed
        assert not e.settings_path.exists()
        r = e.client.post("/settings", data={"sensitivity": "high", "room_name": "Ward 3",
                                             "alert_to": "+923001234567", "camera_index": "1"})
        assert r.status_code == 302
        saved = json.loads(e.settings_path.read_text(encoding="utf-8"))
        assert saved == {"sensitivity": "high", "detector": "ml", "person_check": False, "person_detector": False, "long_lie_s": 0, "room_name": "Ward 3",
                         "alert_to": ["+923001234567"], "camera_index": 1,
                         "camera_type": DEFAULTS["camera_type"]}, saved
        html = e.client.get("/settings").data.decode()
        assert "Ward 3" in html and "Changes apply at the next Start" not in html
        e.runner.running = True
        assert "Changes apply at the next Start" in e.client.get("/settings").data.decode()


def test_clip_path_traversal_rejected():
    with Env() as e:
        clip_dir = e.runs_root / RUN / "clips"
        clip_dir.mkdir(parents=True)
        (clip_dir / "clip_120000.webm").write_bytes(b"VIDEODATA")
        (e.runs_root / "secret").mkdir()
        (e.runs_root / "secret" / "x").write_text("SECRET")
        r = e.client.get(f"/clips/{RUN}/clip_120000.webm")
        assert r.status_code == 200 and r.data == b"VIDEODATA", r.status_code
        r.close()
        for url in ["/clips/..%2F..%2Fsecret/x", f"/clips/{RUN}/..%2F..%2F.env",
                    f"/clips/{RUN}/../../.env", "/clips/secret/x", f"/clips/{RUN}/missing.webm"]:
            r = e.client.get(url)
            assert r.status_code == 404, (url, r.status_code)
            assert b"SECRET" not in r.data and b"should-never-leak" not in r.data, url


def test_history_lists_rows_with_player():
    with Env() as e:
        run = e.runs_root / RUN
        (run / "clips").mkdir(parents=True)
        (run / "alerts.json").write_text(json.dumps([
            {"time": "2026-11-30T12:00:05", "track_id": 3, "status": "got_up"}]))
        (run / "clips.json").write_text(json.dumps([
            {"file": "clip_120002.webm", "start": 0, "end": 4e9, "track_ids": [3],
             "start_iso": "2026-11-30T12:00:02"}]))
        html = e.client.get("/history").data.decode()
        assert "P3" in html and "Got up — OK" in html, html
        assert f'/clips/{RUN}/clip_120002.webm' in html and "<video" in html


def test_results_page_has_no_dataset_names():
    with Env() as e:
        html = e.client.get("/results").data.decode()
        for name in ["UR Fall", "Le2i", "CAUCA", "le2i", "ur_fall", "cauca"]:
            assert name not in html, name
        for text in ["Real falls (88)", "Normal activity (61)", "90%", "11%",
                     "Caught 79", "Missed 9", "No alarm 54", "False alarm 7", "<svg"]:
            assert text in html, text
        # numbers come from results.json, not the template
        e.results_path.write_text(json.dumps({"falls_total": 10, "falls_caught": 5,
                                              "normal_total": 20, "false_alarms": 1}))
        html = e.client.get("/results").data.decode()
        assert "Real falls (10)" in html and "50%" in html and "5%" in html, html


def test_no_secret_in_settings_page():
    old = os.environ.get("TEXTBEE_API_KEY")
    os.environ["TEXTBEE_API_KEY"] = "tb-secret-value-12345"
    try:
        with Env() as e:
            for page in ["/settings", "/", "/history", "/results"]:
                html = e.client.get(page).data.decode()
                assert "tb-secret-value-12345" not in html, page
            assert "tb-secret-value-12345" not in e.client.get("/api/status").data.decode()
    finally:
        if old is None:
            os.environ.pop("TEXTBEE_API_KEY", None)
        else:
            os.environ["TEXTBEE_API_KEY"] = old


def test_history_labels_failed_and_not_sent():
    with Env() as e:
        run = e.runs_root / RUN
        run.mkdir()
        (run / "alerts.json").write_text(json.dumps([
            {"time": "2026-11-30T12:00:05", "track_id": 1, "status": "sent", "dry_run": False,
             "results": [{"status": "error"}]},
            {"time": "2026-11-30T12:00:06", "track_id": 2, "status": "sent", "dry_run": True,
             "results": [{"status": "dry_run"}]},
            {"time": "2026-11-30T12:00:07", "track_id": 3, "status": "sent", "dry_run": False,
             "results": []}]))
        html = e.client.get("/history").data.decode()
        for label in ["SMS failed", "Not sent (SMS not set up)", "Sending…"]:
            assert label in html, label
        assert "SMS sent" not in html, html


def test_live_js_status_texts():
    """The fall card never claims an SMS went out unless it did; the test SMS is only queued."""
    with Env() as e:
        r = e.client.get("/static/live.js")
        js = r.data.decode()
        r.close()
    for text in ['"sent"', "Caregiver notified", '"sending"', "Sending…", '"failed"', "SMS failed",
                 '"not_sent"', "Not sent (SMS not set up)", "Test SMS queued."]:
        assert text in js, text
    assert "Test SMS sent." not in js


def test_run_name_must_match_whole_string():
    """A trailing newline must not pass the run-name check ("$" alone allows one)."""
    from app.dashboard import app as app_mod
    served = []
    orig = app_mod.send_from_directory
    app_mod.send_from_directory = lambda folder, file: served.append(folder) or "served"
    try:
        with Env() as e:
            for run in [RUN + "%0A", "x" + RUN]:
                r = e.client.get(f"/clips/{run}/clip_120000.webm")
                assert r.status_code == 404, (run, r.status_code)
            assert e.client.get(f"/clips/{RUN}_2/clip_120000.webm").status_code == 200
    finally:
        app_mod.send_from_directory = orig
    assert len(served) == 1, served


def main():
    os.environ.setdefault("ALERT_TO", "+923001234567")
    tests = [test_pages_open_without_login, test_api_start_stop_ok_calls_runner,
             test_status_json_shape, test_video_feed_registers_watcher,
             test_video_feed_camera_off_when_stopped, test_start_saves_camera_type_from_dropdown,
             test_settings_invalid_phone_shows_error_and_not_saved,
             test_clip_path_traversal_rejected, test_history_lists_rows_with_player,
             test_results_page_has_no_dataset_names, test_no_secret_in_settings_page,
             test_history_labels_failed_and_not_sent, test_live_js_status_texts,
             test_run_name_must_match_whole_string]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")


if __name__ == "__main__":
    main()
