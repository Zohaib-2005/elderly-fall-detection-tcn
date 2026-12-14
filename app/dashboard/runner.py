"""Background detection thread for the dashboard.

One DetectionSession at a time runs on its own thread via run_session(). After each
frame the latest StepResult (and a JPEG, only while a browser watches the stream) is
stored under self._lock; web request handlers read that or call start/stop/cancel.
Settings are read from settings.json at each start().
"""

import os
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from core.alerts import AlertManager
from core.session import DetectionSession, run_session
from app.dashboard.store import load_settings

CAMERA_OK_S = 2.0       # camera_ok: a frame arrived within this many seconds
STOP_JOIN_S = 20.0      # stop() waits this long (close() may wait 15 s for SMS sends)
INTERNET_EVERY_S = 30.0
JPEG_QUALITY = 80
JPEG_EVERY_S = 0.1      # the stream sends at most 10 fps, so encode at most that often


def textbee_reachable() -> bool:
    try:
        socket.create_connection(("api.textbee.dev", 443), 2).close()
        return True
    except OSError:
        return False


class DetectorRunner:
    def __init__(self, runs_root: Path, settings_path: Path, session_factory=DetectionSession,
                 camera_timeout_s=5.0, internet_check=textbee_reachable):
        self.runs_root = Path(runs_root)
        self.settings_path = Path(settings_path)
        self.session_factory = session_factory
        self.camera_timeout_s = camera_timeout_s
        self.internet_check = internet_check
        self.stop_join_s = STOP_JOIN_S
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._session = None
        self._result = None          # latest StepResult
        self._jpeg = None
        self._jpeg_at = None         # time.monotonic() of the latest encode
        self._last_frame_at = None   # time.monotonic() of the latest frame
        self._run_started = None
        self._ended_reason = None
        self._watchers = 0
        self._internet_ok = False
        self._internet_checked_at = None
        self._internet_busy = False

    # ---- control ----------------------------------------------------------
    def start(self) -> bool:
        """Start a new run with the current settings. False if one is already running."""
        with self._lock:
            if self._running():
                return False
            settings = load_settings(self.settings_path)
            run_dir = self._new_run_dir()
            session = self.session_factory(
                run_dir, camera_index=settings["camera_index"], camera_type=settings["camera_type"],
                sensitivity=settings["sensitivity"], location=settings["room_name"],
                recipients=settings["alert_to"], detector_type=settings["detector"],
                person_check=settings["person_check"], person_detector=settings["person_detector"],
                long_lie_s=settings["long_lie_s"])
            self._stop.clear()
            self._session = session
            self._result = self._jpeg = self._last_frame_at = None
            self._run_started = datetime.now().isoformat(timespec="seconds")
            self._ended_reason = None
            self._thread = threading.Thread(target=self._run, args=(session,), daemon=True)
            self._thread.start()
            return True

    def stop(self):
        """Stop and wait (up to stop_join_s) for the run to end; close() sends any SMS
        still pending. If the thread is still alive after that, ended_reason is
        "stop_timeout" until it finishes."""
        self._stop.set()
        thread = self._thread
        if thread is None:
            return
        thread.join(self.stop_join_s)
        if thread.is_alive():
            print(f"[DASHBOARD] detection thread still running {self.stop_join_s:.0f} s after Stop")
            with self._lock:
                self._ended_reason = "stop_timeout"

    def cancel(self) -> int:
        """'I'm OK': cancel every pending SMS of the current run. Returns how many."""
        with self._lock:
            alerts = self._session.alerts if self._session is not None else None
            return alerts.cancel() if alerts is not None else 0

    def test_alert(self) -> bool:
        """Send a test SMS to the saved phones (own AlertManager, no log file, so not in
        History). Needs load_env() done by the app. Returns False in dry-run."""
        settings = load_settings(self.settings_path)
        manager = AlertManager(log_path=None, recipients=settings["alert_to"], alarm_seconds=3,
                               location=settings["room_name"])
        manager.trigger(test=True)
        return not manager.dry_run

    # ---- stream -----------------------------------------------------------
    def add_watcher(self):
        with self._lock:
            self._watchers += 1

    def remove_watcher(self):
        with self._lock:
            self._watchers = max(0, self._watchers - 1)

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg if self._running() else None

    # ---- status -----------------------------------------------------------
    def status(self) -> dict:
        self._maybe_check_internet()
        settings = load_settings(self.settings_path)
        sms_configured = bool(os.environ.get("TEXTBEE_API_KEY")) and bool(settings["alert_to"])
        with self._lock:
            running = self._running()
            r = self._result if running else None
            camera_ok = (running and self._last_frame_at is not None
                         and time.monotonic() - self._last_frame_at <= CAMERA_OK_S)
            return {
                "running": running,
                "state": (r.state.value if r else "STARTING") if running else "STOPPED",
                "people": r.people if r else 0,
                "down_ids": list(r.down_ids) if r else [],
                "alert": r.alert if r else None,
                "fps": round(r.fps, 1) if r else 0,
                "camera_ok": camera_ok,
                "sms_configured": sms_configured,
                "internet_ok": self._internet_ok,
                "run_started": self._run_started if running else None,
                "ended_reason": self._ended_reason,
            }

    # ---- internals ----------------------------------------------------------
    def _running(self):
        return self._thread is not None and self._thread.is_alive()

    def _new_run_dir(self):
        """run_<YYYYmmdd_HHMMSS>; _2, _3 ... if started twice in one second."""
        self.runs_root.mkdir(parents=True, exist_ok=True)
        base = f"run_{datetime.now():%Y%m%d_%H%M%S}"
        path, n = self.runs_root / base, 1
        while True:
            try:
                path.mkdir()
                return path
            except FileExistsError:
                n += 1
                path = self.runs_root / f"{base}_{n}"

    def _run(self, session):
        reason = None
        try:
            reason = run_session(session, self._on_frame, camera_timeout_s=self.camera_timeout_s,
                                 should_stop=self._stop.is_set)
        except Exception as exc:  # run_session already closed the session
            print(f"[DASHBOARD] detection stopped by an error: {exc}")
            reason = f"error: {exc}"
        finally:
            with self._lock:
                self._ended_reason = reason
                self._session = self._result = self._jpeg = None

    def _on_frame(self, result) -> bool:
        now = time.monotonic()
        with self._lock:
            watching = self._watchers > 0
            jpeg = self._jpeg if watching else None
        due = self._jpeg_at is None or now - self._jpeg_at >= JPEG_EVERY_S
        if watching and due:  # encode outside the lock; skipped when nobody watches
            ok, buf = cv2.imencode(".jpg", result.annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            jpeg = buf.tobytes() if ok else None
            self._jpeg_at = now
        with self._lock:
            self._result = result
            self._jpeg = jpeg
            self._last_frame_at = now
        return not self._stop.is_set()

    def _maybe_check_internet(self):
        with self._lock:
            due = (self._internet_checked_at is None
                   or time.monotonic() - self._internet_checked_at >= INTERNET_EVERY_S)
            if not due or self._internet_busy:
                return
            self._internet_busy = True
        threading.Thread(target=self._check_internet, daemon=True).start()

    def _check_internet(self):
        try:
            ok = bool(self.internet_check())
        except Exception:
            ok = False
        with self._lock:
            self._internet_ok = ok
            self._internet_checked_at = time.monotonic()
            self._internet_busy = False
