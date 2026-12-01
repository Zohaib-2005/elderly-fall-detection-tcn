"""Alert system: local alarm + SMS through an Android phone (textbee).

Usage (from the live loop, once per frame):
    alerts = AlertManager(location=CAMERA_NAME)
    alerts.update(fall_state, confidence, reason, track_id=pid, people_down=[1, 3])
    (once per person per frame; edge trigger and cooldown are per track_id)
    (pass standing=True while that person is on their feet: 2 s of it cancels their
    pending SMS as "got_up")
    alerts.tick()      once per frame: sends SMS whose "I'm OK" window has run out
    alerts.cancel()    "I'm OK" key: drops every pending SMS and stops the alarm
    alerts.toggle_pause()  "P" key: no new alerts for pause_s (15 min, e.g. prayer,
                       whose prostration looks like a fall); P again resumes. Anyone
                       still down when the pause ends is alerted at once.

Design:
- Edge triggered: an alert starts when a person enters FALLING or FALLEN,
  whichever comes first (ALERT_STATES), not on every frame; FALLING -> FALLEN is
  one alert, and a per-person cooldown suppresses repeats. FALLEN-only alerts
  missed more falls (2026-11-29 replay: own clips 20/27 vs 21/27, datasets
  116/165 vs 141/165); the extra false alarms are what the "I'm OK" window is for.
- The local alarm sounds at once; the SMS waits `cancel_s` seconds so the person
  (or someone nearby) can press the "I'm OK" key. Cancelling is manual because
  the detector can flip back to NORMAL in the middle of a real fall.
- Nothing blocks the video loop: the alarm and the HTTP calls run in daemon threads.
- SMS goes out from the SIM of an Android phone running the open-source textbee
  app (github.com/vernu/textbee). The laptop/Pi calls textbee's cloud API, which
  pushes the message to the phone, so both need internet. Recipients see that
  SIM's number as the sender.
- Settings come from environment variables, normally loaded from the
  git-ignored `.env` file at the project root by `load_env()`:
    TEXTBEE_API_KEY        from the textbee dashboard
    ALERT_TO               comma-separated recipients, e.g. +923001234567,+923007654321
  If either is missing the manager runs in dry-run mode (prints what it would send).
- Uses only the standard library (urllib), so it installs nothing on the Pi.
"""

import functools
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from phase5_fall_detection_system.fall_classifier import FallState

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
ALERT_STATES = (FallState.FALLING, FallState.FALLEN)


def display_status(record):
    """What the dashboard shows for an alert record. "sent" in the record only means the
    send thread started, so: pending / cancelled / got_up as stored; otherwise "failed"
    if any send result is an error, "not_sent" in dry-run, "sending" while no result
    has come back, "sent" once textbee accepted it."""
    status = record.get("status", "sent")
    if status in ("pending", "cancelled", "got_up"):
        return status
    results = record.get("results") or []
    if any(r.get("status") == "error" for r in results):
        return "failed"
    if record.get("dry_run"):
        return "not_sent"
    return "sent" if results else "sending"

def load_env(path=ENV_PATH):
    """Copy KEY=value lines from a .env file into os.environ (existing vars win)."""
    if not Path(path).is_file():
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _locked(method):
    """Run the method under self._lock: the detection thread (update/tick) and the
    dashboard's web thread (cancel) and the send threads (_write_log) share the records."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class AlertManager:
    def __init__(self, cooldown_s=60.0, cancel_s=10.0,
                 alarm_seconds=10.0, log_path=None, location="Room 1", pause_s=15 * 60,
                 recipients=None, got_up_s=2.0):
        self.cooldown_s = cooldown_s
        self.cancel_s = cancel_s
        self.pause_s = pause_s
        self._paused_until = None  # P key (prayer): no new alerts until this time
        self.alarm_seconds = alarm_seconds
        self._alarm_stop = threading.Event()
        self._lock = threading.RLock()
        self.log_path = log_path
        self.location = location

        self.textbee_key = os.environ.get("TEXTBEE_API_KEY", "")
        if recipients is not None:
            self.recipients = list(recipients)
        else:
            self.recipients = [r.strip() for r in os.environ.get("ALERT_TO", "").split(",") if r.strip()]
        self.dry_run = not (self.textbee_key and self.recipients)

        self._prev_state = {}   # track_id -> last FallState
        self._last_alert = {}   # track_id -> time of last alert
        self.alerts_sent = []  # history of dicts, also written to log_path
        self._send_threads = []  # every send thread, so send_pending_now(wait_s) can join them
        self.got_up_s = got_up_s
        self._standing_since = {}  # track_id -> start of the current standing streak
        self._last_seen = {}       # track_id -> time of the last update() call

        mode = ("DRY-RUN (set TEXTBEE_API_KEY and ALERT_TO in .env to send)"
                if self.dry_run else f"LIVE via textbee to {len(self.recipients)} number(s)")
        print(f"[ALERT] AlertManager ready, messaging mode: {mode}")

    # ---- public API -------------------------------------------------------
    @_locked
    def update(self, state, confidence=0.0, reason="", track_id=1, people_down=None, now=None,
               standing=False, label=None):
        """Call every frame for each person. Starts an alert when that person enters
        FALLING or FALLEN (whichever comes first).

        The alarm sounds now; the SMS is sent by tick() after cancel_s unless
        cancel() is called first. Edge detection and the cooldown are per
        track_id, so a second person falling still alerts.

        standing=True (caller sees the person on their feet) for got_up_s without
        a break cancels that person's pending SMS as "got_up", even while paused.

        label: the number people see for this person (SMS text, History); defaults
        to track_id. people_down should be shown numbers too. All matching stays
        on track_id.
        """
        now = time.time() if now is None else now
        self._check_got_up(track_id, standing, now)
        if self.pause_left(now) > 0:
            return False  # paused: no new alerts, edge state left for the resume
        prev = self._prev_state.get(track_id, FallState.NORMAL)
        self._prev_state[track_id] = state
        if not (state in ALERT_STATES and prev not in ALERT_STATES):
            return False
        if now - self._last_alert.get(track_id, float("-inf")) < self.cooldown_s:
            print(f"[ALERT] P{track_id} suppressed (cooldown)")
            return False
        self._last_alert[track_id] = now
        record = self._make_record(confidence, reason, track_id, people_down, label)
        record["status"] = "pending"
        record["send_at"] = now + self.cancel_s
        record["alert_at"] = now
        self._write_log()  # History shows it pending; a crash in the window leaves a record
        self._start_alarm()
        print(f"[ALERT] P{track_id} is down: alarm on, SMS in {self.cancel_s:.0f} s "
              f"unless 'I'm OK' is pressed")
        return True

    @_locked
    def tick(self, now=None):
        """Call once per frame: sends every pending SMS whose cancel window has passed."""
        now = time.time() if now is None else now
        for record in self.alerts_sent:
            if record["status"] == "pending" and now >= record["send_at"]:
                record["status"] = "sent"
                self._start_send(record)

    def send_pending_now(self, now=None, wait_s=None):
        """Send every pending SMS now, without waiting for its cancel window. Returns the count.

        wait_s: wait up to this many seconds in total for every send still running to
        finish, also those tick() and trigger() started (use it before the program exits:
        the send threads are daemons and would be killed)."""
        sent = 0
        with self._lock:  # not held while joining below: the send threads need it to log
            for record in self.alerts_sent:
                if record["status"] == "pending":
                    record["status"] = "sent"
                    self._start_send(record)
                    sent += 1
            threads = list(self._send_threads)
        if wait_s is not None:
            deadline = time.monotonic() + wait_s
            for t in threads:
                t.join(max(0.0, deadline - time.monotonic()))
        return sent

    def _check_got_up(self, track_id, standing, now):
        """Track this person's standing streak; a streak of got_up_s that started at or
        after the alert turns their pending record(s) into "got_up"."""
        last = self._last_seen.get(track_id)
        self._last_seen[track_id] = now
        if not standing:
            self._standing_since.pop(track_id, None)
            return
        if track_id not in self._standing_since or last is None or now - last > 0.5:
            self._standing_since[track_id] = now  # new streak (first call or gap broke it)
        since = self._standing_since[track_id]
        if now - since < self.got_up_s:
            return
        got_up = 0
        for record in self.alerts_sent:
            if (record["status"] == "pending" and record["track_id"] == track_id
                    and since >= record["alert_at"]):
                record["status"] = "got_up"
                got_up += 1
        if not got_up:
            return
        self._last_alert.pop(track_id, None)  # a re-fall after getting up alerts again
        print(f"[ALERT] P{track_id} got up: pending SMS cancelled")
        self._write_log()
        if not any(r["status"] == "pending" for r in self.alerts_sent):
            self._alarm_stop.set()

    @_locked
    def toggle_pause(self, now=None):
        """P key: no new alerts for pause_s (e.g. prayer, whose prostration looks like a
        fall), or resume early. Returns True if alerts are now paused. Does not cancel an
        SMS that is already counting down (that is cancel(), the "I'm OK" key)."""
        now = time.time() if now is None else now
        if self.pause_left(now) > 0:
            self._end_pause()
            return False
        self._paused_until = now + self.pause_s
        print(f"[ALERT] Alerts paused for {self.pause_s / 60:.0f} min (press P to resume)")
        return True

    @_locked
    def pause_left(self, now=None):
        """Seconds of pause left, 0.0 when not paused; ends the pause once it has run out."""
        if self._paused_until is None:
            return 0.0
        now = time.time() if now is None else now
        if now >= self._paused_until:
            self._end_pause()
            return 0.0
        return self._paused_until - now

    def _end_pause(self):
        self._paused_until = None
        self._prev_state.clear()  # whoever is still down when the pause ends is alerted
        print("[ALERT] Alerts back on")

    @_locked
    def cancel(self):
        """'I'm OK': drop every pending SMS and stop the alarm. Returns how many were dropped."""
        self._alarm_stop.set()
        dropped = 0
        for record in self.alerts_sent:
            if record["status"] == "pending":
                record["status"] = "cancelled"
                dropped += 1
        if dropped:
            print(f"[ALERT] 'I'm OK' pressed: {dropped} pending SMS cancelled")
            self._write_log()
        return dropped

    @_locked
    def trigger(self, confidence=0.0, reason="", track_id=1, people_down=None, test=False,
                label=None):
        """Fire the alarm and send the SMS now, no cancel window (manual test).
        test=True marks the message as a test."""
        record = self._make_record(confidence, reason, track_id, people_down, label)
        if test:
            record["message"] = "TEST — not a real fall. " + record["message"]
        record["status"] = "sent"
        self._start_alarm()
        self._start_send(record)

    def _start_send(self, record):
        """Send in a daemon thread (caller holds the lock); finished threads are dropped."""
        self._send_threads = [t for t in self._send_threads if t.is_alive()]
        t = threading.Thread(target=self._send_all, args=(record["message"], record), daemon=True)
        t.start()
        self._send_threads.append(t)

    def _make_record(self, confidence, reason, track_id, people_down, label=None):
        when = datetime.now()
        label = track_id if label is None else label
        down = list(people_down) if people_down else [label]
        ids = ", ".join(f"P{i}" for i in down)
        text = (f"FALL ALERT at {self.location}: P{label} may have fallen "
                f"({when:%Y-%m-%d %H:%M:%S}), confidence {confidence:.0%}. "
                f"People down: {len(down)} ({ids}).   Please check immediately.")
        record = {"time": when.isoformat(), "track_id": track_id, "label": label,
                  "people_down": down,
                  "confidence": round(float(confidence), 3),
                  "reason": reason, "message": text, "dry_run": self.dry_run, "results": []}
        self.alerts_sent.append(record)
        return record

    # ---- alarm ------------------------------------------------------------
    def _start_alarm(self):
        self._alarm_stop.clear()
        threading.Thread(target=self._play_alarm, daemon=True).start()

    def _play_alarm(self):
        end = time.time() + self.alarm_seconds
        try:
            if sys.platform == "win32":
                import winsound
                while time.time() < end and not self._alarm_stop.is_set():
                    winsound.Beep(1800, 400)
                    winsound.Beep(1200, 400)
            else:
                # Pi/Linux: try aplay with a generated tone via speaker-test, else terminal bell
                while time.time() < end and not self._alarm_stop.is_set():
                    try:
                        subprocess.run(["speaker-test", "-t", "sine", "-f", "1500", "-l", "1"],
                                       timeout=1.0, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    except (FileNotFoundError, subprocess.TimeoutExpired):
                        sys.stdout.write("\a")
                        sys.stdout.flush()
                        time.sleep(0.5)
        except Exception as exc:  # alarm must never crash detection
            print(f"[ALERT] alarm error: {exc}")

    # ---- messaging --------------------------------------------------------
    def _send_all(self, text, record):
        if self.dry_run:
            print(f"[ALERT] DRY-RUN message: {text}")
            result = {"to": None, "status": "dry_run"}
        else:
            result = self._send_textbee(text)  # not under the lock: up to 10 s
        with self._lock:
            record["results"].append(result)
            self._write_log()

    def _send_textbee(self, text):
        """One request to textbee's cloud; it pushes the SMS to the linked phone."""
        data = json.dumps({"recipients": self.recipients, "message": text}).encode()
        req = urllib.request.Request("https://api.textbee.dev/api/v1/gateway/send-sms",
                                     data=data, method="POST")
        req.add_header("x-api-key", self.textbee_key)
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                print(f"[ALERT] textbee accepted SMS for {self.recipients} "
                      f"(HTTP {resp.status}): {resp.read().decode(errors='replace')[:200]}")
                return {"to": self.recipients, "status": resp.status}
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode(errors="replace")[:200]
            print(f"[ALERT] textbee error {exc.code}: {msg}")
            return {"to": self.recipients, "status": "error", "code": exc.code}
        except Exception as exc:
            print(f"[ALERT] textbee send failed (is the internet on?): {exc}")
            return {"to": self.recipients, "status": "error", "error": str(exc)}

    @_locked
    def _write_log(self):
        if not self.log_path:
            return
        try:
            with open(self.log_path, "w") as f:
                json.dump(self.alerts_sent, f, indent=2)
        except Exception as exc:
            print(f"[ALERT] log write failed: {exc}")


if __name__ == "__main__":
    # Manual test: python -m phase5_fall_detection_system.alert_system  (run from project root)
    load_env()
    m = AlertManager(alarm_seconds=2)
    m.trigger(0.9, "manual test")
    time.sleep(3)
