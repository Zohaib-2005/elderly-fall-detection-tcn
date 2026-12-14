"""Web dashboard: Live (feed + status + Start/Stop + I'm OK), History, Results, Settings.
Open from a phone or laptop on the same WiFi.

Run: python app/dashboard/app.py

No login (user decision 2026-12-01): anyone who can reach this address on the network can
see the camera and use every button, so only run it on a private home WiFi or hotspot.
"""

import re
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import (Flask, Response, abort, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.camera import CAMERA_TYPES
from app.dashboard.store import (DETECTORS, LONG_LIE_CHOICES, SENSITIVITIES, load_history, load_results, load_settings,
                                    save_settings, validate_settings)

STREAM_FPS = 10        # /video_feed sends at most this many frames per second
OFF_FRAME_EVERY_S = 1.0
# run_<date>_<time>, plus _2, _3 ... when two runs start in the same second (runner)
RUN_RE = re.compile(r"run_[0-9]{8}_[0-9]{6}(_[0-9]+)?")  # used with fullmatch
PORT = 5000

# keys: core.alerts.display_status() values, plus "no_sms" for a clip without an alert
STATUS_LABELS = {"pending": "SMS pending", "sending": "Sending…", "sent": "SMS sent",
                 "failed": "SMS failed", "not_sent": "Not sent (SMS not set up)",
                 "cancelled": "Cancelled — I'm OK", "got_up": "Got up — OK",
                 "no_sms": "No SMS (cooldown)"}


def camera_off_jpeg() -> bytes:
    frame = np.full((480, 640, 3), 60, np.uint8)
    cv2.putText(frame, "Camera off", (210, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (200, 200, 200), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", frame)[1].tobytes()


def mjpeg_part(jpeg: bytes) -> bytes:
    return (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
            + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")


def percent(part, total) -> int:
    return round(100 * part / total) if total else 0


def create_app(runner, runs_root: Path, settings_path: Path,
               results_path: Path) -> Flask:
    runs_root, settings_path, results_path = Path(runs_root), Path(settings_path), Path(results_path)
    app = Flask(__name__)
    off_jpeg = camera_off_jpeg()

    @app.context_processor
    def page_globals():
        return {"room_name": load_settings(settings_path)["room_name"]}

    @app.template_filter("clock")
    def clock(iso):
        try:
            return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            return "—"

    # ---- pages --------------------------------------------------------------
    @app.get("/")
    def live():
        return render_template("live.html", page="live",
                               camera_type=load_settings(settings_path)["camera_type"])

    @app.get("/history")
    def history():
        return render_template("history.html", page="history", rows=load_history(runs_root),
                               labels=STATUS_LABELS)

    @app.get("/results")
    def results():
        r = load_results(results_path)
        if not isinstance(r, dict):
            return render_template("results.html", page="results", charts=None)
        falls, caught = r["falls_total"], r["falls_caught"]
        normal, false_alarms = r["normal_total"], r["false_alarms"]
        charts = [
            {"title": f"Real falls ({falls})", "pct": percent(caught, falls),
             "fraction": caught / falls if falls else 0, "centre": "caught", "kind": "good",
             "legend": [("good", f"Caught {caught}"), ("rest", f"Missed {falls - caught}")]},
            {"title": f"Normal activity ({normal})", "pct": percent(false_alarms, normal),
             "fraction": false_alarms / normal if normal else 0, "centre": "false alarm",
             "kind": "bad",
             "legend": [("rest", f"No alarm {normal - false_alarms}"),
                        ("bad", f"False alarm {false_alarms}")]},
        ]
        return render_template("results.html", page="results", charts=charts)

    @app.route("/settings", methods=["GET", "POST"])
    def settings():
        saved = request.args.get("saved") == "1"
        errors = []
        if request.method == "POST":
            values, errors = validate_settings(request.form)
            if not errors:
                save_settings(settings_path, dict(load_settings(settings_path), **values))
                return redirect(url_for("settings", saved=1))
            form = {k: request.form.get(k, "") for k in
                    ("sensitivity", "detector", "long_lie_s", "room_name", "alert_to", "camera_index")}
            form.update(person_check=request.form.get("person_check") == "on",
                        person_detector=request.form.get("person_detector") == "on")
            saved = False
        else:
            s = load_settings(settings_path)
            form = dict(s, alert_to=", ".join(s["alert_to"]))
        page = render_template("settings.html", page="settings", form=form, errors=errors,
                               saved=saved, sensitivities=SENSITIVITIES, detectors=DETECTORS,
                               long_lie_choices=LONG_LIE_CHOICES,
                               running=runner.status()["running"])
        return page, 400 if errors else 200

    # ---- stream and clips -----------------------------------------------------
    @app.get("/video_feed")
    def video_feed():
        def frames():
            runner.add_watcher()
            try:
                last_jpeg, off_sent_at = None, 0.0
                while True:
                    jpeg = runner.latest_jpeg()
                    if jpeg is None:
                        if time.monotonic() - off_sent_at >= OFF_FRAME_EVERY_S:
                            off_sent_at = time.monotonic()
                            yield mjpeg_part(off_jpeg)
                    elif jpeg is not last_jpeg:
                        last_jpeg = jpeg
                        yield mjpeg_part(jpeg)
                    time.sleep(1 / STREAM_FPS)
            finally:
                runner.remove_watcher()

        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/clips/<run>/<path:file>")
    def clip(run, file):
        if not RUN_RE.fullmatch(run):  # match() + "$" would allow a trailing newline
            abort(404)
        return send_from_directory(runs_root / run / "clips", file)

    # ---- API (polled by live.js) ------------------------------------------------
    @app.get("/api/status")
    def api_status():
        return jsonify(runner.status())

    @app.post("/api/start")
    def api_start():
        """Optional JSON {"camera_type": "pi"|"usb"} from the Live page dropdown; it is
        saved to settings.json (so the CLI uses it too) before the run starts."""
        camera_type = (request.get_json(silent=True) or {}).get("camera_type")
        if camera_type is not None:
            if camera_type not in CAMERA_TYPES:
                return jsonify(ok=False, error="camera_type must be pi or usb"), 400
            save_settings(settings_path, dict(load_settings(settings_path), camera_type=camera_type))
        return jsonify(ok=runner.start())

    @app.post("/api/stop")
    def api_stop():
        runner.stop()  # sends any pending SMS before the run closes
        return jsonify(ok=True)

    @app.post("/api/ok")
    def api_ok():
        return jsonify(cancelled=runner.cancel())

    @app.post("/api/test_alert")
    def api_test_alert():
        return jsonify(sent=runner.test_alert())

    return app


def lan_ip() -> str:
    """This machine's address on the WiFi (UDP connect sends nothing)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main():
    from core.config import OUTPUT_ROOT
    from core.alerts import load_env
    from app.dashboard.runner import DetectorRunner  # loads MediaPipe; not needed by tests

    load_env()  # TEXTBEE_API_KEY / ALERT_TO for the SMS
    dashboard_dir = Path(__file__).resolve().parent
    settings_path = dashboard_dir / "settings.json"
    runner = DetectorRunner(OUTPUT_ROOT, settings_path)
    app = create_app(runner, OUTPUT_ROOT, settings_path, dashboard_dir / "results.json")
    print(f"Dashboard: http://{lan_ip()}:{PORT}  (Ctrl+C to quit)")
    try:
        app.run(host="0.0.0.0", port=PORT, threaded=True)
    finally:
        runner.stop()  # a pending SMS is sent, logs and the open clip are written


if __name__ == "__main__":
    main()
