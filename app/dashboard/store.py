"""Dashboard files: settings.json, the run history (alerts + clips) and results.json.

Settings take effect at the next Start. alert_to in settings.json replaces .env's
ALERT_TO; the textbee API key stays only in .env.
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path

from core.camera import CAMERA_TYPES, pi_camera_available
from core.config import CAMERA_INDEX, CAMERA_NAME
from core.alerts import display_status

SENSITIVITIES = ("low", "medium", "high")
# "ml": hard-negative TCN (models/fall_tcn_hn.onnx, tuned preset); "rule": the original rule-based detector.
DETECTORS = ("ml", "rule")
LONG_LIE_CHOICES = (0, 15, 30, 60, 120)  # seconds on the floor before an alarm; 0 = off
PHONE_RE = re.compile(r"^\+[0-9]{8,15}$")  # ASCII digits only (\d accepts Urdu digits)
PK_PHONE_RE = re.compile(r"^\+92[0-9]{10}$")  # textbee queues a short number without error
# An alert may be logged just before its clip starts (same frame, different clocks).
LINK_EARLY_S = 1.0

# alert_to is filled from ALERT_TO when settings are loaded (load_env() may run after import).
DEFAULTS = {"sensitivity": "medium", "detector": "ml", "room_name": CAMERA_NAME, "alert_to": [],
            # extra ML checks, off until validated on real footage (see core/person_validity.py)
            "person_check": False, "person_detector": False, "long_lie_s": 0,
            "camera_index": CAMERA_INDEX,
            # chosen on the Live page next to Start; first run: Pi camera if picamera2 is installed
            "camera_type": "pi" if pi_camera_available() else "usb"}


def _split_phones(text):
    return [p.strip() for p in text.split(",") if p.strip()]


def _read_json(path):
    """Parsed JSON, or None if the file is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_settings(path) -> dict:
    settings = dict(DEFAULTS, alert_to=_split_phones(os.environ.get("ALERT_TO", "")))
    saved = _read_json(path)
    if isinstance(saved, dict):
        settings.update({k: v for k, v in saved.items() if k in DEFAULTS})
    if settings["camera_type"] not in CAMERA_TYPES:
        settings["camera_type"] = DEFAULTS["camera_type"]
    if settings["detector"] not in DETECTORS:
        settings["detector"] = DEFAULTS["detector"]
    for key in ("person_check", "person_detector"):
        settings[key] = settings[key] is True
    if settings["long_lie_s"] not in LONG_LIE_CHOICES:
        settings["long_lie_s"] = DEFAULTS["long_lie_s"]
    return settings


def validate_settings(form: dict) -> tuple[dict, list[str]]:
    """Form strings -> (clean settings, errors). Phones: comma-separated, each +<digits>."""
    errors = []
    sensitivity = str(form.get("sensitivity", "")).strip()
    if sensitivity not in SENSITIVITIES:
        errors.append("Sensitivity must be low, medium or high.")
    detector = str(form.get("detector", DEFAULTS["detector"])).strip()
    if detector not in DETECTORS:
        errors.append("Detector must be ml or rule.")
    room = str(form.get("room_name", "")).strip()
    if not 1 <= len(room) <= 40:
        errors.append("Room name must be 1 to 40 characters.")
    phones = _split_phones(str(form.get("alert_to", "")))
    if not phones:
        errors.append("Enter at least one caregiver phone number.")
    for phone in phones:
        if not PHONE_RE.match(phone):
            errors.append(f"Phone {phone!r} must look like +923001234567 (+ then 8-15 digits).")
        elif phone.startswith("+92") and not PK_PHONE_RE.match(phone):
            errors.append(f"Phone {phone!r}: a Pakistani number needs 10 digits after +92, "
                          f"like +923001234567.")
    camera = str(form.get("camera_index", "")).strip()
    camera_ok = re.fullmatch(r"[0-9]", camera) is not None  # one ASCII digit: 0-9
    if not camera_ok:
        errors.append("Camera index must be a whole number from 0 to 9.")
    long_lie = str(form.get("long_lie_s", "0")).strip()
    if long_lie not in {str(c) for c in LONG_LIE_CHOICES}:
        errors.append("Long-lie alert must be one of: " + ", ".join(str(c) for c in LONG_LIE_CHOICES) + " seconds.")
    settings = {"sensitivity": sensitivity, "detector": detector,
                "person_check": form.get("person_check") == "on",
                "person_detector": form.get("person_detector") == "on",
                "long_lie_s": int(long_lie) if long_lie.isdigit() else 0,
                "room_name": room, "alert_to": phones,
                "camera_index": int(camera) if camera_ok else camera}
    return settings, errors


def save_settings(path, settings):
    Path(path).write_text(json.dumps(settings, indent=2), encoding="utf-8")


def _valid_clip(c):
    return (isinstance(c, dict) and "file" in c and isinstance(c.get("start"), (int, float))
            and isinstance(c.get("end"), (int, float)))


def load_history(runs_root: Path) -> list[dict]:
    """One row per alert and one per clip that has no alert in its span, newest first."""
    rows = []  # (sort time, row)
    for run in sorted(Path(runs_root).glob("run_*")):
        if not run.is_dir():
            continue
        alerts = _read_json(run / "alerts.json")
        clips = _read_json(run / "clips.json")
        alerts = alerts if isinstance(alerts, list) else []
        clips = [c for c in clips if _valid_clip(c)] if isinstance(clips, list) else []
        linked = set()
        for record in alerts:
            try:
                t = datetime.fromisoformat(record["time"]).timestamp()
            except (KeyError, TypeError, ValueError):
                continue
            clip = next((c for c in clips if c["start"] - LINK_EARLY_S <= t <= c["end"]), None)
            if clip is not None:
                linked.add(id(clip))
            rows.append((t, {"kind": "alert", "time_iso": record["time"],
                             "track_ids": [record.get("label", record.get("track_id"))],  # shown number; old runs: track_id
                             "status": display_status(record), "run": run.name,
                             "clip_file": clip["file"] if clip else None}))
        for clip in clips:
            if id(clip) in linked:
                continue
            rows.append((clip["start"], {"kind": "clip", "time_iso": clip.get("start_iso"),
                                         "track_ids": clip.get("track_ids", []),
                                         "status": "no_sms", "run": run.name,
                                         "clip_file": clip["file"]}))
    rows.sort(key=lambda r: r[0], reverse=True)
    return [row for _, row in rows]


def load_results(path) -> dict:
    return _read_json(path)
