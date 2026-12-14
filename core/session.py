"""One detection run: camera -> MediaPipe -> per-person fall states -> alerts + fall clips.

The per-frame loop that used to live in main.py, as a class with no window and
no key handling, so main.py (OpenCV window) and the dashboard (background
thread) drive the same code:

    session = DetectionSession(run_dir)
    reason = run_session(session, on_frame)   # on_frame(StepResult) -> keep going?

The run folder gets alerts.json, fall_events.json (rewritten after each new
event and at close), clips.json and clips/clip_*.webm. No full-run video.
close() sends any SMS still waiting in its "I'm OK" window: a fall happened
and nobody said OK.
"""

import json
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from core.camera import open_camera
from core.config import CAMERA_INDEX, CAMERA_NAME
from core.pose import (
    create_landmarker,
    ensure_model,
    get_connections,
    to_mp_image,
)
from core.alerts import AlertManager, display_status, load_env
from core.clip_recorder import ClipRecorder
from core.visualization import (
    SEVERITY,
    draw_fall_alert,
    draw_hud,
    draw_person_label,
    draw_pose_with_fall_state,
    draw_tag,
)
from core.fall_detector import FallState
from core.person_monitor import PersonMonitor


CLOSE_SEND_WAIT_S = 15.0


def _try(fn, what):
    try:
        fn()
    except Exception as exc:
        print(f"[SESSION] {what} failed: {exc}")


@dataclass
class StepResult:
    annotated: np.ndarray
    state: FallState        # most severe state across everyone
    people: int             # skeletons visible this frame
    down_ids: list[int]
    fps: float              # rolling processing FPS
    alert: dict | None      # {"down_ids", "sms_in_s", "last_status"}; None if nobody down and nothing pending
                            # last_status: alert_system.display_status() of the newest record


class DetectionSession:
    def __init__(self, run_dir: Path, camera_index=CAMERA_INDEX, sensitivity="medium",
                 location=CAMERA_NAME, recipients=None, camera=None, landmarker=None,
                 camera_type=None, detector_type="ml", person_check=False, person_detector=False,
                 long_lie_s=0.0):
        self.run_dir = Path(run_dir)
        self.camera_index = camera_index
        self.camera_type = camera_type  # "pi", "usb" or None (auto), see camera.open_camera
        self.sensitivity = sensitivity
        self.detector_type = detector_type
        # Extra safety checks for the ML detector (all off by default until validated on real footage):
        # person_check = skeleton check, person_detector = EfficientDet-Lite0 person confirmation,
        # long_lie_s = alarm if someone stays on the floor this long (0 = off).
        self.person_check = person_check
        self.person_detector = person_detector
        self.long_lie_s = long_lie_s
        self._person_gate = None
        self.location = location
        self.recipients = recipients
        self.camera = camera
        self.landmarker = landmarker
        self.alerts = None
        self.monitor = None
        self.recorder = None
        self.fall_events = []
        self.frame_idx = 0
        self._opened = False
        self._closed = False

    def open(self):
        if self._opened:
            return
        self._opened = True
        self.run_dir.mkdir(parents=True, exist_ok=True)
        ml_options = {}
        if self.person_check or self.person_detector:
            ml_options["person_gate"] = True
        if self.long_lie_s:
            ml_options["long_lie_s"] = float(self.long_lie_s)
        if self.person_detector:
            from core.person_validity import PersonDetectorGate
            self._person_gate = PersonDetectorGate()
        self.monitor = PersonMonitor(sensitivity=self.sensitivity, detector_type=self.detector_type,
                                     ml_options=ml_options, person_detector=self._person_gate)
        if self.camera is None:
            self.camera = open_camera(self.camera_index, camera_type=self.camera_type)
        if self.landmarker is None:
            self.landmarker = create_landmarker(ensure_model())
        load_env()  # TEXTBEE_API_KEY / ALERT_TO from the git-ignored .env
        self.alerts = AlertManager(log_path=self.run_dir / "alerts.json",
                                   location=self.location, recipients=self.recipients)
        self.recorder = ClipRecorder(self.run_dir / "clips")
        self.connections = get_connections()
        self._origin_ns = None
        self._previous_complete_ns = None
        self._previous_mp_ts = -1
        self._processing_intervals = deque(maxlen=30)

    def step(self) -> StepResult | None:
        """Process one camera frame; None if the camera read failed."""
        ok, frame = self.camera.read()
        capture_ns = time.perf_counter_ns()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        if self._origin_ns is None:
            self._origin_ns = capture_ns

        self.frame_idx += 1
        frame_idx = self.frame_idx
        capture_ms = (capture_ns - self._origin_ns) / 1e6

        mp_ts = max(int(capture_ms), self._previous_mp_ts + 1)
        self._previous_mp_ts = mp_ts

        mp_image = to_mp_image(frame)
        if self._person_gate is not None:
            self._person_gate.update(mp_image, width, height)

        result = self.landmarker.detect_for_video(mp_image, mp_ts)
        infer_end = time.perf_counter_ns()

        # FALL DETECTION, per tracked person
        people = self.monitor.update(result.pose_landmarks or [], capture_ms, width, height)
        anyone_down = bool(self.monitor.people_down())
        down_ids = self.monitor.down_labels()  # shown numbers (P1, P2, ...), not internal IDs

        new_event = False
        for p in people:
            self.alerts.update(p.state, p.confidence, p.reason,
                               track_id=p.track_id, people_down=down_ids, standing=p.standing,
                               label=p.label)

            # DEBUG: Print feature values every 30 frames
            if frame_idx % 30 == 0:
                f = p.features

                def fmt(key):
                    return f"{f[key]:.3f}" if f[key] is not None else "N/A"
                print(f"[DEBUG] Frame {frame_idx} P{p.track_id}: Velocity={fmt('vertical_velocity')}, "
                      f"Angle={fmt('body_angle')}, Aspect={fmt('body_aspect_ratio')}, "
                      f"Quality={f['landmark_quality']}, State={p.state.value}")

            # Log one event per fall per person (on entering FALLING)
            if p.entered_falling:
                self.fall_events.append({
                    "type": "fall_detected",
                    "track_id": p.track_id,
                    "label": p.label,
                    "frame": frame_idx,
                    "timestamp": datetime.now().isoformat(),
                    "confidence": round(p.confidence, 3),
                    "reason": p.reason,
                    "people_down": down_ids,
                })
                new_event = True
                print(f"[FALL] P{p.track_id} | Frame {frame_idx} | "
                      f"Confidence {p.confidence:.0%} | {p.reason}")
        if new_event:
            self._write_fall_events()  # each event on disk at once, so a crash does not lose it

        # Most severe person drives the banner and the HUD status line
        worst = max(people, key=lambda p: (SEVERITY[p.state], p.fallen_duration), default=None)
        fall_state = worst.state if worst else FallState.NORMAL
        fall_confidence = worst.confidence if worst else 0.0
        if fall_state == FallState.NORMAL and anyone_down:
            fall_state = FallState.FALLEN  # a fallen person is briefly hidden
        fallen_duration = max((p.fallen_duration for p in people), default=0.0)
        assessment = worst.assessment if worst else None

        if self._previous_complete_ns is not None:
            dt = (infer_end - self._previous_complete_ns) / 1e9
            if dt > 0:
                self._processing_intervals.append(dt)
        self._previous_complete_ns = infer_end

        intervals = self._processing_intervals
        rolling_fps = len(intervals) / sum(intervals) if intervals and sum(intervals) > 0 else 0.0

        # Draw visualization
        for p in people:
            draw_pose_with_fall_state(frame, p.landmarks, p.states, self.connections, p.state)
        draw_fall_alert(frame, fall_state, fall_confidence, fallen_duration, down_ids)

        annotated = draw_hud(
            frame, assessment, fall_state, fallen_duration, rolling_fps,
            people_count=len(people), down_ids=down_ids,  # visible now, not held tracks
        )
        for p in people:  # after the panel, so IDs are never hidden under the HUD
            draw_person_label(annotated, p.box, p.label, p.state)

        self.alerts.tick()  # sends SMS whose "I'm OK" window has run out
        now = time.time()
        pending = [r["send_at"] for r in self.alerts.alerts_sent if r["status"] == "pending"]
        sms_in_s = None
        if pending:
            left = max(0.0, min(pending) - now)
            sms_in_s = round(left)  # same number the overlay shows
            draw_tag(annotated, f"SMS in {left:.0f}s - press I'm OK", 8, height - 34, (80, 80, 255))
        paused_left = self.alerts.pause_left()
        if paused_left > 0:
            mins, secs = divmod(int(paused_left), 60)
            draw_tag(annotated, f"Alerts paused {mins:02d}:{secs:02d}", 8, height - 64, (0, 165, 255))

        # a clip error (disk, codec, locked clips.json) must not stop detection
        _try(lambda: self.recorder.add(annotated, now, self.monitor.states(), rolling_fps,
                                       labels=self.monitor.labels()),
             "clip recorder")

        alert = None
        if anyone_down or pending:
            records = self.alerts.alerts_sent  # empty if paused before the first alert
            alert = {"down_ids": down_ids, "sms_in_s": sms_in_s,
                     "last_status": display_status(records[-1]) if records else None}
        return StepResult(annotated, fall_state, len(people), down_ids, rolling_fps, alert)

    def close(self):
        """Send still-pending SMS, finish the open clip, write fall_events.json, release
        camera and model. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        # SMS first; each step runs even if an earlier one fails.
        if self.alerts is not None:
            _try(self._send_pending, "send pending SMS")
        if self.recorder is not None:
            _try(lambda: self.recorder.close(time.time()), "close clip")
        if self._opened:
            _try(self._write_fall_events, "write fall_events.json")
        if self.landmarker is not None:
            _try(self.landmarker.close, "close landmarker")
        if self.camera is not None:
            _try(self.camera.release, "release camera")

    def _send_pending(self):
        # Wait for the sends (textbee timeout is 10 s): the send threads are daemons and
        # would be killed when the program exits, losing the alert.
        if self.alerts.send_pending_now(wait_s=CLOSE_SEND_WAIT_S):
            print("[ALERT] Session closing: pending SMS sent now (nobody pressed I'm OK)")

    def _write_fall_events(self):
        with open(self.run_dir / "fall_events.json", "w") as f:
            json.dump({
                "recording_id": self.run_dir.name.removeprefix("run_"),
                "fall_events": self.fall_events,
                "summary": {
                    "total_falls": len(self.fall_events),
                    "total_frames": self.frame_idx,
                },
            }, f, indent=2)


def run_session(session: DetectionSession, on_frame: Callable[[StepResult], bool],
                camera_timeout_s=5.0, clock=time.monotonic,
                should_stop: Callable[[], bool] | None = None) -> str:
    """Open the session and step it until on_frame or should_stop() says stop ("stopped")
    or the camera gives no frame for camera_timeout_s ("camera_lost"). should_stop is
    checked every loop, also while camera reads fail. close() always runs; exceptions
    propagate after it."""
    try:
        session.open()
        last_good = clock()
        while True:
            if should_stop is not None and should_stop():
                return "stopped"
            result = session.step()
            if result is None:
                if clock() - last_good >= camera_timeout_s:
                    print(f"[CAMERA] no frame for {camera_timeout_s:.0f} s: detection stopped")
                    return "camera_lost"
                time.sleep(0.05)
                continue
            last_good = clock()
            if not on_frame(result):
                return "stopped"
    finally:
        session.close()
