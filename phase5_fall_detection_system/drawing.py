"""Drawing helpers for the live fall detector (skeleton, person labels, fall banner, HUD panel).

Moved unchanged from main.py so DetectionSession and main.py share them.
"""

import cv2

from phase1_mediapipe_pose.config import LABEL_INDICES, SHOW_LABELS
from phase5_fall_detection_system.fall_classifier import FallState

STATE_COLORS = {
    FallState.FALLEN: (0, 165, 255),   # orange
    FallState.FALLING: (0, 0, 255),    # red
    FallState.NORMAL: (0, 220, 0),     # green
}
SEVERITY = {FallState.NORMAL: 0, FallState.FALLEN: 1, FallState.FALLING: 2}


def format_ids(ids):
    return ", ".join(f"P{i}" for i in ids)


# --------------------------- Drawing with Fall Detection ---------------------------

def draw_person_label(frame, box, track_id, state):
    """Draw 'P2' (plus ' FALLING'/' FALLEN') above a person's box in their state colour."""
    if box is None:
        return
    h, w = frame.shape[:2]
    x1, y1 = int(box[0] * w), int(box[1] * h)
    x2, y2 = int(box[2] * w), int(box[3] * h)
    color = STATE_COLORS.get(state, STATE_COLORS[FallState.NORMAL])
    text = f"P{track_id}" if state == FallState.NORMAL else f"P{track_id} {state.value}"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = max(y1 - 6, th + 4)
    cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + 4), color, -1)
    cv2.putText(frame, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)


def draw_pose_with_fall_state(frame, landmarks, states, connections, fall_state):
    """Draw skeleton with color based on fall state."""
    h, w = frame.shape[:2]

    # Choose color based on fall state
    if fall_state == FallState.FALLEN:
        line_color = (0, 165, 255)  # Orange
        point_color = (0, 100, 200)
    elif fall_state == FallState.FALLING:
        line_color = (0, 0, 255)  # Red
        point_color = (0, 0, 180)
    else:
        line_color = (0, 220, 0)  # Green
        point_color = (0, 80, 255)

    # Draw lines
    for edge in connections:
        a, b = edge.start, edge.end
        if states[a] == "VALID" and states[b] == "VALID":
            p1 = (int(float(landmarks[a].x) * w), int(float(landmarks[a].y) * h))
            p2 = (int(float(landmarks[b].x) * w), int(float(landmarks[b].y) * h))
            cv2.line(frame, p1, p2, line_color, 2, cv2.LINE_AA)

    # Draw points
    for i, point in enumerate(landmarks):
        state = states[i]
        if state == "VALID":
            x, y = int(float(point.x) * w), int(float(point.y) * h)
            cv2.circle(frame, (x, y), 4, point_color, -1, cv2.LINE_AA)
            if SHOW_LABELS and i in LABEL_INDICES:
                cv2.putText(frame, str(i), (x + 4, y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (255, 255, 255), 1, cv2.LINE_AA)


def draw_fall_alert(frame, fall_state, confidence, fallen_duration, down_ids=None):
    """Draw prominent fall alert overlay (fall_state = most severe person's state)."""
    h, w = frame.shape[:2]
    down_ids = down_ids or []

    if fall_state == FallState.FALLING:
        # Red flashing alert
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 15)

        alert_text = "!!! FALL DETECTED !!!"
        font_scale = 1.5
        thickness = 4
        (text_w, text_h), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)

        # Draw black background
        cv2.rectangle(frame, (w//2 - text_w//2 - 20, h//2 - text_h - 20),
                     (w//2 + text_w//2 + 20, h//2 + text_h + 20),
                     (0, 0, 0), -1)

        # Draw text
        cv2.putText(frame, alert_text,
                   (w//2 - text_w//2, h//2 + text_h//2),
                   cv2.FONT_HERSHEY_DUPLEX, font_scale,
                   (255, 255, 255), thickness, cv2.LINE_AA)

        # Who is down + confidence
        conf_text = f"Confidence: {confidence:.0%}"
        if down_ids:
            conf_text = f"Down: {format_ids(down_ids)} | {conf_text}"
        cv2.putText(frame, conf_text,
                   (w//2 - 100, h//2 + text_h + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                   (255, 255, 255), 2, cv2.LINE_AA)

    elif fall_state == FallState.FALLEN:
        # Orange persistent warning
        cv2.rectangle(frame, (0, 0), (w, h), (0, 165, 255), 12)

        alert_text = f"{len(down_ids)} PEOPLE DOWN" if len(down_ids) >= 2 else "PERSON FALLEN"
        duration_text = f"{fallen_duration:.1f}s"
        if down_ids:
            duration_text = f"{format_ids(down_ids)} | {duration_text}"

        font_scale = 1.2
        thickness = 3
        (text_w, text_h), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)

        # Draw background
        cv2.rectangle(frame, (10, h - 120), (w - 10, h - 10),
                     (0, 0, 0), -1)
        cv2.rectangle(frame, (10, h - 120), (w - 10, h - 10),
                     (0, 165, 255), 3)

        # Draw text
        cv2.putText(frame, alert_text, (30, h - 70),
                   cv2.FONT_HERSHEY_DUPLEX, font_scale,
                   (255, 255, 255), thickness, cv2.LINE_AA)

        cv2.putText(frame, duration_text, (30, h - 30),
                   cv2.FONT_HERSHEY_DUPLEX, 1.0,
                   (0, 165, 255), 2, cv2.LINE_AA)


def draw_panel_v5(frame, result, states, assessment, fall_state, fall_confidence,
                  fallen_duration, latency_ms, capture_fps, processing_fps,
                  frame_index, elapsed_ms, people_count=0, down_ids=None):
    """Enhanced panel with fall detection status.

    The quality lines describe `assessment` (one person); fall_state is the
    most severe state across everyone; the People line covers all tracked IDs.
    """
    panel = frame.copy()
    h, w = panel.shape[:2]
    down_ids = down_ids or []
    people_line = f"People: {people_count} | Down: {len(down_ids)}"
    if down_ids:
        people_line += f" ({format_ids(down_ids)})"

    # Draw background panel
    cv2.rectangle(panel, (0, 0), (w, 236), (20, 20, 20), -1)

    if assessment is not None:
        a = assessment
        g = a["groups"]

        # Fall detection status line
        if fall_state == FallState.FALLEN:
            status_color = (0, 165, 255)  # Orange
            status_text = f"FALL STATUS: FALLEN ({fallen_duration:.1f}s)"
        elif fall_state == FallState.FALLING:
            status_color = (0, 0, 255)  # Red
            status_text = f"FALL STATUS: FALLING ({fall_confidence:.0%})"
        else:
            status_color = (0, 255, 0)  # Green
            status_text = "FALL STATUS: NORMAL"

        lines = [
            "MEDIAPIPE LITE V5 + FALL DETECTION",
            status_text,
            people_line,
            f"Pose: YES | {a['status']}",
            f"Critical joints: {a['critical_valid']}/8 ({a['quality_percent']:.0f}%)",
            f"Shoulders {g['shoulders']['valid']}/2 | Hips {g['hips']['valid']}/2 | "
            f"Knees {g['knees']['valid']}/2 | Ankles {g['ankles']['valid']}/2",
            f"Latency {latency_ms:.1f}ms | Processing FPS {processing_fps:.1f}",
            f"Capture FPS {capture_fps:.1f}",
        ]

        if not a["framing_ok"]:
            cv2.rectangle(panel, (0, h - 62), (w, h - 28), (0, 0, 200), -1)
            cv2.putText(panel, "FRAMING: legs out of frame - step back / tilt camera",
                       (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                       (255, 255, 255), 1, cv2.LINE_AA)
    else:
        lines = [
            "MEDIAPIPE LITE V5 + FALL DETECTION",
            "FALL STATUS: N/A (NO POSE)",
            people_line,
            "Pose: NO",
            f"Latency {latency_ms:.1f}ms | Processing FPS {processing_fps:.1f}",
            f"Capture FPS {capture_fps:.1f}",
            "Check framing, occlusion and lighting",
        ]
        status_color = (128, 128, 128)

    for i, line in enumerate(lines):
        color = (0, 255, 0) if i == 0 else status_color if i == 1 else (245, 245, 245)
        weight = 2 if i == 0 else 2 if i == 1 else 1
        cv2.putText(panel, line, (10, 23 + i * 27),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                   color, weight, cv2.LINE_AA)

    cv2.putText(panel, f"Frame {frame_index} | Elapsed {elapsed_ms / 1000:.2f}s",
               (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
               (255, 255, 0), 1, cv2.LINE_AA)

    return panel
