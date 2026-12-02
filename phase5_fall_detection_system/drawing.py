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


def draw_tag(frame, text, x, y, color, scale=0.55):
    """Small text on a see-through dark box (top-left at x, y); returns the box height."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    h, w = frame.shape[:2]
    x2, y2 = min(x + tw + 12, w), min(y + th + base + 10, h)
    roi = frame[y:y2, x:x2]
    roi[:] = roi // 2  # darken 50% so the video still shows through
    cv2.putText(frame, text, (x + 6, y + th + 5), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)
    return y2 - y


def draw_fall_alert(frame, fall_state, confidence, fallen_duration, down_ids=None):
    """Thin coloured frame border while someone is FALLING (red) or FALLEN (orange).

    The text for the fall lives in the one-line HUD (draw_hud) and the per-person label.
    """
    if fall_state in (FallState.FALLING, FallState.FALLEN):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), STATE_COLORS[fall_state], 6)


def draw_hud(frame, assessment, fall_state, fallen_duration, processing_fps,
             people_count=0, down_ids=None):
    """One compact see-through status line in the top-left corner, plus a framing hint.

    Keeps the camera view clear; detailed joint-quality numbers are no longer drawn.
    """
    panel = frame.copy()
    down_ids = down_ids or []
    who = format_ids(down_ids)
    if fall_state == FallState.FALLING:
        text = f"FALL DETECTED {who}".strip()
    elif fall_state == FallState.FALLEN:
        what = f"{len(down_ids)} DOWN" if len(down_ids) >= 2 else "FALLEN"
        text = f"{what} {who} {fallen_duration:.0f}s".replace("  ", " ")
    elif people_count:
        text = f"OK | {people_count} {'person' if people_count == 1 else 'people'} | {processing_fps:.0f} FPS"
    else:
        text = f"No person | {processing_fps:.0f} FPS"
    if fall_state == FallState.FALLING:
        color = (90, 90, 255)  # lighter red, readable on the dark box
    else:
        color = STATE_COLORS[fall_state] if fall_state != FallState.NORMAL or people_count else (200, 200, 200)
    y = 8 + draw_tag(panel, text, 8, 8, color, 0.6) + 4
    if assessment is not None and not assessment["framing_ok"]:
        draw_tag(panel, "Legs not visible - step back", 8, y, (0, 200, 255), 0.45)
    return panel
