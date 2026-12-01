"""Landmark quality checks (originally from pose_diagnostics_v4.py).

landmark_state() grades one landmark; assess_pose() grades the whole body.
"""

import math

from phase1_mediapipe_pose.config import (
    GROUPS,
    NAMES,
    PRESENCE_THRESHOLD,
    VISIBILITY_THRESHOLD,
)


def finite_coordinates(point):
    try:
        return all(math.isfinite(float(v)) for v in (point.x, point.y, point.z))
    except (TypeError, ValueError):
        return False


def confidence_value(point, attribute):
    value = getattr(point, attribute, None)
    if value is None:
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def inside_frame(point):
    if not finite_coordinates(point):
        return None
    return 0.0 <= float(point.x) <= 1.0 and 0.0 <= float(point.y) <= 1.0


def confidence_state(point):
    visibility = confidence_value(point, "visibility")
    presence = confidence_value(point, "presence")
    if visibility is None or presence is None:
        return "UNKNOWN"
    if visibility < VISIBILITY_THRESHOLD or presence < PRESENCE_THRESHOLD:
        return "LOW"
    return "VALID"


def landmark_state(point):
    if not finite_coordinates(point):
        return "INVALID_COORDINATES"
    if inside_frame(point) is False:
        return "OUT_OF_FRAME"
    confidence = confidence_state(point)
    if confidence == "UNKNOWN":
        return "CONFIDENCE_UNKNOWN"
    if confidence == "LOW":
        return "LOW_CONFIDENCE"
    return "VALID"


def group_stats(states, indices):
    s = [states[i] for i in indices]
    return {
        "valid": sum(x == "VALID" for x in s),
        "total": len(indices),
        "out_of_frame": sum(x == "OUT_OF_FRAME" for x in s),
        "low_confidence": sum(x == "LOW_CONFIDENCE" for x in s),
        "unknown": sum(x == "CONFIDENCE_UNKNOWN" for x in s),
    }


def assess_pose(landmarks, states):
    groups = {name: group_stats(states, ids) for name, ids in GROUPS.items()}
    critical = groups["critical_body"]
    missing = [
        f"{NAMES[i]}:{states[i]}"
        for i in GROUPS["critical_body"] if states[i] != "VALID"
    ]

    if groups["shoulders"]["valid"] < 2 or groups["torso"]["valid"] < 2:
        status = "UPPER_BODY_UNRELIABLE"
    elif critical["valid"] == critical["total"]:
        status = "ALL_CRITICAL_JOINTS_VALID"
    elif groups["hips"]["valid"] == 0:
        status = "HIPS_UNRELIABLE"
    elif groups["knees"]["valid"] == 0 and groups["ankles"]["valid"] == 0:
        status = "UPPER_BODY_ONLY"
    else:
        status = "PARTIAL_BODY"

    lower_out = groups["knees"]["out_of_frame"] + groups["ankles"]["out_of_frame"]
    framing_ok = lower_out == 0

    return {
        "groups": groups,
        "critical_valid": critical["valid"],
        "critical_total": critical["total"],
        "quality_percent": 100.0 * critical["valid"] / critical["total"],
        "missing": missing,
        "status": status,
        "lower_body_valid": groups["legs"]["valid"],
        "framing_ok": framing_ok,
    }
