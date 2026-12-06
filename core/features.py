"""Extract normalized posture features from MediaPipe pose landmarks."""

import math
from collections import deque

HIP_DROP_WINDOW_S = 1.0  # look this far back for the highest hip position
REAPPEAR_MAX_S = 3.0     # after a gap up to this long, compare with the last pre-gap hip
GAP_S = 0.25             # a frame gap longer than this restarts the median filter


class RealtimeFeatureCalculator:
    """Track recent hip positions and calculate posture features per frame."""

    def __init__(self):
        """Initialize feature calculator with history tracking."""
        self.reset()

    def reset(self):
        """Reset history (use when starting new recording or person)."""
        self.previous_cog_height_norm = None
        self._raw_hips = deque(maxlen=3)   # (t, hip_y) for the median filter
        self._hip_history = deque()        # (t, filtered hip_y) for hip_drop

    def reset_velocity(self):
        """After a detection gap: restart per-frame velocity, keep hip history."""
        self.previous_cog_height_norm = None

    def _hip_drop(self, t, hip_y):
        """Filtered hip y now minus the highest (smallest y) recent filtered hip y."""
        if self._raw_hips and t - self._raw_hips[-1][0] > GAP_S:
            self._raw_hips.clear()
        self._raw_hips.append((t, hip_y))
        ys = sorted(y for _, y in self._raw_hips)
        filtered = ys[len(ys) // 2] if len(ys) == 3 else hip_y

        hist = self._hip_history
        while hist and t - hist[0][0] > HIP_DROP_WINDOW_S:
            if len(hist) == 1 and t - hist[0][0] <= REAPPEAR_MAX_S:
                break  # last sample before a gap: keep it for this frame
            hist.popleft()
        drop = max(0.0, filtered - min(y for _, y in hist)) if hist else 0.0
        if hist and t - hist[0][0] > HIP_DROP_WINDOW_S:
            hist.popleft()  # pre-gap sample used once, now drop it
        hist.append((t, filtered))
        return drop

    def calculate_features(
        self,
        landmarks,
        states: list,
        elapsed_ms: float,
        width: int,
        height: int,
    ) -> dict:
        """
        Calculate features from current frame's landmarks.

        Args:
            landmarks: MediaPipe pose landmarks (33 points)
            states: Landmark state list (VALID, LOW_CONFIDENCE, etc.)
            elapsed_ms: Capture time in milliseconds
            width: Frame width in pixels
            height: Frame height in pixels

        Returns:
            Dictionary with normalized posture features:
            - body_angle: Hip→nose angle / 180 (0=upright, 0.5=horizontal, 1=inverted)
            - vertical_velocity: Change in normalized hip height, positive=falling
            - body_aspect_ratio: Width/height ratio / 2, capped at 1 (standing ~0.1-0.35, lying > 0.5)
            - hip_drop: hip below its highest point of the last ~1 s (0-1, frame heights)
            - hips_above_feet: hip height above the ankle / leg length (~1 legs under the
              body, ~0 lying; -1 to 1), None without a fully VALID leg
            - landmark_quality: Quality assessment string
        """
        # Default invalid features
        result = {
            "body_angle": None,
            "vertical_velocity": None,
            "hip_drop": None,
            "body_aspect_ratio": None,
            "hips_above_feet": None,
            "landmark_quality": "INSUFFICIENT",
        }

        # Check critical joints availability
        nose_idx = 0
        left_shoulder_idx = 11
        right_shoulder_idx = 12
        left_hip_idx = 23
        right_hip_idx = 24

        has_nose = states[nose_idx] == "VALID"
        has_left_hip = states[left_hip_idx] == "VALID"
        has_right_hip = states[right_hip_idx] == "VALID"
        shoulders = [landmarks[i] for i in (left_shoulder_idx, right_shoulder_idx)
                     if states[i] == "VALID"]

        # Need one hip and a top point (nose, else shoulder midpoint)
        if not (has_left_hip or has_right_hip) or not (has_nose or shoulders):
            return result

        # Extract landmarks
        if has_nose:
            top_x, top_y = landmarks[nose_idx].x, landmarks[nose_idx].y
        else:
            top_x = sum(p.x for p in shoulders) / len(shoulders)
            top_y = sum(p.y for p in shoulders) / len(shoulders)
        left_hip = landmarks[left_hip_idx]
        right_hip = landmarks[right_hip_idx]

        # Calculate hip midpoint
        if has_left_hip and has_right_hip:
            hip_mid_x = (left_hip.x + right_hip.x) / 2
            hip_mid_y = (left_hip.y + right_hip.y) / 2
        elif has_left_hip:
            hip_mid_x, hip_mid_y = left_hip.x, left_hip.y
        else:
            hip_mid_x, hip_mid_y = right_hip.x, right_hip.y

        # 1. BODY ANGLE (Hip→Nose vector, or Hip→shoulders without a nose)
        dx = float(top_x - hip_mid_x)
        dy = float(hip_mid_y - top_y)  # INVERT Y (image coords go down)

        if math.isfinite(dx) and math.isfinite(dy) and (dx != 0 or dy != 0):
            # Angle with vertical (abs for left/right symmetry)
            angle_rad = math.atan2(abs(dx), dy)
            angle_deg = math.degrees(angle_rad)
            # Clamp 0-180 and normalize to 0-1
            angle_deg = max(0.0, min(180.0, angle_deg))
            result["body_angle"] = angle_deg / 180.0  # 0=upright, 0.5=horizontal
        else:
            result["body_angle"] = 0.0

        # 2. CoG HEIGHT (Normalized hip position)
        cog_height_norm = hip_mid_y  # Already 0-1 (MediaPipe normalizes)
        cog_height_norm = max(0.0, min(1.0, cog_height_norm))
        # 3. VERTICAL VELOCITY (Normalized change)
        if self.previous_cog_height_norm is not None:
            velocity = cog_height_norm - self.previous_cog_height_norm
            # Clamp to reasonable range
            velocity = max(-1.0, min(1.0, velocity))
            result["vertical_velocity"] = velocity
        else:
            result["vertical_velocity"] = 0.0

        self.previous_cog_height_norm = cog_height_norm

        # 3b. HIP DROP over the last ~1 s (time-based, spike-filtered)
        result["hip_drop"] = self._hip_drop(elapsed_ms / 1000.0, cog_height_norm)

        # 4. BODY ASPECT RATIO (bounding box of body)
        critical_joints = [11, 12, 23, 24, 25, 26, 27, 28]  # shoulders, hips, knees, ankles
        valid_joints = [i for i in critical_joints if states[i] == "VALID"]

        if len(valid_joints) >= 6:
            xs = [landmarks[i].x for i in valid_joints]
            ys = [landmarks[i].y for i in valid_joints]

            body_width = max(xs) - min(xs)
            body_height = max(ys) - min(ys)

            if body_height > 0:
                aspect = body_width / body_height
                # Normalize to 0-1: divide by 2 so standing (w/h ~0.2-0.7)
                # gives ~0.1-0.35 and lying sideways (w/h > 1) gives > 0.5.
                # (Old /5 squashed everything into 0.04-0.14.)
                result["body_aspect_ratio"] = min(aspect / 2.0, 1.0)
            else:
                result["body_aspect_ratio"] = 0.1  # Default upright

            # Update quality
            if len(valid_joints) == 8:
                result["landmark_quality"] = "FULL_BODY_VALID"
            else:
                result["landmark_quality"] = "PARTIAL"
        else:
            result["body_aspect_ratio"] = None
            result["landmark_quality"] = "PARTIAL"

        # 4b. HIPS ABOVE FEET (pixels, so the frame's aspect ratio does not bend it)
        legs = []
        for hip_i, knee_i, ankle_i in ((23, 25, 27), (24, 26, 28)):
            if all(states[i] == "VALID" for i in (hip_i, knee_i, ankle_i)):
                hip, knee, ankle = ((landmarks[i].x * width, landmarks[i].y * height)
                                    for i in (hip_i, knee_i, ankle_i))
                length = math.dist(hip, knee) + math.dist(knee, ankle)
                if length > 0:
                    legs.append((ankle[1] - hip[1]) / length)
        if legs:
            result["hips_above_feet"] = sum(legs) / len(legs)

        return result
