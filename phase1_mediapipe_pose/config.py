"""Shared settings for the camera, MediaPipe and output paths.

Imported by phase1_mediapipe_pose and phase5_fall_detection_system.
"""

from pathlib import Path

# --------------------------- Camera ---------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
MAX_READ_FAILURES = 30

# --------------------------- MediaPipe ---------------------------
VISIBILITY_THRESHOLD = 0.50
PRESENCE_THRESHOLD = 0.50
NUM_POSES = 5                 # max people tracked per camera
AUTO_DOWNLOAD_MODEL = True

# --------------------------- Multi-person tracking ---------------------------
CAMERA_NAME = "Room 1"        # shown in alerts, e.g. "Ward 3"
TRACK_MAX_LOST_S = 3.0        # keep a person's ID/state this long after they vanish (live run: 0.5-3 s gaps mid-fall)
TRACK_MAX_LOST_DOWN_S = 15.0  # ...but this long if they were FALLING/FALLEN (lying people get lost)
TRACK_MAX_MATCH_DIST = 1.0    # max centre distance, in body sizes, to keep an ID
DUPLICATE_OVERLAP = 0.6       # skeleton box this much inside another = same body twice; keep the better one
TRACK_RELINK_DIST = 3.0       # 2nd pass: leftover skeleton may take a leftover (unmatched) ID this far away

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/"
    "pose_landmarker_lite.task"
)

# --------------------------- Diagnostics / drawing ---------------------------
TEMPORAL_WINDOW = 5
SHOW_LABELS = True
STATIONARY_SPEED_PX_S = 40.0
JUMP_PX = 60.0
VIDEO_FPS = 20.0

# --------------------------- Paths ---------------------------
PHASE1_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE1_DIR.parent
MODELS_DIR = PHASE1_DIR / "models"
MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"
OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "runs"

# --------------------------- Landmark groups ---------------------------
GROUPS = {
    "head": [0, 7, 8],
    "shoulders": [11, 12],
    "elbows": [13, 14],
    "wrists": [15, 16],
    "torso": [11, 12, 23, 24],
    "hips": [23, 24],
    "knees": [25, 26],
    "ankles": [27, 28],
    "arms": [11, 12, 13, 14, 15, 16],
    "legs": [23, 24, 25, 26, 27, 28],
    "critical_body": [11, 12, 23, 24, 25, 26, 27, 28],
}

NAMES = {
    0: "nose", 1: "left_eye_inner", 2: "left_eye", 3: "left_eye_outer",
    4: "right_eye_inner", 5: "right_eye", 6: "right_eye_outer",
    7: "left_ear", 8: "right_ear", 9: "mouth_left", 10: "mouth_right",
    11: "left_shoulder", 12: "right_shoulder",
    13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    17: "left_pinky", 18: "right_pinky",
    19: "left_index", 20: "right_index",
    21: "left_thumb", 22: "right_thumb",
    23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle",
    29: "left_heel", 30: "right_heel",
    31: "left_foot_index", 32: "right_foot_index",
}
LABEL_INDICES = {0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}
BODY_CENTRE_IDS = [11, 12, 23, 24]
