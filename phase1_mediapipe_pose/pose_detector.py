"""MediaPipe Pose Landmarker setup: model download, landmarker creation, skeleton edges."""

import urllib.request

import cv2
import mediapipe as mp

from phase1_mediapipe_pose.config import (
    AUTO_DOWNLOAD_MODEL,
    MODEL_PATH,
    MODEL_URL,
    MODELS_DIR,
    NUM_POSES,
)


def ensure_model():
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 100_000:
        print(f"[OK] Lite model found: {MODEL_PATH}")
        return MODEL_PATH

    if not AUTO_DOWNLOAD_MODEL:
        raise FileNotFoundError(f"Lite model not found: {MODEL_PATH}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    temp = MODEL_PATH.with_suffix(".task.download")
    print("[DOWNLOAD] Downloading official MediaPipe Lite model...")
    try:
        request = urllib.request.Request(
            MODEL_URL, headers={"User-Agent": "FYP-Pose-Diagnostics-V5"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with open(temp, "wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        if temp.stat().st_size < 100_000:
            raise RuntimeError("Downloaded model file is unexpectedly small.")
        temp.replace(MODEL_PATH)
    except Exception as exc:
        if temp.exists():
            temp.unlink()
        raise RuntimeError(
            "Could not download Lite model. Check internet or download manually:\n"
            + MODEL_URL
        ) from exc
    return MODEL_PATH


def create_landmarker(path):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=NUM_POSES,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def get_connections():
    try:
        return mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
    except AttributeError as exc:
        raise RuntimeError(
            "PoseLandmarksConnections is unavailable in this MediaPipe build."
        ) from exc


def to_mp_image(frame_bgr):
    """Convert an OpenCV BGR frame to a MediaPipe image."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
