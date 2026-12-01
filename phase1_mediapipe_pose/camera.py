"""Camera opening.

On a Raspberry Pi with a ribbon camera (e.g. Camera Module 3 NoIR) OpenCV cannot
open the camera, so picamera2 is used for it (Pi OS: `sudo apt install python3-picamera2`; a venv
needs --system-site-packages). camera_type picks the camera: "pi" (ribbon camera),
"usb" (OpenCV webcam at `index`: DirectShow first, fast on Windows, then the default
backend for Linux), or None (pi when picamera2 is installed, else usb).
"""

import importlib.util

import cv2

from phase1_mediapipe_pose.config import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT


class PiCamera:
    """picamera2 behind the two VideoCapture methods the scripts use: read(), release()."""

    def __init__(self, width, height):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        # "RGB888" in picamera2 is stored B, G, R per pixel: already OpenCV's BGR order.
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"}))
        self.cam.start()

    def read(self):
        return True, self.cam.capture_array()

    def release(self):
        self.cam.stop()
        self.cam.close()


CAMERA_TYPES = ("pi", "usb")


def pi_camera_available():
    return importlib.util.find_spec("picamera2") is not None  # only installed on the Pi


def open_camera(index=CAMERA_INDEX, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, camera_type=None):
    if camera_type is None:
        camera_type = "pi" if pi_camera_available() else "usb"
    if camera_type == "pi":
        if not pi_camera_available():
            raise RuntimeError("Pi camera needs picamera2: sudo apt install python3-picamera2")
        return PiCamera(width, height)

    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError(f"Cannot open USB webcam {index}. Plug it in or close other camera apps.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera
