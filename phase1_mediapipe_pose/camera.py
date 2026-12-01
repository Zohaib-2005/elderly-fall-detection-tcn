"""Camera opening.

On a Raspberry Pi with a ribbon camera (e.g. Camera Module 3 NoIR) OpenCV cannot
open the camera, so picamera2 is used when it is installed (Pi OS:
`sudo apt install python3-picamera2`; a venv needs --system-site-packages).
Otherwise: DirectShow first (fast on Windows), then the default backend
(USB webcams on Linux).
"""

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


def open_camera(index=CAMERA_INDEX, width=CAMERA_WIDTH, height=CAMERA_HEIGHT):
    try:
        import picamera2  # noqa: F401  (only installed on the Pi)
    except ImportError:
        pass
    else:
        return PiCamera(width, height)

    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam. Close other camera apps.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera
