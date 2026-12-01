"""Make augmented copies of our own recordings for robustness checks.

Reads E:/fall_datasets/own/original/*.mp4 and writes one copy per variant to
E:/fall_datasets/own/aug/<variant>/<same name>.mp4. Each variant changes one thing that
can differ in real use:

    mirror  - flipped left/right (falls to the other side)
    dark    - 40% brightness plus sensor noise (dim room, evening)
    far     - shrunk to 60% on a grey border (person further from the camera)
    lowres  - 640x360 (cheaper camera / Pi resolution)
    fps15   - every second frame, 15 FPS (the live pipeline runs ~12-16 FPS)
    tilt    - rotated 7 degrees (camera mounted crooked)
    blur    - Gaussian blur (cheap lens, motion blur)

The copies share the original's falls and timeline, so they are not new, independent
recordings: report them apart from the originals and never tune thresholds on them.

Usage (from the project root):
    python datasets/augment_own.py              # all variants
    python datasets/augment_own.py mirror dark  # only these
"""

import sys
from pathlib import Path

import cv2
import numpy as np

OWN_DIR = Path("E:/fall_datasets/own")
GREY = (114, 114, 114)


def _mirror(frame):
    return cv2.flip(frame, 1)


def _dark(frame, rng):
    noisy = frame.astype(np.float32) * 0.4 + rng.normal(0, 6, frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _far(frame):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (int(w * 0.6), int(h * 0.6)), interpolation=cv2.INTER_AREA)
    out = np.full_like(frame, GREY)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def _lowres(frame):
    return cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)


def _tilt(frame):
    h, w = frame.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 7, 1.0)
    return cv2.warpAffine(frame, m, (w, h), borderValue=GREY)


def _blur(frame):
    return cv2.GaussianBlur(frame, (9, 9), 0)


# name -> (per-frame function taking (frame, rng), keep every n-th frame)
VARIANTS = {
    "mirror": (lambda f, rng: _mirror(f), 1),
    "dark": (_dark, 1),
    "far": (lambda f, rng: _far(f), 1),
    "lowres": (lambda f, rng: _lowres(f), 1),
    "fps15": (lambda f, rng: f, 2),
    "tilt": (lambda f, rng: _tilt(f), 1),
    "blur": (lambda f, rng: _blur(f), 1),
}


def augment(src: Path, dst: Path, variant: str):
    func, every = VARIANTS[variant]
    rng = np.random.default_rng(0)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                out = func(frame, rng)
                if writer is None:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps / every, (out.shape[1], out.shape[0]))
                writer.write(out)
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if writer is None:
        raise RuntimeError(f"cannot read {src}")


def main(argv):
    variants = argv or list(VARIANTS)
    for variant in variants:
        for src in sorted((OWN_DIR / "original").glob("*.mp4")):
            dst = OWN_DIR / "aug" / variant / src.name
            if dst.exists():
                print(f"skip {variant}/{src.name} (exists)")
                continue
            augment(src, dst, variant)
            print(f"{variant}/{src.name}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
