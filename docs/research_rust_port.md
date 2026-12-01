# Research note: porting the fall detector from Python to Rust

Date: 2026-11-29. Research only; no project code was changed.
Question: how could this project (webcam → MediaPipe Pose Landmarker → features → rule-based NORMAL/FALLING/FALLEN state machine → alarm + textbee SMS, target Raspberry Pi 5) be written in Rust instead of Python?

Source policy: every claim links to the project or vendor that owns it ([S#] = Sources list at the end). Crate versions and dates come from the crates.io API on 2026-11-29. Anything without a primary source is marked **unverified**.

---

## 1. Summary and recommendation

**Short answer:** a full Rust port is possible, and it is now easier than it looks. The hard part, pose estimation, does **not** need a model swap or a reimplementation. Since the 1.x releases, the `mediapipe` Python package is itself a thin `ctypes` wrapper around a C shared library (`libmediapipe`) that exports a C API for the Pose Landmarker [S3][S4][S5]. Rust can call the same C functions through FFI. It would load the same `pose_landmarker_lite.task` and get the same 33 landmarks, tracking and thresholds.

Key findings:

1. **No official Rust API exists.** The Pose Landmarker guide lists Web, Android (Kotlin/Java), iOS, Python and Flutter only [S1]. MediaPipe does ship a C API (`mediapipe/tasks/c/vision/pose_landmarker/pose_landmarker.h`: `MpPoseLandmarkerCreate`, `MpPoseLandmarkerDetectForVideo`, ...) [S4]. The Python package loads it with `ctypes.CDLL` (`libmediapipe.dll` / `.so` / `.dylib`) [S5]. The installed 1.2.3 wheel here contains `mediapipe/tasks/c/libmediapipe.dll`, which exports those symbols (checked locally).
2. **Pi 5 binaries look available.** `mediapipe` 1.2.0 and 1.2.3 publish `py3-none-manylinux_2_28_aarch64` wheels [S6]. Raspberry Pi OS is now based on Debian Trixie [S30], whose glibc is 2.41 [S31], which is newer than 2.28. Whether that wheel contains `libmediapipe.so` is **unverified** (I did not download it). Because the wheel is `py3-none` (ctypes, no CPython ABI), it almost certainly does.
3. **Community crate:** `mediapipe` 0.1.0 (nikicat/mediapipe-rs, Apache-2.0, July 2026) wraps this C API. Today it covers face detection and face landmarks only, not pose [S7]. Its README says "there is no linux-aarch64 wheel", which is out of date for 1.2.x [S6]. It also warns that the C structs changed layout in an upstream ABI change (`BaseOptions` grew from 56 to 72 bytes) [S7]. Hand-written FFI must therefore match the exact library version.
4. **Reimplementing MediaPipe on TFLite or ONNX is a large job.** The `.task` bundle holds `pose_detector.tflite` and `pose_landmarks_detector.tflite` [S2]. Around them MediaPipe runs:
   - letterboxing to 224×224 and 256×256;
   - SSD decoding over 2254 anchors with weighted NMS;
   - rotated ROI computation (scale 1.25);
   - 39-landmark decoding with sigmoid visibility/presence and heatmap refinement;
   - projection back to the image;
   - frame-to-frame ROI tracking that skips the detector [S2][S8][S9].

   The Rust TFLite crates are stale: `tflitec` builds TensorFlow v2.9.1 with Bazel [S12], and `tflite` was last released in June 2024 [S10].
5. **We would not lose smoothing, because we don't get it today.** MediaPipe only applies its One-Euro landmark smoothing when `num_poses == 1`. With more than one pose it rejects smoothing [S2]. The project runs `NUM_POSES = 5`, so the current pipeline already gets raw landmarks. Its ROI tracking (detector skipped while tracking holds) is what a reimplementation would have to rebuild [S2].
6. **Alternative models (YOLO-pose, RTMPose, MoveNet) are easy to run in Rust through `ort`.** Examples: the official `ultralytics-inference` crate [S15] and `usls` [S16]. They output **17 COCO keypoints** [S17][S18], and all of the project's feature joints are in that set: nose, ears, shoulders, elbows, wrists, hips, knees, ankles (indices 0, 7, 8, 11–16, 23–28 in `config.py`). The heels and foot indices would be gone. The models also give no separate `visibility`/`presence` values, and every tuned threshold (hip_drop 0.12, angle 0.40/0.30, Fix 12 0.7, PATH_CONFIDENCE) came from MediaPipe landmarks, so they would all need re-tuning. Ultralytics code and weights are AGPL-3.0 [S15].
7. **Speed: expect little gain.** In both languages the per-frame cost is the C++ inference. Python's MediaPipe already runs the model in native code through ctypes [S5]. OpenCV drawing and encoding are native in both, and project measurements show the cost grows with the number of people (~21 ms per frame with nobody in view, ~65 ms with 1–2 people; PROGRESS.md). Rust would remove only Python glue time (features, tracker, state machine, drawing calls). No benchmark exists for this pipeline on a Pi 5, so any number is **unverified** until measured.
8. **The rest ports easily:**
   - features, tracker and state machine: plain Rust structs;
   - logs: `serde_json` + `chrono`;
   - SMS: `ureq` or `reqwest::blocking` POST to `https://api.textbee.dev/api/v1/gateway/send-sms` with an `x-api-key` header [S26];
   - `.env`: `dotenvy` [S24];
   - alarm sound: `rodio` (needs ALSA on Linux) [S25];
   - Pi camera: `libcamera` crate (experimental) [S21] or piping `rpicam-vid --codec yuv420` [S29];
   - drawing and MP4: `opencv` crate (needs system OpenCV + libclang) [S19].

**Recommendation for the FYP:** **keep Python as the shipped system.** Rust is an optional, separate deliverable, done in this order:

- **Option A (lowest risk, keeps all tuning):** port the pure-logic modules to a Rust crate exposed to Python with PyO3/maturin, or test them standalone. Prove parity by replaying the existing `datasets/processed/*_frames.csv` through both implementations. This reuses the replay idea of `evaluate.py check_reproduces`.
- **Option B (full native binary):** a Rust `main` that calls `libmediapipe` through FFI, the `opencv` crate for capture, drawing and MP4, and `libcamera` or `rpicam-vid` on the Pi. Same model, same thresholds.
- **Avoid unless forced:** swapping to an ONNX/YOLO-pose model. It invalidates every threshold and the measured confidences (Section 7).

---

## 2. Candidate crates

Versions and dates are the newest release on crates.io (API, 2026-11-29). "aarch64" means `aarch64-unknown-linux-gnu`, a Tier-1 Rust target [S27].

| Purpose | Crate | Latest (date) | Windows / aarch64 Linux | Notes | Source |
|---|---|---|---|---|---|
| MediaPipe C API bindings | `mediapipe` | 0.1.0 (2026-07-26) | win x64/arm64 yes; linux-aarch64: build lib yourself (README; but see [S6]) | Face only, no pose yet; dlopens `libmediapipe` | [S7] |
| Raw FFI generation | `bindgen` / `libloading` | not checked | both | For hand-written pose FFI against `pose_landmarker.h` | [S4] |
| ONNX Runtime | `ort` | 2.0.0-rc.15 (2026-10-19) | Windows yes; aarch64 Linux prebuilt CPU build listed | Still a release candidate; wraps ONNX Runtime 1.31 | [S13][S14] |
| Pure-Rust inference | `tract-onnx` | 0.23.11 (2026-11-27) | both (ARMv6/7/8 SIMD kernels) | Loads ONNX, NNEF, TFLite ("legacy") | [S11] |
| Pure-Rust ML | `candle-core` (+ `candle-onnx`) | 0.11.1 (2026-10-31) | both | ONNX support via a sub-crate; aimed at transformers | [S20] |
| TFLite C API | `tflitec` | 0.7.0 (2025-07-29) | Windows (manual Bazel); Linux x86_64 tested, aarch64 Linux not in tested list | Builds TF v2.9.1 via Bazel + Python | [S12] |
| TFLite C++ | `tflite` | 0.9.8 (2024-06-24) | unverified | Stale | [S10] |
| YOLO via ort | `ultralytics-inference` | 0.0.61 (2026-11-23) | both | AGPL-3.0; pose = 17 COCO keypoints | [S15] |
| Many vision models via ort | `usls` | 0.2.0-alpha.3 (2026-02-05) | both (unverified per target) | YOLO-pose, RTMPose, RTMO, DWPose; MIT | [S16] |
| OpenCV | `opencv` | 0.102.0 (2026-11-08) | both; needs system OpenCV 4.x/5.x + clang | capture, imgproc drawing, highgui, VideoWriter | [S19] |
| Webcam | `nokhwa` | 0.10.11 (2026-05-15) | MSMF / V4L2 | USB webcams; no libcamera backend listed | [S22] |
| Pi camera | `libcamera` | 0.8.0 (2026-11-05) | Linux only | "Experimental", builds with libcamera v0.4.0–v0.8.0 | [S21] |
| Python bridge | `pyo3` + `maturin` | 0.30.1 (2026-10-14) / 1.16.0 (2026-10-29) | both | CPython 3.9+ | [S23] |
| HTTP | `reqwest` (blocking) / `ureq` | 0.13.5 (2026-09-08) / 3.5.2 (2026-11-12) | both | Blocking API must not run inside an async runtime | [S28] |
| `.env` | `dotenvy` | 0.15.7 (2023-03-22) | both | Maintained fork of `dotenv` (RUSTSEC-2021-0141) | [S24] |
| Audio | `rodio` | 0.23.0 (2026-10-11) | both; Linux needs `libasound2-dev` | Cross-compile notes for aarch64 in README | [S25] |
| JSON / time | `serde_json`, `chrono` | 1.0.154 (2026-10-11), 0.4.45 (2026-06-04) | both | Replaces `json`, `datetime` | crates.io |
| Cross-compiling | `cross` | 0.2.5 (2023-02-04); README says to install from git | needs Docker/Podman | `cross build --target aarch64-unknown-linux-gnu` | [S32] |

---

## 3. Pose estimation in Rust (the hard part)

### 3.1 Is there an official Rust API?
No. The Pose Landmarker guide (last updated 2026-11-20) has quickstarts for Web, Android Kotlin/Java, iOS, Python and Flutter [S1]. The repo has a C API for many vision tasks, including `pose_landmarker` [S4]. No language binding beyond Google's own is mentioned. MediaPipe's latest release is v1.2.3 (2026-11-11) (GitHub releases API).

### 3.2 Option 0 (best fit): call MediaPipe's C API from Rust via FFI
- **Evidence:** `pose_landmarker.h` exports these functions with `MP_EXPORT` (dllexport on Windows):
  - `MpPoseLandmarkerCreate(MpPoseLandmarkerOptions*, ...)`;
  - `MpPoseLandmarkerDetectImage`, `DetectForVideo(..., int64_t timestamp_ms, ...)` and `DetectAsync`;
  - `MpPoseLandmarkerCloseResult` and `MpPoseLandmarkerClose`.

  The options struct carries `running_mode`, `num_poses`, `min_pose_detection_confidence`, `min_pose_presence_confidence`, `min_tracking_confidence` and `output_segmentation_masks` [S4]. Images are built with `MpImageCreateFromUint8Data` [S4b].
- The official Python `pose_landmarker.py` does `import ctypes` and declares `MpPoseLandmarkerResultC(ctypes.Structure)`. `mediapipe_c_bindings.py` loads `lib<name>.dll/.so/.dylib` with `ctypes.CDLL` [S5]. Python already goes through this C layer, so a Rust caller gets identical behavior.
- **Availability:** PyPI `mediapipe` 1.2.3 has `win_amd64`, `win_arm64`, `macosx_11_0_arm64`, `manylinux_2_28_x86_64` and `manylinux_2_28_aarch64` wheels, all `py3-none` [S6]. Locally, the 1.2.3 wheel contains `libmediapipe.dll` (69 MB) with `MpPoseLandmarkerCreate`, `MpPoseLandmarkerDetectForVideo`, `MpImageCreateFromUint8Data` and `MpPoseLandmarkerCloseResult` present (string check on the DLL, 2026-11-29).
- **How:** either extend nikicat's `mediapipe` crate with pose, since it already handles dlopen, SHA-pinned download and two ABI layouts [S7], or write a small `-sys` module with `bindgen` against the header from the matching release tag plus `libloading`.
- **Risks:**
  - The C API is not described in the developer guide; it is only headers in the repo (**unverified** whether Google treats it as a stable public API).
  - Struct layouts changed between releases [S7], so pin the MediaPipe version and generate bindings from that exact tag.
  - The aarch64 wheel contents are **unverified**. Check with `pip download mediapipe==1.2.3 --platform manylinux_2_28_aarch64 --only-binary=:all:` and list the zip.

### 3.3 Option (a): run the bundled `.tflite` models yourself
**What's in the bundle.** `pose_landmarker_graph.cc` loads `pose_detector.tflite` and `pose_landmarks_detector.tflite` from the `.task` resources [S2]. The guide gives inputs of 224×224×3 (detector) and 256×256×3 (landmarker), float16, for lite, full and heavy [S1].

**What you would have to reimplement** (from the C++ graphs):
- **Detector** [S8]:
  - aspect-preserving letterbox (`keep_aspect_ratio(true)`);
  - SSD anchors (224×224 input, offsets 0.5, fixed anchor size, `num_boxes` 2254);
  - box/keypoint decoding (4 keypoints, sigmoid scores, clipping at 100, scales 224);
  - weighted IoU non-max suppression;
  - letterbox removal;
  - detection → rotated rect (rotation from keypoints 0→1, scale 1.25).
- **Landmarker** [S9]:
  - ROI crop/warp;
  - 39 landmarks (33 + 6 auxiliary) with sigmoid visibility/presence;
  - pose-presence thresholding;
  - heatmap refinement (`RefineLandmarksFromHeatmapCalculator`);
  - world landmarks;
  - `LandmarkProjectionCalculator` back to image space;
  - next-frame ROI from auxiliary landmarks (rotation target 90°).
- **Tracking:** "PoseLandmarkerGraph tracks the landmarks over time, and skips the PoseDetectorGraph". The detector runs again only when tracking is lost or fewer than `num_poses` are tracked [S2].
- **Smoothing:** enabled only for `num_poses == 1` in stream mode; `num_poses > 1` with smoothing returns "Currently pose landmarks smoothing only supports a single pose." [S2]. With `NUM_POSES = 5` the project gets unsmoothed landmarks today.

**Runtime crates.**
- `tflitec` wraps the TFLite C API, builds TensorFlow tag v2.9.1 (2022) with Bazel + Python, and lists Linux x86_64 but not aarch64 Linux as tested [S12].
- `tflite` (C++ bindings) was last released 2024-06-24 [S10].
- MediaPipe's own comment says the detector "contains sparse tensors (DENSIFY ops)" [S2], so check any converter or runtime for that op (**unverified** for tract and tflitec).

**Verdict:** a semester-sized side project of its own, with a high risk of subtle accuracy differences.

### 3.4 Option (b): convert to ONNX and run with `ort` / `tract` / `candle`
- `tf2onnx` converts TFLite: `python -m tf2onnx.convert --opset 16 --tflite file.tflite --output model.onnx`. TFLite support is described as recently added, and some flags are marked experimental [S33]. Latest release v1.17.0 (2026-03-04).
- `ort` 2.0.0-rc.15 wraps ONNX Runtime (badge v1.31.0) [S13]. By default it downloads prebuilt static ONNX Runtime binaries built by pyke.io [S14]:
  - `dist.tsv` lists an `aarch64-unknown-linux-gnu` CPU build ("none" feature set) [S14b];
  - Linux binaries are built with Clang and depend on libc++;
  - x86-64 builds require x86-64-v3 (Haswell+) [S14];
  - `load-dynamic` lets you point at your own `libonnxruntime` at runtime [S14c];
  - Debian Trixie also packages onnxruntime 1.21.0 [S31b].
- `tract` is pure Rust with ARMv6/7/8 SIMD kernels and nightly benchmarks on Cortex-A53/A55 boards. It loads ONNX, NNEF and TFLite (legacy) [S11].
- `candle` has a `candle-onnx` sub-crate for "ONNX model evaluation" [S20]. Operator coverage for these models is **unverified**.
- **Converting does not remove the pre/post-processing work in 3.3.** You still reimplement anchors, NMS, ROI, projection and tracking.

### 3.5 Option (c): a different pose model with Rust support
| Model | Keypoints | Rust path | Licence / note |
|---|---|---|---|
| YOLO26/YOLO11/YOLOv8-pose | 17 COCO [S17] | `ultralytics-inference` (official, ort, webcam/RTSP) [S15]; `usls` [S16] | AGPL-3.0 or enterprise licence [S15] |
| RTMPose / RTMO / DWPose | COCO-style (variant-dependent, **unverified** per model) | `usls` [S16] | `usls` itself MIT |
| MoveNet Lightning/Thunder | 17 [S18] | ONNX conversion + `ort`/`tract` (no dedicated crate found) | "30+ FPS on most modern desktops, laptops, and phones" [S18] |

Mapping to this project:
- The features need nose (0), ears (7, 8), shoulders (11, 12), hips (23, 24), knees (25, 26) and ankles (27, 28). Quality groups also use elbows and wrists (`phase1_mediapipe_pose/config.py`). All of these exist in COCO-17.
- Lost: heels/foot index (29–32, used only for labels).
- Lost: MediaPipe's separate `visibility` and `presence`. `pose_diagnostics.py` grades on both; COCO models give one score per keypoint.
- Single-stage YOLO-pose finds all people in one pass. That could help multi-person FPS, since MediaPipe's landmark model runs once per person (PROGRESS.md: ~28 FPS with 1 pose vs ~10–14 FPS with 1–2 people). This is **unverified** for the Pi.
- **Cost:** every threshold and the dataset results (79/88 held-out falls, PATH_CONFIDENCE 0.84/0.86/0.71) are tied to MediaPipe landmarks. All CSVs would need re-extraction and re-tuning.
- Project history matters here. Another team's YOLO+LSTM ONNX model ran at 3–5 FPS on the laptop CPU with 15/15 false detections on our runs (PROGRESS.md, Known issues). That was a different model, but it is a warning.

### 3.6 Option (d): hybrid
- **Python owns pose, Rust owns logic (in-process):** build the features, tracker and detector as a Rust extension with PyO3 + maturin. maturin builds wheels for Windows/Linux/macOS, and PyO3 supports CPython 3.9+ [S23]. Python keeps `cv2`, picamera2 and MediaPipe. This is easy to A/B test inside the current `main.py`.
- **Rust owns the app, Python owns pose (embedded):** PyO3 can also embed Python ("Python from Rust": `py.import`, call functions) [S23b]. This drags the Python runtime onto the Pi anyway.
- **IPC:** a Python pose process sends landmarks as JSON lines or msgpack over a pipe or socket to a Rust process. It is simple, but adds latency and a second process to supervise (design judgment, no source).
- Given Option 0, the hybrid mainly helps as a **stepping stone**, not as the end state.

---

## 4. Camera capture

**`opencv` crate** [S19]:
- Requires an installed OpenCV 4.x or 5.x plus clang/libclang for binding generation.
- Ubuntu/Debian: `apt install libopencv-dev clang libclang-dev`.
- Windows: `choco install llvm opencv` or `vcpkg install llvm opencv4[contrib,nonfree]`, then set `OPENCV_LINK_LIBS`, `OPENCV_LINK_PATHS` and `OPENCV_INCLUDE_PATHS`.
- Trixie packages OpenCV 4.10 [S31b].
- `videoio::VideoCapture` keeps the current `CAP_DSHOW` / default-backend fallback logic one-to-one.

**`nokhwa`** [S22]:
- Pure-Rust webcam capture with native backends (V4L2 on Linux, MSMF on Windows, AVFoundation on Mac) and an optional OpenCV backend ("may be bugged").
- Good for USB webcams. It lists no libcamera backend.

**Pi Camera Module 3 (CSI):**
- Raspberry Pi's supported stack is libcamera, used by `rpicam-apps` and Picamera2. Raspberry Pi OS uses a fork of libcamera [S29].
- Under libcamera, `/dev/video0` and `/dev/video1` are the raw Unicam CSI-2 receivers, and the ISP has separate nodes [S29b]. A plain V4L2 open of `/dev/video0` from OpenCV or nokhwa is therefore not the documented path (**unverified** in practice).
- The libcamera build docs show a `-Dv4l2=true` option [S29c]. What it provides is not explained there (**unverified**).
- Rust options:
  1. **`libcamera` crate** [S21]: "Experimental Rust bindings", needs libcamera via pkg-config, builds with libcamera v0.4.0–v0.8.0, and has no release schedule tied to libcamera ("breaking changes are likely"). Raspberry Pi provides `libcamera-dev` [S29c]. Whether the Pi fork's version is in the 0.4–0.8 range is **unverified**.
  2. **Pipe from `rpicam-vid`**: it can output uncompressed YUV420 (`--codec yuv420`) or MJPEG [S29d]. Spawn it with `std::process::Command` and read frames from stdout (`-o -`; stdout use is **unverified** in the fetched page). This is robust and avoids FFI.
- Current Python: `camera.py` already wraps picamera2 (RGB888) when available. Same split in Rust: an `enum Camera { OpenCv(..), LibCamera(..) }` chosen at start.

---

## 5. Drawing, video writing, display

- **`opencv` crate:** `imgproc::{line, circle, put_text, rectangle}` cover skeleton, banner and HUD. `videoio::VideoWriter` writes the annotated MP4 (docs.rs) [S19b]. `highgui::{imshow, wait_key}` gives the window and Q/ESC/P/O keys. The code maps line-for-line from `main.py`'s `cv2` calls.
- **Alternatives without OpenCV:** `image` + `imageproc` for drawing, `minifb` for a window, and spawning `ffmpeg` for MP4. That is more pieces for no gain while OpenCV is needed for capture anyway (design judgment).
- On a Pi without a desktop, `imshow` needs a display; keep a headless flag (the current Python has the same constraint).

---

## 6. Features, tracker, state machine, logs (the easy part)

About 1,000 lines of the logic is pure arithmetic over landmark arrays and small histories:
- `feature_engineering.py` (299);
- `fall_classifier.py` (434);
- `person_tracker.py` (177);
- `person_monitor.py` (127).

Python constructs and their Rust equivalents:
- `collections.deque` → `std::collections::VecDeque`;
- `Enum` → `enum FallState`;
- dataclasses → structs;
- `Optional[float]` → `Option<f32>`;
- `time.monotonic()` → `std::time::Instant`;
- `fall_events.json` / `alerts.json` → `#[derive(Serialize)]` + `serde_json`;
- timestamps → `chrono` (both crates in the table).

Tests are already plain asserts (`tests/*.py`), so each ports to `#[test]` functions run by `cargo test`.

**Parity check (strongly recommended):** export the existing per-frame CSVs, or reuse `evaluate.py _replay`, to feed identical feature rows into the Rust `FallDetector`, and diff the states. This is the same check `evaluate.py check_reproduces` already does for Python. It turns "is the port correct?" into a number.

---

## 7. Alerts

- **textbee:** `POST https://api.textbee.dev/api/v1/gateway/send-sms`, header `x-api-key`, JSON `{"recipients": [...], "message": ...}` [S26]. This matches `alert_system._send_textbee`.
- **HTTP client:**
  - `reqwest::blocking` needs the `blocking` feature and "must not be executed within an async runtime" [S28].
  - The app has no async runtime, so blocking calls on a worker thread (`std::thread::spawn`) mirror the current `threading` design.
  - `ureq` is a smaller blocking-only alternative.
- **`.env`:** `dotenvy` is the maintained fork recommended by RUSTSEC-2021-0141 [S24]. Same rule as today: never log the values.
- **Alarm sound:** `rodio` plays through `cpal`. On Linux, ALSA (`libasound2-dev`) is always required, and the README gives aarch64 cross-compile steps (`libasound2-dev:arm64`) [S25]. Cancel/stop maps to a `Sink` stop or an `AtomicBool`.
- The 10 s "I'm OK" window, the 15 min pause and per-ID cooldowns are plain timers and port directly.

---

## 8. Building for Raspberry Pi 5

- **Target:** `aarch64-unknown-linux-gnu` is Tier 1 with host tools ("guaranteed to work", glibc 2.17+) [S27].
- **Native build on the Pi (simplest):**
  - packages: `apt install libopencv-dev clang libclang-dev libasound2-dev libcamera-dev` [S19][S25][S29c];
  - then `cargo build --release`;
  - provide `libmediapipe.so` from the aarch64 wheel (Section 3.2), or `libonnxruntime` if using ort.
  - Build time and RAM for the `opencv` crate's binding generation on a Pi are **unverified**.
- **Cross-compiling with `cross`:**
  - needs Docker 20.10+ or Podman 3.4+;
  - the README says to install from git (`cargo install cross --git https://github.com/cross-rs/cross`);
  - extra system libraries are added through `pre-build` hooks in `Cross.toml` / `Cargo.toml` metadata [S32].
  - The crates.io release 0.2.5 dates from 2023-02-04.
  - OpenCV, ALSA and libcamera must be present for arm64 inside the image. That is the painful part, especially for `opencv` (binding generation runs clang against the target headers; the crate supports a CMake toolchain file for cross builds [S19]).
- **Native libraries to ship:** `libmediapipe.so` (or `libonnxruntime`), OpenCV shared libraries (from apt), and the `.task` model file. ort's default is static ONNX Runtime, which avoids one of them [S14].

---

## 9. Trade-offs for an FYP

| | Stay in Python | Hybrid (Rust logic via PyO3) | Full Rust (MediaPipe C API) | Full Rust (ONNX model swap) |
|---|---|---|---|---|
| Same landmarks and thresholds | yes | yes | yes | **no**: re-tune everything |
| Effort | none | low–medium | medium–high | high |
| Main risk | Pi FPS (not yet measured) | build/packaging of the extension on Pi | C API is undocumented, ABI changes [S7]; aarch64 lib unverified | accuracy and false alarms change; AGPL (YOLO) |
| FPS gain | baseline | small (glue only) | small–moderate (glue + no interpreter) **unverified** | depends on model; could help multi-person **unverified** |
| What is lost | nothing | nothing | nothing (smoothing already off with `NUM_POSES = 5` [S2]) | MediaPipe tracking, visibility + presence, heels/feet, all dataset results |

**Where time goes.** Inference is native C++ in every option. Python calls `libmediapipe` [S5], and ONNX Runtime and TFLite are C++. What changes is only the Python per-frame overhead. Nobody has measured how big that is for this pipeline. **Measure first:**
1. Add timing around `detect_for_video` vs everything else in `main.py` on the laptop.
2. Run the same on the Pi 5.

If inference is above roughly 80% of frame time, Rust cannot fix FPS. Fewer `NUM_POSES`, a smaller input resolution or skipping frames will matter more.

**What would actually help on the Pi** (independent of language; known from project notes, not sources):
- per-second instead of per-frame velocity;
- limiting `NUM_POSES`;
- a side-on camera at chest height.

### Recommended path and phased plan

**Phase 0: measure (Python, 1 day).** Profile per-frame time split on the laptop and the Pi 5.

**Phase 1: Rust logic crate + parity (about 1–2 weeks, unverified estimate).**

| Python file | Rust module | Crates |
|---|---|---|
| `phase1_mediapipe_pose/config.py` | `config.rs` (`const`s) | none |
| `phase1_mediapipe_pose/pose_diagnostics.py` | `quality.rs` | none |
| `phase2_feature_extraction/feature_engineering.py` | `features.rs` | none |
| `phase5_fall_detection_system/fall_classifier.py` | `detector.rs` | none |
| `phase5_fall_detection_system/person_tracker.py` | `tracker.rs` | none |
| `phase5_fall_detection_system/person_monitor.py` | `monitor.rs` | none |
| `phase5_fall_detection_system/tests/*.py` | `#[cfg(test)]` / `tests/` | none |
| (new) parity test | `tests/replay.rs` | `csv`, `serde` |

Optionally expose `PersonMonitor.update` through PyO3 and switch `main.py` to it behind a flag.

**Phase 2: native app (if still wanted).**

| Python file | Rust module | Crates |
|---|---|---|
| `phase1_mediapipe_pose/pose_detector.py` | `pose.rs` (FFI to `libmediapipe`) | `bindgen`/`libloading`, or `mediapipe` crate + pose PR |
| `phase1_mediapipe_pose/camera.py` | `camera.rs` | `opencv` (laptop/USB); `libcamera` or `rpicam-vid` pipe (Pi) |
| `phase5_fall_detection_system/alert_system.py` | `alerts.rs` | `ureq` or `reqwest` (blocking), `dotenvy`, `rodio`, `serde_json`, `chrono` |
| `phase5_fall_detection_system/main.py` | `main.rs` (loop, drawing, keys, MP4, JSON) | `opencv` (imgproc, highgui, videoio), `serde_json` |
| `phase1_mediapipe_pose/main.py` | `bin/pose_viewer.rs` | as above |

**Stays in Python:** `phase3_dataset_preparation/prepare_dataset.py`, `phase4_model_training/*` and `datasets/*.py`. These are offline tooling, and porting them adds nothing to the device.

**Phase 3: Pi build and measurement.** Build natively on the Pi 5 and compare FPS and CPU against the Python run on the same clips.

---

## 10. Open questions and risks

1. Does the `manylinux_2_28_aarch64` wheel of mediapipe 1.2.3 contain `libmediapipe.so`, and does it run on Raspberry Pi OS Trixie? (**unverified**; check before any Phase 2 work.)
2. Is the MediaPipe Tasks C API intended as a stable public interface? It is undocumented in the guides, and nikicat documents a breaking layout change [S7].
3. Pi 5 FPS of the current Python pipeline: not measured (PROGRESS.md). Without it, the speed case for Rust is speculation.
4. Is the Pi's libcamera fork version inside the `libcamera` crate's supported range (v0.4.0–v0.8.0) [S21]? (**unverified**)
5. `opencv` crate builds on the Pi: memory and time for clang-based binding generation (**unverified**).
6. FYP scope: a port adds no detection accuracy. Accuracy work (own-camera recordings, false-alarm hour, Pi deployment) is still open in PROGRESS.md Next steps and matters more for the assessment.
7. Licensing if a model is swapped: Ultralytics AGPL-3.0 [S15].

---

## Sources

- [S1] Google AI Edge, Pose landmarker task guide (platforms, bundle, inputs, 33 landmarks, options; updated 2026-11-20): https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
- [S2] MediaPipe source, `pose_landmarker_graph.cc` (tflite names, DENSIFY comment, tracking skips detector, smoothing only for 1 pose): https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/pose_landmarker/pose_landmarker_graph.cc
- [S3] MediaPipe releases (v1.2.3, 2026-11-11): https://github.com/google-ai-edge/mediapipe/releases
- [S4] MediaPipe C API, pose landmarker header: https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/c/vision/pose_landmarker/pose_landmarker.h ; C API vision task list: https://github.com/google-ai-edge/mediapipe/tree/master/mediapipe/tasks/c/vision
- [S4b] MediaPipe C API image header: https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/c/vision/core/image.h
- [S5] MediaPipe Python, `pose_landmarker.py` (ctypes) and `mediapipe_c_bindings.py` (CDLL loading): https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/pose_landmarker.py , https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/core/mediapipe_c_bindings.py
- [S6] PyPI JSON for mediapipe 1.2.3 / 1.2.0 / 0.10.35 (wheel platforms): https://pypi.org/pypi/mediapipe/1.2.3/json , https://pypi.org/pypi/mediapipe/0.10.35/json
- [S7] nikicat/mediapipe-rs README (`mediapipe` crate): https://github.com/nikicat/mediapipe-rs
- [S8] MediaPipe source, `pose_detector_graph.cc` (anchors, NMS, letterbox): https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/pose_detector/pose_detector_graph.cc
- [S9] MediaPipe source, `pose_landmarks_detector_graph.cc` (39 landmarks, heatmap refine, projection, smoothing params): https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/pose_landmarker/pose_landmarks_detector_graph.cc
- [S10] boncheolgu/tflite-rs: https://github.com/boncheolgu/tflite-rs ; crates.io: https://crates.io/crates/tflite
- [S11] sonos/tract README: https://github.com/sonos/tract
- [S12] VoysAI/tflitec-rs README: https://github.com/VoysAI/tflitec-rs
- [S13] pykeio/ort README: https://github.com/pykeio/ort
- [S14] ort docs, Prebuilt binaries: https://ort.pyke.io/misc/prebuilt-binaries ; [S14b] `dist.tsv`: https://github.com/pykeio/ort/blob/main/ort-sys/build/download/dist.tsv ; [S14c] Linking (`load-dynamic`): https://ort.pyke.io/setup/linking
- [S15] ultralytics/inference README (Rust YOLO, AGPL-3.0): https://github.com/ultralytics/inference
- [S16] jamjamjon/usls README: https://github.com/jamjamjon/usls
- [S17] Ultralytics pose task docs (17 COCO keypoints): https://docs.ultralytics.com/tasks/pose/
- [S18] TensorFlow MoveNet tutorial (17 keypoints, Lightning/Thunder): https://www.tensorflow.org/hub/tutorials/movenet
- [S19] twistedfall/opencv-rust README and INSTALL: https://github.com/twistedfall/opencv-rust , https://github.com/twistedfall/opencv-rust/blob/master/INSTALL.md ; [S19b] `VideoWriter` docs: https://docs.rs/opencv/latest/opencv/videoio/struct.VideoWriter.html
- [S20] huggingface/candle README (candle-onnx): https://github.com/huggingface/candle
- [S21] lit-robotics/libcamera-rs README: https://github.com/lit-robotics/libcamera-rs
- [S22] l1npengtul/nokhwa README: https://github.com/l1npengtul/nokhwa
- [S23] PyO3 README: https://github.com/PyO3/pyo3 ; maturin README: https://github.com/PyO3/maturin ; [S23b] PyO3 guide, Python from Rust: https://pyo3.rs/main/python-from-rust.html
- [S24] allan2/dotenvy README: https://github.com/allan2/dotenvy
- [S25] RustAudio/rodio README: https://github.com/RustAudio/rodio
- [S26] vernu/textbee README (send-sms endpoint, `x-api-key`) and docs: https://github.com/vernu/textbee , https://textbee.dev/docs
- [S27] Rust platform support (aarch64-unknown-linux-gnu Tier 1): https://doc.rust-lang.org/nightly/rustc/platform-support.html
- [S28] reqwest `blocking` module docs: https://docs.rs/reqwest/latest/reqwest/blocking/index.html
- [S29] Raspberry Pi docs source, rpicam-apps intro (libcamera fork): https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/accessories/camera/rpicam-apps-intro.adoc ; [S29b] V4L2 device nodes: https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/accessories/camera/v4l2.adoc ; [S29c] building libcamera/rpicam-apps: https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/accessories/camera/rpicam-apps-building.adoc ; [S29d] rpicam-vid (yuv420/mjpeg): https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/accessories/camera/rpicam-vid.adoc ; Picamera2: https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/accessories/camera/libcamera-python.adoc
- [S30] Raspberry Pi OS introduction (based on Debian Trixie): https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/computers/os/rpi-os-introduction.adoc
- [S31] Debian sources API, glibc (trixie 2.41, bookworm 2.36): https://sources.debian.org/api/src/glibc/ ; [S31b] opencv (trixie 4.10.0) and onnxruntime (trixie 1.21.0): https://sources.debian.org/api/src/opencv/ , https://sources.debian.org/api/src/onnxruntime/
- [S32] cross-rs/cross README: https://github.com/cross-rs/cross
- [S33] onnx/tensorflow-onnx README (`--tflite`): https://github.com/onnx/tensorflow-onnx
- Crate versions/dates: crates.io API, e.g. https://crates.io/api/v1/crates/ort/versions (queried 2026-11-29).
- Project facts (FPS, thresholds, results): `PROGRESS.md`, `CODEGRAPH.md`, `phase1_mediapipe_pose/config.py` in this repo.
