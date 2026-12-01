"""Tests for ClipRecorder: short fall clips with pre-roll, end rules, cap and clips.json."""

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from phase5_fall_detection_system.clip_recorder import ClipRecorder
from phase5_fall_detection_system.fall_classifier import FallState

N, F, D = FallState.NORMAL, FallState.FALLING, FallState.FALLEN
FPS = 10


class FakeWriter:
    def __init__(self, path, fps, size):
        self.path, self.fps, self.size = path, fps, size
        self.frames = []  # frame payloads (we pass the timestamp as a marker)
        self.released = False

    def write(self, frame):
        self.frames.append(float(frame[0, 0, 0]) if frame.dtype == np.float64 else frame)

    def release(self):
        self.released = True


def make(clips_dir=None):
    writers = []

    def factory(path, fps, size):
        w = FakeWriter(path, fps, size)
        writers.append(w)
        return w

    if clips_dir is None:
        clips_dir = Path(tempfile.mkdtemp()) / "clips"
    return ClipRecorder(clips_dir, writer_factory=factory), writers


def frame_at(t):
    """Tiny frame whose first pixel stores t so tests can see which frames were written."""
    f = np.zeros((4, 6, 3), dtype=np.float64)
    f[0, 0, 0] = t
    return f


def run(rec, schedule, until):
    """schedule(t) -> states dict; feeds 10 fps frames from t=0 to `until` (exclusive)."""
    for i in range(int(round(until * FPS))):
        t = 1000.0 + i / FPS  # epoch-like offset
        rec.add(frame_at(t), t, schedule(t - 1000.0), FPS)


def rel(x):
    return x - 1000.0


def test_no_fall_writes_nothing():
    rec, writers = make()
    run(rec, lambda t: {1: N}, 20)
    rec.close(1020.0)
    assert writers == [] and rec.clips == []
    assert not rec.clips_dir.exists()  # created lazily
    assert not (rec.clips_dir.parent / "clips.json").exists()


def test_preroll_3s_written_first():
    rec, writers = make()
    run(rec, lambda t: {1: F if t >= 10 - 1e-9 else N}, 11)
    rec.flush()
    assert len(writers) == 1
    first = rel(writers[0].frames[0])
    assert abs(first - 7.0) < 0.11, first
    assert writers[0].fps == FPS and writers[0].size == (6, 4)


def test_ends_3s_after_fallen():
    rec, writers = make()
    run(rec, lambda t: {1: N if t < 10 - 1e-9 else (F if t < 11 - 1e-9 else D)}, 30)
    rec.flush()
    assert len(rec.clips) == 1
    end = rel(rec.clips[0]["end"])
    assert 14 - 1e-6 <= end < 14.2, end
    assert writers[0].released
    assert rel(writers[0].frames[-1]) == end


def test_falling_back_to_normal_ends_3s_after():
    rec, _ = make()
    run(rec, lambda t: {1: F if 10 - 1e-9 <= t < 12 - 1e-9 else N}, 30)
    rec.flush()
    assert len(rec.clips) == 1
    end = rel(rec.clips[0]["end"])
    assert 15 - 1e-6 <= end < 15.2, end


def test_cap_15s():
    rec, _ = make()
    run(rec, lambda t: {1: F if t >= 10 - 1e-9 else N}, 40)
    rec.flush()
    assert len(rec.clips) == 1
    end = rel(rec.clips[0]["end"])
    assert 25 - 1e-6 <= end < 25.2, end


def test_second_fall_extends_same_clip():
    def sched(t):
        s = {1: D if t >= 10 - 1e-9 else N}
        if t >= 13 - 1e-9:
            s[2] = D
        elif t >= 12.5 - 1e-9:
            s[2] = F
        else:
            s[2] = N
        return s

    rec, writers = make()
    run(rec, sched, 30)
    rec.flush()
    assert len(rec.clips) == 1 and len(writers) == 1
    assert rec.clips[0]["track_ids"] == [1, 2]
    end = rel(rec.clips[0]["end"])
    assert 16 - 1e-6 <= end < 16.2, end


def test_clips_json_written():
    rec, _ = make()
    run(rec, lambda t: {3: F if 5 - 1e-9 <= t < 6 - 1e-9 or 20 - 1e-9 <= t < 21 - 1e-9 else N}, 30)
    rec.flush()
    path = rec.clips_dir.parent / "clips.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == rec.clips and len(data) == 2
    c = data[0]
    assert set(c) == {"file", "start", "end", "start_iso", "track_ids"}
    assert c["file"].startswith("clip_") and c["file"].endswith(".webm")
    assert c["track_ids"] == [3]
    assert abs(rel(c["start"]) - 2.0) < 0.11  # pre-roll from t=5
    assert "T" in c["start_iso"]
    assert data[0]["file"] != data[1]["file"]


def test_same_second_name_gets_suffix():
    rec, _ = make()
    # two falls within the same wall-clock second would collide; force by reusing t
    rec.add(frame_at(0), 5000.0, {1: F}, FPS)
    rec.close(5000.0)
    rec.add(frame_at(0), 5000.0, {1: N}, FPS)
    rec.add(frame_at(0), 5000.0, {1: F}, FPS)
    rec.close(5000.0)
    names = [c["file"] for c in rec.clips]
    assert names[1] == names[0].replace(".webm", "_2.webm"), names


def test_close_finishes_open_clip():
    rec, writers = make()
    run(rec, lambda t: {1: F if t >= 10 - 1e-9 else N}, 12)
    assert rec.clips == []
    rec.close(1012.0)
    assert len(rec.clips) == 1 and writers[0].released
    assert rec.clips[0]["end"] == 1012.0
    assert (rec.clips_dir.parent / "clips.json").exists()
    rec.close(1013.0)  # nothing open: no-op
    assert len(rec.clips) == 1


def test_writer_fps_clamped():
    rec, writers = make()
    rec.add(frame_at(0), 100.0, {1: F}, 2.0)
    rec.close(100.0)
    rec.add(frame_at(0), 200.0, {1: N}, 60.0)
    rec.add(frame_at(0), 200.1, {1: F}, 60.0)
    rec.flush()
    assert writers[0].fps == 5 and writers[1].fps == 30


def test_writer_not_opened_records_no_clip():
    class ClosedWriter(FakeWriter):
        def isOpened(self):
            return False

    clips_dir = Path(tempfile.mkdtemp()) / "clips"
    rec = ClipRecorder(clips_dir, writer_factory=ClosedWriter)
    run(rec, lambda t: {1: F if 10 - 1e-9 <= t < 11 - 1e-9 else N}, 20)
    rec.close(1020.0)
    assert rec.clips == []
    assert not (clips_dir.parent / "clips.json").exists()


def test_preroll_frames_are_copies():
    rec, writers = make()
    f = frame_at(1000.0)
    rec.add(f, 1000.0, {1: N}, FPS)
    f[0, 0, 0] = 999.0  # caller reuses / draws on its array
    rec.add(frame_at(1000.1), 1000.1, {1: F}, FPS)
    rec.flush()
    assert writers[0].frames[0] == 1000.0, writers[0].frames[0]


def test_clips_json_has_no_leftover_tmp():
    rec, _ = make()
    run(rec, lambda t: {1: F if 5 - 1e-9 <= t < 6 - 1e-9 else N}, 12)
    rec.flush()
    assert [p.name for p in rec.clips_dir.parent.iterdir() if p.suffix == ".tmp"] == []


def test_real_vp80_writer_writes_file():
    clips_dir = Path(tempfile.mkdtemp()) / "clips"
    rec = ClipRecorder(clips_dir)
    for i in range(20):
        t = 3000.0 + i / FPS
        frame = np.full((120, 160, 3), i * 10, dtype=np.uint8)
        rec.add(frame, t, {1: F if i >= 5 else N}, FPS)
    rec.close(3002.0)
    path = clips_dir / rec.clips[0]["file"]
    assert path.exists() and path.stat().st_size > 0, path


def test_add_returns_fast_with_slow_writer():
    """Encoding runs off the detection thread: opening a clip (3 s pre-roll) and every
    frame after it return at once even if each write takes 50 ms."""
    class SlowWriter(FakeWriter):
        def write(self, frame):
            time.sleep(0.05)
            super().write(frame)

    clips_dir = Path(tempfile.mkdtemp()) / "clips"
    rec = ClipRecorder(clips_dir, writer_factory=SlowWriter)
    worst = 0.0
    for i in range(50):
        t = 1000.0 + i / FPS
        start = time.perf_counter()
        rec.add(frame_at(t), t, {1: F if i >= 35 else N}, FPS)
        worst = max(worst, time.perf_counter() - start)
    assert worst < 0.02, worst
    rec.close(1005.0)  # waits for the writer thread
    assert len(rec.clips) == 1 and (clips_dir.parent / "clips.json").exists()


def test_writer_error_is_logged_not_raised():
    class BrokenWriter(FakeWriter):
        def write(self, frame):
            raise OSError("disk full")

    clips_dir = Path(tempfile.mkdtemp()) / "clips"
    rec = ClipRecorder(clips_dir, writer_factory=BrokenWriter)
    run(rec, lambda t: {1: F if t >= 10 - 1e-9 else N}, 12)
    rec.close(1012.0)  # no exception reaches the caller


def test_clip_track_ids_use_labels():
    rec, _ = make()
    for i in range(int(round(12 * FPS))):
        t = 1000.0 + i / FPS
        state = D if 5 - 1e-9 <= t - 1000.0 < 6 - 1e-9 else N
        rec.add(frame_at(t), t, {7: state}, FPS, labels={7: 1})
    rec.flush()
    assert [c["track_ids"] for c in rec.clips] == [[1]], rec.clips


def main():
    tests = [
        test_clip_track_ids_use_labels,
        test_no_fall_writes_nothing,
        test_preroll_3s_written_first,
        test_ends_3s_after_fallen,
        test_falling_back_to_normal_ends_3s_after,
        test_cap_15s,
        test_second_fall_extends_same_clip,
        test_clips_json_written,
        test_same_second_name_gets_suffix,
        test_close_finishes_open_clip,
        test_writer_fps_clamped,
        test_writer_not_opened_records_no_clip,
        test_preroll_frames_are_copies,
        test_clips_json_has_no_leftover_tmp,
        test_real_vp80_writer_writes_file,
        test_add_returns_fast_with_slow_writer,
        test_writer_error_is_logged_not_raised,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} clip recorder tests passed.")


if __name__ == "__main__":
    main()
