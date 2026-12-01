"""Records short fall clips instead of the whole run.

Rules: a ring buffer keeps the last `pre_s` seconds of frames. A clip opens
when any track enters FALLING/FALLEN (its previous state was not down) and
starts with the buffered frames. While open, `end_at = t + post_s` when a
track enters FALLEN; when nobody is down, `end_at = t + post_s` is set once.
A track going down again clears `end_at`. The clip closes at `t >= end_at`
or after `max_s` seconds. Every closed clip is appended to `clips` and the
whole list is rewritten to `clips_dir.parent / "clips.json"`.

These rules are decided in add() on the caller's (detection) thread; the VP8
encoding runs on a background writer thread fed by a queue, so add() only
copies the frame and enqueues it. A clip appears in `clips` / clips.json when
the writer thread has finished it. close(t) ends the open clip and waits (up to
`close_wait_s`) for the writer. Writer errors are logged, never raised.
"""

import json
import os
import queue
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2

from phase5_fall_detection_system.fall_classifier import FallState

CLIP_FOURCC = "VP80"
CLIP_EXT = ".webm"
DOWN = (FallState.FALLING, FallState.FALLEN)


class ClipRecorder:
    def __init__(self, clips_dir: Path, pre_s=3.0, post_s=3.0, max_s=15.0,
                 fourcc=CLIP_FOURCC, ext=CLIP_EXT, writer_factory=None, close_wait_s=10.0):
        self.clips_dir = Path(clips_dir)
        self.pre_s, self.post_s, self.max_s = pre_s, post_s, max_s
        self.ext = ext
        self.close_wait_s = close_wait_s
        self.writer_factory = writer_factory or (
            lambda path, fps, size: cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size))
        self.clips: list[dict] = []  # finished clips, appended by the writer thread
        self._buffer = deque()  # (t, frame copy)
        self._prev = {}         # track_id -> state from the last add()
        self._names = set()     # clip file names already used in this run
        self._clip = None       # dict being filled while a clip is open (detection thread)
        self._open_t = None
        self._end_at = None
        self._queue = queue.Queue()
        self._thread = None

    def add(self, frame, t: float, states: dict, fps: float, labels: dict | None = None) -> None:
        """states: {track_id: FallState}; labels: {track_id: shown number} for clips.json."""
        copy = frame.copy()  # caller may reuse/draw on its array
        self._buffer.append((t, copy))
        while self._buffer[0][0] < t - self.pre_s:
            self._buffer.popleft()

        entered_down = [i for i, s in states.items() if s in DOWN and self._prev.get(i) not in DOWN]
        entered_fallen = [i for i, s in states.items()
                          if s == FallState.FALLEN and self._prev.get(i) != FallState.FALLEN]
        down = [i for i, s in states.items() if s in DOWN]
        self._prev = dict(states)

        if self._clip is None:
            if not entered_down:
                return
            self._open(copy, t, fps)
        else:
            self._put(("frame", copy))

        self._clip["track_ids"].update((labels or {}).get(i, i) for i in down)
        if entered_down:
            self._end_at = None
        if entered_fallen:
            self._end_at = t + self.post_s
        elif not down and self._end_at is None:
            self._end_at = t + self.post_s

        if (self._end_at is not None and t >= self._end_at) or t - self._open_t >= self.max_s:
            self._finish(t)

    def close(self, t: float) -> None:
        """End the open clip (if any) and wait up to close_wait_s for the writer thread."""
        self._finish(t)
        thread = self._thread
        if thread is None:
            return
        self._put(None)  # stop after everything queued before it
        thread.join(self.close_wait_s)
        if thread.is_alive():
            print(f"[clip] writer still busy {self.close_wait_s:.0f} s after close")
        else:
            self._thread = None

    def flush(self, timeout=10.0) -> bool:
        """Wait until everything queued so far is written. False on timeout."""
        if self._thread is None:
            return True
        done = threading.Event()
        self._put(("flush", done))
        return done.wait(timeout)

    # ---- detection thread ---------------------------------------------------
    def _open(self, frame, t, fps):
        base = "clip_" + datetime.fromtimestamp(t).strftime("%H%M%S")
        name, n = base + self.ext, 1
        while name in self._names or (self.clips_dir / name).exists():
            n += 1
            name = f"{base}_{n}{self.ext}"
        self._names.add(name)
        h, w = frame.shape[:2]
        start = self._buffer[0][0]
        self._clip = {"file": name, "start": start, "end": None,
                      "start_iso": datetime.fromtimestamp(start).isoformat(timespec="seconds"),
                      "track_ids": set()}
        self._open_t = t
        self._end_at = None
        self._put(("open", name, min(max(fps, 5), 30), (w, h), [f for _, f in self._buffer]))

    def _finish(self, t):
        if self._clip is None:
            return
        clip, self._clip = self._clip, None
        clip["end"] = t
        clip["track_ids"] = sorted(clip["track_ids"])
        self._put(("close", clip))

    def _put(self, item):
        if self._thread is None:
            self._thread = threading.Thread(target=self._write_loop, daemon=True)
            self._thread.start()
        self._queue.put(item)

    # ---- writer thread ------------------------------------------------------
    def _write_loop(self):
        writer = None  # None also while a clip whose writer failed to open is "open"
        while True:
            item = self._queue.get()
            if item is None:
                return
            kind = item[0]
            try:
                if kind == "flush":
                    item[1].set()
                elif kind == "open":
                    writer = self._open_writer(*item[1:])
                elif kind == "frame":
                    if writer is not None:
                        writer.write(item[1])
                elif kind == "close":
                    if writer is not None:
                        w, writer = writer, None
                        w.release()
                        self._save(item[1])
            except Exception as exc:  # a broken clip must never stop detection
                print(f"[clip] {kind} failed: {exc}")
                if kind != "frame":
                    writer = None

    def _open_writer(self, name, fps, size, frames):
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        writer = self.writer_factory(self.clips_dir / name, fps, size)
        if hasattr(writer, "isOpened") and not writer.isOpened():
            print(f"[clip] could not open video writer for {name}; clip skipped")
            return None
        for f in frames:
            writer.write(f)
        return writer

    def _save(self, clip):
        self.clips.append(clip)
        path = self.clips_dir.parent / "clips.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.clips, indent=2), encoding="utf-8")
        os.replace(tmp, path)  # readers never see a half-written file
