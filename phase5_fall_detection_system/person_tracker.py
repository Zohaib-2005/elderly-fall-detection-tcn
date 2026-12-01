"""Light multi-person tracker: gives each skeleton a stable anonymous ID.

MediaPipe returns up to NUM_POSES skeletons per frame in no fixed order. This
matches them to the people seen in earlier frames by centre distance divided
by body size (greedy, closest pair first). Size is max(width, height), so a
person whose box goes from tall to wide during a fall keeps their ID.

A second pass gives skeletons still unmatched to IDs still unmatched within
relink_dist body sizes (closest first). MediaPipe often loses a person for
0.5-3 s during the fast part of a fall and finds them again lying somewhere
else; this keeps their ID (and their fall history) instead of starting over.

IDs start at 1, only increase and are never reused within a run. A person not
seen for more than max_lost_s is dropped. No re-identification beyond that:
someone who leaves for longer gets a new ID. Pure Python, no extra dependencies.

shown_numbers() maps the internal IDs to the numbers people see (P1, P2, ...):
1..N in arrival order, closing up when someone is dropped, so a person alone in
the room is P1 however many IDs were used. While anyone is down (hold_ids not
empty) the numbers do not close up, so the number in an alert SMS stays the one
on screen; newcomers then still go to the end. Internal IDs keep keying all
per-person state (detector, alerts, clips).

suppress_duplicates removes a second skeleton MediaPipe sometimes returns for
the same body (live run 2026-11-27: one box 75-99% inside the other; one such
phantom reached FALLEN).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

from phase1_mediapipe_pose.config import (
    DUPLICATE_OVERLAP,
    TRACK_MAX_LOST_DOWN_S,
    TRACK_MAX_LOST_S,
    TRACK_MAX_MATCH_DIST,
    TRACK_RELINK_DIST,
)

Box = tuple  # (x1, y1, x2, y2) in normalised 0-1 image coordinates


def skeleton_box(landmarks, min_visibility=0.5):
    """Box around landmarks with visibility >= min_visibility.

    Falls back to all landmarks when fewer than 2 are visible enough.
    Returns None for an empty list.
    """
    if not landmarks:
        return None
    points = [p for p in landmarks if (getattr(p, "visibility", 1.0) or 0.0) >= min_visibility]
    if len(points) < 2:
        points = list(landmarks)
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def suppress_duplicates(boxes, scores, min_overlap=DUPLICATE_OVERLAP):
    """Return boxes with duplicates replaced by None.

    Two boxes are the same body when their intersection covers at least
    min_overlap of the smaller box; the one with the higher score (mean
    landmark visibility) is kept. None boxes are passed through.
    """
    out = list(boxes)
    order = sorted((i for i, b in enumerate(boxes) if b is not None), key=lambda i: -scores[i])
    kept = []
    for i in order:
        b = boxes[i]
        if any(_overlap_of_smaller(b, boxes[k]) >= min_overlap for k in kept):
            out[i] = None
        else:
            kept.append(i)
    return out


def _overlap_of_smaller(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / smaller if smaller > 0 else 0.0


def _centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _size(box):
    return max(box[2] - box[0], box[3] - box[1], 1e-6)


class _Track:
    __slots__ = ("track_id", "box", "last_seen", "vx", "vy")

    def __init__(self, track_id, box, now_s):
        self.track_id = track_id
        self.box = box
        self.last_seen = now_s
        self.vx = 0.0  # centre velocity, image widths/heights per second (smoothed)
        self.vy = 0.0

    def predicted_centre(self, now_s):
        """Constant-velocity guess, so two people walking past each other don't swap IDs."""
        cx, cy = _centre(self.box)
        dt = min(max(now_s - self.last_seen, 0.0), 0.5)  # don't extrapolate far over gaps
        return cx + self.vx * dt, cy + self.vy * dt

    def move_to(self, box, now_s):
        dt = now_s - self.last_seen
        if dt > 0:
            (ox, oy), (nx, ny) = _centre(self.box), _centre(box)
            self.vx = 0.5 * self.vx + 0.5 * (nx - ox) / dt
            self.vy = 0.5 * self.vy + 0.5 * (ny - oy) / dt
        self.box = box
        self.last_seen = now_s


class PersonTracker:
    def __init__(self, max_lost_s=TRACK_MAX_LOST_S, max_match_dist=TRACK_MAX_MATCH_DIST,
                 max_lost_down_s=TRACK_MAX_LOST_DOWN_S, relink_dist=TRACK_RELINK_DIST):
        self.max_lost_s = max_lost_s
        self.relink_dist = relink_dist
        self.max_lost_down_s = max_lost_down_s
        self.max_match_dist = max_match_dist
        self._tracks = {}
        self._next_id = 1
        self.dropped = []
        self._order = []  # internal IDs in arrival order; None = freed slot kept while someone is down

    @property
    def active_ids(self):
        return sorted(self._tracks)

    def update(self, boxes, now_s, hold_ids=()):
        """Return one ID per box (None for a None box).

        hold_ids: IDs of people currently down; they are kept for
        max_lost_down_s instead of max_lost_s while not detected, because
        MediaPipe often loses people lying on the floor.
        """
        ids = [None] * len(boxes)

        candidates = []
        for bi, box in enumerate(boxes):
            if box is None:
                continue
            cx, cy = _centre(box)
            for track in self._tracks.values():
                tx, ty = track.predicted_centre(now_s)
                cost = math.hypot(cx - tx, cy - ty) / max(_size(track.box), _size(box))
                if cost <= self.relink_dist:
                    candidates.append((cost, bi, track.track_id))
        candidates.sort()

        # Pass 1: normal matching. Pass 2: leftovers relink over a larger distance.
        used_tracks = set()
        for limit in (self.max_match_dist, self.relink_dist):
            for cost, bi, tid in candidates:
                if cost > limit or ids[bi] is not None or tid in used_tracks:
                    continue
                ids[bi] = tid
                used_tracks.add(tid)
                self._tracks[tid].move_to(boxes[bi], now_s)

        for bi, box in enumerate(boxes):
            if box is not None and ids[bi] is None:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _Track(tid, box, now_s)
                self._order.append(tid)
                ids[bi] = tid

        hold = set(hold_ids)
        self.dropped = sorted(
            tid for tid, t in self._tracks.items()
            if now_s - t.last_seen > (self.max_lost_down_s if tid in hold else self.max_lost_s)
        )
        for tid in self.dropped:
            del self._tracks[tid]
        self._order = [None if tid in self.dropped else tid for tid in self._order]
        if not hold:
            self._order = [tid for tid in self._order if tid is not None]
        return ids

    def shown_numbers(self):
        """{internal track ID: number shown to people (1, 2, ...)} for active IDs."""
        return {tid: n + 1 for n, tid in enumerate(self._order) if tid is not None}
