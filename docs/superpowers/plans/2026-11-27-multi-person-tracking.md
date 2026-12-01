# Multi-person Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The live detector watches up to 5 people, gives each a stable anonymous ID, detects falls per person, and alerts with room name, faller ID and number of people down.

**Architecture:** MediaPipe returns up to 5 skeletons per frame. A pure-Python `PersonTracker` matches them to IDs by size-normalised centre distance. A `PersonMonitor` owns one `RealtimeFeatureCalculator` + `FallDetector` per ID and returns per-person results to `main.py`, which draws them and feeds a per-ID `AlertManager`.

**Tech Stack:** Python 3.14 (system `python`), OpenCV, MediaPipe Tasks. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-27-multi-person-tracking-design.md`

## Global Constraints

- No new dependencies (must stay Pi-friendly). Do not add scipy/torch/ultralytics.
- Max people: `NUM_POSES = 5`.
- IDs are anonymous integers, start at 1, increase, never reused within a run; shown as `P<id>`.
- A track unseen for more than `TRACK_MAX_LOST_S = 1.0` seconds is dropped; until then it keeps its ID and fall state.
- Matching uses centre distance divided by body size, never box overlap alone.
- Alert cooldown is per ID (60 s default unchanged). Credentials stay in env vars; dry-run unchanged.
- Pass real capture time (seconds) to `FallDetector.process_frame(timestamp=...)`.
- Do not change fall thresholds in `fall_classifier.py`.
- Tests are plain functions with asserts called from `main()` (project convention, no pytest). Run from the project root.
- No git repo: there are no commit steps. After the last task update `PROGRESS.md` and `CODEGRAPH.md` (project rule).

## Review Focus

1. **Person briefly not detected (0 skeletons for < 1 s) then reappears** → same ID, fall state kept. Test in Task 1 (`test_short_gap_keeps_id`) and Task 2 (`test_lost_fallen_person_still_counted_down`).
2. **Two people walk past each other** → each keeps their ID (no swap when they are not on top of each other). Test in Task 1 (`test_two_people_crossing_keep_ids`).
3. **Skeleton with every landmark low-visibility** → box built from all landmarks, no crash; empty landmark list → ignored. Test in Task 1 (`test_skeleton_box_fallbacks`).
4. **Same person "falls" twice within 60 s while another person falls once** → second alert for the first person suppressed, the other person's alert still fires. Test in Task 3 (`test_cooldown_is_per_person`).
5. **Two people fall in the same frames** → both reach FALLING/FALLEN independently and the alert lists both as down. Tests in Task 2 (`test_two_people_fall_together`) and Task 3 (`test_alert_lists_people_down`).

---

### Task 1: Tracker

**Files:**
- Create: `phase5_fall_detection_system/person_tracker.py`
- Modify: `phase1_mediapipe_pose/config.py` (line 17 `NUM_POSES = 1` → `5`; add `CAMERA_NAME = "Room 1"`, `TRACK_MAX_LOST_S = 1.0`, `TRACK_MAX_MATCH_DIST = 1.0`)
- Test: `phase5_fall_detection_system/tests/test_person_tracker.py`

**Interfaces:**
- Produces:
  - `Box = tuple[float, float, float, float]` — `(x1, y1, x2, y2)` in normalised 0–1 image coords.
  - `skeleton_box(landmarks, min_visibility: float = 0.5) -> Box | None` — box of landmarks with `visibility >= min_visibility`; if fewer than 2 qualify, use all landmarks; `None` for an empty list.
  - `class PersonTracker(max_lost_s: float = TRACK_MAX_LOST_S, max_match_dist: float = TRACK_MAX_MATCH_DIST)`
    - `update(boxes: list[Box | None], now_s: float) -> list[int | None]` — one ID per input box (`None` for a `None` box).
    - `dropped: list[int]` — IDs removed during the last `update`.
    - `active_ids: list[int]` — IDs currently kept (seen or within the lost window).

- [ ] **Step 1: Write the failing tests** (`test_person_tracker.py`, same header/`sys.path` style as `test_fall_classifier.py`, `main()` calls all tests and prints PASS)

```python
def box(cx, cy, w, h): return (cx - w/2, cy - h/2, cx + w/2, cy + h/2)

def test_new_people_get_increasing_ids():
    t = PersonTracker()
    assert t.update([box(.2,.5,.1,.4), box(.7,.5,.1,.4)], 0.0) == [1, 2]

def test_ids_stable_while_walking():
    t = PersonTracker(); t.update([box(.2,.5,.1,.4), box(.7,.5,.1,.4)], 0.0)
    for i in range(1, 20):
        ids = t.update([box(.7 - .005*i,.5,.1,.4), box(.2 + .005*i,.5,.1,.4)], i*0.05)
        assert ids == [2, 1]          # input order swapped, IDs follow the people

def test_id_kept_through_fall():  # tall box -> wide box near the floor within 0.5 s
    t = PersonTracker(); t.update([box(.5,.5,.12,.45)], 0.0)
    for i, (cy, w, h) in enumerate([(.55,.2,.35),(.62,.3,.25),(.7,.42,.15),(.74,.45,.12)], 1):
        assert t.update([box(.5,cy,w,h)], i*0.1) == [1]

def test_short_gap_keeps_id():
    t = PersonTracker(); t.update([box(.5,.5,.1,.4)], 0.0)
    assert t.update([], 0.5) == [] and t.active_ids == [1]
    assert t.update([box(.52,.5,.1,.4)], 0.9) == [1]

def test_long_gap_gives_new_id():
    t = PersonTracker(); t.update([box(.5,.5,.1,.4)], 0.0)
    t.update([], 1.2); assert t.dropped == [1] and t.active_ids == []
    assert t.update([box(.5,.5,.1,.4)], 1.3) == [2]

def test_two_people_crossing_keep_ids():
    t = PersonTracker(); t.update([box(.3,.5,.1,.4), box(.7,.5,.1,.4)], 0.0)
    for i in range(1, 8):   # move toward each other, stop 0.1 apart
        assert t.update([box(.3+.02*i,.5,.1,.4), box(.7-.02*i,.5,.1,.4)], i*0.05) == [1, 2]

def test_far_jump_is_new_person():
    t = PersonTracker(); t.update([box(.1,.5,.1,.4)], 0.0)
    assert t.update([box(.1,.5,.1,.4), box(.9,.5,.1,.4)], 0.05) == [1, 2]

def test_skeleton_box_fallbacks():
    L = lambda x, y, v: type("L", (), {"x": x, "y": y, "visibility": v})()
    assert skeleton_box([]) is None
    b = skeleton_box([L(.2,.3,.1), L(.4,.8,.1), L(.3,.5,.1)])   # all low visibility
    assert b == (.2, .3, .4, .8)
    assert PersonTracker().update([None], 0.0) == [None]
```

- [ ] **Step 2: Run and confirm failure**

Run: `python phase5_fall_detection_system\tests\test_person_tracker.py`
Expected: `ModuleNotFoundError: ... person_tracker`

- [ ] **Step 3: Implement `person_tracker.py` and the config constants**

Matching algorithm (greedy, closest first):
```text
size(box) = max(width, height)        # max() so tall->wide keeps a similar size
cost(track, box) = dist(centre(track.box), centre(box)) / max(size(track.box), size(box))
candidates = all (track, box) pairs with cost <= max_match_dist, sorted by cost
take pairs in order, skipping tracks/boxes already used
matched track: box := new box, last_seen := now_s
unmatched non-None box: new track with next id
tracks with now_s - last_seen > max_lost_s: remove, list in dropped
```

- [ ] **Step 4: Run tests, confirm PASS**

Run: `python phase5_fall_detection_system\tests\test_person_tracker.py`
Expected: every test prints PASS, exit code 0.

---

### Task 2: Per-person monitor

**Files:**
- Create: `phase5_fall_detection_system/person_monitor.py`
- Test: `phase5_fall_detection_system/tests/test_person_monitor.py`

**Interfaces:**
- Consumes: `skeleton_box`, `PersonTracker` (Task 1); `RealtimeFeatureCalculator.calculate_features(landmarks, states, elapsed_ms, width, height) -> dict`; `FallDetector.process_frame(body_angle, vertical_velocity, body_aspect_ratio, landmark_quality, timestamp) -> (FallState, float, str)` and `.fallen_duration`; `landmark_state(point)`, `assess_pose(landmarks, states)` from `phase1_mediapipe_pose/pose_diagnostics.py`.
- Produces:
  - `@dataclass PersonResult: track_id: int, landmarks, states: list[str], assessment: dict, box: Box, features: dict, state: FallState, confidence: float, reason: str, fallen_duration: float, entered_falling: bool` (`entered_falling` True only on the frame this ID enters FALLING).
  - `class PersonMonitor(tracker: PersonTracker | None = None)`
    - `update(poses: list, capture_ms: float, width: int, height: int) -> list[PersonResult]` — one result per detected pose (same order as `poses`). Creates a calculator + detector for a new ID; deletes them for IDs in `tracker.dropped`. Passes `timestamp=capture_ms / 1000`.
    - `people_down() -> list[int]` — sorted IDs whose last state is FALLING or FALLEN, **including tracks not detected this frame but still within the lost window**.
    - `active_count: int` — number of tracked IDs.

- [ ] **Step 1: Write the failing tests** (reuse the `MockLandmark` idea from `feature_engineering.py:175`: 33 points with `x, y, visibility`)

Helper in the test file: `skeleton(cx, t)` returns 33 landmarks for a person centred at `cx`; `t=0` upright (nose y .2, hips .55, ankles .9), `t=1` lying near the floor (all key points around y .85, spread horizontally over 0.35 width), linear in between.

```python
def test_independent_people_get_own_detectors():
    m = PersonMonitor()
    r = m.update([skeleton(.25, 0), skeleton(.75, 0)], 0.0, 640, 480)
    assert [p.track_id for p in r] == [1, 2] and m.active_count == 2
    assert len({id(m._people[1].detector), id(m._people[2].detector)}) == 2

def test_standing_people_stay_normal():   # 60 frames at 20 fps
    ...  # every result.state == FallState.NORMAL, people_down() == []

def test_one_falls_other_stands():
    # 20 standing frames, person at .25 goes t 0->1 over 6 frames (0.3 s), then lies 40 frames;
    # person at .75 stays upright throughout. 20 fps timestamps.
    assert m.people_down() == [1]
    assert any(r.entered_falling for r in history_of(1)) and not any(r.entered_falling for r in history_of(2))

def test_two_people_fall_together():
    # same as above but both fall in the same frames
    assert m.people_down() == [1, 2]

def test_lost_fallen_person_still_counted_down():
    # after test_one_falls_other_stands: 10 frames (0.5 s) where only person 2 is passed
    assert 1 in m.people_down()
    # then 15 more frames (total > 1 s) -> ID 1 dropped
    assert 1 not in m.people_down() and 1 not in m._people
```
If the synthetic fall does not reach FALLING with the current thresholds, adjust the synthetic skeleton (faster drop, flatter lying pose), never the thresholds; note the values used in the test docstring.

- [ ] **Step 2: Run and confirm failure**

Run: `python phase5_fall_detection_system\tests\test_person_monitor.py` → `ModuleNotFoundError: ... person_monitor`

- [ ] **Step 3: Implement `person_monitor.py`** (`_people: dict[int, _Person]` holding `calculator`, `detector`, `last_state`)

- [ ] **Step 4: Run tests, confirm PASS**, and re-run `python phase5_fall_detection_system\tests\test_fall_classifier.py` (6/6 still pass).

---

### Task 3: Per-person alerts

**Files:**
- Modify: `phase5_fall_detection_system/alert_system.py` (`AlertManager.__init__` L36, `update` L58, `trigger` L72, `__main__` block)
- Test: `phase5_fall_detection_system/tests/test_alert_system.py`

**Interfaces:**
- Produces:
  - `AlertManager.update(state, confidence=0.0, reason="", track_id: int = 1, people_down: list[int] | None = None) -> bool` — edge-triggered per `track_id` (per-ID previous state and per-ID last-alert time).
  - `AlertManager.trigger(confidence=0.0, reason="", track_id: int = 1, people_down: list[int] | None = None)`; record gains `"track_id"` and `"people_down"`.
  - Message text (exact): `f"FALL ALERT at {self.location}: P{track_id} may have fallen ({when:%Y-%m-%d %H:%M:%S}), confidence {confidence:.0%}. People down: {n} ({ids}). Please check immediately."` where `ids = ", ".join(f"P{i}" for i in people_down)`, and `people_down` defaults to `[track_id]`.

- [ ] **Step 1: Write the failing tests** (create with `alarm_seconds=0`, `log_path=None`, `location="Ward 3"`; make sure TWILIO env vars are unset so it is dry-run; after each update `time.sleep(0.05)` is not needed because `alerts_sent` is appended synchronously in `trigger`)

```python
def test_each_person_alerts_once():
    a = AlertManager(alarm_seconds=0, location="Ward 3")
    assert a.update(FallState.FALLING, .8, "x", track_id=1, people_down=[1])
    assert not a.update(FallState.FALLING, .8, "x", track_id=1, people_down=[1])   # still falling
    assert a.update(FallState.FALLING, .8, "x", track_id=2, people_down=[1, 2])    # other person
    assert len(a.alerts_sent) == 2

def test_cooldown_is_per_person():
    a = AlertManager(alarm_seconds=0)
    a.update(FallState.FALLING, track_id=1); a.update(FallState.NORMAL, track_id=1)
    assert not a.update(FallState.FALLING, track_id=1)    # within 60 s
    assert a.update(FallState.FALLING, track_id=2)

def test_alert_lists_people_down():
    a = AlertManager(alarm_seconds=0, location="Ward 3")
    a.update(FallState.FALLING, .9, "x", track_id=2, people_down=[1, 2])
    msg = a.alerts_sent[-1]["message"]
    assert "Ward 3" in msg and "P2 may have fallen" in msg and "People down: 2 (P1, P2)" in msg
    assert a.alerts_sent[-1]["track_id"] == 2
```

- [ ] **Step 2: Run and confirm failure** — `python phase5_fall_detection_system\tests\test_alert_system.py` → `TypeError: ... unexpected keyword argument 'track_id'`
- [ ] **Step 3: Implement** (`_prev_state: dict[int, FallState]`, `_last_alert: dict[int, float]`)
- [ ] **Step 4: Run tests, confirm PASS**; also `python -m phase5_fall_detection_system.alert_system` still prints one dry-run alert.

---

### Task 4: Wire into the live loop and draw per person

**Files:**
- Modify: `phase5_fall_detection_system/main.py` — imports (~L30–45), `draw_pose_with_fall_state` L49 (unchanged signature, called per person), new `draw_person_label`, `draw_fall_alert` L84, `draw_panel_v5` L142, setup L242–245, per-frame block L285–332, events JSON L377–385.

**Interfaces:**
- Consumes: `PersonMonitor.update(...) -> list[PersonResult]`, `.people_down()`, `.active_count` (Task 2); `AlertManager.update(..., track_id, people_down)` (Task 3); `CAMERA_NAME` (Task 1).
- Produces:
  - `draw_person_label(frame, box: Box, track_id: int, state: FallState) -> None` — text `P{id}` (plus ` FALLING`/` FALLEN` when not NORMAL) above the box, in that person's state colour (same colours as `draw_pose_with_fall_state`).
  - `draw_fall_alert(frame, fall_state, confidence, fallen_duration, down_ids: list[int] | None = None)` — when `down_ids` has 2+ entries, banner text says how many people are down.
  - `draw_panel_v5(..., people_count: int = 0, down_ids: list[int] | None = None)` — extra HUD line `People: {people_count} | Down: {len(down_ids)} ({P1, P3})`. The existing single-person quality lines use the first result (or none).

Per frame in `main()`:
1. `results = monitor.update(result.pose_landmarks or [], capture_ms, width, height)`.
2. For each `r`: `alert_manager.update(r.state, r.confidence, r.reason, track_id=r.track_id, people_down=monitor.people_down())`; if `r.entered_falling` append to `fall_events` with keys as now plus `"track_id": r.track_id` (replaces the old "every FALLING frame with conf > 0.7" logging, so one event per fall per person).
3. Draw each person (`draw_pose_with_fall_state` + `draw_person_label`); banner uses the most severe state across results (FALLING > FALLEN > NORMAL) and the longest `fallen_duration`.
4. DEBUG print every 30 frames prints one line per person, prefixed `P{id}`.
5. `AlertManager(log_path=..., location=CAMERA_NAME)`.

- [ ] **Step 1: Make the edits.**
- [ ] **Step 2: Syntax/import check** — `python -c "import ast,sys; ast.parse(open('phase5_fall_detection_system/main.py').read())"` and `python -c "import sys; sys.path.insert(0,'.'); import phase5_fall_detection_system.main"` → no error.
- [ ] **Step 3: Offline drawing check** — script in the scratchpad draws two fake `PersonResult`s (one NORMAL, one FALLING) plus the banner and panel on a blank 640×480 frame and saves a PNG; look at it: two labels `P1`, `P2 FALLING`, HUD `People: 2 | Down: 1 (P2)`.
- [ ] **Step 4: Run all tests** — tracker, monitor, alert, fall_classifier → all PASS.

---

### Task 5: Live check, FPS, docs

- [ ] **Step 1: Live run with one person** (`python phase5_fall_detection_system\main.py`, 60 s): IDs shown, no crash; note rolling FPS. (User at the camera; if unattended, report that only 0–1 person was tested.)
- [ ] **Step 2: Live run with 2+ people if available**; record FPS per person count (1, 2, 3) in `PROGRESS.md`.
- [ ] **Step 3: Update `PROGRESS.md`** (status, known issues: per-frame velocity grows as FPS drops, MediaPipe may miss overlapping people; task-log line) and `CODEGRAPH.md` (new files, changed signatures, import graph, line numbers).
