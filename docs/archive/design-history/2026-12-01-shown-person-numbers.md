# Shown Person Numbers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Everything a person sees calls people P1..PN in arrival order, closing up when someone leaves, while internal track IDs stay unchanged.

**Architecture:** `PersonTracker` keeps an arrival-order list of its IDs and maps them to shown numbers; it freezes the close-up while `hold_ids` (people down) is non-empty. `PersonMonitor` puts the number on each `PersonResult`. `DetectionSession` uses numbers for every user-facing output; `AlertManager`, `ClipRecorder` and the History store take the number as a label next to the unchanged internal ID.

**Tech Stack:** Python 3.14 stdlib, OpenCV, Flask/Jinja (unchanged). Tests are plain functions with asserts called from each test file's `main()`.

**Spec:** `docs/superpowers/specs/2026-12-01-shown-person-numbers-design.md`

## Global Constraints

- No new timing constants: "left" = dropped by the tracker (unseen > `TRACK_MAX_LOST_S` 3.0 s, or > `TRACK_MAX_LOST_DOWN_S` 15.0 s for people in `hold_ids`).
- Internal track IDs keep keying detector state, alert edge/cooldown/got-up, clip edge detection. Never key those by the shown number.
- Debug prints (`[DEBUG]`, `[FALL]`, `[ALERT]` console lines) keep internal IDs.
- Old runs without `label` in alerts.json must still show in History (fall back to `track_id`).
- Per-frame cost must stay negligible (Pi target); no new dependencies.
- Not a git repo: no commit steps. Run commands from the project root with system `python`.

## Review Focus

1. Someone leaves while another person is down: the down person's number must not change until nobody is down. (Task 1 test `test_numbers_frozen_while_someone_down`)
2. A person who vanishes and comes back after > 3 s alone in the room is shown as P1 again. (Task 1 test `test_lone_person_back_after_long_gap_is_p1`)
3. "Got up" cancel and cooldown still match by internal ID when label ≠ track_id. (Task 2 test `test_label_in_sms_text_and_record`)
4. History of an old run (alerts.json without `label`) still shows P{track_id}. (Task 3 test `test_history_uses_label_else_track_id`)
5. Dashboard live card `down_ids` and the banner list shown numbers, not internal IDs. (Task 4 test `test_step_down_ids_are_shown_numbers`)

---

### Task 1: Shown numbers in PersonTracker and PersonMonitor

**Files:**
- Modify: `phase5_fall_detection_system/person_tracker.py` (`PersonTracker.__init__`, `update`, new `shown_numbers`; module docstring: one paragraph on shown numbers)
- Modify: `phase5_fall_detection_system/person_monitor.py` (`PersonResult.label`, `PersonMonitor.labels()`, `PersonMonitor.down_labels()`)
- Test: `phase5_fall_detection_system/tests/test_person_tracker.py`, `phase5_fall_detection_system/tests/test_person_monitor.py`

**Interfaces:**
- Produces: `PersonTracker.shown_numbers() -> dict[int, int]` ({track_id: number} for active IDs); `PersonResult.label: int`; `PersonMonitor.labels() -> dict[int, int]`; `PersonMonitor.down_labels() -> list[int]` (sorted shown numbers of `people_down()`).

- [ ] **Step 1: Write the failing tracker tests** (use the file's `box(cx, cy, w, h)` helper; people at x .1/.3/.5/.7, `box(x, .5, .1, .4)`)

```python
def test_shown_numbers_start_at_1_in_arrival_order():
    t = PersonTracker()
    t.update([box(.1, .5, .1, .4), box(.5, .5, .1, .4)], 0.0)
    assert t.shown_numbers() == {1: 1, 2: 2}

def test_shown_numbers_close_up_when_someone_leaves():
    # 4 people; id 2 stops being seen; after > 3 s it is dropped and 3, 4 move up
    # expect {1: 1, 3: 2, 4: 3} at t = 3.5 (feed ids 1, 3, 4 every 0.1 s)

def test_newcomer_gets_next_number():
    # continue the above: a new box at x .9 -> raw id 5, shown_numbers()[5] == 4

def test_lone_person_back_after_long_gap_is_p1():
    # one person at t=0, nothing until t=4.0, then a box at x .8 -> ids == [2], shown_numbers() == {2: 1}

def test_numbers_frozen_while_someone_down():
    # 3 people at t=0; then only ids 1 and 3 seen, hold_ids=[3] every update, until t=3.5
    # -> {1: 1, 3: 3}; a new person appearing while held -> number 4
    # next update with hold_ids=() -> numbers close up: {1: 1, 3: 2, <new>: 3}
```

- [ ] **Step 2: Run, expect FAIL** — `python phase5_fall_detection_system\tests\test_person_tracker.py` → `AttributeError: 'PersonTracker' object has no attribute 'shown_numbers'`

- [ ] **Step 3: Implement in `person_tracker.py`.** Keep `self._order: list` (track_id or `None` for a freed slot). In `update`: append each newly created ID in creation order; replace each dropped ID with `None`; then, if `hold_ids` is empty, remove all `None`s. `shown_numbers()` returns `{tid: i + 1 for i, tid in enumerate(self._order) if tid is not None}`.

- [ ] **Step 4: Run tracker tests, expect all PASS** (14 old + 5 new).

- [ ] **Step 5: Write the failing monitor test** in `test_person_monitor.py` with that file's existing fake-landmark helpers: two skeletons in one `update` → `[r.label for r in results] == [1, 2]`, `monitor.labels() == {1: 1, 2: 2}`, `monitor.down_labels() == []`.

- [ ] **Step 6: Implement** `label` as the last `PersonResult` field (filled from `self.tracker.shown_numbers()[tid]`), `labels()` returning `self.tracker.shown_numbers()`, `down_labels()` returning sorted numbers for `people_down()` IDs present in `labels()`.

- [ ] **Step 7: Run** `python phase5_fall_detection_system\tests\test_person_monitor.py` and the tracker tests → all PASS.

### Task 2: Label in AlertManager and ClipRecorder

**Files:**
- Modify: `phase5_fall_detection_system/alert_system.py` (`update`, `trigger`, `_make_record`)
- Modify: `phase5_fall_detection_system/clip_recorder.py` (`add`)
- Test: `phase5_fall_detection_system/tests/test_alert_system.py`, `phase5_fall_detection_system/tests/test_clip_recorder.py`

**Interfaces:**
- Produces: `AlertManager.update(state, confidence=0.0, reason="", track_id=1, people_down=None, now=None, standing=False, label=None)`; `AlertManager.trigger(..., label=None)`; record gains `"label"` (= `label` if given else `track_id`). `ClipRecorder.add(frame, t, states, fps, labels=None)`: clip `track_ids` store `labels.get(i, i)`.

- [ ] **Step 1: Failing tests**

```python
def test_label_in_sms_text_and_record():
    # dry-run manager; update(FALLING, 0.9, "x", track_id=7, label=2, people_down=[2], now=0)
    r = am.alerts_sent[-1]
    assert "P2 may have fallen" in r["message"] and "(P2)" in r["message"]
    assert r["track_id"] == 7 and r["label"] == 2 and r["people_down"] == [2]
    # standing=True for track_id=7 for >= got_up_s cancels it -> r["status"] == "got_up"

def test_label_defaults_to_track_id():
    # update(..., track_id=3) without label -> record["label"] == 3, "P3 may have fallen" in message
```

In `test_clip_recorder.py`: `test_clip_track_ids_use_labels` — FALLEN for id 7 with `labels={7: 1}` through close → clips.json entry `track_ids == [1]`; existing tests (no `labels`) unchanged.

- [ ] **Step 2: Run both files, expect FAIL** (`unexpected keyword argument 'label'` / `'labels'`).
- [ ] **Step 3: Implement.** Message and `people_down` text use the label; internal dicts stay keyed by `track_id`.
- [ ] **Step 4: Run both files → all PASS.**

### Task 3: History shows the label

**Files:**
- Modify: `phase7_dashboard/store.py` (alert row `track_ids`)
- Test: `phase7_dashboard/tests/test_store.py`

- [ ] **Step 1: Failing test `test_history_uses_label_else_track_id`**: one run with two alert records, `{"track_id": 7, "label": 2, ...}` and an old `{"track_id": 5, ...}` → rows' `track_ids` are `[2]` and `[5]`.
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** `"track_ids": [record.get("label", record.get("track_id"))]`.
- [ ] **Step 4: Run `python phase7_dashboard\tests\test_store.py` → all PASS.**

### Task 4: DetectionSession uses shown numbers everywhere

**Files:**
- Modify: `phase5_fall_detection_system/detection_session.py` (`step`)
- Test: `phase5_fall_detection_system/tests/test_detection_session.py`

**Interfaces:**
- Consumes: `PersonResult.label`, `PersonMonitor.labels()`, `PersonMonitor.down_labels()` (Task 1); `AlertManager.update(..., label=)` (Task 2); `ClipRecorder.add(..., labels=)` (Task 2).

- [ ] **Step 1: Failing test `test_step_down_ids_are_shown_numbers`**: with the file's fake monitor reporting internal down ID 7 whose label is 1, `step()` → `r.down_ids == [1]` and `r.alert["down_ids"] == [1]`. Update the existing fakes to provide `labels()` / `down_labels()` / `PersonResult.label` (keep `test_step_alert_with_person_down_and_no_record` meaning: its fake's label for ID 3 is 3).
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement.** `down = self.monitor.down_labels()` for drawing (`draw_fall_alert`, `draw_panel_v5`), `StepResult.down_ids`, `alert["down_ids"]`, `alerts.update(..., track_id=p.track_id, label=p.label, people_down=down)`, fall event `people_down` = `down` plus `"label": p.label`; `draw_person_label(annotated, p.box, p.label, p.state)`; `recorder.add(..., labels=self.monitor.labels())`. The "hidden fallen person" banner check keeps using `people_down()` (internal) or `down` — both are non-empty together.
- [ ] **Step 4: Run all tests** (every file listed in CLAUDE.md "Commands") → all PASS.

### Task 5: Live check and docs

- [ ] **Step 1:** Run `python phase5_fall_detection_system\main.py` unattended for ~30 s (camera on, nobody required); expect no exception and, if a person is in view, the label `P1`.
- [ ] **Step 2:** Update `PROGRESS.md` (phase 7 row, known issue on ID churn, dated task log line) and `CODEGRAPH.md` (person_tracker, person_monitor, alert_system, clip_recorder, detection_session, store: new names/line numbers).
- [ ] **Step 3:** Ask the user to check live: alone → P1 after leaving and returning; with 2+ people → numbers close up after someone leaves.
