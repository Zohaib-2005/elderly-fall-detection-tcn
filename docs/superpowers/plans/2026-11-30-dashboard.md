# Web dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A password-protected Flask dashboard (home WiFi) that starts/stops the existing fall detector, streams the annotated feed, shows status and the "I'm OK" fall screen, keeps only short fall clips, lists history, shows two result donuts and edits a few settings; plus an automatic "got up — OK" SMS cancel.

**Architecture:** The per-frame loop of `phase5_fall_detection_system/main.py` moves into `DetectionSession` (camera → MediaPipe → `PersonMonitor` → `AlertManager` → drawing → `ClipRecorder`). `main.py` (OpenCV window + keys) and the Flask app (`phase7_dashboard/app.py`, background thread, MJPEG, JSON polling) both drive that one session class. The got-up cancel lives in `AlertManager` / `PersonMonitor`, so it applies everywhere.

**Tech Stack:** Python 3.14 (system `python`), OpenCV 5.1 contrib, MediaPipe 1.2.3, Flask 3.0.3 (already installed), plain HTML/CSS/JS + inline SVG (no CDN, no build step).

**Spec:** `docs/superpowers/specs/2026-11-30-dashboard-design.md`

## Global Constraints
- Run everything from the project root with the system `python`; entry scripts insert the root into `sys.path`; absolute imports (`from phase5_fall_detection_system.x import ...`); no `__init__.py`.
- Tests are plain functions with asserts called from a `main()` in the test file (no pytest).
- Detection behaviour and thresholds unchanged except the approved got-up cancel. Existing tests must keep passing: `test_fall_classifier.py`, `test_feature_engineering.py`, `test_person_tracker.py`, `test_person_monitor.py`, `test_alert_system.py`, `phase4_model_training/tests/test_evaluate.py`, `test_evaluate_own.py`.
- Secrets only in git-ignored `.env` (`TEXTBEE_API_KEY`, `ALERT_TO`, new `DASHBOARD_PASSWORD`). Never read or print `.env` from tooling; never put a secret in code, a page, or `settings.json` output to the browser.
- No CDN or internet-loaded assets in pages.
- Must stay Pi-compatible (Linux, picamera2 path in `camera.py`); no new Windows-only code.
- The folder is **not under git** yet (push is a later task), so there are no commit steps; each task ends with its verification instead.
- Do not delete or modify existing `experiments/runs/run_*` folders.
- After each task, add a dated line to the `PROGRESS.md` task log; at the end refresh `CODEGRAPH.md`, `README.md`, `CLAUDE.md` commands.

## Review Focus
1. Phone browser on the WiFi with the detector stopped/started repeatedly (Start, Stop, Start): second Start must open a fresh run folder and camera; no zombie thread, no "camera busy". → test `test_start_stop_start_makes_two_runs` (Task 7).
2. Stop pressed during the 10 s SMS window: SMS is sent, not lost. → `test_close_sends_pending_sms` (Task 6), `test_stop_with_pending_sends` (Task 7).
3. Camera unplugged mid-run: session ends after 5 s, pending SMS sent, status says camera lost. → `test_camera_lost_ends_after_5s` (Task 6).
4. Person gets up but legs are out of frame (only torso upright): SMS must still go. → `test_upright_torso_without_legs_still_sends` (Task 2).
5. Clip URL with `..` or an absolute path: must 404, never serve files outside `experiments/runs/`. → `test_clip_path_traversal_rejected` (Task 8).

---

### Task 1: Clip codec check + Flask pin

**Files:**
- Modify: `requirements.txt`
- Create: scratchpad script only (not in project)

- [ ] **Step 1:** In a scratchpad script, write 30 random 640×480 BGR frames with `cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"VP80"), 15, (640, 480))` to `test.webm`, then the same with `*"avc1"` to `test.mp4`. Print `writer.isOpened()` and the file size for each; read each back with `cv2.VideoCapture` and count frames.
- [ ] **Step 2:** Open the file(s) that wrote > 0 bytes in the in-app browser via a `<video>` tag on a local HTML page in the scratchpad and confirm it plays.
- [ ] **Step 3:** If `ssh pi` is reachable and `python3 -c "import cv2"` works there, repeat Step 1 on the Pi; otherwise record "Pi codec unchecked" in `PROGRESS.md` Known issues.
- [ ] **Step 4:** Record the choice as `CLIP_FOURCC` / `CLIP_EXT` for Task 5 (expected `"VP80"` / `".webm"`). If neither plays in the browser on the laptop, stop and report to the user (spec fallback = JPEG frames + JS player is then a new decision).
- [ ] **Step 5:** Add `flask==3.0.3` to `requirements.txt`.

Verify: printed sizes > 0, frame count 30 (±1), video plays in the browser.

---

### Task 2: AlertManager — got-up cancel, recipients, flush, test message

**Files:**
- Modify: `phase5_fall_detection_system/alert_system.py`
- Test: `phase5_fall_detection_system/tests/test_alert_system.py` (add tests, add to its `main()`)

**Interfaces:**
- Produces:
  - `AlertManager.__init__(..., recipients: list[str] | None = None, got_up_s: float = 2.0)` — `recipients` given → used instead of `ALERT_TO`; `dry_run` still requires key + recipients.
  - `AlertManager.update(state, confidence=0.0, reason="", track_id=1, people_down=None, now=None, standing=False) -> bool` — new keyword `standing`. While that `track_id` has a `pending` record, `standing=True` on consecutive calls covering ≥ `got_up_s` (continuity broken by any `standing=False` call or a gap > 0.5 s between calls for that track), with the first standing call at or after the record's alert time → that record's status becomes `"got_up"`, log written, alarm stopped if no other record is pending. Other tracks' records untouched.
  - `AlertManager.send_pending_now(now=None) -> int` — every `pending` record becomes `sent` and is sent now; returns count.
  - `AlertManager.trigger(..., test=False)` — `test=True` prefixes the message with `"TEST — not a real fall. "`.
  - Record statuses: `pending | sent | cancelled | got_up`.

- [ ] **Step 1: Write failing tests** (times via `now=`; `alarm_seconds=0`, no `log_path`):
  - `test_standing_2s_in_window_cancels_as_got_up`: FALLEN at t=0 for P1; `standing=True` updates at t=3.0, 3.5, …, 5.0 → record status `"got_up"`; `tick(now=11)` sends nothing (results empty).
  - `test_standing_1s_then_sms_sent`: standing t=3.0–4.0 then `standing=False` at 4.5 → `tick(now=10.1)` status `"sent"`.
  - `test_upright_torso_without_legs_still_sends`: caller passes `standing=False` throughout (legs not visible) → `"sent"` after `tick(now=10.1)`.
  - `test_standing_after_window_does_nothing`: `tick(now=10.1)` first, then standing 11–14 → stays `"sent"`.
  - `test_got_up_is_per_person`: P1 and P2 down at t=0, only P2 stands 3–5 → P2 `"got_up"`, P1 `"sent"` after tick at 10.1.
  - `test_standing_gap_breaks_continuity`: standing at 3.0 and 4.0, nothing, then 4.6 and 5.1 → still `"pending"` at 5.1.
  - `test_send_pending_now`: one pending → returns 1, status `"sent"`.
  - `test_recipients_override_env`: env `ALERT_TO` set, `recipients=["+923001234567"]` → `m.recipients == ["+923001234567"]`.
  - `test_trigger_test_prefix`: `trigger(test=True)` record message starts with `"TEST — not a real fall. "`.
- [ ] **Step 2:** Run `python phase5_fall_detection_system\tests\test_alert_system.py` → new tests fail.
- [ ] **Step 3:** Implement. Per-track standing state: `self._standing_since: dict[int, float]`, `self._last_seen: dict[int, float]`. Do not change the pause, cooldown or edge logic.
- [ ] **Step 4:** Run the alert tests → all pass (21 old + 9 new).

---

### Task 3: PersonMonitor — standing flag, sensitivity, states

**Files:**
- Modify: `phase5_fall_detection_system/person_monitor.py`
- Test: `phase5_fall_detection_system/tests/test_person_monitor.py`

**Interfaces:**
- Produces:
  - `PersonResult.standing: bool` = `body_angle is not None and body_angle < detector.exit_angle_threshold and hips_above_feet is not None and detector.legs_under_threshold is not None and hips_above_feet >= detector.legs_under_threshold` (current frame only; the 2 s continuity is AlertManager's job).
  - `PersonMonitor.__init__(tracker=None, sensitivity: str = "medium")` → every new `FallDetector` gets `tune_sensitivity(sensitivity)`.
  - `PersonMonitor.states() -> dict[int, FallState]` — last state of every tracked person (includes briefly hidden ones).

- [ ] **Step 1: Failing tests** (reuse the file's existing skeleton helpers):
  - `test_standing_true_when_upright_with_legs_under`: upright skeleton with legs → `results[0].standing is True`.
  - `test_standing_false_without_legs`: upright skeleton, leg landmarks invisible → `False`.
  - `test_standing_false_when_lying`: horizontal skeleton → `False`.
  - `test_sensitivity_applied_to_new_detectors`: `PersonMonitor(sensitivity="high")`, one update, the person's detector `exit_angle_threshold == 0.24`.
  - `test_states_includes_hidden_down_person`: drive a person to FALLING/FALLEN, next frame no poses → `states()` still contains the ID with its down state.
- [ ] **Step 2:** Run `python phase5_fall_detection_system\tests\test_person_monitor.py` → new tests fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Monitor tests pass (11 old + 5 new); detector and tracker tests still pass.

---

### Task 4: Replay measurement of the got-up cancel (gate)

**Files:**
- Create: `phase4_model_training/evaluate_got_up.py`
- Test: `phase4_model_training/tests/test_evaluate_got_up.py`
- Modify: `phase4_model_training/results/own_results.md` is NOT regenerated; results go in a new `phase4_model_training/results/got_up_results.md`

**Interfaces:**
- Consumes: `evaluate._replay(rows, params)`, `evaluate.load_rows`, `evaluate.load_or_make_split`, `evaluate.all_clips` labels, `evaluate_own.match(alarms, falls)`, `evaluate_own.FRAMES_CSV/TRUTH_JSON`, `AlertManager` (Task 2), the standing rule of Task 3 applied to CSV row columns `body_angle`, `hips_above_feet` with default detector thresholds.
- Produces: `sms_times(rows, got_up: bool) -> list[float]` — replays rows through `_replay` and a fresh `AlertManager(alarm_seconds=0, log_path=None)` (force `dry_run=True`, sending stubbed) with `now=row["t"]`, `standing=` computed per row, `tick(now=row["t"])` each row and a final `tick(now=last_t + 60)`; returns the alert times of records that ended `"sent"`, merged within `evaluate_own.MERGE_S`.

- [ ] **Step 1: Failing tests** with synthetic rows (`t`, `track_id`, features): `test_fall_then_lying_sends`, `test_fall_then_stand_2s_no_sms` (got_up=True → []; got_up=False → one time), `test_stand_with_legs_missing_sends`.
- [ ] **Step 2:** Run `python phase4_model_training\tests\test_evaluate_got_up.py` → fail.
- [ ] **Step 3:** Implement `sms_times` and `main()` that prints and writes `got_up_results.md` with, for got_up off vs on: own originals falls caught /27 and false SMS on normal clips (match via `evaluate_own.match`, ±window as there); own augmented copies same; public **tune** split falls caught / normal clips with ≥ 1 SMS. Do not use the test split.
- [ ] **Step 4:** Run the tests → pass; run `python phase4_model_training\evaluate_got_up.py` (needs `datasets/processed/*.csv`, present locally).
- [ ] **Step 5 (gate):** If got_up loses any fall on own originals or public tune vs got_up off, STOP and report the numbers to the user before continuing. Otherwise record the numbers in `PROGRESS.md`.

---

### Task 5: ClipRecorder

**Files:**
- Create: `phase5_fall_detection_system/clip_recorder.py`
- Test: `phase5_fall_detection_system/tests/test_clip_recorder.py`

**Interfaces:**
- Produces: `ClipRecorder(clips_dir: Path, pre_s=3.0, post_s=3.0, max_s=15.0, fourcc=CLIP_FOURCC, ext=CLIP_EXT, writer_factory=None)`
  - `add(frame, t: float, states: dict[int, FallState], fps: float) -> None` — `t` is wall-clock epoch seconds.
  - `close(t: float) -> None` — finishes an open clip (used on session end).
  - `clips: list[dict]` each `{"file": str, "start": float, "end": float, "start_iso": str, "track_ids": list[int]}`; also rewritten to `clips_dir.parent / "clips.json"` each time a clip closes.
  - `writer_factory(path, fps, (w, h))` returns an object with `write(frame)` / `release()`; default = `cv2.VideoWriter`.
- Rules (spec "Clip rules"): ring buffer keeps frames with `t >= now - pre_s`. Open when any track enters FALLING/FALLEN (previous state for that track not down); write buffered frames first; name `clip_<HHMMSS>.<ext>` from the open time (append `_2`, `_3` if taken). While open: `end_at = t + post_s` when a track enters FALLEN; if no track is FALLEN-entered and no track is down, `end_at = t + post_s` (set once; cleared if someone goes down again). Close when `t >= end_at` or `t - open_t >= max_s`. A new fall while open: add its ID, clear `end_at`. Writer fps = `fps` at open time, clamped to 5–30.

- [ ] **Step 1: Failing tests** with a fake writer counting frames and 10 fps synthetic frames:
  - `test_no_fall_writes_nothing`
  - `test_preroll_3s_written_first` (fall at t=10 → first written frame t ≈ 7.0)
  - `test_ends_3s_after_fallen` (FALLING 10, FALLEN 11 → closed at ≥ 14, < 14.2)
  - `test_falling_back_to_normal_ends_3s_after` (FALLING 10, NORMAL 12 → closes at 15)
  - `test_cap_15s` (down forever → closes at 25)
  - `test_second_fall_extends_same_clip` (P1 FALLEN 10, P2 FALLING 12.5, P2 FALLEN 13 → one clip, track_ids [1, 2], end ≈ 16)
  - `test_clips_json_written`
  - `test_close_finishes_open_clip`
- [ ] **Step 2:** Run → fail. **Step 3:** Implement. **Step 4:** Run → all pass.

---

### Task 6: DetectionSession + main.py on top

**Files:**
- Create: `phase5_fall_detection_system/drawing.py` (move `STATE_COLORS`, `SEVERITY`, `format_ids`, `draw_person_label`, `draw_pose_with_fall_state`, `draw_fall_alert`, `draw_panel_v5` unchanged from `main.py`)
- Create: `phase5_fall_detection_system/detection_session.py`
- Modify: `phase5_fall_detection_system/main.py` (thin CLI)
- Test: `phase5_fall_detection_system/tests/test_detection_session.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 5.
- Produces:
  - `@dataclass StepResult: annotated (ndarray), state: FallState, people: int, down_ids: list[int], fps: float, alert: dict | None`, where `alert = {"down_ids", "sms_in_s" (soonest pending, int, or None), "last_status" (status of the newest record)}` or `None` when nobody is down and nothing is pending.
  - `DetectionSession(run_dir: Path, camera_index=CAMERA_INDEX, sensitivity="medium", location=CAMERA_NAME, recipients=None, camera=None, landmarker=None)`; `open()` (`PersonMonitor(sensitivity=sensitivity)`, camera via `open_camera(camera_index)` unless injected, model via `create_landmarker(ensure_model())` unless injected, `load_env()`, `AlertManager(log_path=run_dir/"alerts.json", location=location, recipients=recipients)`, `ClipRecorder(run_dir/"clips")`); `step() -> StepResult | None` (None = camera read failed; same per-frame work as today's loop, plus `standing=p.standing` to `alerts.update`, `alerts.tick()`, the "SMS in N s" overlay text changed to `"SMS in N s - press I'm OK"`, the pause overlay kept, `recorder.add(annotated, time.time(), monitor.states(), rolling_fps)`, `fall_events.json` rewritten after each new event); `close()` (`alerts.send_pending_now()`, `recorder.close(time.time())`, write `fall_events.json`, release camera/landmarker; safe to call twice).
  - `session.alerts` (the AlertManager), `session.run_dir`.
  - `run_session(session, on_frame: Callable[[StepResult], bool], camera_timeout_s=5.0) -> str` — loop: `step()`; on `None` keep retrying until `camera_timeout_s` without a good frame → return `"camera_lost"`; `on_frame` returning False → return `"stopped"`; any exception propagates after `close()`; always calls `close()` in `finally`.
- `main.py`: create run dir as today, `run_session` with an `on_frame` that shows `cv2.imshow`, handles Q/ESC (stop), O (`alerts.cancel()`), P (`alerts.toggle_pause()`). No full-run mp4 any more; module docstring updated.

- [ ] **Step 1: Failing tests** with a fake camera (returns N black 640×480 frames then `(False, None)`) and a fake landmarker (`detect_for_video` returns an object with `pose_landmarks=[]`):
  - `test_step_returns_annotated_frame_and_normal`
  - `test_camera_lost_ends_after_5s` (fake camera fails forever; patch time via a `clock` param on `run_session` or monkeypatch `time.monotonic`) → returns `"camera_lost"`, `close()` called.
  - `test_close_sends_pending_sms` (inject a pending record into `session.alerts` with dry-run, `close()` → status `"sent"`).
  - `test_close_writes_fall_events_json`
  - `test_no_full_run_video_written` (run dir has no `.mp4` after a few steps).
- [ ] **Step 2:** Run → fail. **Step 3:** Implement. **Step 4:** Run → pass; all existing tests pass.
- [ ] **Step 5: Live check:** `python phase5_fall_detection_system\main.py` ~60 s with one simulated fall: window works, O cancels, a clip appears in `run_*/clips/` and plays in a browser, `clips.json` and `alerts.json` written, FPS printed is within ~10% of the earlier ~10–14 FPS (1–2 people). Record in `PROGRESS.md`.

---

### Task 7: Dashboard back end (runner, settings, history, results)

**Files:**
- Create: `phase7_dashboard/runner.py`, `phase7_dashboard/store.py`, `phase7_dashboard/results.json`
- Modify: `.gitignore` (add `phase7_dashboard/settings.json`), `.env.example` (add `DASHBOARD_PASSWORD=...`)
- Test: `phase7_dashboard/tests/test_runner.py`, `phase7_dashboard/tests/test_store.py`

**Interfaces:**
- Consumes: `DetectionSession`, `run_session`, `StepResult` (Task 6); `AlertManager.trigger(test=True)` (Task 2).
- Produces:
  - `store.py`: `DEFAULTS` (sensitivity `"medium"`, room `CAMERA_NAME`, `alert_to` = `ALERT_TO` env split on commas, camera `CAMERA_INDEX`); `load_settings(path) -> dict`; `validate_settings(form: dict) -> (dict, list[str] errors)` — sensitivity in low/medium/high; room 1–40 chars; each phone matches `^\+\d{8,15}$`, at least one; camera int 0–9; `save_settings(path, settings)`; `load_history(runs_root: Path) -> list[dict]` — newest first, rows `{"kind": "alert"|"clip", "time_iso", "track_ids", "status" (alert status or "no_sms"), "run", "clip_file" | None}`; an alert links to the clip whose `[start, end]` contains its time; a clip with no alert in its span → row kind "clip", status `"no_sms"`; runs missing `clips.json` → alerts with `clip_file None`; unreadable JSON skipped. `load_results(path) -> dict` (`falls_total 88, falls_caught 79, normal_total 61, false_alarms 7`).
  - `runner.py`: `DetectorRunner(runs_root: Path, settings_path: Path, session_factory=DetectionSession)`; `start() -> bool` (False if running; new `run_<YYYYmmdd_HHMMSS>` dir; thread runs `run_session`); `stop()` (sets flag, joins thread; pending SMS sent by `close()`); `cancel() -> int` (`alerts.cancel()` under the lock); `status() -> dict` (spec `/api/status` shape: `running, state ("STOPPED" when not running), people, down_ids, alert, fps, camera_ok, sms_configured, internet_ok, run_started, ended_reason` ("camera_lost" etc. after an unexpected end)); `latest_jpeg() -> bytes | None` (encode only when `watchers > 0`; `add_watcher()` / `remove_watcher()`); `test_alert()` (own `AlertManager(log_path=None, recipients=settings alert_to, alarm_seconds=3).trigger(test=True)`); internet check `socket.create_connection(("api.textbee.dev", 443), 2)` at most every 30 s in a daemon thread. One `threading.Lock` guards `step()` results and `cancel()`.
- [ ] **Step 1: Failing tests** (fake session class recording calls):
  - store: `test_defaults_when_missing`, `test_bad_phone_rejected`, `test_multiple_phones_ok`, `test_history_links_alert_to_clip`, `test_history_clip_without_alert_no_sms`, `test_history_old_run_without_clips`, `test_results_numbers`.
  - runner: `test_start_twice_runs_once`, `test_start_stop_start_makes_two_runs`, `test_stop_with_pending_sends` (fake session's `close()` called), `test_status_stopped_shape`, `test_camera_lost_reported`, `test_jpeg_only_with_watchers`.
- [ ] **Step 2:** Run both test files → fail. **Step 3:** Implement. **Step 4:** Pass.

---

### Task 8: Flask app, pages, login

**Files:**
- Create: `phase7_dashboard/app.py`, `phase7_dashboard/templates/{base,login,live,history,results,settings}.html`, `phase7_dashboard/static/{style.css,live.js}`
- Test: `phase7_dashboard/tests/test_app.py`

**Interfaces:**
- Consumes: Task 7.
- Produces: `create_app(password: str, runner, runs_root: Path, settings_path: Path, results_path: Path) -> Flask`; `main()` — `load_env()`, exit with message `"Set DASHBOARD_PASSWORD in .env"` if missing, `app.secret_key = os.urandom(32)`, password checked with `hmac.compare_digest`, login sets `session["auth"] = True`, prints `http://<LAN IP>:5000`, `app.run(host="0.0.0.0", port=5000, threaded=True)`.
- Routes exactly as in the spec "Routes" section; `/video_feed` = `multipart/x-mixed-replace; boundary=frame`, ≤ 10 fps, "Camera off" JPEG when stopped, registers a watcher while the generator runs; `/clips/<run>/<file>` uses `send_from_directory(runs_root / run / "clips", file)` after checking `run` matches `^run_\d{8}_\d{6}$`.
- Pages follow the approved sketch: top bar (title + room, Live / History / Results / Settings, logout); Live: feed left, status card + one toggle button ("Start detecting" ↔ "Stop detecting") + "Send test alert" (confirm "This sends a real SMS to the caregiver") right, health strip below; red fall card when `status.alert` is not null with "FALL DETECTED · P1, P3", "SMS to caregiver in N s" / "Caregiver notified" / "Cancelled — I'm OK" / "Got up — OK", big "I'm OK" button; Stop while an SMS is pending asks "An SMS is waiting. Stopping sends it now. Stop?". History: table rows + inline `<video>` player. Results: two SVG donuts ("Real falls (88)": 79 caught 90%; "Normal activity (61)": 7 false alarm 11%), no dataset names. Settings: form, errors inline, note "Changes apply at the next Start" while running. Colors: green NORMAL, amber FALLING, red FALLEN, grey STOPPED; single column under 700 px. `live.js` polls `/api/status` every 500 ms.
- [ ] **Step 1: Failing tests** (Flask test client, fake runner):
  - `test_every_page_redirects_to_login` (each GET route incl. `/video_feed`, `/api/status`, `/clips/...`)
  - `test_wrong_password_rejected`, `test_login_then_live_ok`
  - `test_api_start_stop_ok_calls_runner`, `test_status_json_shape`
  - `test_settings_invalid_phone_shows_error_and_not_saved`
  - `test_clip_path_traversal_rejected` (`/clips/..%2F..%2Fsecret/x`, `/clips/run_20261130_120000/..%2F..%2F.env` → 404)
  - `test_results_page_has_no_dataset_names` (no "UR Fall", "Le2i", "CAUCA" in HTML)
  - `test_no_secret_in_settings_page` (TEXTBEE key value from a fake env not in HTML)
- [ ] **Step 2:** Run `python phase7_dashboard\tests\test_app.py` → fail. **Step 3:** Implement. **Step 4:** Pass.

---

### Task 9: End-to-end check + docs

- [ ] **Step 1:** Add `DASHBOARD_PASSWORD` to `.env` — **the user does this** (tooling never reads/writes `.env`).
- [ ] **Step 2:** `python phase7_dashboard\app.py`; open the printed URL on the laptop browser and on a phone on the same WiFi/hotspot (Windows may ask to allow Python through the firewall — the user approves). Check: login, Start, live feed, status, FPS vs Task 6, simulated fall → red screen + countdown, "I'm OK" cancels; second fall → get up and stand → "Got up — OK"; third fall left lying → SMS (or dry-run) "Caregiver notified"; History shows the clips and they play on the phone; Results donuts; Settings save + validation; Stop with a pending SMS sends it; test alert arrives prefixed "TEST".
- [ ] **Step 2b:** Run every test file listed in Global Constraints plus the new ones; all pass.
- [ ] **Step 3:** Update `PROGRESS.md` (phase status, known issues incl. Pi codec/FPS unchecked, task log), `CODEGRAPH.md` (new files, changed signatures, import graph), `README.md` and `CLAUDE.md` Commands (`python phase7_dashboard\app.py`, new tests, `DASHBOARD_PASSWORD`).
