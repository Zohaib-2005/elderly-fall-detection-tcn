# Web dashboard — design (2026-11-30)

## Intent and why
Today the fall detector runs as `python phase5_fall_detection_system\main.py` with an OpenCV window and keyboard keys (Q stop, O "I'm OK", P pause). That works for development, but:
- the FYP demo needs something examiners can watch and use without a terminal;
- a caregiver needs to see the status and press "I'm OK" from a phone in another room;
- the final target, a Raspberry Pi 5, has no keyboard and may have no screen.

So the detector gets a web dashboard: a page served by the machine running the detector (laptop now, Pi later) and opened in any browser on the **same home WiFi / hotspot**. Users: the developer (Zohaib), FYP examiners, a caregiver.

## Goals
1. Start and stop detection from the page.
2. Watch the live annotated camera feed and the current status.
3. Cancel a pending SMS ("I'm OK") from the page.
4. See past falls/alerts and replay a short clip of each.
5. Show the measured accuracy for examiners.
6. Change a few settings without editing code.
7. Protect it all with a password (it shows live video of a home).

## Non-goals
- Access from outside the home network (no tunnels, no cloud, no HTTPS).
- Prayer pause button on the dashboard (code in `AlertManager.toggle_pause` stays; just not exposed).
- Live feature graphs (body_angle / hip_drop plots).
- Multiple user accounts or roles.
- Recording full-run videos (see clips below).
- Physical Pi buttons (later work).

## Anti-goals (failure even if it "works")
- Detection FPS drops noticeably because of the dashboard (Pi target; per-frame velocity scales with FPS).
- Detection results differ from the current pipeline (same `PersonMonitor` / `FallDetector` / `AlertManager`, same thresholds; the dataset numbers must stay valid).
- A fall alert gets lost because of the dashboard (e.g. a pending SMS silently dropped).
- Secrets (`TEXTBEE_API_KEY`, password) end up in code, in the page, or in a git-tracked file.

## Constraints
- Python 3.14 system interpreter, Flask (already importable), no JS build step, no CDN (the WiFi may have no internet): plain HTML/CSS/JS served by Flask; charts drawn as inline SVG.
- Must run unchanged on the Pi 5 (Linux, picamera2 path in `camera.py`); no Windows-only code beyond what exists.
- Credentials only in the git-ignored `.env`; never read or printed by tooling.
- Thresholds are not touched.

## Approaches considered
| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Flask server; detection loop runs in a background thread inside the same process; MJPEG stream for video; JSON polling for status | One process, reuses all detection code; needs the loop in `main.py` extracted into a reusable piece; small FPS cost for JPEG encoding |
| B | Streamlit | Script reruns on every click fight a continuous camera loop; slow video; weak login; heavy on the Pi |
| C | Dashboard launches `main.py` as a subprocess and reads its JSON files | Minimal code change, but live video and "I'm OK" need inter-process plumbing — more complex than A |
| — | Rust or Go server + Python detector | Discussed; two processes talking over a socket, no speed gain (MediaPipe is the cost). Rejected for the FYP |

User picked **A** (Flask) on 2026-11-30.

## Decided with the user
- **Web page, home WiFi only.**
- **Login**: one shared password in front of every page.
- **Live page**: annotated camera feed (skeletons, per-person labels — the same drawing as the OpenCV window today); big status (STOPPED / NORMAL / FALLING / FALLEN); people count and people down; health strip (FPS, camera OK, SMS configured, internet reachable, run start time).
- **One toggle button**: "Start detecting" ↔ "Stop detecting". The page is always reachable; the camera is only on while detecting.
- **Send test alert** button.
- **Fall screen**: when an alert is active, the Live page turns red, shows "FALL DETECTED · P<id>", "SMS to caregiver in N s", and a large "I'm OK" button (= `AlertManager.cancel()`).
- **No prayer-pause button.**
- **History page**: list of alerts (time, person ID, SMS status sent / cancelled / pending) with a playable clip for each.
- **Fall clips only**: no full-run video is saved any more. Each clip = ~3 s before the alert started → the fall → 3 s after FALLEN is reached. Everything else is never written.
- **Results page**: two donut charts, no dataset names: "Real falls (88)": 79 caught (90%) / 9 missed; "Normal activity (61)": 54 no alarm / 7 false alarm (11%). Numbers = held-out test split from `phase4_model_training/results/dataset_results.md`.
- **Settings page**: sensitivity (low / medium / high), room name, caregiver phone number, camera.

## Design

### Pieces
1. **`phase5_fall_detection_system/detection_session.py`** (new): the per-frame loop of today's `main.py` moved into a class, e.g. `DetectionSession(settings, run_dir)` with `start()`, `step() -> annotated frame + status`, `stop()`. It owns camera, landmarker, `PersonMonitor`, `AlertManager`, the clip recorder, and the drawing calls already in `main.py`. No OpenCV window and no key handling inside it.
2. **`phase5_fall_detection_system/main.py`**: keeps working as the developer CLI (OpenCV window + Q/O/P keys) on top of `DetectionSession`. It switches to clips-only recording like the dashboard (one behaviour, not two).
3. **`phase5_fall_detection_system/clip_recorder.py`** (new): ring buffer of the last 3 s of annotated frames + clip writing (rules below).
4. **`phase7_dashboard/`** (new folder; roadmap phase 7 = final integration): `app.py` (Flask app + routes + the background detection thread), `templates/` (login, live, history, results, settings), `static/` (one CSS file, one small JS file), `results.json` (the four numbers for the donuts).
   Run: `python phase7_dashboard\app.py` → prints the LAN URL, e.g. `http://192.168.x.x:5000`.

### Threading
- One background thread runs `DetectionSession.step()` in a loop while detecting. Start creates the thread; Stop sets a flag and joins it.
- After each step it stores the latest annotated frame (JPEG-encoded only when at least one browser is watching the stream) and a status dict, under a lock.
- Flask request handlers only read that shared state or call thread-safe methods (`cancel`, `stop`). `AlertManager.cancel()` is called from the request thread; guard it with the same lock as `update`/`tick`.
- Only one detection session at a time; Start while running does nothing.

### Routes (all except `/login` require the session cookie)
- `GET /login`, `POST /login`, `POST /logout`.
- `GET /` Live, `GET /history`, `GET /results`, `GET /settings`, `POST /settings`.
- `GET /video_feed`: `multipart/x-mixed-replace` MJPEG, ~10 fps cap (skip frames, do not slow detection). Shows a "Camera off" image when stopped.
- `GET /api/status`: JSON polled every 500 ms by the Live page: `{running, state, people, down_ids, alert: {track_id, sms_in_s, status} | null, fps, camera_ok, sms_configured, internet_ok, run_started}`.
- `POST /api/start`, `POST /api/stop`, `POST /api/ok` (I'm OK), `POST /api/test_alert`.
- `GET /clips/<run>/<file>`: serves a clip file (path must resolve inside `experiments/runs/`).

### Clip rules
- Ring buffer holds the last 3 s of annotated frames (by timestamp, not frame count, since FPS varies).
- A clip **starts** when any person enters FALLING or FALLEN (same edge as an alert). The buffered 3 s are written first.
- A clip **ends** 3 s after a person in it reaches FALLEN. If FALLEN is never reached, it ends 3 s after everyone is back to NORMAL. **Hard cap 15 s** after the clip started.
- A second fall while a clip is open extends that clip (one file), still within the cap.
- File: `experiments/runs/run_<ts>/clips/clip_<HHMMSS>_P<id>.<ext>`; the alert record / fall event stores the clip filename so History can link them.
- Format must play in Chrome on Android and on the laptop. OpenCV's `mp4v` does **not** play in browsers. Builder must verify a codec on both the laptop and the Pi (candidates: WebM/VP8 via `cv2.VideoWriter_fourcc(*"VP80")`, or H.264 `avc1` if available); if neither works on the Pi, store the clip as a folder of JPEGs and play it with a small JS player.
- Memory: 3 s × ~15 fps × 640×480×3 ≈ 40 MB — acceptable on the 4 GB Pi.

### Run folder (per Start → Stop)
`experiments/runs/run_<ts>/`: `alerts.json` (as today), `fall_events.json` (written after **each** event, not only at a clean exit, so a crash does not lose it), `clips/`. No `pose_diagnostics_v5_falldetection.mp4`.
Existing runs are not deleted or modified.

### History page
- Reads every `experiments/runs/run_*/alerts.json`, newest first. Each row: date/time, `P<id>`, SMS status, and a "Play" button if a clip exists (old runs show "no clip").
- Clip plays inline in a `<video>` (or the JPEG player fallback).

### Settings
- Stored in `phase7_dashboard/settings.json` (git-ignored): `sensitivity`, `room_name`, `alert_to`, `camera_index`.
- Defaults when missing: sensitivity `medium`, room = `CAMERA_NAME`, phone = `ALERT_TO` from `.env`, camera = `CAMERA_INDEX`.
- `alert_to` in settings.json overrides `.env`'s `ALERT_TO`. The API key stays only in `.env` and is never shown.
- Changes apply at the next Start (the page says so while running).
- Sensitivity uses the existing `FallDetector.tune_sensitivity()` presets, applied to every detector `PersonMonitor` creates.
- Camera index is ignored on the Pi when picamera2 is used.

### Login
**Removed 2026-12-01 (user decision: "for now i only need a dashboard").** The dashboard now has no login; anyone on the network can view and control it. The original design below is kept for reference.
- Password from `DASHBOARD_PASSWORD` in `.env` (add a placeholder line to `.env.example`). If it is missing, `app.py` refuses to start with a clear message.
- Flask session cookie with a random secret generated at each server start (restart = log in again).
- Constant-time compare; no rate limiting (home WiFi only).

### Auto "got up — OK" (decided with the user 2026-11-30)
Applies everywhere alerts run (dashboard and `main.py`), so it lives in the alert/monitor code, not the dashboard.
- During the 10 s "I'm OK" window, if **the same track ID** is seen **standing for 2 s in a row**, that person's pending SMS is cancelled automatically and the alarm stops (if no one else has a pending SMS).
- Standing = torso upright (`body_angle` < `exit_angle_threshold` 0.30) **and** legs visible and under the hips (`hips_above_feet` ≥ `legs_under_threshold` 0.7). This is rule "R2" from the 2026-11-29 two-stage replay. Not "detector state back to NORMAL": that lost 4–8 real falls on 2026-11-28 because the detector flips to NORMAL mid-fall.
- Not standing (person leaves the frame, legs not visible, upper body only, new track ID after getting up) → SMS is sent as today. Doubt = send.
- The alert record gets status `got_up` (alongside pending / sent / cancelled); History shows "Got up — OK"; the clip is still saved.
- Cancel is per person (unlike the "I'm OK" button, which cancels all).
- A got-up cancel also clears that person's 60 s alert cooldown, so a re-fall after getting up alerts again (user decision 2026-11-30 after the replay below).
- Replay result 2026-11-30 (`phase4_model_training/results/got_up_results.md`): with cooldown reset, own originals 12/27 falls with SMS (same as off), false SMS 8 → 7; public tune 73 → 72/88 fall clips (le2i_Coffee_room_02_57: person stood within 10 s), normal 17 → 16/60. Both "lost" falls are people standing back up within 10 s, which the user defines as OK; the user accepted this.
- Before adopting, replay on own clips and the public tune split with the final parameters and record the falls-caught / false-alert numbers in `PROGRESS.md` and the reports (2026-11-29 measurement with T 10 s, R2: own 21/27 falls, false alerts 17 → 15). If it loses falls, stop and report instead of shipping.

### Stop with a pending SMS
If Stop is pressed while an SMS is waiting in its "I'm OK" window, the SMS is **sent right away** before the session closes — a fall happened and nobody said "I'm OK". The page shows a confirm dialog explaining this.

### Health strip
- FPS: rolling FPS already computed in the loop.
- Camera OK: last `camera.read()` succeeded.
- SMS configured: API key and phone both set (never reveal values).
- Internet: a cheap reachability check of `api.textbee.dev` at most once every 30 s, off the detection thread.

### Look
Follow the approved sketch (this chat, 2026-11-30): top bar with title + room name and the four page links + logout; flat cards; green NORMAL, amber FALLING, red FALLEN, grey STOPPED; works on a phone screen (single column under ~700 px).

## Testing
- Got-up cancel: simulated tracks: fall then stand 2 s within 10 s → `got_up`, no SMS; fall then upright torso but legs hidden → SMS sent; stand only 1 s → SMS sent; stand after 10 s → SMS already sent; two people, one gets up → only their SMS cancelled. Plus the replay measurement above.
- `clip_recorder`: synthetic frames + state sequences → clip start/end times, 3 s pre-roll, FALLEN + 3 s end, NORMAL + 3 s end, 15 s cap, merged second fall.
- Flask test client with a fake camera / fake session: login required on every route, wrong password rejected, start/stop/ok/status JSON shapes, `/clips` rejects paths outside `experiments/runs/`.
- Existing tests must still pass (detector, features, tracker, monitor, alerts, evaluate).
- Live check: laptop webcam via the dashboard opened on a phone over WiFi: start, a simulated fall, clip plays in History, "I'm OK" cancels, FPS compared with today's `main.py` (~10–14 FPS with 1–2 people).
- Pi check later (codec + FPS), as part of the Pi phase.

## Calls made after the builder check (Claude's calls, user to confirm)
1. **Fall screen lifetime.** The Live page is red while anyone is FALLING or FALLEN *or* any SMS is pending. It lists every person down ("P1, P3 down"). Countdown shows the soonest pending SMS. One "I'm OK" cancels all pending SMS (that is what `AlertManager.cancel()` already does). After the SMS is sent the screen stays red with "Caregiver notified" until everyone is back to NORMAL; after "I'm OK" it shows "Cancelled — I'm OK", and after an automatic get-up cancel "Got up — OK", until everyone is NORMAL. No dismiss button, no timeout. `/api/status.alert` becomes `{down_ids, sms_in_s (soonest pending or null), last_status: pending|sent|cancelled}`.
2. **Clips vs alerts.** Clips are their own record: the recorder appends to `run_<ts>/clips.json` (`file, start, end, track_ids`) when a clip closes. File name `clip_<HHMMSS>.<ext>` (no person ID, since one clip can hold several). History has one row per clip and one per alert; an alert links to the clip whose time span contains the alert time. A clip with no alert (cooldown) still shows, labelled "No SMS (cooldown)". `AlertManager`'s record format does not change.
3. **Send test alert.** Message starts with "TEST — not a real fall." Uses its own `AlertManager` with no log file, so it never appears in History. Works whether detection is running or stopped. The page asks for confirmation first ("This sends a real SMS to the caregiver").
4. **Other shutdown paths.** Any exit of the detection thread — Stop, Ctrl+C on the server, an exception — runs one `finally` that sends any still-pending SMS, writes logs, and closes the current clip. Camera failure mid-run: retry reading for 5 s; if it still fails, the session ends the same way and the Live page shows "Camera lost — detection stopped" (health light red).
5. **Caregiver phone.** The field takes one or more numbers separated by commas (same as `ALERT_TO`); a saved value replaces the `.env` list. Each number must match `+<country code><digits>` (8–15 digits); the page refuses to save anything else, so a typo can't silently stop alerts.

## Left to the builder
- Exact class/function names and file split inside the pieces above.
- Clip codec choice after testing (rules above).
- HTML/CSS details within the sketch.
- How "a browser is watching" is tracked for skipping JPEG encoding.
