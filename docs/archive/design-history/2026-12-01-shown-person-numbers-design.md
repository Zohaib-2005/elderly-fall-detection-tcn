# Shown person numbers (P1, P2, … that close up) — short design

Date: 2026-12-01. Status: waiting for user approval.

## Why
With one person in the room the dashboard showed "P4": internal track IDs only go up and are never
reused, so every time the tracker loses someone for > 3 s (left the view, edge fragment, ghost
skeleton) the next sighting gets a new number. The user wants the numbers people see to stay
1..N: one person is P1; if P2 of four leaves, P3 becomes P2 and P4 becomes P3; a newcomer gets
the next free number at the end.

## Goals / non-goals
- Goal: every number a person sees (skeleton label, banner, HUD, SMS text, dashboard live card,
  History, fall_events.json) is the shown number, 1..N in arrival order, closing up when someone
  is dropped by the tracker.
- Non-goal: changing how people are matched between frames. The spike (PROGRESS.md 2026-12-01)
  showed today's tracker already holds a person through camera tilts; camera-motion correction and
  Norfair added ~15 ms/frame and nothing better.
- Anti-goal: a person's fall history or pending alert attaching to someone else because their
  number changed. Internal track IDs stay as they are and keep keying the detector, the
  got-up/cooldown logic and the clip recorder.

## Approaches considered
1. **Today's tracker + a shown-number layer (chosen by the user).** ~0 ms per frame.
2. Today's tracker + optical-flow camera-motion correction + layer: no gain in the spike, +14.7 ms.
3. Norfair (body keypoints + its motion estimator) + layer: lost the person once (P2 for 2.1 s), +15.8 ms.
(BoT-SORT was rejected by the user: built for YOLO boxes, heavy re-ID network.)

## Design
- `PersonTracker` keeps an arrival-order list of its active IDs and exposes
  `shown_numbers() -> {track_id: number}`. "Leaves" = dropped by the tracker, i.e. the existing
  rule: unseen for 3 s, or 15 s if that person is down. No new timing constants.
- **While anyone is down (FALLING/FALLEN), numbers do not close up** — a departed person's slot
  stays empty and newcomers still go to the end — so the number in the SMS ("P2 may have fallen")
  stays the number on the screen during the emergency. Once nobody is down, the numbers close up.
  (My call; answers the open question "should a fallen person keep their number".)
- `DetectionSession` converts IDs to shown numbers at its outputs: skeleton labels, banner/HUD
  down list, `StepResult.down_ids` (dashboard live card), fall_events (`label` added next to
  `track_id`), clip `track_ids` (History).
- `AlertManager.update/trigger` get an optional `label` (shown number, defaults to `track_id`)
  used in the SMS text and stored in the alert record as `label`; `people_down` is passed as
  shown numbers. Internal matching (`record["track_id"]`, cooldown, got-up) is unchanged.
  History shows `label` when present, else `track_id` (old runs).
- Debug prints keep internal IDs.

## Left to the builder
Exact method names; tests first for the numbering (1..N, close-up, freeze while down, newcomer
gets the end) and for the label in the SMS text / History.

## Not covered
Not yet tested live with 2+ people.
