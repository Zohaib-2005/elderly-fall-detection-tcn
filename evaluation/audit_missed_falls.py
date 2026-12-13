"""Frame-by-frame audit of own falls missed by the hard-negative TCN (read-only; no detector change).

For each own fall, replays the saved out-of-fold logits (models/oof_logits_hn.npz, fold model that never saw
the video) through the real MLFallDetector with the default preset, and records per detector call:
time, raw P(FALLING)+P(FALLEN), EMA-smoothed value, the confirmation counter, and the state/reason.
Inside the evaluate_own match window (fall time -3 s .. +4 s) it reports:
  - whether the raw / smoothed probability reached the threshold
  - the longest run of consecutive frames with raw / smoothed probability >= threshold
  - the highest confirmation-counter value reached (an alarm needs confirm_frames)
  - whether FALLING was entered anywhere in the clip near the fall, and when
  - the root cause, from these facts

Writes experiments/missed_fall_audit/ (summary JSON + markdown + per-frame CSV per missed fall).

Usage (from the project root):
    python evaluation/audit_missed_falls.py [--all]   # --all audits all 27 falls, not only the missed ones
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.fall_detector import FallState
from core.ml_fall_detector import ML_TUNED_PRESETS, MLFallDetector
from evaluation.evaluate_ml import replay_clip_tracks
from evaluation.evaluate_own import AFTER_S, BEFORE_S, MERGE_S, match

OUT = ROOT / "experiments" / "missed_fall_audit"


def runs_at_least(values, thr):
    best = cur = 0
    for v in values:
        cur = cur + 1 if v >= thr else 0
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--oof", default=str(ROOT / "models" / "oof_logits_hn.npz"))
    ap.add_argument("--arch", default="TCN_HN")
    args = ap.parse_args()

    cfg = dict(ML_TUNED_PRESETS["medium"])
    thr, need = cfg["enter_fall_prob"], cfg["confirm_frames"]
    oof = np.load(args.oof, allow_pickle=True)["oof"].item()[args.arch]
    tracks_by_clip = np.load(ROOT / "datasets" / "processed" / "ml_tracks_cache.npz", allow_pickle=True)["tracks_by_clip"].item()
    truth = {k: v for k, v in json.loads((ROOT / "datasets" / "annotations" / "fall_times.json").read_text()).items()
             if not k.startswith("_")}
    OUT.mkdir(parents=True, exist_ok=True)

    report = []
    for fold, clips in sorted(oof.items()):
        for clip, logits_per_track in sorted(clips.items()):
            if not clip.startswith("own_fall_"):
                continue
            tracks = tracks_by_clip[clip]
            logs = []          # per track: list of per-call dicts
            it = iter(logits_per_track)

            def make():
                rows = iter(next(it))
                det = MLFallDetector(infer_fn=lambda b: None, **cfg)
                det._build_window = lambda now: None
                log = []
                logs.append(log)

                def run(_w, det=det):
                    z = np.asarray(next(rows), np.float64)
                    p = np.exp(z - z.max()); p /= p.sum()
                    log.append({"t": det._now, "raw_p_down": float(p[1] + p[2])})
                    return z
                det._run_model = run
                orig = det._update_state_machine

                def sm(*a, det=det, log=log):
                    out = orig(*a)
                    log[-1].update(ema_p_down=float(det._ema_probs[1] + det._ema_probs[2]),
                                   counter=det.fall_candidate_frames, state=det._state.value, reason=out[2])
                    return out
                det._update_state_machine = sm
                return det

            trig, alarms = replay_clip_tracks(tracks, make)
            hits, _ = match(alarms, truth.get(clip, []))
            for n, (t_fall, hit) in enumerate(zip(truth[clip], hits), 1):
                if hit and not args.all:
                    continue
                lo, hi = t_fall - BEFORE_S, t_fall + AFTER_S
                best = None
                for tid, log in enumerate(logs):
                    win = [r for r in log if lo <= r["t"] <= hi and "ema_p_down" in r]
                    if not win:
                        continue
                    raw = [r["raw_p_down"] for r in win]
                    ema = [r["ema_p_down"] for r in win]
                    entered = [r["t"] for r in win if r["reason"].startswith("ml_fall_detected")]
                    rec = {
                        "track": tid, "frames_in_window": len(win),
                        "frame_interval_s": float(np.median(np.diff([r["t"] for r in win]))) if len(win) > 1 else None,
                        "raw_peak": max(raw), "ema_peak": max(ema),
                        "raw_reached": max(raw) >= thr, "ema_reached": max(ema) >= thr,
                        "raw_longest_run": runs_at_least(raw, thr), "ema_longest_run": runs_at_least(ema, thr),
                        "max_counter": max(r["counter"] for r in win),
                        "falling_entered_at": entered,
                        "state_at_fall_time": min(win, key=lambda r: abs(r["t"] - t_fall))["state"],
                    }
                    if best is None or (rec["max_counter"], rec["ema_peak"]) > (best["max_counter"], best["ema_peak"]):
                        best, best_win = rec, win
                near = [a for a in alarms if lo - MERGE_S <= a <= hi + MERGE_S]
                tracks_in_window = sum(any(lo <= r["t"] <= hi for r in log) for log in logs)
                frame_times = sorted(r["t"] for log in logs for r in log if lo <= r["t"] <= hi)
                gaps = [b - a for a, b in zip(frame_times, frame_times[1:]) if b - a > 0.25]
                early = [a for a in alarms if lo - MERGE_S <= a < lo]
                if best is None:
                    cause = "no usable pose frames in the window"
                elif early:
                    cause = (f"an alarm fired {lo - early[-1] + BEFORE_S:.1f}s before the marked fall time, just outside "
                             f"the match window (counted as a false alarm), and the person was still FALLING/FALLEN")
                elif best["raw_peak"] < thr:
                    cause = f"model never reached {thr} (raw peak {best['raw_peak']:.3f})"
                elif best["ema_peak"] < thr:
                    cause = (f"raw probability reached {thr} for {best['raw_longest_run']} frame(s), "
                             f"but smoothing kept the EMA below it (EMA peak {best['ema_peak']:.3f})")
                elif best["max_counter"] < need:
                    cause = (f"EMA >= {thr} for at most {best['ema_longest_run']} consecutive frame(s); "
                             f"the confirmation counter peaked at {best['max_counter']} of {need}")
                else:
                    cause = "confirmation reached but the alarm fell outside the match window or merged with another alarm"
                entry = {"clip": clip, "fall": n, "fall_time_s": t_fall, "fold": int(fold), "caught": bool(hit),
                         "threshold": thr, "confirm_frames": need, "alarms_near": near, "cause": cause,
                         "tracks_in_window": tracks_in_window, "pose_gaps_over_0_25s": len(gaps),
                         "longest_pose_gap_s": max(gaps, default=0.0), **(best or {})}
                report.append(entry)
                if best is not None:
                    with (OUT / f"{clip}_fall{n}.csv").open("w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=["t", "raw_p_down", "ema_p_down", "counter", "state", "reason"])
                        w.writeheader()
                        w.writerows(best_win)

    (OUT / "audit.json").write_text(json.dumps({"preset": cfg, "falls": report}, indent=2, default=float), encoding="utf-8")
    lines = [f"# Missed-fall audit (hard-negative TCN, out-of-fold, preset {cfg})", "",
             f"Window: {BEFORE_S}s before to {AFTER_S}s after each marked fall. Counts are detector calls (video frames).", "",
             "| Fall | Raw peak | Raw frames >= thr (longest run) | EMA peak | EMA frames >= thr (longest run) | Counter peak / needed | Track ids in window | Pose gaps > 0.25 s | Cause |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for e in report:
        lines.append(f"| {e['clip'].replace('own_', '')} #{e['fall']} | {e.get('raw_peak', 0):.3f} | {e.get('raw_longest_run', 0)} | "
                     f"{e.get('ema_peak', 0):.3f} | {e.get('ema_longest_run', 0)} | {e.get('max_counter', 0)}/{e['confirm_frames']} | "
                     f"{e['tracks_in_window']} | {e['pose_gaps_over_0_25s']} (longest {e['longest_pose_gap_s']:.2f}s) | {e['cause']} |")
    (OUT / "audit.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
