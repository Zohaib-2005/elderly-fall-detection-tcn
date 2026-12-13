"""Peak out-of-fold TCN fall probability around each of the 27 own falls (no training).

For every own fall (marked time in datasets/annotations/fall_times.json), uses the saved out-of-fold logits
of the CV fold model that never saw that video (models/oof_logits.npz) and reports, inside the evaluate_own
match window around the fall:
  - raw peak of P(FALLING) + P(FALLEN)
  - peak after EMA smoothing (the tuned preset's alpha)
  - "sustained" level: the highest value the smoothed probability holds for N consecutive frames
    (N = the preset's confirm_frames); the alarm needs this >= enter_fall_prob
and whether the tuned preset caught the fall.

Usage (from the project root):
    python evaluation/own_fall_peaks.py [--arch TCN] [--oof models/oof_logits.npz]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ml_fall_detector import MLFallDetector
from evaluation.evaluate_ml import replay_clip_tracks
from evaluation.evaluate_own import AFTER_S, BEFORE_S, match


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="TCN")
    ap.add_argument("--oof", default=str(ROOT / "models" / "oof_logits.npz"))
    ap.add_argument("--preset", default=str(ROOT / "models" / "tuned_presets.json"))
    args = ap.parse_args()

    oof = np.load(args.oof, allow_pickle=True)["oof"].item()[args.arch]
    cfg = json.loads(Path(args.preset).read_text(encoding="utf-8"))[args.arch]["config"]
    tracks_by_clip = np.load(ROOT / "datasets" / "processed" / "ml_tracks_cache.npz", allow_pickle=True)["tracks_by_clip"].item()
    truth = {k: v for k, v in json.loads((ROOT / "datasets" / "annotations" / "fall_times.json").read_text()).items()
             if not k.startswith("_")}
    alpha, need = cfg.get("ema_alpha", 0.45), cfg.get("confirm_frames", 2)

    rows = []
    for fold, clips in oof.items():
        for clip, logits_per_track in clips.items():
            if not clip.startswith("own_fall_"):
                continue
            tracks = tracks_by_clip[clip]
            # 1) times at which the model ran, per track (same order as the saved logits)
            series = []
            it = iter(logits_per_track)

            def make_rec():
                rows_it, times = iter(next(it)), []
                series.append(times)
                det = MLFallDetector(infer_fn=lambda b: None, **cfg)
                det._build_window = lambda now: None

                def run(_w, det=det):
                    times.append(det._now)
                    return next(rows_it)
                det._run_model = run
                return det
            replay_clip_tracks(tracks, make_rec)
            per_track = []
            for times, logits in zip(series, logits_per_track):
                p = softmax(np.asarray(logits, np.float64))
                p_down = p[:, 1] + p[:, 2]
                ema, prev, prev_t = np.empty_like(p_down), None, None
                for i, (t, v) in enumerate(zip(times, p_down)):
                    prev = v if (prev is None or (t - prev_t) > 0.5) else alpha * v + (1 - alpha) * prev
                    ema[i], prev_t = prev, t
                per_track.append((np.asarray(times), p_down, ema))
            # 2) tuned preset alarms for this clip
            it2 = iter(logits_per_track)

            def make_tuned():
                r = iter(next(it2))
                det = MLFallDetector(infer_fn=lambda b: None, **cfg)
                det._build_window = lambda now: None
                det._run_model = lambda w: next(r)
                return det
            _, alarms = replay_clip_tracks(tracks, make_tuned)
            hits, _ = match(alarms, truth.get(clip, []))
            for n, (t_fall, hit) in enumerate(zip(truth.get(clip, []), hits), 1):
                raw = smooth = sustained = 0.0
                for times, p_down, ema in per_track:
                    m = (times >= t_fall - BEFORE_S) & (times <= t_fall + AFTER_S)
                    if not m.any():
                        continue
                    raw, smooth = max(raw, float(p_down[m].max())), max(smooth, float(ema[m].max()))
                    e = ema[m]
                    if len(e) >= need:
                        sustained = max(sustained, float(max(e[i:i + need].min() for i in range(len(e) - need + 1))))
                rows.append((clip.replace("own_", ""), n, t_fall, fold, raw, smooth, sustained, bool(hit)))

    rows.sort()
    print(f"{args.arch} out-of-fold, preset {cfg}; window {BEFORE_S}s before to {AFTER_S}s after each marked fall")
    print("| Fall | # | Time (s) | Fold | Raw peak P(fall) | Smoothed peak | Held for "
          f"{need} frames | Caught at tuned preset |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for clip, n, t, fold, raw, smooth, sus, hit in rows:
        print(f"| {clip} | {n} | {t:.1f} | {fold} | {raw:.3f} | {smooth:.3f} | {sus:.3f} | {'yes' if hit else 'MISSED'} |")
    missed = [r for r in rows if not r[7]]
    print(f"\nCaught {len(rows) - len(missed)}/{len(rows)}. Missed falls, held level: "
          + ", ".join(f"{r[0]}#{r[1]}={r[6]:.2f}" for r in missed))
    for lo, hi in ((0.80, 0.92), (0.75, 0.80), (0.0, 0.75)):
        print(f"  missed with held level in [{lo:.2f}, {hi:.2f}): {sum(lo <= r[6] < hi for r in missed)}")


if __name__ == "__main__":
    main()
