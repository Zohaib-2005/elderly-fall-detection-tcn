"""Controlled threshold / confirmation experiment for the hard-negative TCN (validation folds only).

Every setting is replayed on exactly the same data with exactly the same logic as
scripts/tune_ml_thresholds.py: the saved out-of-fold logits of the 5 CV fold models
(models/oof_logits_hn.npz), i.e. public-val clips (30, each scored by all 5 fold models) plus each own clip
scored by the fold model that never saw its video. The 149-clip public test split is never read
(tune_ml_thresholds._init refuses to run if a public test clip is in the data).

Metrics per setting:
  fall recall      own falls caught (evaluate_own.match window) + public-val fall clips that alarm
  false alarms/min own normal clips (alarms / minutes)
  normal alarmed   public-val normal clips that alarm at least once
  F1               precision = caught / (caught + all false alarms)
  detection delay  first alarm time minus the marked fall time: own falls (fall_times.json) and Le2i
                   public-val falls (annotated start frame); URFD/CAUCAFall have no fall time and are skipped

Writes experiments/threshold_confirm/results.json and results.md (separate from the baseline files).

Usage (from the project root):
    python evaluation/threshold_experiment.py [--workers 2]
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.tune_ml_thresholds as T
from evaluation.evaluate_own import AFTER_S, BEFORE_S, match

OOF = [str(ROOT / "models" / "oof_logits_hn.npz")]
ARCH = "TCN_HN"
OUT = ROOT / "experiments" / "threshold_confirm"

BASE = {"alarm_on": "falling", "ema_alpha": 0.65}
SETTINGS = [
    ("A: 0.92 / 8 frames (current default = Medium)", dict(BASE, enter_fall_prob=0.92, confirm_frames=8)),
    ("B: 0.92 / 6 frames", dict(BASE, enter_fall_prob=0.92, confirm_frames=6)),
    ("C: 0.92 / 5 frames", dict(BASE, enter_fall_prob=0.92, confirm_frames=5)),
    ("D: 0.90 / 8 frames", dict(BASE, enter_fall_prob=0.90, confirm_frames=8)),
    ("High: 0.86 / 8 frames", dict(BASE, enter_fall_prob=0.86, confirm_frames=8)),
    ("Low: 0.95 / 10 frames", dict(BASE, enter_fall_prob=0.95, confirm_frames=10)),
]


def _init():
    T._init(OOF, [ARCH])
    labels = json.loads(T.LABELS_JSON.read_text(encoding="utf-8"))
    T._G["le2i_bounds"] = {k: tuple(v) for k, v in labels["le2i_bounds"].items()}


def _time_of_frame(tracks, frame):
    for tr in tracks.values():
        idx = np.searchsorted(tr["frames"], frame)
        if idx < len(tr["frames"]):
            return float(tr["times"][idx])
    return None


def run(item):
    name, cfg = item
    g = T._G
    own = {"falls": 0, "caught": 0, "fa": 0, "min": 0.0}
    pub = {"falls": 0, "caught": 0, "fa": 0, "normal": 0, "alarmed": 0}
    delays_own, delays_le2i = [], []
    for fold in g["oof"][ARCH].values():
        for clip, logits in fold.items():
            trig, alarms = T._replay(clip, logits, cfg)
            tracks = g["tracks"][clip]
            if clip.startswith("own_"):
                if clip.startswith("own_fall_"):
                    times = g["truth"].get(clip, [])
                    hits, _ = match(alarms, times)
                    own["falls"] += len(hits)
                    own["caught"] += int(sum(hits))
                    for t_fall, hit in zip(times, hits):
                        if hit:
                            first = min(a for a in alarms if t_fall - BEFORE_S <= a <= t_fall + AFTER_S)
                            delays_own.append(first - t_fall)
                else:
                    own["fa"] += len(alarms)
                    own["min"] += T._clip_minutes(tracks)
            elif g["labels"][clip] == "fall":
                pub["falls"] += 1
                pub["caught"] += int(trig)
                if trig and clip in g["le2i_bounds"]:
                    t0 = _time_of_frame(tracks, g["le2i_bounds"][clip][0])
                    if t0 is not None:
                        delays_le2i.append(alarms[0] - t0)
            else:
                pub["normal"] += 1
                pub["alarmed"] += int(trig)
                pub["fa"] += len(alarms)
    caught, falls = own["caught"] + pub["caught"], own["falls"] + pub["falls"]
    recall = caught / falls
    precision = caught / max(caught + own["fa"] + pub["fa"], 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    def d(v):
        return {"n": len(v), "median_s": float(np.median(v)) if v else None, "mean_s": float(np.mean(v)) if v else None}
    return {"name": name, "config": cfg, "recall": recall, "precision": precision, "f1": f1,
            "own_caught": own["caught"], "own_falls": own["falls"], "own_fa": own["fa"], "own_min": own["min"],
            "own_fa_per_min": own["fa"] / own["min"], "pub_caught": pub["caught"], "pub_falls": pub["falls"],
            "pub_alarmed": pub["alarmed"], "pub_normal": pub["normal"],
            "delay_own": d(delays_own), "delay_le2i": d(delays_le2i)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    _init()
    if args.workers > 1:
        with Pool(args.workers, initializer=_init) as pool:
            results = pool.map(run, SETTINGS)
    else:
        results = [run(s) for s in SETTINGS]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"model": "models/fall_tcn_hn.onnx (out-of-fold logits)",
                                                  "data": "5 CV validation folds; public test not used",
                                                  "results": results}, indent=2, default=float), encoding="utf-8")
    lines = ["# Threshold / confirmation experiment (hard-negative TCN, validation folds only)", "",
             "All settings: alarm on FALLING, EMA 0.65. Same out-of-fold predictions and evaluation logic for every row.",
             "Own: 27 falls, 7.9 normal minutes. Public-val: 30 clips x 5 fold models = 90 fall and 60 normal replays.", "",
             "| Setting | Fall recall | Own falls | Public-val falls | Own false alarms / min | Public-val normal alarmed | F1 | Delay own (median) | Delay Le2i (median) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        do, dl = r["delay_own"], r["delay_le2i"]
        lines.append(f"| {r['name']} | {r['recall']*100:.1f}% | {r['own_caught']}/{r['own_falls']} | {r['pub_caught']}/{r['pub_falls']} | "
                     f"{r['own_fa_per_min']:.2f} ({r['own_fa']}) | {r['pub_alarmed']}/{r['pub_normal']} "
                     f"({r['pub_alarmed']/r['pub_normal']*100:.1f}%) | {r['f1']:.3f} | "
                     f"{do['median_s']:+.2f}s (n={do['n']}) | {dl['median_s']:+.2f}s (n={dl['n']}) |")
    lines += ["", "Delay = first alarm minus the marked fall time (own) or annotated fall start (Le2i); negative means "
              "the alarm came before the marked time (the marks are approximate)."]
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
