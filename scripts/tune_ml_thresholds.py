"""Tune MLFallDetector post-processing on cross-validation predictions only.

Uses the out-of-fold model outputs saved by scripts/train_models.py (models/oof_logits.npz): for every CV fold,
the logits of that fold's model on its validation clips (public-val + the held-out own fold). The 149-clip
public test split is never read here.

Grid (per model, TCN and GRU separately):
  - alarm_on "falling": alarm as soon as FALLING is entered (current behaviour);
    enter_fall_prob x ema_alpha x confirm_frames
  - alarm_on "fallen": FALLING is only internal; alarm when FALLEN is confirmed, i.e. P(FALLEN) >= fallen_prob
    for fallen_confirm_s after FALLING (or sustained_fallen_s straight from NORMAL);
    enter_fall_prob x fallen_prob x fallen_confirm_s x ema_alpha x confirm_frames

Scored on validation exactly like evaluation/evaluate_ml.py: an own fall is caught if an alarm starts within the
evaluate_own window around its marked time; every alarm in a normal clip is a false alarm; a public-val fall
clip is caught if it alarms anywhere; a public-val normal clip counts once if it alarms.

Selection: maximise event F1 (precision = caught / (caught + false alarms)) subject to
  own false alarms per minute < 2.15 (rule baseline) and public-val normal clips alarmed < 11.5% (rule baseline).
If no setting meets both, the one with the smallest constraint violation is reported and flagged.
Writes models/tuned_presets.json and evaluation/results/ml_threshold_tuning.md.

Usage (from the project root):
    python scripts/tune_ml_thresholds.py --workers 2
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ml_fall_detector import MLFallDetector
from evaluation.evaluate_ml import replay_clip_tracks
from evaluation.evaluate_own import match

MODELS = ROOT / "models"
OOF_NPZ = MODELS / "oof_logits.npz"
TRACKS_NPZ = ROOT / "datasets" / "processed" / "ml_tracks_cache.npz"
LABELS_JSON = ROOT / "datasets" / "processed" / "ml_labels.json"
TRUTH_JSON = ROOT / "datasets" / "annotations" / "fall_times.json"
SPLIT_JSON = ROOT / "datasets" / "splits" / "ml_split.json"
PRESETS_JSON = MODELS / "tuned_presets.json"
REPORT_MD = ROOT / "evaluation" / "results" / "ml_threshold_tuning.md"

RULE_OWN_FA_PER_MIN = 17 / 7.9   # 2.15 (evaluation/results/own_results.md)
RULE_PUB_ALARM_RATE = 7 / 61     # 11.5% of public test normal clips

UNTUNED = {"alarm_on": "falling"}  # MLFallDetector medium preset, as in the first comparison

_G: dict = {}


def _init(oof_paths=None, archs=None):
    _G["oof"] = {}
    for path in (oof_paths or [OOF_NPZ]):
        _G["oof"].update(np.load(path, allow_pickle=True)["oof"].item())
    if archs:
        _G["oof"] = {a: v for a, v in _G["oof"].items() if a in archs}
    _G["tracks"] = np.load(TRACKS_NPZ, allow_pickle=True)["tracks_by_clip"].item()
    _G["labels"] = json.loads(LABELS_JSON.read_text(encoding="utf-8"))["clip_labels"]
    _G["truth"] = {k: v for k, v in json.loads(TRUTH_JSON.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    _G["public_test"] = set(split["public_test"])
    for arch in _G["oof"]:
        for fold in _G["oof"][arch].values():
            assert not set(fold) & _G["public_test"], "public test clip found in tuning data"


def grid_recovery():
    """Lower enter thresholds (0.70-0.92), alarm on FALLING or on confirmed FALLEN, and the post-fall
    recovery check on/off (it only suppresses alarms together with alarm_on='fallen')."""
    out = [dict(UNTUNED)]
    for enter, ema, conf in itertools.product((0.7, 0.75, 0.78, 0.8, 0.86, 0.92), (0.25, 0.45, 0.65), (2, 4, 8)):
        out.append({"alarm_on": "falling", "enter_fall_prob": enter, "ema_alpha": ema, "confirm_frames": conf})
    for rec, enter, fprob, fconf, ema, conf in itertools.product((False, True), (0.7, 0.75, 0.78, 0.8, 0.86, 0.92),
                                                                (0.65, 0.75), (0.35, 0.8), (0.25, 0.45, 0.65), (2, 4)):
        out.append({"alarm_on": "fallen", "recovery_check": rec, "enter_fall_prob": enter, "fallen_prob": fprob,
                    "fallen_confirm_s": fconf, "sustained_fallen_s": max(0.8, fconf),
                    "ema_alpha": ema, "confirm_frames": conf})
    return out


def grid():
    out = [dict(UNTUNED)]
    for enter, ema, conf in itertools.product((0.5, 0.65, 0.72, 0.8, 0.86, 0.92), (0.25, 0.45, 0.65), (2, 4, 6, 8)):
        out.append({"alarm_on": "falling", "enter_fall_prob": enter, "ema_alpha": ema, "confirm_frames": conf})
    for enter, fprob, fconf, ema, conf in itertools.product((0.65, 0.8, 0.92), (0.65, 0.75, 0.85, 0.92),
                                                           (0.35, 0.8, 1.5), (0.25, 0.45, 0.65), (2, 4)):
        out.append({"alarm_on": "fallen", "enter_fall_prob": enter, "fallen_prob": fprob,
                    "fallen_confirm_s": fconf, "sustained_fallen_s": max(0.8, fconf),
                    "ema_alpha": ema, "confirm_frames": conf})
    return out


def _clip_minutes(tracks) -> float:
    ends = [float(tr["times"][-1]) for tr in tracks.values() if len(tr["times"])]
    return max(ends) / 60.0 if ends else 0.0


def _replay(clip, logits_per_track, cfg):
    tracks = _G["tracks"].get(clip) or {}
    it = iter(logits_per_track)

    def make():
        rows = iter(next(it))
        det = MLFallDetector(infer_fn=lambda b: None, **cfg)
        det._build_window = lambda now: None
        det._run_model = lambda w: next(rows)
        return det
    return replay_clip_tracks(tracks, make) if tracks else (False, [])


def score(task):
    arch, cfg = task
    labels, truth = _G["labels"], _G["truth"]
    own = {"falls": 0, "caught": 0, "fa": 0, "min": 0.0}
    pub = {"falls": 0, "caught": 0, "fa": 0, "normal": 0, "alarmed": 0}
    for fold in _G["oof"][arch].values():
        for clip, logits in fold.items():
            trig, alarms = _replay(clip, logits, cfg)
            if clip.startswith("own_"):
                if clip.startswith("own_fall_"):
                    hits, _extra = match(alarms, truth.get(clip, []))
                    own["falls"] += len(hits)
                    own["caught"] += int(sum(hits))
                else:
                    own["fa"] += len(alarms)
                    own["min"] += _clip_minutes(_G["tracks"][clip])
            elif labels[clip] == "fall":
                pub["falls"] += 1
                pub["caught"] += int(trig)
            else:
                pub["normal"] += 1
                pub["alarmed"] += int(trig)
                pub["fa"] += len(alarms)
    caught, falls = own["caught"] + pub["caught"], own["falls"] + pub["falls"]
    fa = own["fa"] + pub["fa"]
    recall = caught / max(falls, 1)
    precision = caught / max(caught + fa, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    own_fa_min = own["fa"] / max(own["min"], 1e-9)
    pub_rate = pub["alarmed"] / max(pub["normal"], 1)
    feasible = own_fa_min < RULE_OWN_FA_PER_MIN and pub_rate < RULE_PUB_ALARM_RATE
    violation = max(0.0, own_fa_min / RULE_OWN_FA_PER_MIN - 1) + max(0.0, pub_rate / RULE_PUB_ALARM_RATE - 1)
    return {"arch": arch, "cfg": cfg, "f1": f1, "recall": recall, "precision": precision,
            "own_caught": own["caught"], "own_falls": own["falls"], "own_fa": own["fa"], "own_min": own["min"],
            "own_fa_min": own_fa_min, "pub_caught": pub["caught"], "pub_falls": pub["falls"],
            "pub_alarmed": pub["alarmed"], "pub_normal": pub["normal"], "pub_rate": pub_rate,
            "feasible": feasible, "violation": violation}


def cfg_str(cfg):
    if cfg == UNTUNED:
        return "untuned (medium preset, alarm on FALLING)"
    parts = [f"alarm on {cfg['alarm_on'].upper()}", f"enter p>={cfg['enter_fall_prob']}"]
    if cfg["alarm_on"] == "fallen":
        parts += [f"fallen p>={cfg['fallen_prob']} for {cfg['fallen_confirm_s']}s"]
    if cfg.get("recovery_check"):
        parts += ["recovery check"]
    parts += [f"EMA {cfg['ema_alpha']}", f"{cfg['confirm_frames']} confirm frames"]
    return ", ".join(parts)


def row(r):
    return (f"| {cfg_str(r['cfg'])} | {r['f1']:.3f} | {r['recall']*100:.1f}% | {r['precision']*100:.1f}% | "
            f"{r['own_caught']}/{r['own_falls']} | {r['own_fa']} ({r['own_fa_min']:.2f}/min) | "
            f"{r['pub_caught']}/{r['pub_falls']} | {r['pub_alarmed']}/{r['pub_normal']} ({r['pub_rate']*100:.1f}%) | "
            f"{'yes' if r['feasible'] else 'no'} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--oof", nargs="+", default=None, help="one or more oof_logits*.npz files (default models/oof_logits.npz)")
    ap.add_argument("--archs", default=None, help="only these models, e.g. TCN,TCN_HN")
    ap.add_argument("--grid", choices=("default", "recovery"), default="default",
                    help="recovery = lower enter thresholds + post-fall recovery check on/off")
    ap.add_argument("--tag", default="", help="suffix for outputs, e.g. hn -> models/tuned_presets_hn.json")
    args = ap.parse_args()
    global PRESETS_JSON, REPORT_MD
    if args.tag:
        PRESETS_JSON = PRESETS_JSON.with_name(f"tuned_presets_{args.tag}.json")
        REPORT_MD = REPORT_MD.with_name(f"ml_threshold_tuning_{args.tag}.md")
    arch_filter = [a.strip().upper() for a in args.archs.split(",")] if args.archs else None
    _init(args.oof, arch_filter)
    archs = sorted(_G["oof"])
    configs = grid_recovery() if args.grid == "recovery" else grid()
    tasks = [(a, c) for a in archs for c in configs]
    print(f"{len(configs)} settings x {len(archs)} models = {len(tasks)} replays of the validation folds", flush=True)
    t0 = time.perf_counter()
    if args.workers > 1:
        with Pool(args.workers, initializer=_init, initargs=(args.oof, arch_filter)) as pool:
            results = []
            for i, r in enumerate(pool.imap_unordered(score, tasks, chunksize=4), 1):
                results.append(r)
                if i % 50 == 0:
                    print(f"  {i}/{len(tasks)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    else:
        results = [score(t) for t in tasks]

    presets, lines = {}, [
        "# ML detector threshold tuning (validation folds only)",
        "",
        "Tuned on out-of-fold predictions of the 5 CV fold models: public-val clips (30, scored by all 5 fold",
        "models) plus each own clip scored by the fold model that never saw it. The public test split was not used.",
        f"Constraints: own false alarms < {RULE_OWN_FA_PER_MIN:.2f}/min and public-val normal clips alarmed",
        f"< {RULE_PUB_ALARM_RATE*100:.1f}% (rule baseline). Objective: event F1. Because own clips were used to tune,",
        "the tuned own numbers below are validation numbers, not an independent test.",
        "",
    ]
    hdr = ["| Setting | F1 | Recall | Precision | Own falls | Own false alarms | Public-val falls | Public-val normal alarmed | Meets both limits |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for arch in archs:
        rs = [r for r in results if r["arch"] == arch]
        feas = [r for r in rs if r["feasible"]]
        best = max(feas, key=lambda r: (r["f1"], r["recall"])) if feas else min(rs, key=lambda r: (r["violation"], -r["f1"]))
        base = next(r for r in rs if r["cfg"] == UNTUNED)
        presets[arch] = {"config": best["cfg"], "feasible": best["feasible"],
                         "validation": {k: v for k, v in best.items() if k not in ("cfg", "arch")}}
        lines += [f"## {arch}", "", f"Chosen: **{cfg_str(best['cfg'])}**"
                  + ("" if best["feasible"] else " (no setting met both limits; smallest violation shown)"),
                  f"{len(feas)} of {len(rs)} settings met both limits.", ""] + hdr + [row(best), row(base)]
        lines += ["", f"Top 10 feasible settings by F1 ({arch}):", ""] + hdr
        lines += [row(r) for r in sorted(feas, key=lambda r: (-r["f1"], -r["recall"]))[:10]] + [""]
    PRESETS_JSON.write_text(json.dumps(presets, indent=2, default=float), encoding="utf-8")
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {PRESETS_JSON} and {REPORT_MD} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
