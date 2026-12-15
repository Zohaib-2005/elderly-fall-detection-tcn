"""Evaluate the ONNX 1D TCN (MLFallDetector) vs the rule-based FallDetector baseline.

Replays cached per-clip tracks from datasets/processed/ml_tracks_cache.npz through
both detectors on:
  1. Validation split (datasets/splits/ml_split.json["val"]) for threshold calibration.
  2. Public held-out test split (ml_split.json["public_test"], 149 clips across
     URFD, Le2i, and CAUCAFall).
  3. Own recordings: both the leak-free held-out own_test subset and all 13 originals.

Writes evaluation/results/ml_vs_rule_results.md and prints a side-by-side comparison table.

Usage (from the project root):
    python evaluation/evaluate_ml.py
    python evaluation/evaluate_ml.py --no-calibrate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.fall_detector import FallDetector, FallState
from core.ml_fall_detector import DEFAULT_ONNX_PATH, MLFallDetector
from evaluation.evaluate import dataset_of
from evaluation.evaluate_own import AFTER_S, BEFORE_S, MERGE_S, match

TRACKS_CACHE_NPZ = ROOT / "datasets" / "processed" / "ml_tracks_cache.npz"
ML_SPLIT_JSON = ROOT / "datasets" / "splits" / "ml_split.json"
TRUTH_JSON = ROOT / "datasets" / "annotations" / "fall_times.json"
REPORT_MD = ROOT / "evaluation" / "results" / "ml_vs_rule_results.md"
META_JSON = ROOT / "models" / "fall_detector_meta.json"
CV_JSON = ROOT / "models" / "cv_results.json"

EVENT_STATES = (FallState.FALLING, FallState.FALLEN)


def _opt_float(val: float) -> float | None:
    return None if np.isnan(val) else float(val)


def replay_clip_tracks(tracks: dict, make_detector) -> tuple[bool, list[float]]:
    """Replay all tracks in a clip through a fresh detector per track.

    Returns (triggered_anywhere, merged_event_start_times).
    """
    triggered = False
    event_times: list[float] = []
    for tid in sorted(tracks):
        tr = tracks[tid]
        det = make_detector()
        prev_state = FallState.NORMAL
        for i in range(len(tr["times"])):
            t_s = float(tr["times"][i])
            ba = _opt_float(tr["body_angle"][i])
            vv = _opt_float(tr["vertical_velocity"][i])
            hd = _opt_float(tr["hip_drop"][i])
            ar = _opt_float(tr["body_aspect_ratio"][i])
            haf = _opt_float(tr["hips_above_feet"][i])
            lq = str(tr["landmark_quality"][i])

            if isinstance(det, MLFallDetector):
                det.process_frame(
                    body_angle=ba,
                    vertical_velocity=vv,
                    body_aspect_ratio=ar,
                    landmark_quality=lq,
                    timestamp=t_s,
                    hip_drop=hd,
                    hips_above_feet=haf,
                    ml_vec=tr["feats"][i],
                )
            else:
                det.process_frame(
                    body_angle=ba,
                    vertical_velocity=vv,
                    body_aspect_ratio=ar,
                    landmark_quality=lq,
                    timestamp=t_s,
                    hip_drop=hd,
                    hips_above_feet=haf,
                )
            state = det.current_state
            if state in EVENT_STATES:
                triggered = True
                if prev_state not in EVENT_STATES:
                    event_times.append(t_s)
            prev_state = state

    event_times.sort()
    merged: list[float] = []
    for t in event_times:
        if not merged or t - merged[-1] >= MERGE_S:
            merged.append(t)
    return triggered, merged


def score_public_clips(clips: list[str], clip_labels: dict[str, str], tracks_by_clip: dict, make_detector) -> dict:
    caught = falls = false_alarms = adls = 0
    missed_clips, fp_clips = [], []
    for c in clips:
        lab = clip_labels[c]
        tracks = tracks_by_clip.get(c, {})
        trig, _ = replay_clip_tracks(tracks, make_detector) if tracks else (False, [])
        if lab == "fall":
            falls += 1
            if trig:
                caught += 1
            else:
                missed_clips.append(c)
        else:
            adls += 1
            if trig:
                false_alarms += 1
                fp_clips.append(c)
    return {
        "caught": caught,
        "falls": falls,
        "missed": falls - caught,
        "false_alarms": false_alarms,
        "adls": adls,
        "recall": caught / max(falls, 1),
        "fpr": false_alarms / max(adls, 1),
        "missed_clips": sorted(missed_clips),
        "fp_clips": sorted(fp_clips),
    }


def score_own_clips(clips: list[str], truth: dict[str, list[float]], tracks_by_clip: dict, make_detector) -> dict:
    falls_caught = falls_total = fall_clip_fa = adl_fa = 0
    adl_minutes = 0.0
    for c in sorted(clips):
        tracks = tracks_by_clip.get(c, {})
        _, alarms = replay_clip_tracks(tracks, make_detector) if tracks else (False, [])
        if c.startswith("own_fall_"):
            want = truth.get(c, [])
            hit_flags, extra = match(alarms, want)
            falls_caught += sum(hit_flags)
            falls_total += len(hit_flags)
            fall_clip_fa += extra
        else:
            adl_fa += len(alarms)
            if tracks:
                max_t = max(float(tr["times"][-1]) for tr in tracks.values() if len(tr["times"]))
                adl_minutes += max_t / 60.0
    return {
        "caught": falls_caught,
        "falls": falls_total,
        "fall_clip_fa": fall_clip_fa,
        "adl_fa": adl_fa,
        "adl_minutes": adl_minutes,
    }


def calibrate_on_val(val_clips: list[str], clip_labels: dict[str, str], tracks_by_clip: dict, truth: dict) -> dict:
    """Grid search inference hysteresis/smoothing parameters on val split only."""
    # The exported model is trained on all 13 own clips, so calibrate on public-val only.
    pub_val = [c for c in val_clips if not c.startswith("own_")]
    own_val: list[str] = []

    best_obj = -1e9
    best_cfg = {"enter_fall_prob": 0.50, "fallen_prob": 0.52, "confirm_frames": 2, "ema_alpha": 0.45}

    for enter_p in (0.45, 0.52, 0.58, 0.65, 0.72):
        for confirm in (2, 3, 4):
            for ema in (0.35, 0.45, 0.60):
                cfg = {
                    "enter_fall_prob": enter_p,
                    "fallen_prob": max(enter_p, 0.52),
                    "confirm_frames": confirm,
                    "ema_alpha": ema,
                }
                pub_res = score_public_clips(
                    pub_val, clip_labels, tracks_by_clip, lambda cfg=cfg: MLFallDetector(**cfg)
                )
                own_res = score_own_clips(
                    own_val, truth, tracks_by_clip, lambda cfg=cfg: MLFallDetector(**cfg)
                )
                # Balance public recall & low false alarm rate + own val false alarms
                tot_falls = pub_res["falls"] + own_res["falls"]
                tot_caught = pub_res["caught"] + own_res["caught"]
                recall = tot_caught / max(tot_falls, 1)
                fpr = pub_res["fpr"]
                own_fa_pen = 0.04 * own_res["adl_fa"]
                obj = recall - 0.8 * fpr - own_fa_pen - 0.01 * confirm
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = cfg
    return best_cfg


def benchmark_latency(tracks_by_clip: dict, ml_cfg: dict, n_frames: int = 500) -> tuple[float, float]:
    """Measure average ms/frame for FallDetector vs MLFallDetector on real feature streams."""
    sample_tracks = []
    for clip in sorted(tracks_by_clip):
        for tr in tracks_by_clip[clip].values():
            sample_tracks.append(tr)
            if sum(len(x["times"]) for x in sample_tracks) >= n_frames:
                break
        if sum(len(x["times"]) for x in sample_tracks) >= n_frames:
            break

    # Warm up ORT session
    warm = MLFallDetector(**ml_cfg)
    warm.process_frame(landmark_quality="FULL_BODY_VALID", timestamp=0.05, ml_vec=sample_tracks[0]["feats"][0])

    t0 = time.perf_counter()
    count = 0
    for tr in sample_tracks:
        det = FallDetector()
        for i in range(len(tr["times"])):
            det.process_frame(
                body_angle=_opt_float(tr["body_angle"][i]),
                vertical_velocity=_opt_float(tr["vertical_velocity"][i]),
                body_aspect_ratio=_opt_float(tr["body_aspect_ratio"][i]),
                landmark_quality=str(tr["landmark_quality"][i]),
                timestamp=float(tr["times"][i]),
                hip_drop=_opt_float(tr["hip_drop"][i]),
                hips_above_feet=_opt_float(tr["hips_above_feet"][i]),
            )
            count += 1
    rule_ms = (time.perf_counter() - t0) * 1000.0 / max(count, 1)

    t0 = time.perf_counter()
    for tr in sample_tracks:
        det = MLFallDetector(**ml_cfg)
        for i in range(len(tr["times"])):
            det.process_frame(
                body_angle=_opt_float(tr["body_angle"][i]),
                vertical_velocity=_opt_float(tr["vertical_velocity"][i]),
                body_aspect_ratio=_opt_float(tr["body_aspect_ratio"][i]),
                landmark_quality=str(tr["landmark_quality"][i]),
                timestamp=float(tr["times"][i]),
                hip_drop=_opt_float(tr["hip_drop"][i]),
                hips_above_feet=_opt_float(tr["hips_above_feet"][i]),
                ml_vec=tr["feats"][i],
            )
    ml_ms = (time.perf_counter() - t0) * 1000.0 / max(count, 1)
    return rule_ms, ml_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-calibrate", action="store_true", help="Use default MLFallDetector preset without val tuning")
    ap.add_argument("--model", default=str(DEFAULT_ONNX_PATH),
                    help="ONNX model to evaluate, e.g. models/fall_tcn_hn.onnx or models/fall_tcn.onnx")
    ap.add_argument("--preset", default=None,
                    help="JSON from scripts/tune_ml_thresholds.py; uses the entry for this model (e.g. TCN_HN)")
    args = ap.parse_args()

    global MLFallDetector, META_JSON, REPORT_MD
    model_path = Path(args.model).resolve()
    base_cls = MLFallDetector

    class _ModelDetector(base_cls):
        def __init__(self, **kw):
            kw.setdefault("model_path", model_path)
            super().__init__(**kw)

    MLFallDetector = _ModelDetector  # every detector below uses --model
    stem = model_path.stem  # e.g. fall_tcn_hn
    if (model_path.parent / f"{stem}_meta.json").exists():
        META_JSON = model_path.parent / f"{stem}_meta.json"
    REPORT_MD = REPORT_MD.parent / f"ml_vs_rule_{stem}.md"

    split = json.loads(ML_SPLIT_JSON.read_text(encoding="utf-8"))
    truth = {k: v for k, v in json.loads(TRUTH_JSON.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    tracks_by_clip = np.load(TRACKS_CACHE_NPZ, allow_pickle=True)["tracks_by_clip"].item()

    # Build clip -> label lookup from split & naming conventions
    from evaluation.prepare_dataset import cauca_clips, le2i_clips, urfd_clips

    clip_labels = {c: lab for c, lab, _, _ in urfd_clips() + le2i_clips() + cauca_clips()}
    for c in split["own_train"] + split["own_val"] + split["own_test"]:
        clip_labels[c] = "fall" if c.startswith("own_fall_") else "adl"

    if args.preset:
        arch_key = stem.replace("fall_", "").upper()
        ml_cfg = json.loads(Path(args.preset).read_text(encoding="utf-8"))[arch_key]["config"]
        REPORT_MD = REPORT_MD.parent / f"ml_vs_rule_{stem}_tuned.md"
    elif args.no_calibrate:
        ml_cfg = {}
    else:
        ml_cfg = calibrate_on_val(split["val"], clip_labels, tracks_by_clip, truth)
    print(f"ML operating config (calibrated on val): {ml_cfg}")

    if META_JSON.exists() and not args.preset:
        meta = json.loads(META_JSON.read_text(encoding="utf-8"))
        meta["calibrated_config"] = ml_cfg
        META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    pub_test = split["public_test"]
    groups = {
        "urfd": [c for c in pub_test if dataset_of(c) == "urfd"],
        "le2i": [c for c in pub_test if dataset_of(c) == "le2i"],
        "cauca": [c for c in pub_test if dataset_of(c) == "cauca"],
        "all_public_test": pub_test,
    }

    pub_rule = {g: score_public_clips(cs, clip_labels, tracks_by_clip, FallDetector) for g, cs in groups.items()}
    pub_ml = {
        g: score_public_clips(cs, clip_labels, tracks_by_clip, lambda: MLFallDetector(**ml_cfg))
        for g, cs in groups.items()
    }

    own_all = sorted(split["own_train"] + split["own_val"] + split["own_test"])
    own_test = split["own_test"]
    own_test_rule = score_own_clips(own_test, truth, tracks_by_clip, FallDetector)
    own_test_ml = score_own_clips(own_test, truth, tracks_by_clip, lambda: MLFallDetector(**ml_cfg))
    own_all_rule = score_own_clips(own_all, truth, tracks_by_clip, FallDetector)
    own_all_ml = score_own_clips(own_all, truth, tracks_by_clip, lambda: MLFallDetector(**ml_cfg))

    rule_ms, ml_ms = benchmark_latency(tracks_by_clip, ml_cfg)

    meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.exists() else {}
    arch = meta.get("arch", "ML")
    cv = json.loads(CV_JSON.read_text(encoding="utf-8")) if CV_JSON.exists() else None

    lines = [
        f"# ML {arch} vs Rule-Based Baseline Comparison",
        "",
        "Generated by `evaluation/evaluate_ml.py` from cached MediaPipe Pose Lite tracks (`ml_tracks_cache.npz`).",
        f"- ONNX model: `{model_path.relative_to(ROOT).as_posix()}`",
        f"- ML config: `{ml_cfg or 'MLFallDetector medium preset (no tuning)'}`",
        f"- Inference latency (classifier only): Rule `{rule_ms:.3f} ms/frame` vs ML {arch} (ONNX CPU) `{ml_ms:.3f} ms/frame`",
        "",
        "## Public Held-Out Test Split (149 clips: URFD + Le2i + CAUCAFall)",
        "",
        f"| Dataset (Test) | Rule Baseline (Falls Caught) | Rule Baseline (False Alarms) | ML {arch} (Falls Caught) | ML {arch} (False Alarms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for g in ("urfd", "le2i", "cauca", "all_public_test"):
        r, m = pub_rule[g], pub_ml[g]
        lines.append(
            f"| {g} | {r['caught']}/{r['falls']} ({r['recall']*100:.1f}%) | "
            f"{r['false_alarms']}/{r['adls']} ({r['fpr']*100:.1f}%) | "
            f"{m['caught']}/{m['falls']} ({m['recall']*100:.1f}%) | "
            f"{m['false_alarms']}/{m['adls']} ({m['fpr']*100:.1f}%) |"
        )

    lines += [
        "",
        "## Own Recordings Comparison (First FALLING/FALLEN Trigger)",
        "",
        f"| Subset | Rule Baseline (Falls Caught) | Rule Baseline (Normal False Alerts) | ML {arch} (Falls Caught) | ML {arch} (Normal False Alerts) | Normal Minutes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if cv is not None:
        w = arch if arch in cv["own_oof"] else cv.get("winner", next(iter(cv["own_oof"])))
        oof = cv["own_oof"][w]
        o_falls = sum(r.get("falls", 0) for r in oof.values())
        o_caught = sum(r.get("caught", 0) for r in oof.values())
        o_fa = sum(r["alarms"] for r in oof.values() if r["label"] != "fall")
        lines.append(
            f"| own_all, out-of-fold (13 originals, 5-fold by video; each clip scored by a {w} that never saw it; "
            f"medium preset) | {own_all_rule['caught']}/{own_all_rule['falls']} | {own_all_rule['adl_fa']} | "
            f"{o_caught}/{o_falls} | {o_fa} | {own_all_rule['adl_minutes']:.1f} |"
        )
    lines += [
        (
            f"| own_all, final model (trained on all 13 clips, so optimistic) | {own_all_rule['caught']}/{own_all_rule['falls']} | "
            f"{own_all_rule['adl_fa']} | {own_all_ml['caught']}/{own_all_ml['falls']} | "
            f"{own_all_ml['adl_fa']} | {own_all_ml['adl_minutes']:.1f} |"
        ),
        "",
        f"## Public Held-Out Test Errors (ML {arch})",
        "",
        f"- Missed falls: {', '.join(pub_ml['all_public_test']['missed_clips']) or 'none'}",
        f"- False alarms: {', '.join(pub_ml['all_public_test']['fp_clips']) or 'none'}",
        "",
    ]

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(lines)
    REPORT_MD.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)


if __name__ == "__main__":
    main()
