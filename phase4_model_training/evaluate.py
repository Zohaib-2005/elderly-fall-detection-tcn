"""Evaluate the rule-based FallDetector on UR Fall + Le2i + CAUCAFall features (no model training).

Reads datasets/processed/{urfd,le2i,cauca}_frames.csv (from phase3_dataset_preparation/prepare_dataset.py),
replays fresh FallDetectors over the stored features, sweeps thresholds on the tune split,
measures each rule path's hit rate (= its confidence) and reports results on the test split.

Usage (from the project root):
    python phase4_model_training\\evaluate.py

"before" and the sweep baseline are the current FallDetector defaults. The replay check
uses EXTRACTION_PARAMS[dataset]: the settings each CSV was extracted with (all three
re-extracted on 2026-11-29 with the hips_above_feet column, while Fix 12 gated single
frames at 0.6). Update it when a CSV is re-extracted.
"""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase5_fall_detection_system.fall_classifier import FallDetector

FRAME_CSVS = [ROOT / "datasets" / "processed" / f"{d}_frames.csv"
              for d in ("urfd", "le2i", "cauca")]
SPLIT_JSON = ROOT / "datasets" / "splits" / "split.json"
REPORT_MD = ROOT / "phase4_model_training" / "results" / "dataset_results.md"
DATASETS = ("urfd", "le2i", "cauca")
# FallDetector settings each CSV was extracted with (differences from today's defaults).
_FIX12_FRAME = {"legs_under_threshold": 0.6, "legs_under_window_s": 0.0}
EXTRACTION_PARAMS = {"urfd": _FIX12_FRAME, "le2i": _FIX12_FRAME, "cauca": _FIX12_FRAME}

# Reasons with which the detector enters FALLING or FALLEN.
PATHS = ("fall_detected", "confirmed_fallen", "sustained_horizontal")
FLOAT_COLS = ("t", "body_angle", "hip_drop", "vertical_velocity", "body_aspect_ratio",
              "hips_above_feet")  # hips_above_feet: absent in CSVs made before 2026-11-29


def dataset_of(clip: str) -> str:
    for prefix in ("le2i", "cauca"):
        if clip.startswith(prefix + "_"):
            return prefix
    return "urfd"


def load_rows(*csv_paths) -> dict:
    """Rows grouped by clip, in file (frame) order; empty cells -> None."""
    by_clip = defaultdict(list)
    for csv_path in csv_paths:
        with open(csv_path, newline="") as fh:
            for raw in csv.DictReader(fh):
                row = dict(raw)
                for col in FLOAT_COLS:
                    value = raw.get(col, "")
                    row[col] = float(value) if value != "" else None
                row["track_id"] = int(raw["track_id"])
                by_clip[raw["clip"]].append(row)
    return dict(by_clip)


def all_clips() -> dict:
    """Clip -> 'fall' / 'adl' for every labelled clip (includes clips with no rows)."""
    from phase3_dataset_preparation.prepare_dataset import cauca_clips, le2i_clips, urfd_clips
    return {clip: label for clip, label, _, _ in urfd_clips() + le2i_clips() + cauca_clips()}


def load_or_make_split(path, clips: dict, seed=0) -> dict:
    """Half/half split stratified by dataset and label, saved to `path`. Clips already in
    the saved split never move; clips not in it yet are split the same way and added."""
    path = Path(path)
    split = json.loads(path.read_text()) if path.exists() else {"tune": [], "test": []}
    known = set(split["tune"]) | set(split["test"])
    new = {c: lab for c, lab in clips.items() if c not in known}
    if not new:
        return split
    rng = random.Random(seed)
    for group in sorted({(dataset_of(c), lab) for c, lab in new.items()}):
        names = sorted(c for c, lab in new.items() if (dataset_of(c), lab) == group)
        rng.shuffle(names)
        half = len(names) // 2
        split["tune"] = sorted(split["tune"] + names[:half])
        split["test"] = sorted(split["test"] + names[half:])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2))
    return split


def _replay(rows, params):
    """Yield (row, state, confidence, reason) with one fresh detector per track."""
    detectors = {}
    for row in rows:
        det = detectors.get(row["track_id"])
        if det is None:
            det = detectors[row["track_id"]] = FallDetector(**params)
        _, conf, reason = det.process_frame(
            body_angle=row["body_angle"],
            vertical_velocity=row["vertical_velocity"],
            body_aspect_ratio=row["body_aspect_ratio"],
            landmark_quality=row["landmark_quality"],
            timestamp=row["t"],
            hip_drop=row["hip_drop"],
            hips_above_feet=row.get("hips_above_feet"),
        )
        yield row, det.current_state, conf, reason


def replay_clip(rows, params: dict) -> set:
    """Trigger paths (see PATHS) seen anywhere in the clip."""
    seen = set()
    for _, _, _, reason in _replay(rows, params):
        path = reason.split("|")[0]
        if path in PATHS:
            seen.add(path)
    return seen


def check_reproduces(rows_by_clip) -> int:
    """Rows whose replayed state differs from the state stored at extraction time."""
    return sum(state.value != row["state"]
               for clip, rows in rows_by_clip.items()
               for row, state, _, _ in _replay(rows, EXTRACTION_PARAMS[dataset_of(clip)]))


def score(clips, labels, rows_by_clip, params) -> dict:
    per_clip = {c: replay_clip(rows_by_clip.get(c, []), params) for c in clips}
    falls = [c for c in clips if labels[c] == "fall"]
    adls = [c for c in clips if labels[c] == "adl"]
    caught = sum(bool(per_clip[c]) for c in falls)
    return {
        "caught": caught,
        "missed": len(falls) - caught,
        "false_alarms": sum(bool(per_clip[c]) for c in adls),
        "falls": len(falls),
        "adls": len(adls),
        "per_clip": per_clip,
    }


def path_confidence(per_clip, labels) -> dict:
    """Per path: share of clips where it fired that are falls; None if it never fired."""
    conf = {}
    for path in PATHS:
        fired = [c for c, paths in per_clip.items() if path in paths]
        conf[path] = (sum(labels[c] == "fall" for c in fired) / len(fired)) if fired else None
    return conf


DEFAULTS = {name: getattr(FallDetector(), name) for name in (
    "hip_drop_threshold", "body_angle_threshold", "lying_angle_threshold",
    "sustained_horizontal_s")}
GRID = {
    "hip_drop_threshold": [0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16],
    "body_angle_threshold": [0.30, 0.35, 0.40, 0.45],
    "lying_angle_threshold": [0.38, 0.42, 0.46],
    "sustained_horizontal_s": [1.5, 2.0, 3.0],
}


def _distance(params):
    return sum(abs(params[k] - DEFAULTS[k]) / DEFAULTS[k] for k in params)


def sweep(tune_clips, labels, rows_by_clip):
    """Best params on the tune split. Only settings at least as good as the current
    defaults on both counts (caught, false alarms) qualify; among those: most caught,
    then fewest false alarms, then smallest change. Returns (best_params, table), table
    sorted with qualifying settings first."""
    exit_angle = FallDetector().exit_angle_threshold
    table = []
    for hd in GRID["hip_drop_threshold"]:
        for ba in GRID["body_angle_threshold"]:
            if exit_angle >= ba:
                continue
            for la in GRID["lying_angle_threshold"]:
                for sh in GRID["sustained_horizontal_s"]:
                    params = {"hip_drop_threshold": hd, "body_angle_threshold": ba,
                              "lying_angle_threshold": la, "sustained_horizontal_s": sh}
                    res = score(tune_clips, labels, rows_by_clip, params)
                    table.append((params, res["caught"], res["false_alarms"]))
    base = score(tune_clips, labels, rows_by_clip, {})
    worse = lambda e: e[1] < base["caught"] or e[2] > base["false_alarms"]
    table.sort(key=lambda e: (worse(e), -e[1], e[2], _distance(e[0])))
    return table[0][0], table


def clip_summary(clips, rows_by_clip):
    """Per clip: peak hip_drop, peak body_angle, longest spell (s) with angle >= 0.42."""
    out = {}
    for c in clips:
        rows = rows_by_clip.get(c, [])
        drops = [r["hip_drop"] for r in rows if r["hip_drop"] is not None]
        angles = [r["body_angle"] for r in rows if r["body_angle"] is not None]
        longest, since = 0.0, {}
        for r in rows:
            tid = r["track_id"]
            if r["body_angle"] is not None and r["body_angle"] >= 0.42:
                since.setdefault(tid, r["t"])
                longest = max(longest, r["t"] - since[tid])
            else:
                since.pop(tid, None)
        out[c] = (max(drops, default=None), max(angles, default=None), longest)
    return out


def _stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return "n/a"
    return f"{values[len(values) // 2]:.2f} ({values[0]:.2f}-{values[-1]:.2f})"


def _fmt(conf):
    return "not observed (kept default)" if conf is None else f"{conf:.2f}"


def _by_dataset(clips):
    groups = {d: [c for c in clips if dataset_of(c) == d] for d in DATASETS}
    groups["all"] = list(clips)
    return groups


def write_report(path, labels, split, rows_by_clip, mismatches, best, table,
                 tests, conf_tune):
    """tests: {group: (score with defaults, score with best)} for the test split."""
    tune = split["tune"]
    summary = clip_summary(tune, rows_by_clip)
    no_person = sorted(c for c in labels if c not in rows_by_clip)
    lines = [
        "# Dataset evaluation of the rule-based detector (UR Fall + Le2i + CAUCAFall)",
        "",
        "Generated by `phase4_model_training/evaluate.py` from `datasets/processed/*_frames.csv`",
        "(live pipeline: MediaPipe lite, `PersonMonitor`; RGB half of each UR Fall frame,",
        "Le2i rooms with annotations only, CAUCAFall videos).",
        "",
    ]
    for d in DATASETS:
        clips = [c for c in labels if dataset_of(c) == d]
        lines.append(f"- {d}: {sum(labels[c] == 'fall' for c in clips)} fall, "
                     f"{sum(labels[c] == 'adl' for c in clips)} adl clips.")
    lines += [
        f"- Split (seed 0, stratified by dataset and label): {len(tune)} tune / "
        f"{len(split['test'])} test.",
        f"- Clips with no person detected: {', '.join(no_person) or 'none'}.",
        f"- Replay check: {mismatches} rows differ from the live states (should be 0).",
        "- A clip counts as triggered if any track enters FALLING or FALLEN.",
        "",
        "## Features per clip (tune split): median (min-max)",
        "",
        "| clips | peak hip_drop | peak body_angle | longest lying (angle >= 0.42), s |",
        "|---|---|---|---|",
    ]
    for d in DATASETS:
        for label in ("fall", "adl"):
            vals = [summary[c] for c in tune if labels[c] == label and dataset_of(c) == d]
            lines.append(f"| {d} {label} ({len(vals)}) | {_stats(v[0] for v in vals)} | "
                         f"{_stats(v[1] for v in vals)} | {_stats(v[2] for v in vals)} |")
    lines += ["", "## Thresholds", "", "| parameter | before | chosen (tune split) |",
              "|---|---|---|"]
    lines += [f"| `{k}` | {DEFAULTS[k]} | {best[k]} |" for k in DEFAULTS]
    top = table[0]
    lines += ["", f"Tune split with the chosen values: {top[1]} falls caught, "
              f"{top[2]} false alarms ({len(table)} combinations tried).", "",
              "## Test split (held out)", "",
              "| clips | thresholds | falls caught | falls missed | false alarms (adl clips) |",
              "|---|---|---|---|---|"]
    for group, (before, chosen) in tests.items():
        for name, res in (("before", before), ("chosen", chosen)):
            lines.append(f"| {group} | {name} | {res['caught']}/{res['falls']} | "
                         f"{res['missed']} | {res['false_alarms']}/{res['adls']} |")
    lines += ["", "## Measured confidence per rule path (tune split, chosen thresholds)", "",
              "Share of clips where the path fired that were real falls.", "",
              "| path | confidence |", "|---|---|"]
    lines += [f"| `{p}` | {_fmt(conf_tune[p])} |" for p in PATHS]
    per_clip = tests["all"][1]["per_clip"]
    missed = sorted(c for c, p in per_clip.items() if labels[c] == "fall" and not p)
    false = sorted(c for c, p in per_clip.items() if labels[c] == "adl" and p)
    lines += ["", "## Test split errors (chosen thresholds)", "",
              f"- Missed falls: {', '.join(missed) or 'none'}",
              f"- False alarms: {', '.join(false) or 'none'}", "",
              "## Limits", "",
              "- Dataset cameras differ from the live camera; `hip_drop` is in frame heights,",
              "  so check the values on own recordings.",
              "- Non-fall clips are few (UR Fall 40, Le2i 31, CAUCAFall 50) and short; false alarms per hour of",
              "  real use cannot be measured from these clips.",
              "- The selection rule was changed once after its first result on the test split",
              "  was seen (it picked hip_drop 0.06: 58/63 falls, 9/36 false alarms on test). The",
              "  chosen setting's test gain is one clip, so read it as 'no worse', not 'better'.",
              "- Clip-level scoring: a trigger anywhere in a fall clip counts as caught, even if",
              "  it is not at the annotated fall time.",
              "- Datasets are 25-30 FPS; the live pipeline runs ~12-16 FPS (per-frame velocity is",
              "  only the fallback descent signal).", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    labels = all_clips()
    rows_by_clip = load_rows(*[p for p in FRAME_CSVS if p.exists()])
    split = load_or_make_split(SPLIT_JSON, labels)
    mismatches = check_reproduces(rows_by_clip)
    print(f"Replay check: {mismatches} mismatches")

    best, table = sweep(split["tune"], labels, rows_by_clip)
    print(f"Best params (tune): {best} -> caught {table[0][1]}, false alarms {table[0][2]}")
    tune_best = score(split["tune"], labels, rows_by_clip, best)
    conf_tune = path_confidence(tune_best["per_clip"], labels)
    tests = {}
    for group, clips in _by_dataset(split["test"]).items():
        tests[group] = (score(clips, labels, rows_by_clip, {}),
                        score(clips, labels, rows_by_clip, best))
        for name, res in zip(("before", "chosen"), tests[group]):
            print(f"Test {group} {name}: caught {res['caught']}/{res['falls']}, "
                  f"false alarms {res['false_alarms']}/{res['adls']}")
    print(f"Path confidence (tune): {conf_tune}")
    write_report(REPORT_MD, labels, split, rows_by_clip, mismatches, best, table,
                 tests, conf_tune)
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()
