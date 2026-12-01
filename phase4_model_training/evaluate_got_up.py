"""Does the got-up cancel lose real falls? Replay stored features through a real AlertManager.

Each clip's rows go through fresh FallDetectors (evaluate._replay) and one AlertManager
(alarm_seconds=0, no log, dry-run, sending and alarm stubbed) with now = row time: per-track
edge into FALLING or FALLEN, 60 s per-track cooldown, 10 s cancel window. With got_up on,
`standing` is the live rule of PersonResult.standing (body_angle < exit_angle_threshold and
hips_above_feet >= legs_under_threshold, default FallDetector thresholds) on the CSV columns.
An SMS counts when its record ends "sent".

Scoring:
- own recordings (originals and augmented copies): SMS alert times matched to the fall
  times with evaluate_own.match (same windows and merging as evaluate_own.py);
- public datasets, tune split only: a fall clip is caught if it sends >= 1 SMS, a normal
  clip is a false alarm if it sends >= 1 SMS.

Usage (from the project root):
    python phase4_model_training\\evaluate_got_up.py
"""

import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase4_model_training.evaluate import (
    FRAME_CSVS, SPLIT_JSON, _replay, all_clips, load_or_make_split, load_rows,
)
from phase4_model_training.evaluate_own import (
    EVENT_STATES, FRAMES_CSV, GROUPS, MERGE_S, TRUTH_JSON, alarm_times, match, split_name,
)
from phase5_fall_detection_system.alert_system import AlertManager
from phase5_fall_detection_system.fall_classifier import FallDetector

REPORT_MD = ROOT / "phase4_model_training" / "results" / "got_up_results.md"
_DEFAULT = FallDetector()
EXIT_ANGLE = _DEFAULT.exit_angle_threshold
LEGS_UNDER = _DEFAULT.legs_under_threshold


def is_standing(row) -> bool:
    angle, haf = row["body_angle"], row.get("hips_above_feet")
    return angle is not None and angle < EXIT_ANGLE and haf is not None and haf >= LEGS_UNDER


def sms_times(rows, got_up: bool) -> list:
    """Alert times of SMS that end "sent" when replaying `rows`, merged within MERGE_S.
    A got-up cancel also clears that person's cooldown (AlertManager, 2026-11-30)."""
    with contextlib.redirect_stdout(io.StringIO()):
        m = AlertManager(alarm_seconds=0, log_path=None, recipients=[])
        m.dry_run = True
        m._send_all = lambda text, record: None
        m._start_alarm = lambda: None
        for row, state, conf, reason in _replay(rows, {}):
            now = row["t"]
            m.update(state, conf, reason, track_id=row["track_id"], now=now,
                     standing=got_up and is_standing(row))
            m.tick(now=now)
        if rows:
            m.tick(now=rows[-1]["t"] + 60)
    times = []
    for t in sorted(r["alert_at"] for r in m.alerts_sent if r["status"] == "sent"):
        if not times or t - times[-1] >= MERGE_S:
            times.append(t)
    return times


VARIANTS = {  # name -> keyword arguments of sms_times
    "off": {"got_up": False},
    "on": {"got_up": True},
}


def own_scores(rows_by_clip, truth, times_fn):
    """({group: (caught, falls, false in fall clips, false in normal clips, normal minutes)},
    set of caught (clip, fall time) on the originals)."""
    out, caught_orig = {g: [0, 0, 0, 0, 0.0] for g in GROUPS}, set()
    for clip, rows in rows_by_clip.items():
        base, group = split_name(clip)
        falls = truth.get(base, [])
        caught, extra = match(times_fn(rows), falls)
        tot = out[group]
        tot[0] += sum(caught)
        tot[1] += len(caught)
        if group == "original":
            caught_orig |= {(clip, f) for f, c in zip(falls, caught) if c}
        if clip.startswith("own_fall_"):
            tot[2] += extra
        else:
            tot[3] += extra
            tot[4] += rows[-1]["t"] / 60 if rows else 0.0
    return {g: tuple(v) for g, v in out.items() if v[1] or v[4]}, caught_orig


def public_tune(rows_by_clip, tune, kwargs):
    """{tune clip: sends >= 1 SMS}."""
    return {clip: bool(sms_times(rows_by_clip.get(clip, []), **kwargs)) for clip in tune}


def _diff(a, b):
    """'clip @fall s' for each (clip, fall time) in a but not in b."""
    return ", ".join(f"{c} @{f} s" for c, f in sorted(a - b)) or "none"


def main():
    truth = {k: v for k, v in json.loads(TRUTH_JSON.read_text()).items() if not k.startswith("_")}
    own = load_rows(FRAMES_CSV)
    own_res = {"alarm starts (ref)": own_scores(
        own, truth, lambda rows: alarm_times(rows, states=EVENT_STATES))}
    for name, kw in VARIANTS.items():
        own_res[name] = own_scores(own, truth, lambda rows, kw=kw: sms_times(rows, **kw))

    labels = all_clips()
    pub_rows = load_rows(*[p for p in FRAME_CSVS if p.exists()])
    tune = load_or_make_split(SPLIT_JSON, labels)["tune"]
    falls = [c for c in tune if labels[c] == "fall"]
    adls = [c for c in tune if labels[c] == "adl"]
    pub = {name: public_tune(pub_rows, tune, kw) for name, kw in VARIANTS.items()}

    lines = [
        "# Got-up cancel: replay measurement",
        "",
        "Generated by `phase4_model_training/evaluate_got_up.py`. Stored features replayed",
        "through FallDetector defaults and a real AlertManager (edge into FALLING/FALLEN per",
        "track, 60 s per-track cooldown, 10 s cancel window). got_up on: a pending SMS is",
        f"cancelled after >= 2 s of standing (body_angle < {EXIT_ANGLE}, hips_above_feet >= "
        f"{LEGS_UNDER}); gaps > 0.5 s break the streak; a got_up cancel also clears that",
        "track's 60 s cooldown, so a re-fall after getting up alerts again (adopted 2026-11-30).",
        "",
        "## Own recordings (per fall, `evaluate_own.match`, alarms merged within "
        f"{MERGE_S:.0f} s)",
        "",
        "`alarm starts (ref)` = evaluate_own.py's first-of-FALLING/FALLEN alarm starts (no",
        "cooldown), for comparison with earlier reports. The SMS rows are lower mainly because",
        "of the 60 s per-track cooldown: our fall clips repeat falls every ~10 s on the same",
        "track, so later falls are suppressed (with cooldown 0 the off replay gives 21/27 and",
        "17 again).",
        "",
        "| clips | variant | falls caught | false SMS in fall clips | false SMS in normal clips "
        "| normal minutes |",
        "|---|---|---|---|---|---|",
    ]
    groups = list(own_res["off"][0])
    copies = [g for g in groups if g != "original"]
    for label, gs in [(g, [g]) for g in groups] + [("all copies", copies)]:
        for name, (res, _) in own_res.items():
            v = [sum(res[g][i] for g in gs) for i in range(5)]
            lines.append(f"| {label} | {name} | {v[0]}/{v[1]} | {v[2]} | {v[3]} | {v[4]:.1f} |")
    off_caught = own_res["off"][1]
    lines += ["", "Own original falls vs got_up off:", ""]
    for name in list(VARIANTS)[1:]:
        caught = own_res[name][1]
        lines.append(f"- {name}: lost {_diff(off_caught, caught)}; gained "
                     f"{_diff(caught, off_caught)}")

    lines += [
        "",
        "## Public datasets, tune split (clip level)",
        "",
        "| variant | fall clips with >= 1 SMS | normal clips with >= 1 SMS |",
        "|---|---|---|",
    ]
    for name, res in pub.items():
        lines.append(f"| {name} | {sum(res[c] for c in falls)}/{len(falls)} | "
                     f"{sum(res[c] for c in adls)}/{len(adls)} |")
    lines += ["", "Tune clips vs got_up off:", ""]
    for name in list(VARIANTS)[1:]:
        res, off = pub[name], pub["off"]
        lost = [c for c in falls if off[c] and not res[c]]
        gained = [c for c in falls if res[c] and not off[c]]
        quiet = [c for c in adls if off[c] and not res[c]]
        lines.append(f"- {name}: fall clips lost {', '.join(sorted(lost)) or 'none'}; gained "
                     f"{', '.join(sorted(gained)) or 'none'}; normal clips no longer alerting "
                     f"{', '.join(sorted(quiet)) or 'none'}")
    lines.append("")
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
