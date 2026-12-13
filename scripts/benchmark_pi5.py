"""End-to-end benchmark for the Raspberry Pi 5 (also runs on a laptop).

Measures, per frame, over N frames (default 500):
  read      camera or video read
  pose      MediaPipe Pose Landmarker Lite (detect_for_video)
  monitor   PersonMonitor.update: tracking + feature extraction + fall detector
            (with --detector ml this includes the ONNX TCN window inference)
  total     wall time per frame (end-to-end FPS = 1000 / mean total)
and logs CPU temperature, CPU use (system and this process), RAM (process RSS and system), 1-minute load,
CPU frequency and Pi throttle flags. --duration runs a sustained test and compares first- vs last-minute FPS.
No alerts, SMS, clips or display: only the detection pipeline is timed.

Usage (from the project root):
    python scripts/benchmark_pi5.py                         # camera from dashboard settings, ML detector
    python scripts/benchmark_pi5.py --video E:/fall_datasets/own/original/own_fall_left_1.mp4
    python scripts/benchmark_pi5.py --camera-type pi --frames 500 --detector rule
Results: experiments/benchmarks/bench_<time>.json (summary + per-second system log) and .csv (per frame).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.camera import open_camera
from core.ml_fall_detector import DEFAULT_ONNX_PATH
from core.person_monitor import PersonMonitor
from core.pose import create_landmarker, ensure_model, to_mp_image

OUT_DIR = ROOT / "experiments" / "benchmarks"


def cpu_temp_c() -> float | None:
    """Pi / Linux: thermal zone 0 in millidegrees. None elsewhere."""
    for path in ("/sys/class/thermal/thermal_zone0/temp",):
        try:
            return int(Path(path).read_text().strip()) / 1000.0
        except (OSError, ValueError):
            pass
    return None


def cpu_freq_mhz() -> float | None:
    try:
        return int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def throttled() -> str | None:
    """Pi firmware throttle flags (0x0 = never throttled); needs vcgencmd."""
    try:
        import subprocess
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2)
        return out.stdout.strip() or None
    except (OSError, ValueError, Exception):
        return None


_PREV_STAT = {}


def system_cpu_percent() -> float | None:
    """All-core CPU use since the previous call, from /proc/stat (Linux); psutil elsewhere if installed."""
    try:
        f = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        idle, total = f[3] + f[4], sum(f)
        prev = _PREV_STAT.get("cpu")
        _PREV_STAT["cpu"] = (idle, total)
        if prev is None or total == prev[1]:
            return None
        return 100.0 * (1 - (idle - prev[0]) / (total - prev[1]))
    except (OSError, ValueError, IndexError):
        try:
            import psutil
            return psutil.cpu_percent(interval=None)
        except Exception:
            return None


def memory_mb() -> dict:
    """Process RSS and system used/total memory in MB (Linux /proc; psutil elsewhere if installed)."""
    out = {"rss_mb": None, "sys_used_mb": None, "sys_total_mb": None}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rss_mb"] = int(line.split()[1]) / 1024
        info = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
        out["sys_total_mb"] = info["MemTotal"] / 1024
        out["sys_used_mb"] = (info["MemTotal"] - info["MemAvailable"]) / 1024
    except (OSError, ValueError, KeyError, IndexError):
        try:
            import psutil
            vm = psutil.virtual_memory()
            out.update(rss_mb=psutil.Process().memory_info().rss / 2**20,
                       sys_used_mb=(vm.total - vm.available) / 2**20, sys_total_mb=vm.total / 2**20)
        except Exception:
            pass
    return out


def load_avg() -> float | None:
    try:
        return os.getloadavg()[0]
    except (OSError, AttributeError):
        return None


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--duration", type=float, default=0,
                    help="seconds to run instead of --frames (sustained test, e.g. 600 for 10 minutes)")
    ap.add_argument("--warmup", type=int, default=20, help="frames run before timing starts")
    ap.add_argument("--video", default=None, help="read frames from this file instead of a camera (loops)")
    ap.add_argument("--camera-index", type=int, default=None)
    ap.add_argument("--camera-type", choices=("pi", "usb"), default=None)
    ap.add_argument("--detector", choices=("ml", "rule"), default="ml")
    ap.add_argument("--model", default=str(DEFAULT_ONNX_PATH))
    ap.add_argument("--sensitivity", default="medium")
    args = ap.parse_args()

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"cannot open video {args.video}")
        source = f"video:{Path(args.video).name}"
    else:
        kw = {}
        if args.camera_index is not None:
            kw["index"] = args.camera_index
        if args.camera_type:
            kw["camera_type"] = args.camera_type
        cap = open_camera(**kw)
        source = f"camera:{args.camera_type or 'auto'}"

    landmarker = create_landmarker(ensure_model())
    monitor = PersonMonitor(sensitivity=args.sensitivity, detector_type=args.detector, model_path=args.model)
    print(f"Source {source} | detector {monitor.detector_type} | model {Path(args.model).name} | "
          f"{args.frames} timed frames after {args.warmup} warm-up", flush=True)

    rows, syslog = [], []
    t_start = time.perf_counter()
    last_log = 0.0
    proc0 = time.process_time()
    last_proc, last_wall = proc0, t_start
    system_cpu_percent()  # prime the /proc/stat delta
    ts_ms = 0
    n = 0
    try:
        while (time.perf_counter() - t_start < args.duration) if args.duration else (n < args.frames + args.warmup):
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok and args.video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok:
                print("frame read failed; stopping", flush=True)
                break
            t1 = time.perf_counter()
            h, w = frame.shape[:2]
            ts_ms = max(int((t1 - t_start) * 1000), ts_ms + 1)  # strictly increasing for detect_for_video
            result = landmarker.detect_for_video(to_mp_image(frame), ts_ms)
            t2 = time.perf_counter()
            people = monitor.update(result.pose_landmarks or [], ts_ms, w, h)
            t3 = time.perf_counter()
            n += 1
            if n > args.warmup:
                rows.append({"frame": n - args.warmup, "read_ms": (t1 - t0) * 1e3, "pose_ms": (t2 - t1) * 1e3,
                             "monitor_ms": (t3 - t2) * 1e3, "total_ms": (t3 - t0) * 1e3,
                             "people": len(people)})
            now = t3 - t_start
            if now - last_log >= 1.0:
                last_log = now
                proc, wall = time.process_time(), time.perf_counter()
                entry = {"t_s": round(now, 1), "frames": n, "cpu_temp_c": cpu_temp_c(), "load_1m": load_avg(),
                         "cpu_mhz": cpu_freq_mhz(), "system_cpu_pct": system_cpu_percent(),
                         "process_cpu_pct": 100.0 * (proc - last_proc) / max(wall - last_wall, 1e-9), **memory_mb()}
                last_proc, last_wall = proc, wall
                syslog.append(entry)
                print(f"  t={now:6.1f}s frames={n:5d} temp={entry['cpu_temp_c']} cpu={entry['system_cpu_pct']} "
                      f"proc={entry['process_cpu_pct']:.0f}% rss={entry['rss_mb']} MB mhz={entry['cpu_mhz']}", flush=True)
    finally:
        cap.release()
        landmarker.close()

    if not rows:
        sys.exit("no frames timed")
    wall = sum(r["total_ms"] for r in rows) / 1000.0
    summary = {
        "when": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(), "machine": platform.machine(), "system": platform.platform(),
        "python": platform.python_version(), "source": source, "detector": monitor.detector_type,
        "model": Path(args.model).name if monitor.detector_type == "ml" else None,
        "frames": len(rows), "fps": len(rows) / wall,
        "frames_with_person": sum(r["people"] > 0 for r in rows),
        "read_ms": stats([r["read_ms"] for r in rows]), "pose_ms": stats([r["pose_ms"] for r in rows]),
        "monitor_ms": stats([r["monitor_ms"] for r in rows]), "total_ms": stats([r["total_ms"] for r in rows]),
        "process_cpu_s": time.process_time() - proc0,
        "cpu_temp_c_max": max((e["cpu_temp_c"] for e in syslog if e["cpu_temp_c"] is not None), default=None),
        "cpu_temp_c_last": syslog[-1]["cpu_temp_c"] if syslog else None,
        "system_cpu_pct_mean": float(np.mean([e["system_cpu_pct"] for e in syslog if e["system_cpu_pct"] is not None]))
        if any(e["system_cpu_pct"] is not None for e in syslog) else None,
        "process_cpu_pct_mean": float(np.mean([e["process_cpu_pct"] for e in syslog])) if syslog else None,
        "rss_mb_max": max((e["rss_mb"] for e in syslog if e["rss_mb"] is not None), default=None),
        "sys_used_mb_max": max((e["sys_used_mb"] for e in syslog if e["sys_used_mb"] is not None), default=None),
        "fps_first_minute": None, "fps_last_minute": None,
        "throttled": throttled(),
        "system_log": syslog,
    }
    # sustained FPS: compare the first and last 60 s of timed frames
    t_acc, ends = 0.0, []
    for r in rows:
        t_acc += r["total_ms"] / 1000.0
        ends.append(t_acc)
    if t_acc >= 120:
        summary["fps_first_minute"] = sum(e <= 60 for e in ends) / 60.0
        summary["fps_last_minute"] = sum(e > t_acc - 60 for e in ends) / 60.0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"\nEnd-to-end: {summary['fps']:.1f} FPS over {len(rows)} frames "
          f"({summary['frames_with_person']} with a person)")
    for k in ("read_ms", "pose_ms", "monitor_ms", "total_ms"):
        s = summary[k]
        print(f"  {k:<10} mean {s['mean']:6.1f}  median {s['median']:6.1f}  p95 {s['p95']:6.1f}  max {s['max']:6.1f} ms")
    print(f"  max CPU temp {summary['cpu_temp_c_max']} C, throttled {summary['throttled']}, "
          f"system CPU {summary['system_cpu_pct_mean']}%, process CPU {summary['process_cpu_pct_mean']:.0f}%, "
          f"max RSS {summary['rss_mb_max']} MB, max system RAM used {summary['sys_used_mb_max']} MB")
    if summary["fps_first_minute"] is not None:
        print(f"  sustained: {summary['fps_first_minute']:.1f} FPS first minute, {summary['fps_last_minute']:.1f} FPS last minute")
    print(f"Saved {stem.with_suffix('.json')} and .csv")


if __name__ == "__main__":
    main()
