"""Checks for the TCN/GRU experiment: data leakage and that the detector really runs the ONNX file.

1. Leakage
   - public train / val / test clip sets do not overlap (ml_split.json)
   - in every cross-validation fold, no own clip is in both training and validation
     (fold lists from models/cv_results.json); augmented own copies are never used
   - the 5 own folds cover all 13 own originals exactly once
   - no window in a training set is byte-identical to a window in its validation/test set
     (catches duplicated recordings under different names)
2. ONNX loading
   - for each models/fall_<arch>.onnx: MLFallDetector(model_path=...) runs a real track and the
     logits it uses equal a direct onnxruntime call on the same window
   - PersonMonitor(detector_type="ml", model_path=...) builds MLFallDetector instances (not the
     rule detector), and the default PersonMonitor still uses the rule-based FallDetector

Usage (from the project root):
    python evaluation/verify_ml.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import onnxruntime as ort

from core.fall_detector import FallDetector
from core.ml_fall_detector import DEFAULT_ONNX_PATH, ML_TUNED_PRESETS, MLFallDetector
from core.person_monitor import PersonMonitor, _Person
from scripts.prepare_sequences import ML_SPLIT_JSON, TRACKS_CACHE_NPZ, TRUTH_JSON, label_track_frames, slice_track_windows

MODELS = ROOT / "models"
LABELS_JSON = ROOT / "datasets" / "processed" / "ml_labels.json"


def window_hashes(clips, tracks_by_clip, clip_labels, le2i_bounds, own_truth):
    hashes = set()
    for c in clips:
        tracks = tracks_by_clip.get(c) or {}
        if not tracks:
            continue
        tid = max(tracks, key=lambda t: len(tracks[t]["times"]))
        tr = tracks[tid]
        y = label_track_frames(c, clip_labels[c], tr, le2i_bounds, own_truth)
        X, _ = slice_track_windows(tr["times"], tr["feats"], y, stride=4)
        for w in X:
            hashes.add(hashlib.sha1(np.ascontiguousarray(w).tobytes()).hexdigest())
    return hashes


def main():
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS  " if cond else "FAIL  ") + msg)

    split = json.loads(ML_SPLIT_JSON.read_text(encoding="utf-8"))
    cv = json.loads((MODELS / "cv_results.json").read_text(encoding="utf-8"))
    labels = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
    clip_labels = labels["clip_labels"]
    le2i_bounds = {k: tuple(v) for k, v in labels["le2i_bounds"].items()}
    own_truth = {k: v for k, v in json.loads(TRUTH_JSON.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    own_all = sorted(split["own_train"] + split["own_val"] + split["own_test"])
    for c in own_all:
        clip_labels[c] = "fall" if c.startswith("own_fall_") else "adl"
    tracks_by_clip = np.load(TRACKS_CACHE_NPZ, allow_pickle=True)["tracks_by_clip"].item()

    pub_train = {c for c in split["train"] if not c.startswith("own_")}
    pub_val = {c for c in split["val"] if not c.startswith("own_")}
    pub_test = set(split["public_test"])
    print("== Leakage ==")
    check(not pub_train & pub_val, f"public train ({len(pub_train)}) and val ({len(pub_val)}) share no clip")
    check(not (pub_train | pub_val) & pub_test, f"public test ({len(pub_test)}) shares no clip with train/val")

    folds = cv["folds"]
    flat = [c for f in folds for c in f]
    check(sorted(flat) == own_all, f"{len(folds)} own folds cover all {len(own_all)} own originals exactly once")
    check(all(any(c.startswith("own_fall_") for c in f) and any(c.startswith("own_adl_") for c in f) for f in folds),
          "every own fold holds out at least one fall clip and one normal clip")
    check(not any("_aug" in c or "/" in c for c in flat), "no augmented own copies in any fold")

    test_hashes = window_hashes(sorted(pub_test), tracks_by_clip, clip_labels, le2i_bounds, own_truth)
    val_hashes = window_hashes(sorted(pub_val), tracks_by_clip, clip_labels, le2i_bounds, own_truth)
    for k, f in enumerate(folds):
        own_tr = [c for c in own_all if c not in f]
        tr_h = window_hashes(sorted(pub_train) + own_tr, tracks_by_clip, clip_labels, le2i_bounds, own_truth)
        va_h = val_hashes | window_hashes(f, tracks_by_clip, clip_labels, le2i_bounds, own_truth)
        check(not set(own_tr) & set(f), f"fold {k}: own train and own val share no video")
        check(not tr_h & va_h, f"fold {k}: no identical window in train and val ({len(tr_h)} vs {len(va_h)} windows)")
        check(not tr_h & test_hashes, f"fold {k}: no identical window in train and public test")

    print("\n== ONNX loading ==")
    sample_clip = "own_fall_left_1"
    tr = next(iter(tracks_by_clip[sample_clip].values()))
    for arch in ("tcn_hn", "tcn", "gru"):
        path = MODELS / f"fall_{arch}.onnx"
        if not path.exists():
            check(False, f"{path.name} exists")
            continue
        seen = []
        det = MLFallDetector(model_path=path)
        orig = det._run_model
        det._run_model = lambda w, orig=orig: (seen.append((w.copy(), orig(w))), seen[-1][1])[1]
        for i in range(min(200, len(tr["times"]))):
            det.process_frame(landmark_quality=str(tr["landmark_quality"][i]), timestamp=float(tr["times"][i]),
                              ml_vec=tr["feats"][i])
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        w, used = seen[-1]
        direct = sess.run(["logits"], {"sequence": w[None].astype(np.float32)})[0][0]
        check(len(seen) > 0 and np.allclose(used, direct, atol=1e-5),
              f"{path.name}: MLFallDetector ran it on {len(seen)} frames; logits match a direct onnxruntime call")
        mon = PersonMonitor(detector_type="ml", model_path=path)
        p = _Person(mon.sensitivity, detector_type=mon.detector_type, model_path=mon.model_path)
        check(isinstance(p.detector, MLFallDetector) and Path(p.detector.model_path) == path,
              f"PersonMonitor(detector_type='ml', model_path={path.name}) uses MLFallDetector with that file")

    mon = PersonMonitor()
    p = _Person(mon.sensitivity, detector_type=mon.detector_type, model_path=mon.model_path)
    d = p.detector
    check(isinstance(d, MLFallDetector) and Path(d.model_path) == DEFAULT_ONNX_PATH
          and DEFAULT_ONNX_PATH.name == "fall_tcn_hn.onnx",
          f"default PersonMonitor uses MLFallDetector with {DEFAULT_ONNX_PATH.name}")
    preset = ML_TUNED_PRESETS["medium"]
    check(all(getattr(d, k) == v for k, v in preset.items()),
          f"default detector runs the tuned preset {preset}")
    mon = PersonMonitor(detector_type="rule")
    p = _Person(mon.sensitivity, detector_type=mon.detector_type, model_path=mon.model_path)
    check(isinstance(p.detector, FallDetector), "detector_type='rule' still gives the rule-based FallDetector")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
