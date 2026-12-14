"""Train a compact 1D TCN and a GRU side by side on the same video-grouped folds and export both to ONNX.

Data comes from the cached MediaPipe tracks written by scripts/prepare_sequences.py
(datasets/processed/ml_tracks_cache.npz), so no video is decoded here.

Splits (all grouped by source video, so no recording contributes frames to two sets):
  - Public clips: train / val from datasets/splits/ml_split.json. The public held-out
    test split (same 149 clips as the rule-based baseline) is never touched here.
  - Own original recordings (13 clips, 27 falls): StratifiedGroupKFold (5 folds, grouped by
    video, stratified by fall/normal), so every fold has fall and normal own clips in both
    training and validation. Augmented own copies are not used (no cached tracks).

For each fold, both models train on public-train + own clips outside the fold and are scored
on public-val + the own fold. Each own clip is therefore scored by models that never saw it,
which gives out-of-fold numbers over all 27 own falls.

Validation metrics per model (averaged over folds, plus pooled own out-of-fold):
  - window macro F1 and fall F1 (FALLING|FALLEN vs NORMAL)
  - event fall recall: public-val fall clips that trigger + own falls caught (evaluate_own.match)
  - false alarms per minute of normal activity (alarms in normal clips / their minutes)
  - ONNX CPU latency per 32-frame window (2 threads, batch 1, median of 300 runs)

No model is selected or made the default. After cross-validation, both models are retrained on
public-train + all 13 own clips (checkpoint chosen on public-val) and exported side by side to
models/fall_tcn.onnx and models/fall_gru.onnx. Training uses CUDA when available (e.g. Colab);
replay, ONNX export and latency always run on CPU. Labels are cached in datasets/processed/ml_labels.json
so the script also runs where the raw videos (E:/fall_datasets) are absent.

Usage (from the project root):
    python scripts/train_models.py
    python scripts/train_models.py --epochs 30 --threads 2
    python scripts/train_models.py --final-only GRU      # retrain/export one model only
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ml_fall_detector import MLFallDetector
from core.ml_features import ML_NUM_FEATURES, ML_WINDOW_SIZE
from evaluation.evaluate_ml import replay_clip_tracks
from evaluation.evaluate_own import match
from evaluation.prepare_dataset import CAUCA_DIR, LE2I_DIR, RAW_DIR as URFD_DIR, cauca_clips, le2i_clips, urfd_clips
from scripts.prepare_sequences import (
    CLASS_NAMES,
    ML_SPLIT_JSON,
    TRACKS_CACHE_NPZ,
    TRUTH_JSON,
    label_track_frames,
    le2i_fall_bounds,
    slice_track_windows,
)
from scripts.train_tcn import FocalLoss, SequenceDataset, evaluate_windows

MODELS_DIR = ROOT / "models"
CV_JSON = MODELS_DIR / "cv_results.json"
OOF_NPZ = MODELS_DIR / "oof_logits.npz"  # per fold/model/val clip: model logits for every frame of every track
OOF_LOGITS: dict = {}  # {arch: {fold: {clip: [logits per track (sorted track ids)]}}}
_CURRENT = {"arch": None, "fold": None}
REPORT_MD = ROOT / "evaluation" / "results" / "tcn_vs_gru_results.md"

LABELS_JSON = ROOT / "datasets" / "processed" / "ml_labels.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



# --------------------------------------------------------------------------- models

class CausalBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, k: int = 3, dropout: float = 0.15):
        super().__init__()
        self.pad = dilation * (k - 1)
        self.conv1 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(F.relu(self.bn1(self.conv1(F.pad(x, (self.pad, 0))))))
        h = self.drop(F.relu(self.bn2(self.conv2(F.pad(h, (self.pad, 0))))))
        return F.relu(h + x)


class TCN(nn.Module):
    """3 dilated causal residual blocks (dilation 1, 2, 4), receptive field 29 frames."""

    def __init__(self, in_f: int = ML_NUM_FEATURES, ch: int = 40, n_cls: int = 3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_f, ch, 1), nn.BatchNorm1d(ch), nn.ReLU())
        self.blocks = nn.Sequential(CausalBlock(ch, 1), CausalBlock(ch, 2), CausalBlock(ch, 4))
        self.head = nn.Sequential(nn.Linear(ch * 2, ch), nn.ReLU(), nn.Dropout(0.2), nn.Linear(ch, n_cls))

    def forward(self, x):  # x: (B, T, F)
        h = self.blocks(self.stem(x.transpose(1, 2)))
        return self.head(torch.cat([h[:, :, -1], h[:, :, -4:].mean(-1)], dim=-1))


class GRUNet(nn.Module):
    """2-layer GRU classifier reading the final hidden state."""

    def __init__(self, in_f: int = ML_NUM_FEATURES, hidden: int = 48, n_cls: int = 3):
        super().__init__()
        self.norm = nn.LayerNorm(in_f)
        self.gru = nn.GRU(in_f, hidden, num_layers=2, batch_first=True, dropout=0.15)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, n_cls))

    def forward(self, x):
        out, _ = self.gru(self.norm(x))
        return self.head(out[:, -1])


ARCHS = {"TCN": TCN, "GRU": GRUNet}


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- data

def build_windows(clips, tracks_by_clip, clip_labels, le2i_bounds, own_truth, stride, oversample,
                  return_adl=False):
    """Windows + labels for the clips. With return_adl, also a bool mask: window comes from a normal
    (ADL) clip such as walking, hopping, kneeling, sitting down or picking up an object."""
    xs, ys, adl = [], [], []
    for clip in clips:
        tracks = tracks_by_clip.get(clip) or {}
        if not tracks:
            continue
        tid = max(tracks, key=lambda t: len(tracks[t]["times"]))
        tr = tracks[tid]
        y = label_track_frames(clip, clip_labels[clip], tr, le2i_bounds, own_truth)
        xw, yw = slice_track_windows(tr["times"], tr["feats"], y, stride=stride, oversample_events=oversample)
        if len(xw):
            xs.append(xw)
            ys.append(yw)
            adl.append(np.full(len(yw), clip_labels[clip] != "fall"))
    if not xs:
        X, Y, A = np.empty((0, ML_WINDOW_SIZE, ML_NUM_FEATURES), np.float32), np.empty((0,), np.int64), np.empty((0,), bool)
    else:
        X, Y, A = np.concatenate(xs), np.concatenate(ys), np.concatenate(adl)
    return (X, Y, A) if return_adl else (X, Y)


def mine_hard_negatives(model, X, y, adl, threshold):
    """Indices of NORMAL windows from normal clips that the model scores as a fall:
    P(FALLING) + P(FALLEN) >= threshold (no augmentation, CPU, eval mode)."""
    model.eval()
    p_down = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            probs = torch.softmax(model(torch.from_numpy(X[i:i + 1024].astype(np.float32))), dim=-1).numpy()
            p_down.append(probs[:, 1] + probs[:, 2])
    p_down = np.concatenate(p_down) if p_down else np.empty((0,))
    return np.where(adl & (y == 0) & (p_down >= threshold))[0]


def train_with_hard_negatives(arch, X_tr, y_tr, adl_tr, X_va, y_va, epochs, seed, factor, threshold,
                              pos_scale, log_prefix=""):
    """Stage 1: train as usual. Stage 2: retrain from scratch with every hard-negative window
    repeated `factor` times in total (factor-1 extra copies), so false-alarm look-alikes weigh more."""
    if factor <= 1:
        return train_one(arch, X_tr, y_tr, X_va, y_va, epochs, seed, log_prefix, pos_scale=pos_scale)
    stage1, _, _ = train_one(arch, X_tr, y_tr, X_va, y_va, epochs, seed, log_prefix + "[stage 1] ", pos_scale=pos_scale)
    idx = mine_hard_negatives(stage1, X_tr, y_tr, adl_tr, threshold)
    n_norm_adl = int((adl_tr & (y_tr == 0)).sum())
    print(f"{log_prefix}hard negatives: {len(idx)} of {n_norm_adl} normal-clip windows have P(fall) >= {threshold}; "
          f"repeating each {factor}x", flush=True)
    if len(idx):
        X_tr = np.concatenate([X_tr] + [X_tr[idx]] * (factor - 1))
        y_tr = np.concatenate([y_tr] + [y_tr[idx]] * (factor - 1))
    return train_one(arch, X_tr, y_tr, X_va, y_va, epochs, seed, log_prefix + "[stage 2] ", pos_scale=pos_scale)


def clip_minutes(tracks: dict) -> float:
    ends = [float(tr["times"][-1]) for tr in tracks.values() if len(tr["times"])]
    return max(ends) / 60.0 if ends else 0.0


# --------------------------------------------------------------------------- training

def train_one(arch, X_tr, y_tr, X_va, y_va, epochs, seed, log_prefix="", pos_scale=1.0, history=None):
    """history: optional list; one dict per epoch (train loss, val window metrics) is appended."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    counts = np.bincount(y_tr, minlength=3).astype(np.float32)
    w = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    w = w / w.mean()
    # Extra weight on FALLING so missed falls cost more; NORMAL kept near 1 to limit false alarms.
    # pos_scale < 1 softens both fall classes (FALLING, FALLEN) for better-calibrated probabilities.
    class_w = torch.tensor([w[0] * 1.1, w[1] * 1.25 * pos_scale, w[2] * pos_scale], dtype=torch.float32)

    dev = DEVICE
    model = ARCHS[arch]().to(dev)
    crit = FocalLoss(weight=class_w.to(dev), gamma=1.5)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    tr_loader = DataLoader(SequenceDataset(X_tr, y_tr, train=True, seed=seed), batch_size=128, shuffle=True)
    va_loader = DataLoader(SequenceDataset(X_va, y_va), batch_size=512)

    best, best_state, best_ep = None, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, n_seen = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss_sum += float(loss) * len(yb)
            n_seen += len(yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        m = evaluate_windows(model, va_loader, dev)
        if history is not None:
            history.append({"epoch": ep, "train_loss": loss_sum / max(n_seen, 1), **m})
        if best is None or m["score"] > best["score"]:
            best, best_ep = m, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model = model.cpu()  # replay, ONNX export and latency always run on CPU, like the Pi
    model.load_state_dict(best_state)
    model.eval()
    print(f"{log_prefix}{arch}: best epoch {best_ep}, val macroF1={best['macro_f1']:.3f} "
          f"fallF1={best['fall_f1']:.3f}", flush=True)
    return model, best, best_ep


def torch_infer_fn(model):
    def fn(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(batch)).numpy()
    return fn


_WINDOW_CACHE: dict[str, list[np.ndarray]] = {}


def clip_windows(clip: str, tracks: dict) -> list[np.ndarray]:
    """Windows MLFallDetector builds for every frame of every track (sorted track ids).

    The detector's buffer and resampling depend only on the track data, not on the model
    or the state machine, so they are computed once per clip and reused for every model.
    """
    if clip not in _WINDOW_CACHE:
        per_track = []

        def make():
            wins = []
            per_track.append(wins)

            def collect(batch):
                wins.append(batch[0].copy())
                return np.zeros((1, 3), np.float32)
            return MLFallDetector(infer_fn=collect)

        replay_clip_tracks(tracks, make)
        _WINDOW_CACHE[clip] = [np.asarray(w, np.float32).reshape(-1, ML_WINDOW_SIZE, ML_NUM_FEATURES)
                               for w in per_track]
    return _WINDOW_CACHE[clip]


def fast_replay(clip: str, tracks: dict, model):
    """Same result as replay_clip_tracks with a torch-backed MLFallDetector, but the model
    runs once per track on all cached windows instead of once per frame."""
    logits_per_track = []
    with torch.no_grad():
        for wins in clip_windows(clip, tracks):
            logits_per_track.append(model(torch.from_numpy(wins)).numpy() if len(wins) else np.zeros((0, 3)))
    if _CURRENT["arch"] is not None:
        OOF_LOGITS.setdefault(_CURRENT["arch"], {}).setdefault(_CURRENT["fold"], {})[clip] = logits_per_track
    it_tracks = iter(logits_per_track)

    def make():
        rows = iter(next(it_tracks))
        det = MLFallDetector()
        det._build_window = lambda now: None
        det._run_model = lambda window: next(rows)
        return det
    return replay_clip_tracks(tracks, make)


def event_scores(model, clips, clip_labels, tracks_by_clip, own_truth):
    """Replay clips through MLFallDetector (medium preset) and return per-clip results."""
    model.eval()
    out = {}
    for c in clips:
        tracks = tracks_by_clip.get(c) or {}
        trig, alarms = fast_replay(c, tracks, model) if tracks else (False, [])
        rec = {"label": clip_labels[c], "minutes": clip_minutes(tracks), "alarms": len(alarms)}
        if c.startswith("own_fall_"):
            hits, extra = match(alarms, own_truth.get(c, []))
            rec.update(falls=len(hits), caught=int(sum(hits)), extra=extra)
        elif clip_labels[c] == "fall":
            rec.update(falls=1, caught=int(trig), extra=0)
        out[c] = rec
    return out


def summarize_events(per_clip: dict) -> dict:
    falls = sum(r.get("falls", 0) for r in per_clip.values())
    caught = sum(r.get("caught", 0) for r in per_clip.values())
    normal = [r for r in per_clip.values() if r["label"] != "fall"]
    fa = sum(r["alarms"] for r in normal)
    minutes = sum(r["minutes"] for r in normal)
    return {"falls": falls, "caught": caught, "recall": caught / max(falls, 1),
            "false_alarms": fa, "normal_minutes": minutes, "fa_per_min": fa / max(minutes, 1e-9)}


def onnx_export(model, path: Path, sample: np.ndarray):
    model.eval()
    torch.onnx.export(model, torch.from_numpy(sample[:2]), str(path), input_names=["sequence"],
                      output_names=["logits"], dynamic_axes={"sequence": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(torch.from_numpy(sample[:16])).numpy()
    diff = float(np.max(np.abs(ref - sess.run(["logits"], {"sequence": sample[:16]})[0])))
    assert diff < 1e-4, f"ONNX parity check failed for {path.name}: {diff}"
    return diff


def onnx_latency_ms(path: Path, sample: np.ndarray, runs: int = 300) -> float:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    x = sample[:1].astype(np.float32)
    for _ in range(30):
        sess.run(["logits"], {"sequence": x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(["logits"], {"sequence": x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def export_final(arch, X_tr, y_tr, X_va, y_va, epochs, seed, adl_tr=None, hn=None, suffix="") -> dict:
    """Train ARCH on public-train + all own clips (checkpoint on public-val) and export
    models/fall_<arch><suffix>.onnx. Nothing is made the detector's default model.
    hn = (factor, threshold, pos_scale) turns on hard-negative mining (see train_with_hard_negatives)."""
    if hn:
        final, fm, fep = train_with_hard_negatives(arch, X_tr, y_tr, adl_tr, X_va, y_va, epochs, seed, *hn,
                                                   log_prefix="  [final] ")
    else:
        final, fm, fep = train_one(arch, X_tr, y_tr, X_va, y_va, epochs, seed, "  [final] ")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    arch_file = f"{arch.lower()}{suffix}"
    out = MODELS_DIR / f"fall_{arch_file}.onnx"
    diff = onnx_export(final, out, X_va[:32].astype(np.float32))
    torch.save({"arch": arch, "model": final.state_dict()}, MODELS_DIR / f"fall_{arch_file}.pt")
    meta = {
        "arch": arch, "params": n_params(final), "window_size": ML_WINDOW_SIZE,
        "num_features": ML_NUM_FEATURES, "sample_rate_hz": 20.0, "classes": list(CLASS_NAMES),
        "final_best_epoch": fep, "final_public_val_window_metrics": fm, "onnx_max_diff": diff,
        "trained_on": "public-train + all 13 own originals; checkpoint chosen on public-val",
        "hard_negatives": {"factor": hn[0], "threshold": hn[1], "pos_weight_scale": hn[2]} if hn else None,
    }
    (MODELS_DIR / f"fall_{arch_file}_meta.json").write_text(json.dumps(meta, indent=2, default=float),
                                                               encoding="utf-8")
    print(f"Saved {out} (params {n_params(final):,}, ONNX max diff {diff:.2e})", flush=True)
    return meta


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2, help="CPU threads for PyTorch (keep low on a shared PC)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--final-only", choices=tuple(ARCHS), default=None,
                    help="Skip cross-validation; train ARCH on public-train + all own clips and export "
                         "models/fall_<arch>.onnx (no model is made the default)")
    ap.add_argument("--archs", default="TCN,GRU", help="comma-separated models to train, e.g. TCN")
    ap.add_argument("--hard-negatives", type=int, default=0,
                    help="repeat each hard-negative window this many times in total (e.g. 3 or 4); 0 = off")
    ap.add_argument("--hn-threshold", type=float, default=0.5,
                    help="a NORMAL window from a normal clip is a hard negative if stage-1 P(fall) >= this")
    ap.add_argument("--pos-weight-scale", type=float, default=1.0,
                    help="multiply the FALLING and FALLEN class weights (e.g. 0.85 for calibration)")
    ap.add_argument("--tag", default="", help="suffix for outputs, e.g. hn -> models/fall_tcn_hn.onnx")
    ap.add_argument("--folds-from", default=None,
                    help="reuse the own-clip folds saved in this cv_results json (exact same splits)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    global CV_JSON, OOF_NPZ, REPORT_MD
    active = [a.strip().upper() for a in args.archs.split(",") if a.strip()]
    assert all(a in ARCHS for a in active), f"unknown model in --archs: {active}"
    suffix = f"_{args.tag.lower()}" if args.tag else ""
    if suffix:
        CV_JSON = CV_JSON.with_name(f"cv_results{suffix}.json")
        OOF_NPZ = OOF_NPZ.with_name(f"oof_logits{suffix}.npz")
        REPORT_MD = REPORT_MD.with_name(f"tcn_vs_gru_results{suffix}.md")
    hn = (args.hard_negatives, args.hn_threshold, args.pos_weight_scale) \
        if (args.hard_negatives > 1 or args.pos_weight_scale != 1.0) else None

    split = json.loads(ML_SPLIT_JSON.read_text(encoding="utf-8"))
    own_truth = {k: v for k, v in json.loads(TRUTH_JSON.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    tracks_by_clip = np.load(TRACKS_CACHE_NPZ, allow_pickle=True)["tracks_by_clip"].item()
    if LE2I_DIR.exists() and CAUCA_DIR.exists() and URFD_DIR.exists():
        # Raw videos available (the PC): read labels and save them for machines without E:\ (Colab).
        le2i_bounds = le2i_fall_bounds(LE2I_DIR)
        clip_labels = {c: lab for c, lab, _, _ in urfd_clips() + le2i_clips() + cauca_clips()}
        LABELS_JSON.write_text(json.dumps({"clip_labels": clip_labels, "le2i_bounds": le2i_bounds}, indent=1),
                               encoding="utf-8")
    else:
        saved = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
        clip_labels = saved["clip_labels"]
        le2i_bounds = {k: tuple(v) for k, v in saved["le2i_bounds"].items()}
    print(f"Device for training: {DEVICE}")
    own_all = sorted(split["own_train"] + split["own_val"] + split["own_test"])
    for c in own_all:
        clip_labels[c] = "fall" if c.startswith("own_fall_") else "adl"

    pub_train = [c for c in split["train"] if not c.startswith("own_")]
    pub_val = [c for c in split["val"] if not c.startswith("own_")]
    assert not set(pub_train) & set(split["public_test"]) and not set(pub_val) & set(split["public_test"])

    X_fin, y_fin, adl_fin = build_windows(pub_train + own_all, tracks_by_clip, clip_labels, le2i_bounds, own_truth,
                                          4, True, return_adl=True)
    X_fva, y_fva = build_windows(pub_val, tracks_by_clip, clip_labels, le2i_bounds, own_truth, 4, False)
    if args.final_only:
        export_final(args.final_only, X_fin, y_fin, X_fva, y_fva, args.epochs, args.seed, adl_fin, hn, suffix)
        return

    # Own: stratified, video-grouped K-fold (each clip is its own group).
    own_y = np.array([1 if clip_labels[c] == "fall" else 0 for c in own_all])
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = [[own_all[i] for i in va] for _, va in sgkf.split(np.zeros(len(own_all)), own_y, groups=own_all)]
    if args.folds_from:
        folds = json.loads(Path(args.folds_from).read_text(encoding="utf-8"))["folds"]
        assert sorted(c for f in folds for c in f) == own_all, "saved folds do not cover the 13 own clips"
        print(f"Using the own folds saved in {args.folds_from}")
    for k, f in enumerate(folds):
        print(f"Own fold {k}: {f}")

    sample = None
    fold_rows = {a: [] for a in active}
    own_oof = {a: {} for a in active}
    pub_val_events = {a: [] for a in active}
    t_start = time.perf_counter()

    for k, own_va in enumerate(folds):
        own_tr = [c for c in own_all if c not in own_va]
        tr_clips, va_clips = pub_train + own_tr, pub_val + own_va
        assert not set(tr_clips) & set(va_clips)
        X_tr, y_tr, adl_tr = build_windows(tr_clips, tracks_by_clip, clip_labels, le2i_bounds, own_truth, 4, True,
                                           return_adl=True)
        X_va, y_va = build_windows(va_clips, tracks_by_clip, clip_labels, le2i_bounds, own_truth, 4, False)
        sample = X_va[:32].astype(np.float32)
        print(f"\nFold {k}: train windows {np.bincount(y_tr, minlength=3).tolist()}, "
              f"val windows {np.bincount(y_va, minlength=3).tolist()}", flush=True)
        for arch in active:
            if hn:
                model, wm, ep = train_with_hard_negatives(arch, X_tr, y_tr, adl_tr, X_va, y_va, args.epochs,
                                                          args.seed + k, *hn, log_prefix=f"  [fold {k}] ")
            else:
                model, wm, ep = train_one(arch, X_tr, y_tr, X_va, y_va, args.epochs, args.seed + k, f"  [fold {k}] ")
            _CURRENT.update(arch=arch + suffix.upper(), fold=k)
            ev = event_scores(model, va_clips, clip_labels, tracks_by_clip, own_truth)
            _CURRENT.update(arch=None, fold=None)
            torch.save(model.state_dict(), MODELS_DIR / f"cv_fold{k}_{arch.lower()}{suffix}.pt")
            for c in own_va:
                own_oof[arch][c] = ev[c]
            pub_val_events[arch].append({c: ev[c] for c in pub_val})
            s = summarize_events(ev)
            fold_rows[arch].append({"fold": k, "epoch": ep, "macro_f1": wm["macro_f1"], "fall_f1": wm["fall_f1"],
                                    "fall_window_recall": wm["fall_recall"], **s})
            print(f"  [fold {k}] {arch}: event recall {s['caught']}/{s['falls']}, "
                  f"FA {s['false_alarms']} in {s['normal_minutes']:.1f} min "
                  f"({s['fa_per_min']:.2f}/min)  elapsed {time.perf_counter() - t_start:.0f}s", flush=True)

    # Latency + parameter count per architecture (fresh model, exported to a temp ONNX).
    summary = {}
    with tempfile.TemporaryDirectory() as td:
        for arch in active:
            m = ARCHS[arch]().eval()
            p = Path(td) / f"{arch}.onnx"
            onnx_export(m, p, sample)
            rows = fold_rows[arch]
            own_s = summarize_events(own_oof[arch])
            all_s = summarize_events({**own_oof[arch], **{f"{c}#{i}": r for i, d in enumerate(pub_val_events[arch])
                                                          for c, r in d.items()}})
            summary[arch] = {
                "params": n_params(m),
                "latency_ms": onnx_latency_ms(p, sample),
                "macro_f1": float(np.mean([r["macro_f1"] for r in rows])),
                "fall_f1": float(np.mean([r["fall_f1"] for r in rows])),
                "recall": all_s["recall"],
                "fa_per_min": all_s["fa_per_min"],
                "own_oof": own_s,
                "pub_val_recall_mean": float(np.mean([summarize_events(d)["recall"] for d in pub_val_events[arch]])),
                "pub_val_fa_per_min_mean": float(np.mean([summarize_events(d)["fa_per_min"] for d in pub_val_events[arch]])),
            }

    lines = [
        "# TCN vs GRU (5-fold, video-grouped validation)",
        "",
        f"Training device: {DEVICE}. Validation = public-val clips + one own fold (StratifiedGroupKFold by video,",
        "stratified fall/normal). Detector thresholds are the `MLFallDetector` medium preset in every fold (no tuning",
        "on validation). False alarms count alarms in normal clips only. No model is selected here.",
        "",
        "## Per fold",
        "",
        "| Fold | Own clips held out | Model | Best epoch | Macro F1 | Fall F1 | Falls caught | False alarms | Normal min | FA / min |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in range(len(folds)):
        for arch in active:
            r = fold_rows[arch][k]
            lines.append(f"| {k} | {', '.join(c.replace('own_', '') for c in folds[k])} | {arch} | {r['epoch']} | "
                         f"{r['macro_f1']:.3f} | {r['fall_f1']:.3f} | {r['caught']}/{r['falls']} | "
                         f"{r['false_alarms']} | {r['normal_minutes']:.1f} | {r['fa_per_min']:.2f} |")
    lines += [
        "",
        "## Averages and own out-of-fold totals",
        "",
        "| Model | Params | ONNX size | Macro F1 (mean) | Fall F1 (mean) | Fall recall (pooled) | FA / min (pooled) | Own falls caught (OOF) | Own false alarms (OOF) | ONNX latency / window |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    finals = {arch: export_final(arch, X_fin, y_fin, X_fva, y_fva, args.epochs, args.seed, adl_fin, hn, suffix)
              for arch in active}
    for arch, s in summary.items():
        o = s["own_oof"]
        size_kb = (MODELS_DIR / f"fall_{arch.lower()}{suffix}.onnx").stat().st_size / 1024
        lines.append(
            f"| {arch} | {s['params']:,} | {size_kb:.0f} KB | {s['macro_f1']:.3f} | {s['fall_f1']:.3f} | "
            f"{s['recall']*100:.1f}% | {s['fa_per_min']:.2f} | {o['caught']}/{o['falls']} | "
            f"{o['false_alarms']} in {o['normal_minutes']:.1f} min ({o['fa_per_min']:.2f}/min) | {s['latency_ms']:.3f} ms |"
        )
    lines += ["", "Latency: ONNX Runtime, CPU, 2 threads, batch 1, median of 300 runs on the machine that ran this script."
              " The Raspberry Pi 5 will be slower.", "",
              "Rule-based baseline for reference: 79/88 public test falls (89.8%), own 21/27 falls with 17 false alerts "
              "in 7.9 min (2.15/min).", ""]
    report = "\n".join(lines)
    print("\n" + report)

    np.savez_compressed(OOF_NPZ, oof=np.array(OOF_LOGITS, dtype=object))
    CV_JSON.write_text(json.dumps({"device": str(DEVICE), "folds": folds, "fold_rows": fold_rows, "own_oof": own_oof,
                                   "summary": summary, "finals": finals, "hard_negatives": hn,
                                   "archs": active, "tag": args.tag}, indent=2, default=float), encoding="utf-8")
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(report, encoding="utf-8")
    print(f"Saved models/fall_tcn.onnx, models/fall_gru.onnx, {CV_JSON}, {REPORT_MD}  "
          f"(total {time.perf_counter() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
