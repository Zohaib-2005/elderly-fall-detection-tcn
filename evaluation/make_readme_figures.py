"""Make the README figures from measured results (no numbers are typed in by hand except where noted).

Window-level figures use the default model (models/fall_tcn_hn.onnx) on the 149-clip public test split:
every 32-frame window (stride 4) of each clip's main track, labelled as in training (Le2i: annotated fall frames;
URFD/CAUCAFall: estimated fall time). Event-level figures use the replay results in evaluation/results/.

Writes docs/images/*.png and docs/images/metrics.json.

Usage (from the project root):
    python evaluation/make_readme_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_sequences import label_track_frames, slice_track_windows

OUT = ROOT / "docs" / "images"
CLASSES = ["NORMAL", "FALLING", "FALLEN"]
COLORS = {"NORMAL": "#2e9e44", "FALLING": "#d64541", "FALLEN": "#f39c12", "rule": "#8a8f98", "tcn": "#5b8def",
          "hn": "#1f4fb8"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def public_test_windows():
    split = json.loads((ROOT / "datasets/splits/ml_split.json").read_text())
    labels = json.loads((ROOT / "datasets/processed/ml_labels.json").read_text())
    clip_labels, bounds = labels["clip_labels"], {k: tuple(v) for k, v in labels["le2i_bounds"].items()}
    tracks = np.load(ROOT / "datasets/processed/ml_tracks_cache.npz", allow_pickle=True)["tracks_by_clip"].item()
    xs, ys = [], []
    for clip in split["public_test"]:
        tr_all = tracks.get(clip) or {}
        if not tr_all:
            continue
        tr = tr_all[max(tr_all, key=lambda t: len(tr_all[t]["times"]))]
        y = label_track_frames(clip, clip_labels[clip], tr, bounds, {})
        X, Y = slice_track_windows(tr["times"], tr["feats"], y, stride=4)
        if len(X):
            xs.append(X)
            ys.append(Y)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y = public_test_windows()
    sess = ort.InferenceSession(str(ROOT / "models/fall_tcn_hn.onnx"), providers=["CPUExecutionProvider"])
    logits = np.concatenate([sess.run(["logits"], {"sequence": X[i:i + 512]})[0] for i in range(0, len(X), 512)])
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    pred = p.argmax(1)
    metrics = {"windows": int(len(y)), "class_counts": np.bincount(y, minlength=3).tolist(),
               "accuracy": float((pred == y).mean())}

    # 1. confusion matrix
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]*100:.0f}%", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.55 else "#1b1f24", fontsize=9)
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (public test windows)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png")
    plt.close(fig)
    metrics["confusion_matrix"] = cm.tolist()

    # 2. per-class precision / recall / F1
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    metrics["per_class"] = {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                                "support": int(sup[i])} for i, c in enumerate(CLASSES)}
    metrics["macro_f1"] = float(f1.mean())
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    w = 0.26
    for k, (name, vals) in enumerate((("Precision", prec), ("Recall", rec), ("F1", f1))):
        bars = ax.bar(np.arange(3) + (k - 1) * w, vals, w, label=name, color=["#9db7e8", "#5b8def", "#1f4fb8"][k])
        ax.bar_label(bars, [f"{v:.2f}" for v in vals], fontsize=7, padding=2)
    ax.set_xticks(range(3), CLASSES)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Per-class scores (public test windows)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(OUT / "per_class_metrics.png")
    plt.close(fig)

    # 3. ROC curves (one-vs-rest + fall vs normal)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    metrics["auc"] = {}
    for i, c in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y == i, p[:, i])
        a = auc(fpr, tpr)
        metrics["auc"][c] = float(a)
        ax.plot(fpr, tpr, color=COLORS[c], label=f"{c} (AUC {a:.3f})")
    fpr, tpr, _ = roc_curve(y > 0, p[:, 1] + p[:, 2])
    a = auc(fpr, tpr)
    metrics["auc"]["fall_vs_normal"] = float(a)
    ax.plot(fpr, tpr, color="#1b1f24", ls="--", label=f"Fall vs normal (AUC {a:.3f})")
    ax.plot([0, 1], [0, 1], color="#c9ccd1", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (public test windows)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "roc_curves.png")
    plt.close(fig)

    # 4. event-level comparison (public test, from evaluation/results/*_tuned.md and dataset_results.md)
    det = ["Rule-based", "TCN (tuned)", "Hard-negative TCN\n(tuned, default)"]
    caught = [79, 79, 82]
    alarmed = [7, 3, 1]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    for ax, vals, total, title in ((axes[0], caught, 88, "Falls caught (of 88)"),
                                   (axes[1], alarmed, 61, "Normal clips with a false alarm (of 61)")):
        bars = ax.bar(det, vals, color=[COLORS["rule"], COLORS["tcn"], COLORS["hn"]])
        ax.bar_label(bars, [f"{v} ({v/total*100:.1f}%)" for v in vals], fontsize=8, padding=2)
        ax.set_ylim(0, total * 1.12)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Public held-out test set (149 clips)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "detector_comparison.png")
    plt.close(fig)

    # 5. feature distributions: NORMAL vs FALLEN windows (last frame of each window)
    names = {39: "Hip height (0 top, 1 bottom)", 40: "Body angle (0 upright, 0.5 flat)",
             43: "Width / height ratio", 44: "Hips above feet"}
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    last = X[:, -1, :]
    for ax, (col, title) in zip(axes, names.items()):
        for i, c in enumerate(CLASSES):
            vals = last[y == i, col]
            if col == 44:
                vals = vals[last[y == i, 45] > 0.5]
            ax.hist(vals, bins=30, alpha=0.55, density=True, color=COLORS[c], label=c)
        ax.set_title(title, fontsize=9)
        ax.set_yticks([])
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Posture features by state (public test windows, last frame of each window)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "feature_distributions.png")
    plt.close(fig)

    # 6. Pi 5 per-stage latency (values from the user's Pi 5 benchmark run, 13 Dec 2026)
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    stages = [("MediaPipe pose", 54.4, "#5b8def"), ("Video read", 2.1, "#9db7e8"), ("Tracking + features + TCN", 1.0, "#1f4fb8")]
    left = 0
    for name, ms, col in stages:
        ax.barh([0], [ms], left=left, color=col, label=f"{name} {ms} ms")
        left += ms
    ax.set_yticks([])
    ax.set_xlabel("Milliseconds per frame (mean 57.5 ms, 17.4 FPS)")
    ax.set_title("Raspberry Pi 5: where the time goes")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    fig.tight_layout()
    fig.savefig(OUT / "pi5_latency.png")
    plt.close(fig)

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
