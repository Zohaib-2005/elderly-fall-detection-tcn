"""Training curves for the README: re-trains the TCN on CV fold 0 with the default model's settings
(hard negatives x4, fall class weights x0.85) and records loss and validation scores per epoch.
The shipped models/fall_tcn_hn.onnx is not touched.

Usage (from the project root):
    python evaluation/make_training_curves.py
Writes docs/images/training_curves.png and docs/images/training_history.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.train_models as TM

OUT = ROOT / "docs" / "images"


def main():
    torch.set_num_threads(2)
    split = json.loads(TM.ML_SPLIT_JSON.read_text(encoding="utf-8"))
    labels = json.loads(TM.LABELS_JSON.read_text(encoding="utf-8"))
    clip_labels, bounds = labels["clip_labels"], {k: tuple(v) for k, v in labels["le2i_bounds"].items()}
    truth = {k: v for k, v in json.loads(TM.TRUTH_JSON.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    tracks = np.load(TM.TRACKS_CACHE_NPZ, allow_pickle=True)["tracks_by_clip"].item()
    own_all = sorted(split["own_train"] + split["own_val"] + split["own_test"])
    for c in own_all:
        clip_labels[c] = "fall" if c.startswith("own_fall_") else "adl"
    folds = json.loads((ROOT / "models" / "cv_results_run2.json").read_text())["folds"]
    pub_train = [c for c in split["train"] if not c.startswith("own_")]
    pub_val = [c for c in split["val"] if not c.startswith("own_")]
    own_va = folds[0]
    own_tr = [c for c in own_all if c not in own_va]
    X_tr, y_tr, adl = TM.build_windows(pub_train + own_tr, tracks, clip_labels, bounds, truth, 4, True, return_adl=True)
    X_va, y_va = TM.build_windows(pub_val + own_va, tracks, clip_labels, bounds, truth, 4, False)

    stage1 = []
    m1, _, _ = TM.train_one("TCN", X_tr, y_tr, X_va, y_va, 30, 42, "[stage 1] ", pos_scale=0.85, history=stage1)
    idx = TM.mine_hard_negatives(m1, X_tr, y_tr, adl, 0.5)
    X2 = np.concatenate([X_tr] + [X_tr[idx]] * 3)
    y2 = np.concatenate([y_tr] + [y_tr[idx]] * 3)
    stage2 = []
    TM.train_one("TCN", X2, y2, X_va, y_va, 30, 42, "[stage 2] ", pos_scale=0.85, history=stage2)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "training_history.json").write_text(json.dumps({"fold": 0, "hard_negatives": int(len(idx)),
                                                           "stage1": stage1, "stage2": stage2}, indent=1))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for hist, name, ls in ((stage1, "stage 1", "--"), (stage2, "stage 2 (hard negatives)", "-")):
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train_loss"] for h in hist], ls=ls, color="#1f4fb8", label=name)
        axes[1].plot(ep, [h["macro_f1"] for h in hist], ls=ls, color="#1f4fb8", label=f"macro F1, {name}")
        axes[1].plot(ep, [h["fall_f1"] for h in hist], ls=ls, color="#d64541", label=f"fall F1, {name}")
    axes[0].set_title("Training loss (focal)")
    axes[1].set_title("Validation window scores")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("Hard-negative TCN training, CV fold 0", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=130)
    print("hard negatives:", len(idx))


if __name__ == "__main__":
    main()
