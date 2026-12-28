"""Train the PyTorch MLP on one frozen fold and plot macro F1 on BOTH sets.

Usage (from this worktree; ``data/`` and ``.venv/`` live in the main checkout):

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/torch_mlp_f1_curves.py

The special pipeline keeps the label inside the training loop — the
``TensorDataset`` carries ``y`` together with ``X`` and the full training set
is re-scored after every epoch — so macro F1 can be drawn for the training set
AND the validation set at once. sklearn's MLPClassifier records no such
train-F1 curve. Preprocessing is the project's own ``build_preprocessor``,
fitted on the fold's training rows only (no leakage); the split is one of the
frozen folds, so the validation rows are never trained on.

Requires torch (CPU wheel); see the note in ``requirements.txt``.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the src layout is importable when running as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from daa.config import OUTPUTS_DIR, SEED
from daa.data import explicit_spec, infer_column_spec, load_train
from daa.features.preprocess import build_preprocessor
from daa.features.selection import resolve_feature_set, subset_spec
from daa.models.torch_mlp import train_torch_mlp
from daa.splits import get_folds

REPEAT = 0
FOLD = 0
PLOT_PATH = OUTPUTS_DIR / "torch_mlp_f1_curves.png"
HISTORY_PATH = OUTPUTS_DIR / "torch_mlp_f1_history.csv"


def main() -> None:
    X, y = load_train()
    folds = get_folds(y)
    fold = next(f for f in folds if f.repeat == REPEAT and f.fold == FOLD)

    spec = explicit_spec(infer_column_spec(X))
    columns = list(resolve_feature_set("selected", spec, target=y))
    spec = subset_spec(spec, columns)

    # Fitted on the fold's TRAIN rows only; validation rows are only transformed.
    preprocessor = build_preprocessor(spec, variant="impute")
    X_train = np.asarray(preprocessor.fit_transform(X.iloc[fold.train_idx]), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(X.iloc[fold.val_idx]), dtype=np.float32)
    y_train = y.iloc[fold.train_idx].to_numpy(dtype=np.int64)
    y_val = y.iloc[fold.val_idx].to_numpy(dtype=np.int64)

    print(f"fold repeat={REPEAT} fold={FOLD}: train {X_train.shape} | val {X_val.shape}")

    net, history, best_epoch = train_torch_mlp(
        X_train,
        y_train,
        X_val,
        y_val,
        hidden=(128, 64),
        epochs=200,
        batch_size=256,
        lr=1e-3,
        weight_decay=1e-4,
        patience=20,
        seed=SEED,
    )

    run = len(history.val_f1)
    print(f"torch threads used: {torch.get_num_threads()}")
    print(f"epochs run: {run} (max 200) | best val epoch: {best_epoch}")
    print(
        f"best val macro F1: {history.val_f1[best_epoch]:.4f} "
        f"| train macro F1 at that epoch: {history.train_f1[best_epoch]:.4f}"
    )
    print(
        f"final epoch {run - 1}: train F1 {history.train_f1[-1]:.4f} "
        f"| val F1 {history.val_f1[-1]:.4f}"
    )

    history_df = pd.DataFrame(
        {
            "epoch": np.arange(run),
            "train_macro_f1": history.train_f1,
            "val_macro_f1": history.val_f1,
            "train_loss": history.train_loss,
            "val_loss": history.val_loss,
        }
    )
    history_df.to_csv(HISTORY_PATH, index=False)
    print(f"wrote {HISTORY_PATH}")

    epochs = np.arange(run)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(epochs, history.train_f1, marker="o", ms=3, color="tab:blue", label="F1 macro TREINO")
    ax.plot(epochs, history.val_f1, marker="o", ms=3, color="tab:red", label="F1 macro VALIDAÇÃO")
    ax.axvline(best_epoch, color="gray", ls="--", alpha=0.8)
    ax.scatter(
        [best_epoch],
        [history.val_f1[best_epoch]],
        s=90,
        facecolors="none",
        edgecolors="black",
        linewidths=1.5,
        zorder=5,
    )
    ax.annotate(
        f"melhor época: {best_epoch}\nF1 val = {history.val_f1[best_epoch]:.3f}",
        xy=(best_epoch, history.val_f1[best_epoch]),
        xycoords="data",
        textcoords="axes fraction",
        xytext=(0.55, 0.30),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=9,
    )
    ax.set_xlabel("época")
    ax.set_ylabel("F1 macro ↑")
    ax.set_ylim(0, 1.02)
    ax.set_title(
        "MLP em PyTorch (softmax) — F1 macro em ambos os conjuntos\n"
        f"fold frozen repeat={REPEAT} fold={FOLD} · feature set 'selected' · "
        f"early stopping parou na época {run - 1}"
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"wrote {PLOT_PATH}")


if __name__ == "__main__":
    main()
