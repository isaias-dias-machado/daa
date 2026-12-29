"""The OOF probability contract shared by every model.

Each model that runs the frozen CV writes one directory:

    outputs/oof/<model_name>/oof_probs.npy   (n_train, 16) float64
    outputs/oof/<model_name>/test_probs.npy  (n_test, 16) float64
    outputs/oof/<model_name>/meta.json

``oof_probs`` averages the repeats per training row and keeps the original
positional row order of ``daa.data.load_train()``; ``test_probs`` averages
the fold-models' probabilities on the test set. Downstream consumers
(voting, stacking, ordinal thresholds) only ever see these matrices, so any
model — torch, sklearn, future ones — plugs in by writing this contract.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import OUTPUTS_DIR
from ..utils import git_sha

N_CLASSES = 16


def contract_dir(model_name: str) -> Path:
    return OUTPUTS_DIR / "oof" / model_name


def _validate_probs(probs: np.ndarray, n_rows: int, name: str) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != N_CLASSES:
        raise ValueError(f"{name} must have shape (n, {N_CLASSES}), got {probs.shape}")
    if probs.shape[0] != n_rows:
        raise ValueError(f"{name} has {probs.shape[0]} rows, expected {n_rows}")
    if not np.isfinite(probs).all():
        raise ValueError(f"{name} contains non-finite values")
    if (probs < -1e-9).any():
        raise ValueError(f"{name} contains negative probabilities")
    deviation = np.abs(probs.sum(axis=1) - 1.0).max()
    if deviation > 1e-4:
        raise ValueError(f"{name} rows must sum to 1 (max deviation {deviation:.2e})")
    return probs


def save_contract(
    model_name: str,
    oof_probs: np.ndarray,
    test_probs: np.ndarray,
    *,
    n_train: int,
    n_test: int,
    meta: dict | None = None,
) -> Path:
    """Validate and persist one model's OOF + test probability matrices."""
    oof = _validate_probs(oof_probs, n_train, "oof_probs")
    test = _validate_probs(test_probs, n_test, "test_probs")
    directory = contract_dir(model_name)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "oof_probs.npy", oof)
    np.save(directory / "test_probs.npy", test)
    metadata = {
        "model": model_name,
        "n_classes": N_CLASSES,
        "n_train": int(n_train),
        "n_test": int(n_test),
        "row_order": "positional order of daa.data.load_train()",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        **(meta or {}),
    }
    (directory / "meta.json").write_text(json.dumps(metadata, indent=2))
    return directory


def load_contract(model_name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load and re-validate one model's contract matrices + metadata."""
    directory = contract_dir(model_name)
    oof = np.load(directory / "oof_probs.npy")
    test = np.load(directory / "test_probs.npy")
    meta_path = directory / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    _validate_probs(oof, meta.get("n_train", oof.shape[0]), "oof_probs")
    _validate_probs(test, meta.get("n_test", test.shape[0]), "test_probs")
    return oof, test, meta


def aggregate_oof_probs(n_rows: int, entries, n_repeats: int) -> np.ndarray:
    """Average per-row probabilities over repeats, preserving row order.

    ``entries`` is an iterable of ``(repeat, val_idx, probs)`` collected from
    the CV folds; every row must appear exactly ``n_repeats`` times, which is
    what guarantees the average is over repeats and not over arbitrary folds.
    """
    sums = np.zeros((n_rows, N_CLASSES))
    counts = np.zeros(n_rows, dtype=np.int64)
    for _repeat, val_idx, probs in entries:
        sums[val_idx] += np.asarray(probs, dtype=np.float64)
        counts[val_idx] += 1
    if not (counts == n_repeats).all():
        raise ValueError(
            f"every row must appear exactly {n_repeats} times; got counts {np.unique(counts)}"
        )
    return sums / counts[:, None]


def average_test_probs(fold_test_probs) -> np.ndarray:
    """Mean of the fold-models' test probabilities -> (n_test, n_classes)."""
    stack = np.asarray(list(fold_test_probs), dtype=np.float64)
    if stack.ndim != 3 or stack.shape[2] != N_CLASSES:
        raise ValueError("expected a list of (n_test, n_classes) matrices")
    return stack.mean(axis=0)
