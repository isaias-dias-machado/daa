"""Frozen-fold CV for cumulative ordinal Torch MLP and CatBoost models.

Both variants fit 15 binary targets ``1(y > k)``, ``k=0..14``, and convert the
resulting cumulative probabilities with ``cumulative_to_probs``.  The outer
folds are the shared 5 folds x 3 repeats; only outer-training rows feed the
stratified internal 12% early-stopping split.  Existing contracts are never
overwritten and no Kaggle submission is created.

Smoke test (one fold, no score CSV and no OOF contract)::

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python \
        scripts/ordinal_torch_catboost_cv.py --model catboost --smoke

Full run (after inspecting the smoke timing)::

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python \
        scripts/ordinal_torch_catboost_cv.py --model catboost --n-jobs 6

``torch`` uses the exact enriched ``svm_fe`` input set and fold-local
preprocessing. ``catboost`` uses the exact 289 inputs of
``lgbm_255_fe_ordinal`` and the established CatBoost frame preparation.
"""

from __future__ import annotations

import argparse
import copy
import os

# Parallelism comes from outer folds; each worker gets one library thread.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
import time
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

import fe_signal_cv as fe_ops
import gbm_255_cv as gbm_ops
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from daa.config import OUTPUTS_DIR, SEED
from daa.data import ColumnSpec, explicit_spec, infer_column_spec, load_test, load_train
from daa.ensemble.contract import (
    N_CLASSES,
    aggregate_oof_probs,
    average_test_probs,
    contract_dir,
    save_contract,
)
from daa.evaluation.metrics import macro_f1
from daa.features.engineered import add_engineered_features
from daa.features.preprocess import build_preprocessor
from daa.models.lgbm_ordinal import cumulative_to_probs
from daa.models.torch_mlp import MLPNet, TorchHistory
from daa.splits import Fold, get_folds

N_CUTS = N_CLASSES - 1
INTERNAL_VAL_FRACTION = gbm_ops.INTERNAL_VAL_FRACTION
MODEL_NAMES = {
    "torch": "torch_mlp_fe_ordinal",
    "catboost": "catboost_255_fe_ordinal",
}

# Frozen Torch architecture and optimization settings from torch_mlp_cv.py.
TORCH_HIDDEN = (128, 64)
TORCH_EPOCHS = 200
TORCH_BATCH_SIZE = 256
TORCH_LEARNING_RATE = 1e-3
TORCH_WEIGHT_DECAY = 1e-4
TORCH_PATIENCE = 20

# Established CatBoost settings from gbm_255_cv.py, with a binary loss.
CATBOOST_ITERATIONS = 3000
CATBOOST_LEARNING_RATE = 0.05
CATBOOST_DEPTH = 6
CATBOOST_EARLY_STOPPING_ROUNDS = 100
CATBOOST_ONE_HOT_MAX_SIZE = 255


@dataclass
class PreparedData:
    """Feature frames and provenance needed by the fold workers."""

    features: pd.DataFrame
    test_features: pd.DataFrame
    target: pd.Series
    row_ids: pd.Series
    spec: ColumnSpec
    feature_metadata: dict
    engineered_columns: list[str]
    nominal_columns: list[str]


def cumulative_targets(y: np.ndarray) -> np.ndarray:
    """Return the 15 binary columns ``[1(y > 0), ..., 1(y > 14)]``."""
    labels = np.asarray(y, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if ((labels < 0) | (labels >= N_CLASSES)).any():
        raise ValueError(f"y must contain only bands 0..{N_CLASSES - 1}")
    targets = (labels[:, None] > np.arange(N_CUTS)[None, :]).astype(np.float32)
    if targets.shape != (len(labels), N_CUTS):
        raise RuntimeError(f"invalid cumulative target shape: {targets.shape}")
    if not (targets[:, :-1] >= targets[:, 1:]).all():
        raise RuntimeError("cumulative targets must be non-increasing across cuts")
    return targets


def _check_probs(probs: np.ndarray, n_rows: int, name: str) -> None:
    """Validate a probability matrix before a smoke test or contract write."""
    matrix = np.asarray(probs, dtype=np.float64)
    if matrix.shape != (n_rows, N_CLASSES):
        raise ValueError(f"{name} has shape {matrix.shape}, expected {(n_rows, N_CLASSES)}")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f"{name} contains non-finite or negative probabilities")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-8, rtol=0):
        raise ValueError(f"{name} rows do not sum to one")


def prepare_data(model: str) -> PreparedData:
    """Build exactly the requested feature set without fitting preprocessing."""
    if model not in MODEL_NAMES:
        raise ValueError(f"unknown model family: {model}")
    features, target = load_train()
    test_features, row_ids = load_test()
    base_spec = explicit_spec(infer_column_spec(features))
    engineered = add_engineered_features(features)
    test_engineered = add_engineered_features(test_features)
    engineered_columns = [column for column in engineered.columns if column not in features.columns]
    if any(column not in test_engineered.columns for column in engineered_columns):
        raise ValueError("engineered train/test columns differ")

    if model == "torch":
        spec, feature_metadata = fe_ops._svm_spec(
            base_spec, engineered, engineered_columns, target
        )
        if len(spec.input_columns) != 105:
            raise ValueError(f"torch ordinal expected 105 inputs, got {len(spec.input_columns)}")
        return PreparedData(
            features=engineered,
            test_features=test_engineered,
            target=target,
            row_ids=row_ids,
            spec=spec,
            feature_metadata=feature_metadata,
            engineered_columns=engineered_columns,
            nominal_columns=[],
        )

    spec = fe_ops._lgbm_spec(base_spec, engineered, engineered_columns)
    if len(spec.input_columns) != 289:
        raise ValueError(f"CatBoost ordinal expected 289 inputs, got {len(spec.input_columns)}")
    model_features, model_test, nominal = gbm_ops.prepare_frames(
        engineered, test_engineered, spec, "catboost"
    )
    return PreparedData(
        features=model_features,
        test_features=model_test,
        target=target,
        row_ids=row_ids,
        spec=spec,
        feature_metadata={"base_feature_set": "all", "original_input_columns": 255},
        engineered_columns=engineered_columns,
        nominal_columns=nominal,
    )


@torch.no_grad()
def _torch_score(
    net: MLPNet,
    features: torch.Tensor,
    labels: np.ndarray,
    targets: torch.Tensor,
    loss_fn: nn.BCEWithLogitsLoss,
) -> tuple[float, float]:
    """Score converted 16-class macro F1 and cumulative BCE on one split."""
    net.eval()
    logits = net(features)
    loss = float(loss_fn(logits, targets).item())
    probabilities = cumulative_to_probs(torch.sigmoid(logits).numpy())
    return macro_f1(labels, probabilities.argmax(axis=1)), loss


@torch.no_grad()
def torch_ordinal_predict_proba(net: MLPNet, features: np.ndarray) -> np.ndarray:
    """Apply sigmoid to 15 logits and reuse the shared cumulative conversion."""
    net.eval()
    tensor = torch.from_numpy(np.array(features, dtype=np.float32))
    cumulative = torch.sigmoid(net(tensor)).numpy()
    return cumulative_to_probs(cumulative)


def train_torch_ordinal(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int = SEED,
    num_threads: int = 1,
) -> tuple[MLPNet, TorchHistory, int]:
    """Train the frozen MLP body with 15 unweighted cumulative BCE logits.

    Early stopping watches macro F1 after sigmoid + cumulative conversion on
    the internal validation rows only, then restores the best network weights.
    """
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    train_features = torch.from_numpy(np.array(X_train, dtype=np.float32))
    val_features = torch.from_numpy(np.array(X_val, dtype=np.float32))
    train_labels = np.asarray(y_train, dtype=np.int64)
    val_labels = np.asarray(y_val, dtype=np.int64)
    train_targets = torch.from_numpy(cumulative_targets(train_labels))
    val_targets = torch.from_numpy(cumulative_targets(val_labels))

    # MLPNet is reused unchanged; only its final width changes from 16 to 15.
    net = MLPNet(train_features.shape[1], N_CUTS, TORCH_HIDDEN)
    loss_fn = nn.BCEWithLogitsLoss()  # Deliberately no weight or pos_weight.
    optimizer = torch.optim.Adam(
        net.parameters(), lr=TORCH_LEARNING_RATE, weight_decay=TORCH_WEIGHT_DECAY
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_features, train_targets),
        batch_size=TORCH_BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    history = TorchHistory()
    best_epoch = -1
    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    for epoch in range(TORCH_EPOCHS):
        net.train()
        for feature_batch, target_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(feature_batch), target_batch)
            loss.backward()
            optimizer.step()

        train_f1, train_loss = _torch_score(
            net, train_features, train_labels, train_targets, loss_fn
        )
        val_f1, val_loss = _torch_score(net, val_features, val_labels, val_targets, loss_fn)
        history.train_f1.append(train_f1)
        history.val_f1.append(val_f1)
        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(net.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= TORCH_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("Torch ordinal training did not produce a best state")
    net.load_state_dict(best_state)
    net.eval()
    return net, history, best_epoch


def _internal_split(y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Carve the same stratified 12% internal split from outer-train rows only."""
    return train_test_split(
        np.arange(len(y_train)),
        test_size=INTERNAL_VAL_FRACTION,
        random_state=SEED,
        stratify=y_train,
    )


def run_torch_fold(data: PreparedData, fold: Fold) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Fit fold-local preprocessing and one ordinal Torch model."""
    started = time.perf_counter()
    preprocessor = build_preprocessor(data.spec, variant="impute")
    train_matrix = np.asarray(
        preprocessor.fit_transform(data.features.iloc[fold.train_idx]), dtype=np.float32
    )
    val_matrix = np.asarray(
        preprocessor.transform(data.features.iloc[fold.val_idx]), dtype=np.float32
    )
    test_matrix = np.asarray(preprocessor.transform(data.test_features), dtype=np.float32)
    y_train = data.target.iloc[fold.train_idx].to_numpy(dtype=np.int64)
    y_val = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    subtrain_idx, internal_val_idx = _internal_split(y_train)

    net, history, best_epoch = train_torch_ordinal(
        train_matrix[subtrain_idx],
        y_train[subtrain_idx],
        train_matrix[internal_val_idx],
        y_train[internal_val_idx],
        seed=SEED,
        num_threads=1,
    )
    val_probs = torch_ordinal_predict_proba(net, val_matrix)
    test_probs = torch_ordinal_predict_proba(net, test_matrix)
    _check_probs(val_probs, len(fold.val_idx), "Torch validation probabilities")
    _check_probs(test_probs, len(data.row_ids), "Torch test probabilities")
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(y_val, val_probs.argmax(axis=1)),
        "best_epoch": best_epoch,
        "best_internal_macro_f1": history.val_f1[best_epoch],
        "epochs_run": len(history.val_f1),
        "n_transformed_features": train_matrix.shape[1],
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, fold.val_idx, val_probs, test_probs


def _positive_class_probability(model, features: pd.DataFrame) -> np.ndarray:
    """Extract P(binary label = 1), including a constant-model fallback."""
    raw = np.asarray(model.predict_proba(features), dtype=np.float64)
    classes = np.asarray(model.classes_)
    if raw.ndim != 2 or raw.shape[0] != len(features):
        raise ValueError("binary classifier returned an invalid probability matrix")
    if raw.shape[1] == 1:
        return np.full(len(features), float(classes[0] == 1), dtype=np.float64)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"binary classifier has unexpected classes: {classes.tolist()}")
    return raw[:, positive[0]]


class OrdinalCatBoost:
    """Fifteen unweighted binary CatBoost classifiers for ``P(y > k)``."""

    def __init__(self) -> None:
        self.models_ = []
        self.best_iterations_ = []

    def fit(
        self,
        features: pd.DataFrame,
        labels: np.ndarray,
        *,
        eval_features: pd.DataFrame,
        eval_labels: np.ndarray,
        categorical_feature: list[str],
    ) -> OrdinalCatBoost:
        """Fit every cut with early stopping on the supplied internal split."""
        from catboost import CatBoostClassifier

        labels = np.asarray(labels, dtype=np.int64)
        eval_labels = np.asarray(eval_labels, dtype=np.int64)
        if labels.ndim != 1 or eval_labels.ndim != 1:
            raise ValueError("labels and eval_labels must be one-dimensional")
        if len(labels) != len(features) or len(eval_labels) != len(eval_features):
            raise ValueError("feature and label row counts differ")

        self.models_ = []
        self.best_iterations_ = []
        for cut in range(N_CUTS):
            binary = (labels > cut).astype(np.int64)
            eval_binary = (eval_labels > cut).astype(np.int64)
            if np.unique(binary).size != 2 or np.unique(eval_binary).size != 2:
                raise ValueError(f"cut {cut} needs both binary classes in train and internal validation")
            model = CatBoostClassifier(
                iterations=CATBOOST_ITERATIONS,
                learning_rate=CATBOOST_LEARNING_RATE,
                depth=CATBOOST_DEPTH,
                loss_function="Logloss",
                eval_metric="Logloss",
                auto_class_weights=None,
                random_seed=SEED,
                thread_count=1,
                verbose=0,
                allow_writing_files=False,
                use_best_model=True,
                early_stopping_rounds=CATBOOST_EARLY_STOPPING_ROUNDS,
                one_hot_max_size=CATBOOST_ONE_HOT_MAX_SIZE,
            )
            model.fit(
                features,
                binary,
                cat_features=categorical_feature,
                eval_set=(eval_features, eval_binary),
                use_best_model=True,
                verbose=0,
            )
            self.models_.append(model)
            best_iteration = getattr(model, "best_iteration_", None)
            if best_iteration is None:
                best_iteration = model.get_best_iteration()
            self.best_iterations_.append(int(best_iteration or 0))
        return self

    def predict_cumulative(self, features: pd.DataFrame) -> np.ndarray:
        """Return clipped, monotone cumulative probabilities for all cuts."""
        if len(self.models_) != N_CUTS:
            raise RuntimeError("OrdinalCatBoost is not fitted")
        raw = np.column_stack(
            [_positive_class_probability(model, features) for model in self.models_]
        )
        return np.minimum.accumulate(np.clip(raw, 0.0, 1.0), axis=1)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Convert cumulative probabilities to a valid 16-class distribution."""
        return cumulative_to_probs(self.predict_cumulative(features))


def run_catboost_fold(
    data: PreparedData, fold: Fold
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 15 binary CatBoost models on one frozen outer fold."""
    started = time.perf_counter()
    y_train = data.target.iloc[fold.train_idx].to_numpy(dtype=np.int64)
    y_val = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    subtrain_idx, internal_val_idx = _internal_split(y_train)
    train_features = data.features.iloc[fold.train_idx]
    model = OrdinalCatBoost()
    model.fit(
        train_features.iloc[subtrain_idx],
        y_train[subtrain_idx],
        eval_features=train_features.iloc[internal_val_idx],
        eval_labels=y_train[internal_val_idx],
        categorical_feature=data.nominal_columns,
    )
    val_probs = model.predict_proba(data.features.iloc[fold.val_idx])
    test_probs = model.predict_proba(data.test_features)
    _check_probs(val_probs, len(fold.val_idx), "CatBoost validation probabilities")
    _check_probs(test_probs, len(data.row_ids), "CatBoost test probabilities")
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(y_val, val_probs.argmax(axis=1)),
        "mean_best_iteration": float(np.mean(model.best_iterations_)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, fold.val_idx, val_probs, test_probs


def _ensure_contract_absent(model_name: str) -> None:
    directory = contract_dir(model_name)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing contract: {directory}")


def _ensure_new_outputs(model_name: str, score_path: Path) -> None:
    _ensure_contract_absent(model_name)
    if score_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {score_path}")


def _metadata(data: PreparedData, model: str, scores: pd.DataFrame, folds: list[Fold]) -> dict:
    """Collect model, feature and honest-protocol provenance for meta.json."""
    common = {
        "feature_set": data.feature_metadata["base_feature_set"],
        "n_input_columns": len(data.spec.input_columns),
        "engineered_columns": data.engineered_columns,
        "cuts": list(range(N_CUTS)),
        "monotonicity": (
            "clip to [0,1], np.minimum.accumulate, adjacent differences, "
            "clip probabilities to >=0 and normalize each row"
        ),
        "conversion": "daa.models.lgbm_ordinal.cumulative_to_probs",
        "internal_val_fraction": INTERNAL_VAL_FRACTION,
        "n_repeats": max(fold.repeat for fold in folds) + 1,
        "n_folds": len(folds),
        "seed": SEED,
        "script": "scripts/ordinal_torch_catboost_cv.py",
        "kaggle_submission": "not generated or sent",
        "mean_elapsed_seconds": float(scores["elapsed_seconds"].mean()),
        **data.feature_metadata,
    }
    if model == "torch":
        common.update(
            {
                "feature_set": "selected+skip_logic+flags+engineered",
                "base_contract": "torch_mlp",
                "feature_contract": "svm_fe",
                "model_type": "frozen MLPNet body with 15 cumulative logits for P(y > k)",
                "hidden_layers": list(TORCH_HIDDEN),
                "loss": "BCEWithLogitsLoss",
                "class_weight": None,
                "pos_weight": None,
                "params": {
                    "epochs_cap": TORCH_EPOCHS,
                    "batch_size": TORCH_BATCH_SIZE,
                    "learning_rate": TORCH_LEARNING_RATE,
                    "weight_decay": TORCH_WEIGHT_DECAY,
                    "patience": TORCH_PATIENCE,
                },
                "preprocessing": (
                    " fitted inside each outer-training fold: numeric median imputation + "
                    "StandardScaler; nominal one-hot; ordinal most-frequent + ordinal encoding"
                ).strip(),
                "early_stopping_metric": (
                    "macro F1 of converted 16-class probabilities on internal 12% only"
                ),
                "mean_best_epoch": float(scores["best_epoch"].mean()),
                "mean_epochs_run": float(scores["epochs_run"].mean()),
                "transformed_feature_counts": sorted(
                    scores["n_transformed_features"].unique().tolist()
                ),
            }
        )
    else:
        common.update(
            {
                "feature_set": "all+engineered",
                "base_contract": "catboost_255",
                "feature_contract": "lgbm_255_fe_ordinal",
                "model_type": "15 binary CatBoost classifiers for P(y > k), k=0..14",
                "loss": "Logloss",
                "class_weight": None,
                "auto_class_weights": None,
                "params": {
                    "iterations_cap": CATBOOST_ITERATIONS,
                    "learning_rate": CATBOOST_LEARNING_RATE,
                    "depth": CATBOOST_DEPTH,
                    "early_stopping_rounds": CATBOOST_EARLY_STOPPING_ROUNDS,
                    "one_hot_max_size": CATBOOST_ONE_HOT_MAX_SIZE,
                    "thread_count_per_model": 1,
                },
                "preprocessing": (
                    "numeric NaN native; nominal NaN -> '__MISSING__' string level; "
                    "nominal columns passed as cat_features"
                ),
                "one_hot_caveat": (
                    "one_hot_max_size=255 one-hot encodes the low-cardinality nominal "
                    "columns internally; this run does not isolate native categorical/CTR behavior"
                ),
                "early_stopping_metric": "binary Logloss on internal 12% for each cut",
                "mean_best_iteration": float(scores["mean_best_iteration"].mean()),
                "n_nominal_columns": len(data.nominal_columns),
            }
        )
    return common


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), required=True)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run only the first frozen fold, print timing, and write no outputs",
    )
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n-jobs must be at least 1")

    model_name = MODEL_NAMES[args.model]
    score_path = OUTPUTS_DIR / f"{model_name}_cv.csv"
    if not args.smoke:
        _ensure_new_outputs(model_name, score_path)
    data = prepare_data(args.model)
    folds = get_folds(data.target)
    if len(folds) != 15:
        raise ValueError(f"the ordinal run requires the frozen 15 folds, got {len(folds)}")
    selected_folds = folds[:1] if args.smoke else folds
    print(
        f"running {args.model} ordinal on {len(data.spec.input_columns)} inputs; "
        f"folds={len(selected_folds)}, cuts={N_CUTS}, internal_validation="
        f"{INTERNAL_VAL_FRACTION:.0%}, class_weight=None",
        flush=True,
    )

    if args.smoke:
        started = time.perf_counter()
        if args.model == "torch":
            result = run_torch_fold(data, selected_folds[0])
        else:
            result = run_catboost_fold(data, selected_folds[0])
        elapsed = time.perf_counter() - started
        row, val_idx, val_probs, test_probs = result
        if not np.array_equal(val_idx, selected_folds[0].val_idx):
            raise RuntimeError("smoke validation indices changed")
        estimated_sequential = elapsed * len(folds)
        estimated_parallel = estimated_sequential / args.n_jobs
        print(f"smoke fold row: {row}", flush=True)
        print(f"smoke probabilities: val={val_probs.shape}, test={test_probs.shape}", flush=True)
        print(f"smoke wall time: {elapsed:.3f} seconds", flush=True)
        print(
            f"estimated full 15-fold time: {estimated_sequential:.1f}s sequential; "
            f"{estimated_parallel:.1f}s idealized with {args.n_jobs} workers "
            f"({estimated_parallel / 60:.2f} min)",
            flush=True,
        )
        print("smoke only: no score CSV, OOF contract, or Kaggle submission written", flush=True)
        return

    run_fold = run_torch_fold if args.model == "torch" else run_catboost_fold
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(run_fold)(data, fold) for fold in selected_folds
    )
    scores = pd.DataFrame([result[0] for result in results]).sort_values(["repeat", "fold"])
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(score_path, index=False)
    print(scores.to_string(index=False))
    print(
        f"\nmacro F1 over {len(scores)} frozen folds: "
        f"{scores['val_macro_f1'].mean():.10f} +/- "
        f"{scores['val_macro_f1'].std(ddof=0):.10f} | wrote {score_path}"
    )

    # The score CSV belongs to this run; guard only the contract at this point.
    _ensure_contract_absent(model_name)
    entries = [(result[0]["repeat"], result[1], result[2]) for result in results]
    oof_probs = aggregate_oof_probs(len(data.target), entries, n_repeats=3)
    test_probs = average_test_probs([result[3] for result in results])
    directory = save_contract(
        model_name,
        oof_probs,
        test_probs,
        n_train=len(data.target),
        n_test=len(data.row_ids),
        meta=_metadata(data, args.model, scores, folds),
    )
    print(
        f"wrote OOF contract: {directory} "
        f"(oof_probs {oof_probs.shape}, test_probs {test_probs.shape})"
    )


if __name__ == "__main__":
    main()
