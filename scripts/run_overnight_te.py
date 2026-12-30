"""Controlled overnight promotion of continuous-age OOF target encoding.

The parent process is deliberately lightweight.  Every training family runs in
an independent Python subprocess, sequentially, under a hard ``timeout`` and
with six library threads.  A full contract is published only after all 15
frozen folds finish and validate; existing contracts are never overwritten.

Preflight is mandatory and fingerprinted against this script, the evaluation
helper and ``target_encoding.py``.  Smoke contracts live only below
``outputs/overnight_te_runs`` and contain just their real outer-validation
fold.  No Kaggle submission is generated or sent by any command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
SCRIPT_PATH = Path(__file__).resolve()
EVALUATION_SCRIPT = ROOT / "scripts" / "overnight_te_evaluation.py"
TE_MODULE_PATH = ROOT / "src" / "daa" / "features" / "target_encoding.py"
OUTPUTS_DIR = Path(os.environ.get("DAA_OUTPUT_DIR", ROOT / "outputs"))
RUN_ROOT = OUTPUTS_DIR / "overnight_te_runs"
LOG_PATH = OUTPUTS_DIR / "overnight_te_run.log"
PREFLIGHT_MARKER_NAME = "preflight_complete.json"
OLD_HASHES_NAME = "old_contract_hashes.json"
RUN_STATE_NAME = "run_state.json"
N_CLASSES = 16
N_CUTS = 15
THREADS = 6
TOTAL_BUDGET_SECONDS = 9 * 60 * 60
MIN_START_AVAILABLE_GIB = 4.0
MIN_WORKER_AVAILABLE_GIB = 1.25
WORKER_ADDRESS_SPACE_LIMIT_GIB = 6.0
CONTRACT_ERRORS = (OSError, ValueError, KeyError, TypeError, EOFError)

os.environ.setdefault("DAA_DATA_DIR", str(ROOT / "data"))
os.environ.setdefault("DAA_OUTPUT_DIR", str(OUTPUTS_DIR))
os.environ.setdefault("DAA_SPLITS_PATH", str(ROOT / "splits" / "folds.npz"))
os.environ.setdefault(
    "DAA_SELECTED_FEATURES_PATH", str(OUTPUTS_DIR / "selected_features.json")
)


@dataclass(frozen=True)
class BlockSpec:
    model: str
    timeout_minutes: int


TRAINING_BLOCKS = (
    BlockSpec("lgbm_te_tuned_ordinal", 45),
    BlockSpec("lgbm_te_extratrees_ordinal", 50),
    BlockSpec("xgb_te_tuned_ordinal", 135),
    BlockSpec("catboost_te_ordinal", 135),
    BlockSpec("torch_resnet_te_ordinal", 105),
)
NEW_MODELS = tuple(block.model for block in TRAINING_BLOCKS)
EVALUATION_TIMEOUT_MINUTES = 30
EVALUATION_RESERVE_SECONDS = EVALUATION_TIMEOUT_MINUTES * 60

LGBM_TUNED_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "n_estimators": 2500,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "colsample_bytree": 0.5,
    "subsample": 0.8,
    "subsample_freq": 1,
    "min_child_samples": 40,
    "reg_lambda": 5.0,
    "early_stopping_rounds": 80,
    "extra_trees": False,
}
LGBM_EXTRATREES_PARAMS: dict[str, Any] = {
    **LGBM_TUNED_PARAMS,
    "num_leaves": 63,
    "colsample_bytree": 0.4,
    "min_child_samples": 50,
    "reg_lambda": 10.0,
    "extra_trees": True,
}
XGB_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "enable_categorical": True,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.5,
    "reg_lambda": 5.0,
    "reg_alpha": 1.0,
    "n_estimators": 2500,
    "early_stopping_rounds": 80,
    "eval_metric": "logloss",
}
CATBOOST_PARAMS: dict[str, Any] = {
    "iterations": 2500,
    "learning_rate": 0.04,
    "depth": 6,
    "l2_leaf_reg": 5.0,
    "early_stopping_rounds": 80,
    "one_hot_max_size": 255,
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
}
TORCH_PARAMS: dict[str, Any] = {
    "hidden": 256,
    "residual_blocks": 3,
    "dropout": 0.25,
    "epochs": 60,
    "patience": 10,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-2,
}


class TimeGateError(RuntimeError):
    """The worker's clean deadline expired before the external hard kill."""


class MemoryGateError(RuntimeError):
    """Available RAM crossed the worker's protective low-water mark."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def emit(message: str) -> None:
    print(f"[{utc_now()}] {message}", flush=True)


def json_write(path: Path, value: Any) -> None:
    from daa.utils import json_default

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, default=json_default) + "\n", encoding="utf-8"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight_signature() -> str:
    digest = hashlib.sha256()
    for path in (SCRIPT_PATH, EVALUATION_SCRIPT, TE_MODULE_PATH):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(sha256_file(path).encode())
    return digest.hexdigest()


def memory_status() -> dict[str, float]:
    values: dict[str, float] = {}
    with Path("/proc/meminfo").open(encoding="ascii") as handle:
        for line in handle:
            key, raw_value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
                values[key] = float(raw_value.strip().split()[0]) / 1024**2
    values["process_peak_rss_gib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    )
    return values


def limit_worker_address_space() -> float:
    """Cap each training worker's virtual memory before heavy imports."""
    limit = int(WORKER_ADDRESS_SPACE_LIMIT_GIB * 1024**3)
    _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    return limit / 1024**3


def release_memory() -> None:
    """Collect Python garbage and return native heap pages when supported."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def check_worker_gates(deadline: float, model: str) -> None:
    if time.time() >= deadline:
        raise TimeGateError(f"{model}: clean worker deadline exhausted")
    available = memory_status()["MemAvailable"]
    if available < MIN_WORKER_AVAILABLE_GIB:
        raise MemoryGateError(
            f"{model}: MemAvailable {available:.2f} GiB is below "
            f"{MIN_WORKER_AVAILABLE_GIB:.2f} GiB"
        )


def validate_probs(probs: Any, n_rows: int, name: str) -> Any:
    import numpy as np

    matrix = np.asarray(probs, dtype=np.float64)
    if matrix.shape != (n_rows, N_CLASSES):
        raise ValueError(f"{name}: shape {matrix.shape}, expected {(n_rows, N_CLASSES)}")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f"{name}: non-finite or negative probabilities")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-8, rtol=0):
        raise ValueError(f"{name}: rows do not sum to one")
    return matrix


def read_contract_directory(directory: Path, *, full: bool) -> tuple[Any, Any, dict]:
    import numpy as np

    oof = np.load(directory / "oof_probs.npy", allow_pickle=False)
    test = np.load(directory / "test_probs.npy", allow_pickle=False)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    validate_probs(oof, int(meta["n_train"]), f"{directory} OOF")
    validate_probs(test, int(meta["n_test"]), f"{directory} test")
    if meta.get("model") != directory.name or meta.get("n_classes") != N_CLASSES:
        raise ValueError(f"{directory}: model/class metadata mismatch")
    if full:
        expected_folds = {(repeat, fold) for repeat in range(3) for fold in range(5)}
        scores = meta.get("fold_scores", [])
        actual_folds = {(int(row["repeat"]), int(row["fold"])) for row in scores}
        if meta.get("n_repeats") != 3 or meta.get("n_folds") != 15:
            raise ValueError(f"{directory}: not a homogeneous 3 x 5 contract")
        if meta.get("folds_per_repeat") != 5 or actual_folds != expected_folds:
            raise ValueError(f"{directory}: incomplete frozen-fold provenance")
        if len(scores) != 15:
            raise ValueError(f"{directory}: expected 15 fold scores")
    return oof, test, meta


def contract_state(model: str) -> tuple[str, str]:
    directory = OUTPUTS_DIR / "oof" / model
    if not directory.exists():
        return "absent", ""
    try:
        read_contract_directory(directory, full=True)
    except CONTRACT_ERRORS as exc:  # An invalid existing directory is never altered.
        return "invalid", f"{type(exc).__name__}: {exc}"
    return "valid", ""


def preflight_root() -> Path:
    return RUN_ROOT / "preflight" / preflight_signature()[:16]


def preflight_marker_path() -> Path:
    return preflight_root() / PREFLIGHT_MARKER_NAME


def require_preflight() -> None:
    marker_path = preflight_marker_path()
    if not marker_path.exists():
        raise RuntimeError("preflight is missing; run the preflight command first")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("signature") != preflight_signature() or marker.get("status") != "passed":
        raise RuntimeError("preflight is stale or did not pass for the current code")
    if set(marker.get("models", {})) != set(NEW_MODELS):
        raise RuntimeError("preflight does not cover all five workers")
    if any(row.get("status") != "passed" for row in marker["models"].values()):
        raise RuntimeError("at least one worker did not pass preflight")
    if marker.get("evaluation_self_check", {}).get("status") != "passed":
        raise RuntimeError("evaluation self-check did not pass")


def snapshot_old_contracts() -> Path:
    path = RUN_ROOT / OLD_HASHES_NAME
    if path.exists():
        verification = verify_old_contracts()
        if verification["status"] != "passed":
            raise RuntimeError(f"old contract hashes changed before rerun: {verification}")
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"created_utc": utc_now()}
    snapshot = dict(payload.get("files", {}))
    current = {}
    oof_root = OUTPUTS_DIR / "oof"
    if oof_root.exists():
        for file_path in sorted(oof_root.rglob("*")):
            if file_path.is_file():
                relative = str(file_path.relative_to(OUTPUTS_DIR))
                current[relative] = sha256_file(file_path)
    added = sorted(set(current) - set(snapshot))
    snapshot.update({relative: current[relative] for relative in added})
    json_write(
        path,
        {**payload, "updated_utc": utc_now(), "added_files": added, "files": snapshot},
    )
    return path


def verify_old_contracts() -> dict[str, Any]:
    path = RUN_ROOT / OLD_HASHES_NAME
    if not path.exists():
        return {"status": "no_baseline"}
    expected = json.loads(path.read_text(encoding="utf-8"))["files"]
    changed = []
    missing = []
    for relative, old_hash in expected.items():
        file_path = OUTPUTS_DIR / relative
        if not file_path.exists():
            missing.append(relative)
        elif sha256_file(file_path) != old_hash:
            changed.append(relative)
    return {
        "status": "passed" if not changed and not missing else "failed",
        "checked": len(expected),
        "changed": changed,
        "missing": missing,
    }


def rename_noreplace(source: Path, destination: Path) -> None:
    """Atomically rename a complete directory without replacing any destination."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = libc.renameat2
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,  # AT_FDCWD
        os.fsencode(source),
        -100,
        os.fsencode(destination),
        1,  # RENAME_NOREPLACE
    )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def publish_full_contract(
    model: str,
    results: list[tuple[dict, Any, Any, Any]],
    data: Any,
    metadata: dict[str, Any],
) -> Path:
    """Validate everything, then exclusively create a new contract directory."""
    import numpy as np

    from daa.ensemble.contract import aggregate_oof_probs, average_test_probs

    if len(results) != 15:
        raise ValueError(f"{model}: refusing to publish {len(results)} folds")
    entries = [(row["repeat"], val_idx, probs) for row, val_idx, probs, _ in results]
    oof = aggregate_oof_probs(len(data.target), entries, n_repeats=3)
    test = average_test_probs([result[3] for result in results])
    validate_probs(oof, len(data.target), f"{model} OOF")
    validate_probs(test, len(data.row_ids), f"{model} test")
    meta = {
        "model": model,
        "n_classes": N_CLASSES,
        "n_train": len(data.target),
        "n_test": len(data.row_ids),
        "row_order": "positional order of the recode-only training frame",
        "created_utc": utc_now(),
        "n_repeats": 3,
        "n_folds": 15,
        "folds_per_repeat": 5,
        "folds": [0, 1, 2, 3, 4],
        "kaggle_submission": "not generated or sent",
        **metadata,
        "fold_scores": [result[0] for result in results],
    }
    json.dumps(meta, default=str)
    directory = OUTPUTS_DIR / "oof" / model
    state, reason = contract_state(model)
    if state == "valid":
        return directory
    if state == "invalid":
        raise FileExistsError(f"refusing to alter invalid existing contract: {reason}")

    staging_parent = RUN_ROOT / model / f".publish-{os.getpid()}-{time.time_ns()}"
    staging = staging_parent / model
    try:
        staging.mkdir(parents=True, exist_ok=False)
        with (staging / "oof_probs.npy").open("xb") as handle:
            np.save(handle, oof, allow_pickle=False)
        with (staging / "test_probs.npy").open("xb") as handle:
            np.save(handle, test, allow_pickle=False)
        with (staging / "meta.json").open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(meta, indent=2, default=str) + "\n")
        read_contract_directory(staging, full=True)

        # Re-check after staging: a concurrent writer is never replaced.
        state, reason = contract_state(model)
        if state == "valid":
            return directory
        if state == "invalid":
            raise FileExistsError(f"refusing to alter invalid existing contract: {reason}")
        directory.parent.mkdir(parents=True, exist_ok=True)
        rename_noreplace(staging, directory)
        read_contract_directory(directory, full=True)
        return directory
    finally:
        # Only our staging tree is removed.  Before the atomic rename a hard
        # kill can leave staging debris, never a partial final contract.
        if staging_parent.exists():
            shutil.rmtree(staging_parent)


def write_smoke_contract(model: str, result: tuple, data: Any, metadata: dict) -> Path:
    """Write a real one-fold smoke contract outside the final contract root."""
    import numpy as np

    row, val_idx, val_probs, test_probs = result
    validate_probs(val_probs, len(val_idx), f"{model} smoke OOF")
    validate_probs(test_probs, len(data.row_ids), f"{model} smoke test")
    directory = preflight_root() / model
    meta = {
        "model": model,
        "n_classes": N_CLASSES,
        "n_train": len(val_idx),
        "n_test": len(data.row_ids),
        "row_order": "real outer-validation rows only; preflight, not a full OOF contract",
        "created_utc": utc_now(),
        "n_repeats": 1,
        "n_folds": 1,
        "smoke": True,
        "source_repeat": row["repeat"],
        "source_fold": row["fold"],
        "kaggle_submission": "not generated or sent",
        **metadata,
        "fold_scores": [row],
    }
    json.dumps(meta, default=str)
    contract_paths = {
        name: directory / name for name in ("oof_probs.npy", "test_probs.npy", "meta.json")
    }
    if any(path.exists() for path in contract_paths.values()):
        raise FileExistsError(f"refusing to overwrite smoke contract files in {directory}")
    # The worker writes status.json in this directory before training starts.
    directory.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        with contract_paths["oof_probs.npy"].open("xb") as handle:
            np.save(handle, val_probs, allow_pickle=False)
        created.append(contract_paths["oof_probs.npy"])
        with contract_paths["test_probs.npy"].open("xb") as handle:
            np.save(handle, test_probs, allow_pickle=False)
        created.append(contract_paths["test_probs.npy"])
        with contract_paths["meta.json"].open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(meta, indent=2, default=str) + "\n")
        created.append(contract_paths["meta.json"])
        read_contract_directory(directory, full=False)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return directory


def model_params(model: str, smoke: bool) -> dict[str, Any]:
    params = {
        "lgbm_te_tuned_ordinal": LGBM_TUNED_PARAMS,
        "lgbm_te_extratrees_ordinal": LGBM_EXTRATREES_PARAMS,
        "xgb_te_tuned_ordinal": XGB_PARAMS,
        "catboost_te_ordinal": CATBOOST_PARAMS,
        "torch_resnet_te_ordinal": TORCH_PARAMS,
    }[model]
    result = dict(params)
    if smoke:
        if "n_estimators" in result:
            result["n_estimators"] = 3
            result["early_stopping_rounds"] = 2
        if "iterations" in result:
            result["iterations"] = 4
            result["early_stopping_rounds"] = 2
        if model == "torch_resnet_te_ordinal":
            result["epochs"] = 2
            result["patience"] = 1
    return result


def prepare_tree_features(data: Any, fold: Any, *, catboost: bool) -> dict[str, Any]:
    import numpy as np
    import ordinal_family_cv as base
    import pandas as pd

    from daa.features.target_encoding import AGE_MIDPOINTS, fit_age_target_encoding

    outer_features, outer_labels, subtrain_idx, internal_idx = base._outer_parts(data, fold)
    subtrain_frame = outer_features.iloc[subtrain_idx]
    internal_frame = outer_features.iloc[internal_idx]
    validation_frame = data.features.iloc[fold.val_idx]
    subtrain_labels = outer_labels[subtrain_idx]
    internal_labels = outer_labels[internal_idx]
    encoding = fit_age_target_encoding(
        subtrain_frame,
        AGE_MIDPOINTS[subtrain_labels],
        subtrain_labels,
        data.nominal_columns,
    )
    encoder = base.FoldNativeCategorical(data.numeric_columns, data.nominal_columns)
    raw_frames = {
        "subtrain": encoder.fit_transform(subtrain_frame),
        "internal": encoder.transform(internal_frame),
        "validation": encoder.transform(validation_frame),
        "test": encoder.transform(data.test_features),
    }
    te_matrices = {
        "subtrain": encoding.subtrain_features,
        "internal": encoding.transform(internal_frame),
        "validation": encoding.transform(validation_frame),
        "test": encoding.transform(data.test_features),
    }
    names = encoding.feature_names
    frames = {}
    for name, frame in raw_frames.items():
        if catboost:
            for column in data.nominal_columns:
                frame[column] = frame[column].astype(object).fillna("__MISSING__")
        extra = pd.DataFrame(te_matrices[name], columns=names, index=frame.index)
        joined = pd.concat([frame, extra], axis=1)
        for column in data.numeric_columns + names:
            joined[column] = joined[column].to_numpy(dtype=np.float32, copy=True)
        frames[name] = joined
    columns = list(frames["subtrain"].columns)
    if any(list(frame.columns) != columns for frame in frames.values()):
        raise RuntimeError("tree feature columns are not aligned")
    return {
        "frames": frames,
        "subtrain_labels": subtrain_labels,
        "internal_labels": internal_labels,
        "te_columns": len(encoding.columns),
        "n_features": len(columns),
    }


def positive_class_probability(model: Any, features: Any) -> Any:
    import numpy as np

    raw = np.asarray(model.predict_proba(features), dtype=np.float64)
    classes = np.asarray(model.classes_)
    if raw.ndim != 2 or raw.shape[0] != len(features):
        raise ValueError("binary classifier returned an invalid probability matrix")
    if raw.shape[1] == 1:
        return np.full(len(features), float(classes[0] == 1), dtype=np.float64)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"unexpected binary classes: {classes.tolist()}")
    return raw[:, positive[0]]


def best_iteration(model: Any) -> int:
    if hasattr(model, "get_best_iteration"):
        return int(model.get_best_iteration() or 0)
    for name in ("best_iteration", "best_iteration_"):
        value = getattr(model, name, None)
        if value is not None:
            return int(value or 0)
    return 0


def run_binary_cuts(
    model_name: str,
    prepared: dict[str, Any],
    *,
    fit_cut: Any,
    deadline: float,
) -> tuple[Any, Any, dict[str, Any]]:
    import numpy as np

    from daa.models.lgbm_ordinal import cumulative_to_probs

    frames = prepared["frames"]
    subtrain_labels = prepared["subtrain_labels"]
    internal_labels = prepared["internal_labels"]
    validation_columns = []
    test_columns = []
    best_iterations = []
    constant_cuts = 0
    for cut in range(N_CUTS):
        check_worker_gates(deadline, model_name)
        binary = (subtrain_labels > cut).astype(np.int64)
        eval_binary = (internal_labels > cut).astype(np.int64)
        if np.unique(binary).size < 2 or np.unique(eval_binary).size < 2:
            constant = float(binary.mean())
            validation_q = np.full(len(frames["validation"]), constant)
            test_q = np.full(len(frames["test"]), constant)
            best_iterations.append(0)
            constant_cuts += 1
        else:
            fitted = fit_cut(cut, binary, eval_binary)
            validation_q = positive_class_probability(fitted, frames["validation"])
            test_q = positive_class_probability(fitted, frames["test"])
            best_iterations.append(best_iteration(fitted))
            del fitted
        validation_q = np.clip(
            np.asarray(validation_q, dtype=np.float32), 0.0, 1.0
        )
        test_q = np.clip(np.asarray(test_q, dtype=np.float32), 0.0, 1.0)
        if not np.isfinite(validation_q).all() or not np.isfinite(test_q).all():
            raise ValueError(f"{model_name}: non-finite cumulative probability at cut {cut}")
        validation_columns.append(validation_q)
        test_columns.append(test_q)
        if cut in {0, 4, 9, 14}:
            emit(
                f"{model_name} cut {cut}: best_iteration={best_iterations[-1]}, "
                f"RAM={memory_status()}"
            )
        release_memory()
    validation_probs = cumulative_to_probs(np.column_stack(validation_columns))
    test_probs = cumulative_to_probs(np.column_stack(test_columns))
    validate_probs(validation_probs, len(frames["validation"]), f"{model_name} validation")
    validate_probs(test_probs, len(frames["test"]), f"{model_name} test")
    return validation_probs, test_probs, {
        "mean_best_iteration": float(np.mean(best_iterations)),
        "constant_cuts": constant_cuts,
    }


def run_tree_fold(
    model: str,
    data: Any,
    fold: Any,
    params: dict[str, Any],
    *,
    threads: int,
    deadline: float,
) -> tuple[dict, Any, Any, Any]:
    started = time.perf_counter()
    import numpy as np

    from daa.config import SEED
    from daa.evaluation.metrics import macro_f1

    prepared = prepare_tree_features(data, fold, catboost=model == "catboost_te_ordinal")
    frames = prepared["frames"]
    common = {
        "random_state": SEED,
        "n_jobs": threads,
    }

    if model.startswith("lgbm_"):
        import lightgbm as lgb

        def fit_cut(cut: int, binary: Any, eval_binary: Any) -> Any:
            del cut
            fit_params = {key: value for key, value in params.items() if key != "early_stopping_rounds"}
            fitted = lgb.LGBMClassifier(
                **fit_params,
                **common,
                class_weight=None,
                scale_pos_weight=1.0,
                verbosity=-1,
            )
            fitted.fit(
                frames["subtrain"],
                binary,
                eval_set=[(frames["internal"], eval_binary)],
                eval_metric="binary_logloss",
                categorical_feature=data.nominal_columns,
                callbacks=[lgb.early_stopping(params["early_stopping_rounds"], verbose=False)],
            )
            return fitted

    elif model == "xgb_te_tuned_ordinal":
        from xgboost import XGBClassifier

        def fit_cut(cut: int, binary: Any, eval_binary: Any) -> Any:
            del cut
            fitted = XGBClassifier(**params, **common, verbosity=0)
            fitted.fit(
                frames["subtrain"],
                binary,
                eval_set=[(frames["internal"], eval_binary)],
                verbose=False,
            )
            return fitted

    elif model == "catboost_te_ordinal":
        from catboost import CatBoostClassifier

        def fit_cut(cut: int, binary: Any, eval_binary: Any) -> Any:
            del cut
            fitted = CatBoostClassifier(
                **params,
                auto_class_weights=None,
                random_seed=SEED,
                thread_count=threads,
                verbose=0,
                allow_writing_files=False,
                use_best_model=True,
            )
            fitted.fit(
                frames["subtrain"],
                binary,
                cat_features=data.nominal_columns,
                eval_set=(frames["internal"], eval_binary),
                use_best_model=True,
                verbose=0,
            )
            return fitted

    else:
        raise ValueError(f"unknown tree family: {model}")

    validation_probs, test_probs, info = run_binary_cuts(
        model, prepared, fit_cut=fit_cut, deadline=deadline
    )
    labels = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(labels, validation_probs.argmax(axis=1)),
        **info,
        "te_columns": prepared["te_columns"],
        "n_features": prepared["n_features"],
        "elapsed_seconds": time.perf_counter() - started,
        **memory_status(),
    }
    return row, fold.val_idx, validation_probs, test_probs


def prepare_torch_features(data: Any, fold: Any) -> dict[str, Any]:
    import numpy as np
    import ordinal_family_cv as base
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from daa.features.target_encoding import (
        AGE_MIDPOINTS,
        category_series,
        fit_age_target_encoding,
    )

    outer_features, outer_labels, subtrain_idx, internal_idx = base._outer_parts(data, fold)
    raw = {
        "subtrain": outer_features.iloc[subtrain_idx],
        "internal": outer_features.iloc[internal_idx],
        "validation": data.features.iloc[fold.val_idx],
        "test": data.test_features,
    }
    subtrain_labels = outer_labels[subtrain_idx]
    internal_labels = outer_labels[internal_idx]
    encoding = fit_age_target_encoding(
        raw["subtrain"],
        AGE_MIDPOINTS[subtrain_labels],
        subtrain_labels,
        data.nominal_columns,
    )
    te = {
        "subtrain": encoding.subtrain_features,
        "internal": encoding.transform(raw["internal"]),
        "validation": encoding.transform(raw["validation"]),
        "test": encoding.transform(raw["test"]),
    }
    low_cardinality = [
        column for column in data.nominal_columns if column not in set(encoding.columns)
    ]

    def numeric(frame: Any) -> np.ndarray:
        values = np.array(
            frame[data.numeric_columns].to_numpy(dtype=np.float64), copy=True
        )
        values[~np.isfinite(values)] = np.nan
        return values

    numeric_matrices = {name: numeric(frame) for name, frame in raw.items()}
    with np.errstate(all="ignore"):
        medians = np.nanmedian(numeric_matrices["subtrain"], axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)

    def impute(values: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(values), values, medians[None, :])

    scaler = StandardScaler()
    subtrain_scaled = scaler.fit_transform(
        np.column_stack(
            [impute(numeric_matrices["subtrain"]), te["subtrain"]]
        ).astype(np.float32)
    )
    scaled = {"subtrain": subtrain_scaled}
    for name in ("internal", "validation", "test"):
        scaled[name] = scaler.transform(
            np.column_stack([impute(numeric_matrices[name]), te[name]]).astype(
                np.float32
            )
        )

    if low_cardinality:
        one_hot = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
        normalized = {
            name: pd_dataframe_categories(frame, low_cardinality, category_series)
            for name, frame in raw.items()
        }
        one_hot.fit(normalized["subtrain"])
        one_hot_matrices = {
            name: one_hot.transform(normalized[name]) for name in raw
        }
        one_hot_names = list(one_hot.get_feature_names_out(low_cardinality))
    else:
        one_hot_matrices = {
            name: np.empty((len(frame), 0), dtype=np.float32)
            for name, frame in raw.items()
        }
        one_hot_names = []

    matrices = {}
    for name, frame in raw.items():
        numeric_missing = (~np.isfinite(numeric_matrices[name])).astype(np.float32)
        nominal_missing = frame[data.nominal_columns].isna().to_numpy(dtype=np.float32)
        missing = np.column_stack([numeric_missing, nominal_missing])
        matrix = np.column_stack(
            [scaled[name], missing, one_hot_matrices[name]]
        ).astype(np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Torch {name} matrix contains non-finite values")
        matrices[name] = matrix
    widths = {matrix.shape[1] for matrix in matrices.values()}
    if len(widths) != 1:
        raise RuntimeError(f"Torch feature widths differ: {widths}")
    return {
        "matrices": matrices,
        "subtrain_labels": subtrain_labels,
        "internal_labels": internal_labels,
        "te_columns": len(encoding.columns),
        "low_cardinality_columns": low_cardinality,
        "one_hot_columns": one_hot_names,
        "n_features": widths.pop(),
    }


def pd_dataframe_categories(frame: Any, columns: list[str], category_series: Any) -> Any:
    """Build a string/missing-sentinel frame without mutating the input."""
    import pandas as pd

    return pd.DataFrame(
        {column: category_series(frame, column).to_numpy() for column in columns},
        index=frame.index,
    )


def create_resnet_model(input_width: int, params: dict[str, Any]) -> Any:
    from torch import nn

    class ResidualBlock(nn.Module):
        def __init__(self, hidden: int, dropout: float):
            super().__init__()
            self.norm = nn.LayerNorm(hidden)
            self.first = nn.Linear(hidden, hidden)
            self.second = nn.Linear(hidden, hidden)
            self.activation = nn.SiLU()
            self.dropout = nn.Dropout(dropout)

        def forward(self, values: Any) -> Any:
            residual = values
            output = self.norm(values)
            output = self.first(output)
            output = self.activation(output)
            output = self.dropout(output)
            output = self.second(output)
            output = self.dropout(output)
            return output + residual

    class TabularResNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden = int(params["hidden"])
            self.projection = nn.Linear(input_width, hidden)
            self.blocks = nn.ModuleList(
                ResidualBlock(hidden, float(params["dropout"]))
                for _ in range(int(params["residual_blocks"]))
            )
            self.final_norm = nn.LayerNorm(hidden)
            self.head = nn.Linear(hidden, N_CUTS)

        def forward(self, values: Any) -> Any:
            output = self.projection(values)
            for block in self.blocks:
                output = block(output)
            return self.head(self.final_norm(output))

    return TabularResNet()


def cumulative_targets(labels: Any) -> Any:
    import numpy as np

    values = np.asarray(labels, dtype=np.int64)
    return (values[:, None] > np.arange(N_CUTS)[None, :]).astype(np.float32)


def predict_torch_probs(model: Any, matrix: Any, *, batch_size: int = 4096) -> Any:
    import numpy as np
    import torch

    from daa.models.lgbm_ordinal import cumulative_to_probs

    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            values = torch.from_numpy(
                np.array(matrix[start : start + batch_size], dtype=np.float32, copy=True)
            )
            batches.append(torch.sigmoid(model(values)).numpy())
    if not batches:
        raise ValueError("cannot predict an empty Torch matrix")
    return cumulative_to_probs(np.vstack(batches))


def train_torch_model(
    prepared: dict[str, Any],
    params: dict[str, Any],
    *,
    threads: int,
    deadline: float,
) -> tuple[Any, dict[str, Any]]:
    import copy

    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from daa.config import SEED
    from daa.evaluation.metrics import macro_f1
    from daa.models.lgbm_ordinal import cumulative_to_probs

    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    matrices = prepared["matrices"]
    train_x = torch.from_numpy(matrices["subtrain"])
    train_y = torch.from_numpy(cumulative_targets(prepared["subtrain_labels"]))
    model = create_resnet_model(matrices["subtrain"].shape[1], params)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(params["epochs"])
    )
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=int(params["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    def internal_score() -> tuple[float, float]:
        model.eval()
        logits_batches = []
        loss_sum = 0.0
        with torch.no_grad():
            for start in range(0, len(matrices["internal"]), 4096):
                values = torch.from_numpy(matrices["internal"][start : start + 4096])
                logits = model(values)
                logits_batches.append(logits.numpy())
                targets = torch.from_numpy(
                    cumulative_targets(prepared["internal_labels"][start : start + 4096])
                )
                loss_sum += float(loss_fn(logits, targets).item()) * len(values)
        probabilities = cumulative_to_probs(np.vstack(logits_batches))
        score = macro_f1(prepared["internal_labels"], probabilities.argmax(axis=1))
        return score, loss_sum / len(matrices["internal"])

    best_state = None
    best_f1 = -1.0
    best_epoch = -1
    stale_epochs = 0
    epochs_run = 0
    for epoch in range(int(params["epochs"])):
        check_worker_gates(deadline, "torch_resnet_te_ordinal")
        model.train()
        for values, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(values), targets)
            loss.backward()
            optimizer.step()
        scheduler.step()
        epochs_run = epoch + 1
        internal_f1, internal_loss = internal_score()
        emit(
            f"torch epoch {epoch}: internal_f1={internal_f1:.6f}, "
            f"loss={internal_loss:.6f}, RAM={memory_status()}"
        )
        if internal_f1 > best_f1 + 1e-12:
            best_f1 = internal_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= int(params["patience"]):
                break
    if best_state is None:
        raise RuntimeError("Torch training did not produce a best state")
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": best_epoch,
        "best_internal_macro_f1": float(best_f1),
        "epochs_run": epochs_run,
        "n_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }


def run_torch_fold(
    data: Any,
    fold: Any,
    params: dict[str, Any],
    *,
    threads: int,
    deadline: float,
) -> tuple[dict, Any, Any, Any]:
    started = time.perf_counter()
    import numpy as np

    from daa.evaluation.metrics import macro_f1

    prepared = prepare_torch_features(data, fold)
    model, info = train_torch_model(
        prepared, params, threads=threads, deadline=deadline
    )
    validation_probs = predict_torch_probs(model, prepared["matrices"]["validation"])
    test_probs = predict_torch_probs(model, prepared["matrices"]["test"])
    validate_probs(validation_probs, len(fold.val_idx), "Torch validation")
    validate_probs(test_probs, len(data.row_ids), "Torch test")
    labels = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(labels, validation_probs.argmax(axis=1)),
        **info,
        "te_columns": prepared["te_columns"],
        "low_cardinality_columns": len(prepared["low_cardinality_columns"]),
        "one_hot_features": len(prepared["one_hot_columns"]),
        "n_features": prepared["n_features"],
        "elapsed_seconds": time.perf_counter() - started,
        **memory_status(),
    }
    del model
    return row, fold.val_idx, validation_probs, test_probs


def load_worker_data() -> tuple[Any, list[Any], Any]:
    import ordinal_family_cv as base

    from daa.config import SPLITS_PATH
    from daa.splits import load_folds

    data = base.load_standard_data("xgb")
    if len(data.spec.input_columns) != 289:
        raise ValueError(f"expected 289 inputs, got {len(data.spec.input_columns)}")
    if len(data.numeric_columns) != 65 or len(data.nominal_columns) != 224:
        raise ValueError("unexpected standard numeric/nominal role counts")
    folds = load_folds(data.target, SPLITS_PATH)
    if len(folds) != 15:
        raise ValueError(f"expected 15 frozen folds, got {len(folds)}")
    return data, folds, base


def write_worker_ready_file(model: str) -> None:
    """Publish this worker's process group for the parent's wall-clock watchdog."""
    raw_path = os.environ.get("DAA_WORKER_READY_FILE")
    if not raw_path:
        return
    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "model": model,
                "pid": os.getpid(),
                "pgid": os.getpgid(0),
                "written_utc": utc_now(),
            },
            handle,
        )


def run_worker(model: str, *, smoke: bool, budget_seconds: float, threads: int) -> int:
    write_worker_ready_file(model)
    address_space_limit = limit_worker_address_space()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(threads)
    if model not in NEW_MODELS:
        raise ValueError(f"unknown worker: {model}")
    if not smoke:
        require_preflight()
        state, reason = contract_state(model)
        if state == "valid":
            emit(f"{model}: valid contract already exists; skipping")
            return 0
        if state == "invalid":
            emit(f"{model}: refusing invalid existing contract: {reason}")
            return 1
    started = time.perf_counter()
    started_wall = time.time()
    deadline = started_wall + max(1.0, budget_seconds - 20.0)
    status_root = preflight_root() / model if smoke else RUN_ROOT / model
    status_path = status_root / "status.json"
    params = model_params(model, smoke)
    json_write(
        status_path,
        {
            "model": model,
            "status": "running",
            "smoke": smoke,
            "updated_utc": utc_now(),
            "params": params,
            "threads": threads,
            "address_space_limit_gib": address_space_limit,
            "wall_deadline_utc": datetime.fromtimestamp(deadline, UTC).isoformat(),
            "memory": memory_status(),
        },
    )
    results = []
    try:
        import torch

        from daa.utils import git_sha

        data, folds, base = load_worker_data()
        torch.set_num_threads(threads)
        selected_folds = folds[:1] if smoke else folds
        emit(
            f"{model}: smoke={smoke}, folds={len(selected_folds)}, threads={threads}, "
            f"params={params}, RAM={memory_status()}"
        )
        for fold in selected_folds:
            check_worker_gates(deadline, model)
            if model == "torch_resnet_te_ordinal":
                result = run_torch_fold(
                    data, fold, params, threads=threads, deadline=deadline
                )
            else:
                result = run_tree_fold(
                    model, data, fold, params, threads=threads, deadline=deadline
                )
            results.append(result)
            row = result[0]
            emit(f"{model} fold repeat={fold.repeat}/{fold.fold}: {row}")
            import pandas as pd

            fold_path = status_root / ("smoke_folds.csv" if smoke else "folds.csv")
            pd.DataFrame([item[0] for item in results]).to_csv(fold_path, index=False)
            json_write(
                status_path,
                {
                    "model": model,
                    "status": "running",
                    "smoke": smoke,
                    "folds_completed": len(results),
                    "updated_utc": utc_now(),
                    "memory": memory_status(),
                },
            )
            release_memory()
        is_torch = model == "torch_resnet_te_ordinal"
        metadata = {
            "git_sha": git_sha(),
            "seed": base.SEED,
            "internal_val_fraction": float(base.INTERNAL_VAL_FRACTION),
            "input_encoding": "recode.py + standard engineered.py; no fe2/level_maps",
            "representation": (
                "65 numeric + TE mean/std for high-cardinality nominals + "
                "one-hot for low-cardinality nominals + 289 missing indicators"
                if is_torch
                else "289 native numeric/categorical columns + TE mean/std columns"
            ),
            "n_input_columns": 289,
            "numeric_input_columns": 65,
            "nominal_input_columns": 224,
            "model_type": (
                "one joint TabularResNet with 15 cumulative logits and unweighted BCEWithLogitsLoss"
                if is_torch
                else "15 independent binary cumulative P(y > k) models"
            ),
            "params": params,
            "threads": threads,
            "dense_dtype": (
                "float32 dense model matrix"
                if is_torch
                else "float32 numeric+TE; nominal remains pandas Categorical/object"
            ),
            "target_encoding": (
                "age midpoints; mean and smoothed variance/std; m=20; NaN own category; "
                "unknown=global subtrain stats; internal five-fold OOF on 88% subtrain"
            ),
            "conversion": "clip + np.minimum.accumulate + adjacent differences + normalize",
            "class_weight": None,
            "catboost_ctr": False if model == "catboost_te_ordinal" else None,
            "smoke": smoke,
        }
        if smoke:
            directory = write_smoke_contract(model, results[0], data, metadata)
        else:
            directory = publish_full_contract(model, results, data, metadata)
        json_write(
            status_path,
            {
                "model": model,
                "status": "completed",
                "smoke": smoke,
                "folds_completed": len(results),
                "elapsed_seconds": time.perf_counter() - started,
                "contract": str(directory),
                "memory": memory_status(),
            },
        )
        emit(f"{model}: wrote validated contract {directory}")
        return 0
    except TimeGateError as exc:
        status = "timeout"
        code = 124
        error = str(exc)
    except MemoryGateError as exc:
        status = "memory_aborted"
        code = 75
        error = str(exc)
    except Exception as exc:  # noqa: BLE001 - isolated worker must fail cleanly.
        status = "failed"
        code = 1
        error = f"{type(exc).__name__}: {exc}"
    json_write(
        status_path,
        {
            "model": model,
            "status": status,
            "smoke": smoke,
            "folds_completed": len(results),
            "elapsed_seconds": time.perf_counter() - started,
            "error": error,
            "memory": memory_status(),
        },
    )
    emit(f"{model}: {status}: {error}")
    return code


def child_environment(
    threads: int, *, evaluation: bool = False, ready_path: Path | None = None
) -> dict[str, str]:
    environment = os.environ.copy()
    library_threads = "1" if evaluation else str(threads)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[variable] = library_threads
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "scripts")]
    )
    environment["DAA_DATA_DIR"] = str(ROOT / "data")
    environment["DAA_OUTPUT_DIR"] = str(OUTPUTS_DIR)
    environment["DAA_SPLITS_PATH"] = str(ROOT / "splits" / "folds.npz")
    environment["DAA_SELECTED_FEATURES_PATH"] = str(
        OUTPUTS_DIR / "selected_features.json"
    )
    environment["MALLOC_ARENA_MAX"] = "2"
    if ready_path is not None:
        environment["DAA_WORKER_READY_FILE"] = str(ready_path)
    return environment


def execute_python(
    arguments: list[str],
    *,
    timeout_seconds: float,
    threads: int,
    evaluation: bool = False,
) -> dict[str, Any]:
    """Run with active-time and wall-clock process-group deadlines.

    GNU timeout and ``subprocess.run`` remain active-time backstops.  The
    parent watchdog uses ``time.time()`` and the worker's published PGID, so a
    suspend/resume or wall-clock jump cannot bypass the rigid wall budget.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    timeout_binary = shutil.which("timeout")
    if timeout_binary is None:
        raise RuntimeError("GNU timeout is required to terminate worker process trees")
    python = ROOT / ".venv" / "bin" / "python"
    command = [
        timeout_binary,
        "--signal=TERM",
        "--kill-after=10s",
        f"{max(1.0, timeout_seconds):.3f}",
        str(python),
        *arguments,
    ]
    ready_path = RUN_ROOT / f".wall-{os.getpid()}-{time.time_ns()}.json"
    started_wall = time.time()
    wall_deadline = started_wall + max(1.0, timeout_seconds)
    started = time.perf_counter()
    start_memory = memory_status()
    samples = []
    monitor_errors: list[str] = []
    stop_monitor = threading.Event()
    wall_timeout = threading.Event()
    wall_kill_sent = threading.Event()

    def signal_worker(signal_number: int) -> None:
        if not ready_path.exists():
            return
        try:
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            pgid = int(ready["pgid"])
            if pgid == os.getpgid(0):
                raise RuntimeError("refusing to signal the parent's own process group")
            os.killpg(pgid, signal_number)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            monitor_errors.append(f"signal {signal_number}: {type(exc).__name__}: {exc}")

    def monitor() -> None:
        next_sample = started_wall
        while not stop_monitor.wait(1.0):
            now = time.time()
            if now >= next_sample:
                samples.append(memory_status())
                next_sample = now + 15.0
            if now >= wall_deadline and not wall_timeout.is_set():
                wall_timeout.set()
                signal_worker(signal.SIGTERM)
            if (
                wall_timeout.is_set()
                and now >= wall_deadline + 10.0
                and not wall_kill_sent.is_set()
            ):
                wall_kill_sent.set()
                signal_worker(signal.SIGKILL)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    emit(
        f"START command={command} RAM={start_memory} "
        f"wall_deadline={datetime.fromtimestamp(wall_deadline, UTC).isoformat()}"
    )
    try:
        with LOG_PATH.open("a", encoding="utf-8") as log_handle:
            log_handle.write(f"[{utc_now()}] START {command} RAM={start_memory}\n")
            log_handle.flush()
            try:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=child_environment(
                        threads, evaluation=evaluation, ready_path=ready_path
                    ),
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_seconds + 20.0,
                    check=False,
                )
                returncode = completed.returncode
                error = ""
            except subprocess.TimeoutExpired as exc:
                returncode = 124
                error = f"outer subprocess guard expired: {exc}"
    finally:
        stop_monitor.set()
        monitor_thread.join(timeout=2.0)
        ready_path.unlink(missing_ok=True)
    elapsed = time.perf_counter() - started
    wall_elapsed = time.time() - started_wall
    if wall_timeout.is_set():
        returncode = 124
        error = "wall-clock deadline exceeded; worker process group signalled"
    if monitor_errors:
        error = "; ".join([error, *sorted(set(monitor_errors))]).strip("; ")
    final_memory = memory_status()
    available_samples = [sample["MemAvailable"] for sample in samples]
    result = {
        "returncode": returncode,
        "elapsed_seconds": elapsed,
        "wall_elapsed_seconds": wall_elapsed,
        "wall_timeout": wall_timeout.is_set(),
        "wall_deadline_utc": datetime.fromtimestamp(wall_deadline, UTC).isoformat(),
        "error": error,
        "ram_start": start_memory,
        "ram_end": final_memory,
        "ram_min_available_gib": min(available_samples, default=final_memory["MemAvailable"]),
        "timeout_seconds": timeout_seconds,
    }
    emit(
        f"END returncode={returncode} active={elapsed:.1f}s "
        f"wall={wall_elapsed:.1f}s wall_timeout={wall_timeout.is_set()} RAM={final_memory}"
    )
    with LOG_PATH.open("a", encoding="utf-8") as log_handle:
        log_handle.write(f"[{utc_now()}] END {json.dumps(result, default=str)}\n")
    return result


def smoke_contract_valid(model: str) -> bool:
    directory = preflight_root() / model
    if not directory.exists():
        return False
    try:
        _oof, _test, meta = read_contract_directory(directory, full=False)
        return bool(meta.get("smoke")) and meta.get("n_folds") == 1
    except CONTRACT_ERRORS:
        return False


def command_preflight(args: argparse.Namespace) -> int:
    signature = preflight_signature()
    root = preflight_root()
    root.mkdir(parents=True, exist_ok=True)
    model_results = {}
    for block in TRAINING_BLOCKS:
        if smoke_contract_valid(block.model):
            model_results[block.model] = {"status": "passed", "reused": True}
            emit(f"preflight {block.model}: reused valid smoke contract")
            continue
        result = execute_python(
            [
                str(SCRIPT_PATH),
                "worker",
                block.model,
                "--smoke",
                "--threads",
                str(args.threads),
                "--budget-seconds",
                str(args.smoke_timeout),
            ],
            timeout_seconds=args.smoke_timeout,
            threads=args.threads,
        )
        passed = result["returncode"] == 0 and smoke_contract_valid(block.model)
        model_results[block.model] = {"status": "passed" if passed else "failed", **result}
        if not passed:
            emit(f"preflight {block.model}: FAILED")
    self_check_path = root / "evaluation_self_check.json"
    if model_results and all(row["status"] == "passed" for row in model_results.values()):
        result = execute_python(
            [str(EVALUATION_SCRIPT), "--self-check", "--threads", str(args.threads)],
            timeout_seconds=args.self_check_timeout,
            threads=args.threads,
            evaluation=True,
        )
        self_check = {
            "status": "passed"
            if result["returncode"] == 0 and self_check_path.exists()
            else "failed",
            **result,
        }
    else:
        self_check = {"status": "skipped"}
    status = (
        "passed"
        if all(row["status"] == "passed" for row in model_results.values())
        and self_check["status"] == "passed"
        else "failed"
    )
    json_write(
        preflight_marker_path(),
        {
            "signature": signature,
            "status": status,
            "created_utc": utc_now(),
            "models": model_results,
            "evaluation_self_check": self_check,
        },
    )
    emit(f"preflight {status}: {preflight_marker_path()}")
    return 0 if status == "passed" else 1


def resolve_wall_deadlines(
    started_wall: float, deadline_utc: str | None
) -> tuple[float, float]:
    """Return training and overall deadlines, respecting the 9 h and user caps."""
    overall_deadline = started_wall + TOTAL_BUDGET_SECONDS
    if deadline_utc:
        parsed = datetime.fromisoformat(deadline_utc)
        if parsed.tzinfo is None:
            raise ValueError("deadline-utc must include an explicit timezone")
        overall_deadline = min(overall_deadline, parsed.timestamp())
    training_deadline = overall_deadline - EVALUATION_RESERVE_SECONDS
    if training_deadline <= started_wall:
        raise ValueError("deadline leaves no training time after the evaluation reserve")
    return training_deadline, overall_deadline


def command_run(args: argparse.Namespace) -> int:
    require_preflight()
    snapshot_old_contracts()
    started = time.perf_counter()
    started_wall = time.time()
    training_deadline, overall_deadline = resolve_wall_deadlines(
        started_wall, args.deadline_utc
    )
    state = {
        "status": "running",
        "started_utc": utc_now(),
        "total_budget_seconds": TOTAL_BUDGET_SECONDS,
        "effective_budget_seconds": overall_deadline - started_wall,
        "requested_deadline_utc": args.deadline_utc,
        "training_deadline_utc": datetime.fromtimestamp(training_deadline, UTC).isoformat(),
        "overall_deadline_utc": datetime.fromtimestamp(overall_deadline, UTC).isoformat(),
        "evaluation_reserve_seconds": EVALUATION_RESERVE_SECONDS,
        "preflight_signature": preflight_signature(),
        "blocks": [],
    }
    state_path = RUN_ROOT / RUN_STATE_NAME
    json_write(state_path, state)
    for block in TRAINING_BLOCKS:
        contract_status, reason = contract_state(block.model)
        if contract_status == "valid":
            row = {"model": block.model, "status": "skipped_valid", "reason": reason}
            state["blocks"].append(row)
            json_write(state_path, state)
            emit(f"{block.model}: skipped valid contract")
            continue
        if contract_status == "invalid":
            state["blocks"].append(
                {"model": block.model, "status": "failed_invalid_existing", "error": reason}
            )
            json_write(state_path, state)
            continue
        remaining = training_deadline - time.time()
        if remaining <= 0:
            state["blocks"].append({"model": block.model, "status": "skipped_global_timeout"})
            json_write(state_path, state)
            continue
        available = memory_status()["MemAvailable"]
        if available < MIN_START_AVAILABLE_GIB:
            state["blocks"].append(
                {
                    "model": block.model,
                    "status": "skipped_low_ram",
                    "available_gib": available,
                }
            )
            json_write(state_path, state)
            emit(f"{block.model}: skipped; only {available:.2f} GiB available")
            continue
        timeout = min(block.timeout_minutes * 60.0, remaining)
        result = execute_python(
            [
                str(SCRIPT_PATH),
                "worker",
                block.model,
                "--threads",
                str(args.threads),
                "--budget-seconds",
                str(timeout),
            ],
            timeout_seconds=timeout,
            threads=args.threads,
        )
        valid = contract_state(block.model)[0] == "valid"
        status = "completed" if valid else ("timeout" if result["returncode"] == 124 else "failed")
        worker_status_path = RUN_ROOT / block.model / "status.json"
        if not valid and worker_status_path.exists():
            worker_status = json.loads(worker_status_path.read_text(encoding="utf-8"))
            if worker_status.get("status") == "running":
                worker_status["status"] = status
            worker_status["parent_returncode"] = result["returncode"]
            worker_status["updated_utc"] = utc_now()
            json_write(worker_status_path, worker_status)
        state["blocks"].append({"model": block.model, "status": status, **result})
        json_write(state_path, state)
        emit(f"between blocks RAM={memory_status()} old_hashes={verify_old_contracts()}")
    state["status"] = "evaluating"
    json_write(state_path, state)
    remaining = overall_deadline - time.time()
    evaluation_result = {"status": "skipped_global_timeout"}
    if remaining > 0:
        timeout = min(EVALUATION_TIMEOUT_MINUTES * 60.0, remaining)
        result = execute_python(
            [
                str(EVALUATION_SCRIPT),
                "--threads",
                str(args.threads),
                "--run-state",
                str(state_path),
            ],
            timeout_seconds=timeout,
            threads=args.threads,
            evaluation=True,
        )
        evaluation_result = {
            "status": "completed" if result["returncode"] == 0 else "failed",
            **result,
        }
    state["evaluation"] = evaluation_result
    state["old_contract_verification"] = verify_old_contracts()
    state["elapsed_seconds"] = time.perf_counter() - started
    state["wall_elapsed_seconds"] = time.time() - started_wall
    training_ok = all(
        row.get("status") in {"completed", "skipped_valid"} for row in state["blocks"]
    )
    state["status"] = (
        "completed"
        if training_ok
        and evaluation_result.get("status") == "completed"
        and state["old_contract_verification"].get("status") == "passed"
        else "completed_with_errors"
    )
    state["finished_utc"] = utc_now()
    json_write(state_path, state)
    emit(f"overnight run {state['status']}: {state_path}")
    return 0 if state["status"] == "completed" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--threads", type=int, default=THREADS)
    preflight.add_argument("--smoke-timeout", type=float, default=600.0)
    preflight.add_argument("--self-check-timeout", type=float, default=900.0)
    preflight.set_defaults(function=command_preflight)
    run = subparsers.add_parser("run")
    run.add_argument("--threads", type=int, default=THREADS)
    run.add_argument(
        "--deadline-utc",
        help="Absolute ISO deadline with timezone; the earlier of this and the 9 h cap wins",
    )
    run.set_defaults(function=command_run)
    worker = subparsers.add_parser("worker")
    worker.add_argument("model", choices=NEW_MODELS)
    worker.add_argument("--smoke", action="store_true")
    worker.add_argument("--threads", type=int, default=THREADS)
    worker.add_argument("--budget-seconds", type=float, default=3600.0)
    worker.set_defaults(
        function=lambda args: run_worker(
            args.model,
            smoke=args.smoke,
            budget_seconds=args.budget_seconds,
            threads=args.threads,
        )
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > THREADS:
        raise ValueError(f"threads must be between 1 and {THREADS}")
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
