"""Tests for the ensembling package: contract, voting, stacking, ordinal, evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from daa.evaluation.metrics import macro_f1
from daa.ensemble import (
    N_CLASSES,
    StackingMetaModel,
    aggregate_oof_probs,
    apply_ordinal,
    average_test_probs,
    expected_value,
    fit_ordinal,
    honest_row_cv,
    load_contract,
    predict_with_thresholds,
    save_contract,
    soft_voting,
    tune_thresholds,
    tune_voting_weights,
)


def _probs(rng, n, sharp=False):
    raw = rng.normal(size=(n, N_CLASSES))
    if sharp:
        raw *= 4.0
    e = np.exp(raw - raw.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_contract_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr("daa.ensemble.contract.OUTPUTS_DIR", tmp_path)
    rng = np.random.default_rng(0)
    oof, test = _probs(rng, 50), _probs(rng, 20)
    save_contract("toy", oof, test, n_train=50, n_test=20, meta={"tag": "x"})
    loaded_oof, loaded_test, meta = load_contract("toy")
    assert np.allclose(loaded_oof, oof)
    assert np.allclose(loaded_test, test)
    assert meta["tag"] == "x" and meta["n_train"] == 50


def test_contract_rejects_bad_matrices(tmp_path, monkeypatch):
    monkeypatch.setattr("daa.ensemble.contract.OUTPUTS_DIR", tmp_path)
    rng = np.random.default_rng(0)
    bad = _probs(rng, 10)
    bad[0] = 0.0  # row no longer sums to 1
    with pytest.raises(ValueError, match="sum to 1"):
        save_contract("toy", bad, _probs(rng, 5), n_train=10, n_test=5)
    with pytest.raises(ValueError, match="shape"):
        save_contract("toy", np.zeros((10, 5)), _probs(rng, 5), n_train=10, n_test=5)


def test_aggregate_oof_probs_averages_repeats_in_row_order():
    rng = np.random.default_rng(1)
    n = 30
    entries = []
    for repeat in range(3):
        idx = rng.permutation(n)
        entries.append((repeat, idx, _probs(rng, n)))
    sums = np.zeros((n, N_CLASSES))
    for _r, idx, p in entries:
        sums[idx] += p
    assert np.allclose(aggregate_oof_probs(n, entries, n_repeats=3), sums / 3.0)
    with pytest.raises(ValueError, match="exactly 3 times"):
        aggregate_oof_probs(n, entries[:1], n_repeats=3)


def test_average_test_probs():
    rng = np.random.default_rng(2)
    mats = [_probs(rng, 12) for _ in range(4)]
    got = average_test_probs(mats)
    assert got.shape == (12, N_CLASSES)
    assert np.allclose(got, np.mean(mats, axis=0))


def test_soft_voting_validates_weights():
    rng = np.random.default_rng(3)
    a, b = _probs(rng, 10), _probs(rng, 10)
    with pytest.raises(ValueError, match="sum to 1"):
        soft_voting([a, b], [0.5, 0.6])
    with pytest.raises(ValueError, match="non-negative"):
        soft_voting([a, b], [1.5, -0.5])
    assert np.allclose(soft_voting([a, b], [0.25, 0.75]), 0.25 * a + 0.75 * b)


def test_tune_voting_weights_prefers_the_better_model():
    rng = np.random.default_rng(4)
    n = 400
    y = rng.integers(0, N_CLASSES, size=n)
    good = np.full((n, N_CLASSES), 0.4 / (N_CLASSES - 1))
    good[np.arange(n), y] = 0.6  # correct alone, but not dominant when blended
    noise = _probs(rng, n, sharp=True)  # confident but wrong
    initial = macro_f1(y, soft_voting([noise, good], [0.5, 0.5]).argmax(axis=1))
    weights = tune_voting_weights([noise, good], y, passes=2, grid_size=11)
    tuned = macro_f1(y, soft_voting([noise, good], weights).argmax(axis=1))
    assert weights.sum() == pytest.approx(1.0)
    assert tuned >= initial  # coordinate ascent never makes things worse
    assert weights[1] > weights[0]  # the good model gets the larger weight


def test_stacking_meta_model_shapes():
    rng = np.random.default_rng(5)
    n = 300
    y = rng.integers(0, N_CLASSES, size=n)
    probs = [_probs(rng, n), _probs(rng, n)]
    meta = StackingMetaModel(["a", "b"], max_iter=200).fit(probs, y)
    out = meta.predict_proba(probs)
    assert out.shape == (n, N_CLASSES)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)


def test_ordinal_expected_value_and_midpoint_rounding():
    probs = np.zeros((3, N_CLASSES))
    probs[0, 0] = 1.0
    probs[1, 7] = 1.0
    probs[2, 15] = 1.0
    assert np.allclose(expected_value(probs), [0.0, 7.0, 15.0])
    midpoints = np.arange(1, N_CLASSES) - 0.5
    scores = np.array([0.4, 0.6, 2.5, 14.7])
    assert (predict_with_thresholds(scores, midpoints) == np.clip(np.rint(scores), 0, 15)).all()


def test_tune_thresholds_returns_ordered_cuts():
    rng = np.random.default_rng(6)
    n = 500
    y = rng.integers(0, N_CLASSES, size=n)
    cuts = tune_thresholds(expected_value(_probs(rng, n, sharp=True)), y, passes=1, grid_size=5)
    assert len(cuts) == N_CLASSES - 1
    assert (np.diff(cuts) > 0).all()


def test_fit_and_apply_ordinal_round_trip():
    rng = np.random.default_rng(8)
    n = 300
    y = rng.integers(0, N_CLASSES, size=n)
    probs = _probs(rng, n, sharp=True)
    cuts = fit_ordinal(probs, y, passes=1, grid_size=5)
    pred = apply_ordinal(probs, cuts)
    assert pred.shape == (n,)
    assert set(np.unique(pred)).issubset(set(range(N_CLASSES)))


def test_honest_row_cv_table_configs():
    rng = np.random.default_rng(7)
    n = 240
    y = rng.integers(0, N_CLASSES, size=n)
    model_probs = {"a": _probs(rng, n, sharp=True), "b": _probs(rng, n)}
    table, raw = honest_row_cv(
        model_probs,
        y,
        n_splits=2,
        threshold_passes=1,
        threshold_grid=3,
        weight_passes=1,
        weight_grid=3,
    )
    assert set(table["config"]) == {
        "a (argmax)",
        "a +ordinal",
        "b (argmax)",
        "b +ordinal",
        "soft_voting (argmax)",
        "soft_voting +ordinal",
        "stacking (argmax)",
        "stacking +ordinal",
    }
    assert table["mean"].between(0, 1).all()
    assert len(raw) == 8 * 2  # 8 configurations x 2 row folds
