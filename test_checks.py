"""Mandatory model testing - four checks (run: python -m pytest -q test_checks.py)
1. functional validity   2. inference performance   3. data quality / leakage   4. reproducibility
"""
import time

import numpy as np
import pandas as pd
import pytest

import adaptive_selection as A


@pytest.fixture(scope="module")
def setup():
    df, feats = A.load_jm1()
    splits = A.make_splits(df, feats, A.CONFIG["seed"])
    models = A.fit_models(splits, A.CONFIG["seed"])
    return df, feats, splits, models


# 1. functional validity ------------------------------------------------------
def test_new_model_outputs_valid(setup):
    _, _, splits, models = setup
    X, _ = splits["test"]
    p = models["MLP"].predict(X)
    proba = models["MLP"].predict_proba(X)
    assert p.shape == (len(X),)
    assert set(np.unique(p)) <= {0, 1}
    assert np.allclose(proba.sum(1), 1) and (proba >= 0).all()


def test_new_model_handles_missing_values(setup):
    _, _, splits, models = setup
    Xd = A.degrade(splits["test"][0], 0.2, seed=1)
    assert Xd.isna().any().any()
    assert len(models["MLP"].predict(Xd)) == len(Xd)


def test_controller_switches_on_band_change(setup):
    _, _, splits, models = setup
    X, _ = splits["test"]
    ctrl = A.AdaptiveController(models, {"clean": "MLP", "degraded": "SVM"}, tau=0.01)
    ctrl.predict_batch(X.iloc[:200], 0)
    ctrl.predict_batch(A.degrade(X.iloc[200:400], 0.10, seed=7), 1)
    ctrl.predict_batch(X.iloc[400:600], 2)
    assert [e["new_state"]["model"] for e in ctrl.log] == ["MLP", "SVM", "MLP"]
    assert ctrl.adaptation_count == 2
    ev = ctrl.log[1]
    for key in ("trigger_missing_rate", "previous_state", "action", "new_state"):
        assert key in ev


def test_controller_uses_no_labels():
    import inspect
    sig = inspect.signature(A.AdaptiveController.predict_batch)
    assert "y" not in sig.parameters  # only features reach the controller


def test_degradation_keeps_labels_and_rate(setup):
    _, _, splits, _ = setup
    X, y = splits["val_a"]
    y_before = y.copy()
    Xd = A.degrade(X, 0.10, seed=3)
    assert abs(A.missing_rate(Xd) - 0.10) < 0.01
    assert y.equals(y_before)


# 2. inference performance ----------------------------------------------------
def test_new_model_latency_budget(setup):
    _, _, splits, models = setup
    X, _ = splits["test"]
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        models["MLP"].predict(X.iloc[:260])
        ts.append((time.perf_counter() - t0) * 1000)
    p95 = np.percentile(ts, 95)
    assert p95 < 50, f"p95 {p95:.1f} ms per 260-row batch"


def test_monitor_overhead_small(setup):
    _, _, splits, _ = setup
    X = A.degrade(splits["test"][0].iloc[:260], 0.1, seed=1)
    t0 = time.perf_counter()
    for _ in range(100):
        A.missing_rate(X)
    assert (time.perf_counter() - t0) * 10 < 5  # < 5 ms per call


# 3. data quality / leakage ---------------------------------------------------
def test_no_cross_split_duplicates(setup):
    _, _, splits, _ = setup
    assert all(v == 0 for v in A.cross_split_duplicates(splits).values())


def test_no_target_features(setup):
    _, feats, _, _ = setup
    assert "label" not in feats
    assert not any(k in f.lower() for f in feats for k in ("bug", "defect"))


def test_scaler_fitted_on_train_only(setup):
    _, _, splits, models = setup
    X_tr, _ = splits["train"]
    prep = models["SVM"][:-1]
    Z = prep.transform(X_tr)
    assert np.allclose(Z.mean(0), 0, atol=1e-6)
    imp = models["SVM"].named_steps["impute"]
    assert np.allclose(imp.statistics_, np.median(np.log1p(X_tr.to_numpy()), axis=0))


# 4. reproducibility ----------------------------------------------------------
def test_reproducible_training_and_degradation(setup):
    _, _, splits, models = setup
    X, _ = splits["test"]
    again = A.fit_models(splits, A.CONFIG["seed"])
    for m in models:
        assert np.array_equal(models[m].predict(X), again[m].predict(X))
    a = A.degrade(X, 0.1, seed=5)
    b = A.degrade(X, 0.1, seed=5)
    pd.testing.assert_frame_equal(a, b)
