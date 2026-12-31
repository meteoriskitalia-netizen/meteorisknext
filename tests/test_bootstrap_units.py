# -*- coding: utf-8 -*-
"""Phase 1 correction 1: multi-lead bootstrap delta/CI must be in q^2 (no x255^2 double scaling)."""
import numpy as np

from engines.nowcast_ml import multilead as ML


def test_bootstrap_delta_by_day_synthetic_units_q2():
    # per-sample errors already in q^2: model MSE 1, persistence MSE 4 -> delta = 3 q^2
    m = np.array([1.0, 1.0, 1.0, 1.0])
    p = np.array([4.0, 4.0, 4.0, 4.0])
    days = np.array(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"])
    res = ML.bootstrap_delta_by_day(m, p, days, n_boot=200)
    assert res["delta_mse_q"] == 3.0
    assert res["ci90"] == [3.0, 3.0]
    assert res["ci95"] == [3.0, 3.0]
    assert res["unit"] == "q^2"
    # the historical bug multiplied by 255^2 = 65025
    assert abs(res["delta_mse_q"] / (4.0 - 1.0) - 1.0) < 1e-9


def test_bootstrap_delta_by_day_weighted_days():
    # day A delta 2 (m=1,p=3), day B delta 2 (m=2,p=4), day C delta 0 (m=0,p=0)
    m = np.array([1.0, 2.0, 0.0])
    p = np.array([3.0, 4.0, 0.0])
    days = np.array(["a", "b", "c"])
    res = ML.bootstrap_delta_by_day(m, p, days, n_boot=500)
    assert abs(res["delta_mse_q"] - (2.0 + 2.0 + 0.0) / 3.0) < 1e-4
    assert res["n_days"] == 3


def test_evaluate_patches_bootstrap_matches_mse_difference():
    rng = np.random.default_rng(7)
    n = 24
    X = rng.integers(0, 40, (n, 3, 16, 16)).astype(np.uint8)
    Y = rng.integers(0, 40, (n, 12, 16, 16)).astype(np.uint8)
    C = rng.normal(size=(n, 69)).astype(np.float32)
    days = np.array(["2026-12-01"] * 8 + ["2026-12-02"] * 8 + ["2026-12-03"] * 8)
    model = ML.MultiLeadMLP()
    for k in model.weights:
        model.weights[k] = np.zeros_like(model.weights[k])
    model.weights["b3"][:] = 0.05  # non-zero residual shift
    ev = ML.evaluate_patches(model, X, Y, C, days)
    assert ev["n"] == n and ev["n_days"] == 3
    for lead in ev["leads"]:
        diff = lead["mse_persistence_q"] - lead["mse_model_q"]
        reported = lead["delta_mse_q_bootstrap"]["delta_mse_q"]
        assert abs(reported - diff) <= 0.01, (reported, diff)
        ratio = reported / diff if abs(diff) > 1e-9 else 1.0
        assert abs(ratio - 1.0) < 0.02, ratio
        assert abs(ratio - 65025.0) > 1.0
        assert lead["delta_mse_q_bootstrap"]["unit"] == "q^2"
        # event bootstrap is reported too, with the same q^2 point delta
        evb = lead["delta_mse_q_bootstrap_event"]
        assert evb["unit"] == "q^2"
        assert abs(evb["delta_mse_q"] - diff) <= 0.01
        assert evb["n_events"] >= 1
