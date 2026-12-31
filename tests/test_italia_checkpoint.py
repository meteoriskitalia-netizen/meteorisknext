# -*- coding: utf-8 -*-
"""Phase 1 correction 8: eval_italia declares checkpoint version, flags stale state, recomputes on request."""
import json
from pathlib import Path

import numpy as np

from engines.nowcast_ml import eval_italia as E, multilead as ML, nwp


def test_resolve_checkpoint_current_version_matches_declaration():
    root = Path(__file__).resolve().parents[1]
    ck = E.resolve_checkpoint(root)
    declared = json.loads((root / "models" / "nowcast_ml" / "multilead.json").read_text(encoding="utf-8"))["model_version"]
    assert ck["model_version"] == declared
    assert ck["version_matches_declared"] is True
    assert ck["sha_matches_declared"] is True
    assert ck["checkpoint_sha256"] == ck["declared_checkpoint_sha256"]
    assert ck["model"].weights["W1"].shape[0] == 843


def test_resolve_checkpoint_flags_undeclared_or_mismatched(tmp_path):
    model = ML.MultiLeadMLP()
    for k in model.weights:
        model.weights[k] = np.zeros_like(model.weights[k])
    p = tmp_path / "models" / "nowcast_ml" / "multilead.npz"
    ML.save_weights(p, model, metadata={"model_version": "v_ckpt", "created_at": "2026-01-01T00:00:00Z"})
    (p.parent / "multilead.json").write_text(json.dumps({"model_version": "v_other",
                                                          "checkpoint_sha256": "deadbeef"}), encoding="utf-8")
    ck = E.resolve_checkpoint(tmp_path)
    assert ck["model_version"] == "v_ckpt"
    assert ck["declared_version"] == "v_other"
    assert ck["version_matches_declared"] is False
    assert ck["sha_matches_declared"] is False


def _fake_state(versions=("old_v", "old_v")):
    days = {}
    for i, ver in enumerate(versions):
        days["2026-12-0%d" % (i + 1)] = {
            "date": "2026-12-0%d" % (i + 1), "period": "val", "n_issues": 1,
            "n_pixels": 100, "nwp_mask_mean": 1.0 if i == 0 else 0.0,
            "model_version": ver,
            "leads": [{"lead_min": lead, "n_pixels_valid": 50 * (i + 1) if i == 0 else 100,
                       "mse_model_q": 10.0 + i, "mse_persistence_q": 20.0 + i,
                       "skill_vs_persistence": 0.5} for lead in ML.LEADS],
            "thresholds": {"5|0.5": [1, 0, 0, 1, 0, 0]},
        }
    return {"days": days, "periods": {}}


def test_stale_days_and_apply_stale_policy():
    st = _fake_state(("old_v", "new_v"))
    assert E.stale_days(st, "new_v") == ["2026-12-01"]
    st2, info = E.apply_stale_policy(st, "new_v", n_tiles=2, n_leads=12, recompute_stale=False)
    assert st2 is st
    assert info["stale"] is True and info["stale_days"] == ["2026-12-01"]
    assert info["recomputed_from_scratch"] is False
    st3, info3 = E.apply_stale_policy(st, "new_v", n_tiles=2, n_leads=12, recompute_stale=True)
    assert st3["days"] == {}
    assert info3["recomputed_from_scratch"] is True
    assert info3["stale_days_dropped"] == ["2026-12-01"]
    # already current: nothing stale, recompute flag has no effect
    st4, info4 = E.apply_stale_policy(st, "old_v", n_tiles=2, n_leads=12, recompute_stale=False)
    assert info4["stale"] is True and info4["stale_days"] == ["2026-12-02"]


def test_period_aggregate_weights_by_valid_pixels_and_declares_stale():
    st = _fake_state(("old_v", "new_v"))
    agg = E.period_aggregate(st, "val", current_model_version="new_v")
    assert agg["n_days"] == 2
    assert agg["stale"] is True
    assert agg["model_versions"] == ["new_v", "old_v"]
    assert agg["current_model_version"] == "new_v"
    l0 = agg["leads"][0]
    # weights: day1 n_pixels_valid=50, day2=100 -> (10*50 + 11*100)/150 = 10.6667
    assert l0["n_pixels_valid"] == 150
    assert abs(l0["mse_model_q"] - (10.0 * 50 + 11.0 * 100) / 150.0) < 1e-3
    assert abs(l0["mse_persistence_q"] - (20.0 * 50 + 21.0 * 100) / 150.0) < 1e-3
    # current model only -> stale False
    st_cur = _fake_state(("new_v", "new_v"))
    agg2 = E.period_aggregate(st_cur, "val", current_model_version="new_v")
    assert agg2["stale"] is False and agg2["model_versions"] == ["new_v"]


def test_nwp_coverage_uses_actual_mask():
    arch = nwp.empty_archive()
    days = [
        {"date": "2026-12-01", "period": "val", "nwp_mask_mean": 0.0},
        {"date": "2026-12-02", "period": "val", "nwp_mask_mean": 0.8},
        {"date": "2026-12-03", "period": "val", "issue_times_utc": ["11:00"]},
    ]
    cov = E.compute_nwp_coverage(arch, days)
    # 2 days with explicit mask: only 1 has NWP; legacy day without key falls back (no hour in empty archive -> 0)
    assert cov["by_period"]["val"]["days"] == 3
    assert cov["by_period"]["val"]["days_with_nwp"] == 1
    assert cov["mask_based"] is True


def test_existing_italia_metrics_declare_their_model_version():
    root = Path(__file__).resolve().parents[1]
    import json as _json
    doc = _json.loads((root / "metrics" / "nowcast_ml_italia.json").read_text(encoding="utf-8"))
    # the historical evaluation declares the model version it was computed with
    assert doc["model"]["model_version"]
    for per in ("val", "all81", "prod", "live"):
        if per in doc["periods"]:
            assert isinstance(doc["periods"][per]["model_versions"], list)
            assert doc["periods"][per]["model_versions"]
