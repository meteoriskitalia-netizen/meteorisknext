# -*- coding: utf-8 -*-
"""Phase 1 correction 7: verify_gate keeps existing thresholds and reports multi-lead + MAE/CSI/FSS diagnostics."""
import json

import numpy as np

from src import verify_gate as VG


def _legacy_metrics(n=288, skill=0.148, ci90=(3.2, 95.8), **extra):
    v = {
        "n": n, "n_days": 16,
        "mse_model_q": 247.5, "mse_persistence_q": 290.5,
        "mae_model_q": 8.607, "mae_persistence_q": 8.215,
        "skill_vs_persistence": skill,
        "delta_mse_q_bootstrap": {"ci90": list(ci90)},
    }
    v.update(extra)
    return {"validation": v, "model_version": "m1"}


def test_legacy_gate_thresholds_unchanged():
    g = VG.evaluate_nowcast_gate(_legacy_metrics())
    assert g["passed"] is True
    assert g["checks"] == {"n_val_ge_100": True, "skill_ge_0": True,
                           "relative_skill_ge_2pct": True, "delta_ci90_low_gt_0": True}
    # n < 100 fails
    assert VG.evaluate_nowcast_gate(_legacy_metrics(n=99))["passed"] is False
    # skill < 2% fails even if positive
    g2 = VG.evaluate_nowcast_gate(_legacy_metrics(skill=0.019))
    assert g2["passed"] is False and "relative_skill_ge_2pct" in g2["reasons"]
    # non-positive skill fails
    assert VG.evaluate_nowcast_gate(_legacy_metrics(skill=0.0))["passed"] is False
    # CI90 lower <= 0 fails; exactly > 0 passes (same strict > threshold as before)
    g3 = VG.evaluate_nowcast_gate(_legacy_metrics(ci90=(0.0, 50.0)))
    assert g3["passed"] is False and "delta_ci90_low_gt_0" in g3["reasons"]
    assert VG.evaluate_nowcast_gate(_legacy_metrics(ci90=(0.001, 50.0)))["passed"] is True
    # no samples -> not_evaluable (same as before)
    g4 = VG.evaluate_nowcast_gate({"validation": {}})
    assert g4["passed"] is False and g4["status"] == "not_evaluable"


def test_legacy_gate_diagnostics_mae_do_not_change_pass():
    # MAE worse than persistence: reported as diagnostic, gate result unchanged
    g = VG.evaluate_nowcast_gate(_legacy_metrics())
    d = g["diagnostics"]
    assert d["mae_model_q"] == 8.607 and d["mae_persistence_q"] == 8.215
    assert d["mae_skill_vs_persistence"] < 0
    assert d["csi"] is None and d["fss"] is None  # absent -> n.d. (None), never 0
    assert g["passed"] is True
    # with thresholds/fss present, diagnostics exposes them
    thr = {"0.5": {"model": {"csi": 0.8, "pod": 0.9, "far": 0.1},
                   "persistence": {"csi": 0.81, "pod": 0.9, "far": 0.1}}}
    fss = {"0.5": {"1": {"model": 0.7, "persistence": 0.71}}}
    g2 = VG.evaluate_nowcast_gate(_legacy_metrics(thresholds=thr, fss=fss))
    assert g2["diagnostics"]["csi"]["0.5"]["model"]["csi"] == 0.8
    assert g2["diagnostics"]["fss"]["0.5"]["1"]["model"] == 0.7
    assert g2["passed"] is True


def _multilead_metrics():
    leads = []
    for i, lead in enumerate((5, 10, 60)):
        leads.append({
            "lead_min": lead, "n": 480, "n_days": 16,
            "mse_model_q": 100.0 + i, "mse_persistence_q": 95.0 + i,
            "skill_vs_persistence": round(1 - (100.0 + i) / (95.0 + i), 6),
            "mae_model_q": 9.0, "mae_persistence_q": 8.5, "mae_skill_vs_persistence": -0.05,
            "bias_model_q": 0.5, "n_pixels_valid": 1000,
            "thresholds": {"0.5": {"model": {"csi": 0.7, "pod": 0.8, "far": 0.1},
                                   "persistence": {"csi": 0.72, "pod": 0.82, "far": 0.1}}},
            "fss": {"0.5": {"1": {"model": 0.6, "persistence": 0.62}}},
            "delta_mse_q_bootstrap": {"ci90": [-5.0, 1.0]},
            "delta_mse_q_bootstrap_event": {"ci90": [-6.0, 2.0], "n_events": 3},
        })
    return {"model_version": "ml_v2", "validation_seed_heldout": {"n": 480, "n_days": 16, "leads": leads, "aggregate": None}}


def test_multilead_diagnostic_never_sets_gate_passed():
    g = VG.evaluate_nowcast_multilead_diagnostic(_multilead_metrics(), current_model_version="ml_v2")
    assert g["gate_evaluated"] is False and g["diagnostic_only"] is True
    assert g["passed"] is None and g["status"] == "diagnostic_only"
    assert g["stale_vs_current_model"] is False
    assert g["aggregate"]["n_leads"] == 3
    assert g["aggregate"]["leads_with_positive_skill"] == 0
    assert g["leads"][0]["mae_model_q"] == 9.0
    assert g["leads"][0]["fss"]["0.5"]["1"]["model"] == 0.6
    assert g["diagnostics"] == {"mae_available": True, "csi_available": True, "fss_available": True}
    # stale model flagged when current differs
    g2 = VG.evaluate_nowcast_multilead_diagnostic(_multilead_metrics(), current_model_version="ml_v3")
    assert g2["stale_vs_current_model"] is True
    # missing metrics -> n.d., no crash
    g3 = VG.evaluate_nowcast_multilead_diagnostic({}, current_model_version="ml_v3")
    assert g3["passed"] is None and g3["aggregate"] is None and g3["leads"] == []
    assert g3["reasons"] == ["no_multilead_metrics"]


def test_verify_gate_main_writes_gate_with_multilead(tmp_path):
    (tmp_path / "metrics" / "nowcast_ml").mkdir(parents=True)
    (tmp_path / "metrics" / "nowcast_ml" / "latest.json").write_text(json.dumps(_legacy_metrics()), encoding="utf-8")
    (tmp_path / "metrics" / "nowcast_ml_multilead").mkdir(parents=True)
    (tmp_path / "metrics" / "nowcast_ml_multilead" / "latest.json").write_text(json.dumps(_multilead_metrics()), encoding="utf-8")
    (tmp_path / "models" / "nowcast_ml").mkdir(parents=True)
    (tmp_path / "models" / "nowcast_ml" / "multilead.json").write_text(json.dumps({"model_version": "ml_v2"}), encoding="utf-8")
    rc = VG.main(["--root", str(tmp_path), "--out", str(tmp_path / "metrics" / "gate.json")])
    assert rc == 0
    doc = json.loads((tmp_path / "metrics" / "gate.json").read_text(encoding="utf-8"))
    assert doc["nowcast_ml"]["passed"] is True
    assert "nowcast_ml_multilead" in doc
    assert doc["nowcast_ml_multilead"]["gate_evaluated"] is False
    assert doc["nowcast_ml_multilead"]["passed"] is None
    assert doc["nowcast_ml_multilead"]["model_version"] == "ml_v2"
    assert doc["structure_ml"]["status"] == "not_evaluable"
    assert doc["activated"] is False
    assert doc["any_gate_passed"] is True
    # empty root: no crash, no gate passed, multilead n.d.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert VG.main(["--root", str(empty)]) == 0
    d2 = json.loads((empty / "metrics" / "gate.json").read_text(encoding="utf-8"))
    assert d2["nowcast_ml"]["status"] == "not_evaluable"
    assert d2["nowcast_ml_multilead"]["reasons"] == ["no_multilead_metrics"]
    assert d2["any_gate_passed"] is False
    # no NaN literals in the JSON document
    text = (empty / "metrics" / "gate.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
