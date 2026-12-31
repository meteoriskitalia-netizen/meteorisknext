# -*- coding: utf-8 -*-
"""B2A tests: Teacher/Student comparison infrastructure (no training)."""
import json

import numpy as np
import pytest

from engines.structure_ml import comparison


def _dataset(seed=7, n_events=12, per_event=6):
    rng = np.random.default_rng(seed)
    samples = []
    y = []
    for e in range(n_events):
        for j in range(per_event):
            pos = 1 if j == 0 else 0
            samples.append({"sample_id": "e%02d_s%d" % (e, j),
                            "event_id": "indep-%02d" % e, "label": pos})
            y.append(pos)
    y = np.asarray(y, dtype=float)
    n = len(y)
    scores = {
        "doppler_baseline": np.clip(0.25 + 0.45 * y + rng.normal(0, 0.30, n), 0, 1),
        "logistic_regression": np.clip(0.20 + 0.40 * y + rng.normal(0, 0.30, n), 0, 1),
        "mlp": np.clip(0.25 + 0.35 * y + rng.normal(0, 0.32, n), 0, 1),
        "teacher": np.clip(0.05 + 0.90 * y + rng.normal(0, 0.06, n), 0, 1),
        "student": np.clip(0.30 + 0.40 * y + rng.normal(0, 0.25, n), 0, 1),
    }
    return samples, {k: v.tolist() for k, v in scores.items()}


GOOD_INPUTS = {"required": ["dbzh", "temporal"], "optional": ["doppler"]}


def test_teacher_with_clear_advantage_authorizes_distillation():
    samples, scores = _dataset()
    rep = comparison.compare_models(samples, scores, student_inputs=GOOD_INPUTS,
                                    n_bootstrap=300, seed=20261231)
    assert rep["schema"] == comparison.SCHEMA
    assert rep["training_performed"] is False
    assert rep["protocol"]["bootstrap_unit"].startswith("independent_event_id")
    assert set(rep["models"].keys()) >= set(comparison.MODELS)
    for m in comparison.MODELS:
        assert rep["models"][m]["evaluated"] is True
        assert rep["models"][m]["roc_auc"] is not None
        assert rep["models"][m]["pr_auc"] is not None
        assert rep["models"][m]["brier"] is not None
    ta = rep["teacher_advantage"]
    assert ta["demonstrated"] is True
    assert ta["distillation_authorized"] is True
    assert ta["reasons"] == []
    vs = ta["vs_best_baseline"]
    assert vs["teacher_metric"] > vs["baseline_metric"]
    assert vs["ci_low"] is not None and vs["ci_low"] > 0.0
    assert vs["n_valid_replicates"] > 0
    st = rep["student"]
    assert st["works_with_dbzh_and_time_without_doppler"] is True
    assert st["requires_doppler"] is False
    assert st["evaluated"] is True
    # comparisons vs baselines exist with paired bootstrap fields
    for b in comparison.DEFAULT_BASELINES:
        row = rep["comparisons_vs_baselines"]["teacher"][b]
        assert row["metric"] == "pr_auc"
        assert "delta" in row and "ci_low" in row and "ci_high" in row
    assert json.dumps(rep)  # JSON serializable


def test_teacher_without_advantage_does_not_authorize_distillation():
    samples, scores = _dataset()
    scores["teacher"] = list(scores["doppler_baseline"])  # same as a baseline
    rep = comparison.compare_models(samples, scores, student_inputs=GOOD_INPUTS,
                                    n_bootstrap=200)
    ta = rep["teacher_advantage"]
    assert ta["demonstrated"] is False
    assert ta["distillation_authorized"] is False
    assert "teacher_not_above_best_baseline" in ta["reasons"]
    rep2 = comparison.compare_models(samples, scores, student_inputs=GOOD_INPUTS,
                                     n_bootstrap=200)
    assert rep2["teacher_advantage"]["demonstrated"] is False


def test_minimum_events_and_positives_enforced():
    samples, scores = _dataset()
    rep = comparison.compare_models(samples, scores, student_inputs=GOOD_INPUTS,
                                    n_bootstrap=100, min_independent_events=999)
    ta = rep["teacher_advantage"]
    assert ta["demonstrated"] is False and ta["distillation_authorized"] is False
    assert "insufficient_independent_events_or_positives" in ta["reasons"]
    rep2 = comparison.compare_models(samples, scores, student_inputs=GOOD_INPUTS,
                                     n_bootstrap=100, min_positives=999)
    assert rep2["teacher_advantage"]["demonstrated"] is False


def test_missing_teacher_is_not_authorized():
    samples, scores = _dataset()
    scores.pop("teacher")
    rep = comparison.compare_models(samples, scores, student_inputs=GOOD_INPUTS,
                                    n_bootstrap=50)
    ta = rep["teacher_advantage"]
    assert rep["models"]["teacher"]["evaluated"] is False
    assert ta["demonstrated"] is False and ta["distillation_authorized"] is False
    assert "teacher_missing" in ta["reasons"]


def test_student_must_not_require_doppler():
    samples, scores = _dataset()
    bad = {"required": ["dbzh", "temporal", "doppler"], "optional": []}
    rep = comparison.compare_models(samples, scores, student_inputs=bad,
                                    n_bootstrap=50)
    st = rep["student"]
    assert st["works_with_dbzh_and_time_without_doppler"] is False
    assert st["requires_doppler"] is True
    assert "student_must_not_require_doppler" in st["reasons"]
    bad2 = {"required": ["dbzh"], "optional": ["doppler"]}
    rep2 = comparison.compare_models(samples, scores, student_inputs=bad2,
                                     n_bootstrap=50)
    assert rep2["student"]["works_with_dbzh_and_time_without_doppler"] is False
    assert "student_must_require_temporal_information" in rep2["student"]["reasons"]


def test_comparison_is_deterministic_and_validates_inputs(tmp_path):
    samples, scores = _dataset()
    r1 = comparison.compare_models(samples, scores, student_inputs=GOOD_INPUTS,
                                   n_bootstrap=100, seed=42)
    r2 = comparison.compare_models(samples, scores, student_inputs=GOOD_INPUTS,
                                   n_bootstrap=100, seed=42)
    assert r1["comparisons_vs_baselines"] == r2["comparisons_vs_baselines"]
    out = tmp_path / "comparison.json"
    comparison.write_comparison(out, r1)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["schema"] == comparison.SCHEMA

    with pytest.raises(ValueError):
        comparison.compare_models([], scores)
    with pytest.raises(ValueError):
        bad = dict(scores)
        bad["teacher"] = [0.5] * 3
        comparison.compare_models(samples, bad)
    with pytest.raises(ValueError):
        bad = dict(scores)
        bad["teacher"] = list(scores["teacher"])
        bad["teacher"][0] = float("nan")
        comparison.compare_models(samples, bad)
    with pytest.raises(ValueError):
        bad_samples = [dict(s) for s in samples]
        bad_samples[0]["label"] = 2
        comparison.compare_models(bad_samples, scores)
    with pytest.raises(ValueError):
        bad_samples = [dict(s) for s in samples]
        bad_samples[0]["event_id"] = ""
        comparison.compare_models(bad_samples, scores)
    with pytest.raises(ValueError):
        comparison.compare_models(samples, scores, primary_metric="brier")
