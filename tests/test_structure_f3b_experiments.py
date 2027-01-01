# -*- coding: utf-8 -*-
"""Fase 3B tests: Motore B experiments (split, LOEO, metrics, Doppler, checkpoints)."""
import json
from pathlib import Path

import numpy as np
import pytest

from engines.structure_ml import experiments as E
from engines.structure_ml import features as F

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Dataset split & independent events
# ---------------------------------------------------------------------------
def test_split_seed_and_real_never_mixed():
    sp = E.load_split(REPO)
    seed = sp["seed_rows"]
    real = sp["real_rows"]
    assert sp["other_rows"] == []
    assert len(seed) == 108
    assert sum(int(r["label"]) for r in seed) == 6
    assert len(set(r["event"] for r in seed)) == 6
    assert all(r["origin"] == "seed_pilot_dwd_48h_demo" for r in seed)
    assert len(real) >= 19
    assert all(r["origin"] == "recorded_dwd_event" for r in real)
    assert all(r["label_level"] == "L0" for r in real)
    assert all("label_semantics" in r for r in real)
    # proxy rule: at most 1 positive per recorded event (some events may have
    # no cell within 5 km after the revival accumulation), never mixed rows
    by_ev = {}
    for r in real:
        by_ev.setdefault(r["event"], []).append(int(r["label"]))
    assert all(sum(v) <= 1 for v in by_ev.values())
    assert sum(sum(v) for v in by_ev.values()) == sum(int(r["label"]) for r in real)
    assert not ({r["event"] for r in seed} & {r["event"] for r in real})


def test_seed_independent_events_merge_2_and_3():
    sp = E.load_split(REPO)
    mp, rep = E.seed_independent_event_map(REPO, sp["seed_rows"])
    assert len(rep["events"]) == 5
    e2 = "2_20261229T125500_ros"
    e3 = "3_20261229T130000_ros"
    assert mp[e2] == mp[e3]
    assert len(set(mp.values())) == 5
    # the chained observation links directly to the first one (no cluster merge needed)
    assert all(len(e["members"]) >= 1 for e in rep["events"])
    merged_members = [e for e in rep["events"] if len(e["members"]) == 2]
    assert len(merged_members) == 1
    assert {m["key"] for m in merged_members[0]["members"]} == {e2, e3}


def test_real_recording_legacy_two_observations_are_one_independent_event():
    # B2A historical check preserved after the revival recorder expands the
    # recorded dataset: the two original B2A events (isn 12:45 + eis 12:50)
    # must still resolve to the SAME independent event. Totals are no longer
    # frozen at 2/1 because new events are appended by the recorder.
    sp = E.load_split(REPO)
    mp, rep = E.real_independent_event_map(REPO, sp["real_rows"])
    legacy = [ev for ev in mp if ("20261231T124500Z" in ev or "20261231T125000Z" in ev)]
    assert len(legacy) == 2
    assert mp[legacy[0]] == mp[legacy[1]]
    assert rep["n_observations"] >= 2
    assert rep["n_independent_events"] >= 1


# ---------------------------------------------------------------------------
# LOEO correctness / no leakage / metrics / bootstrap
# ---------------------------------------------------------------------------
def test_loeo_has_no_test_label_leakage():
    rng = np.random.default_rng(3)
    groups = np.asarray(["e1"] * 12 + ["e2"] * 10 + ["e3"] * 9)
    X = rng.normal(size=(len(groups), 4))
    y = (rng.random(len(groups)) < 0.25).astype(int)
    y[0] = 1
    oof1, folds1 = E.loeo_oof(X, y, groups, epochs=5)
    y2 = y.copy()
    y2[groups == "e3"] = 1 - y2[groups == "e3"]
    oof2, _ = E.loeo_oof(X, y2, groups, epochs=5)
    # predictions on e3 were produced by a model trained without e3: unchanged
    assert np.allclose(oof1["logistic"][groups == "e3"], oof2["logistic"][groups == "e3"])
    assert np.allclose(oof1["mlp"][groups == "e3"], oof2["mlp"][groups == "e3"])
    # but predictions on e1 changed (model saw e3 labels in training)
    assert not np.allclose(oof1["logistic"][groups == "e1"], oof2["logistic"][groups == "e1"])
    assert len(folds1) == 3
    for m in ("logistic", "mlp"):
        assert np.all(np.isfinite(oof1[m]))
        assert np.all((oof1[m] >= 0) & (oof1[m] <= 1))
    with pytest.raises(ValueError):
        E.loeo_oof(X, y, np.asarray(["only"] * len(y)))


def test_loeo_perfect_signal_metrics_and_confusion():
    # feature 0 perfectly separates the positives of every event
    rows = []
    y = []
    groups = []
    for e in range(4):
        for j in range(10):
            lab = 1 if j == 0 else 0
            rows.append([10.0 if lab else 0.0, float(e), 0.1 * j])
            y.append(lab)
            groups.append("ev%d" % e)
    X = np.asarray(rows)
    groups = np.asarray(groups)
    oof, _ = E.loeo_oof(X, np.asarray(y), groups, epochs=30)
    for m in ("logistic", "mlp"):
        met = E.continuous_metrics(y, oof[m])
        assert met["roc_auc"] == 1.0
        assert met["pr_auc"] == 1.0
        cm = met["confusion_at_0.5"]
        assert cm["fp"] == 0 and cm["fn"] == 0
        assert cm["precision"] == 1.0 and cm["recall"] == 1.0 and cm["f1"] == 1.0


def test_confusion_and_baseline_metrics():
    y = [1, 1, 0, 0, 0, 0]
    p = [0.9, 0.2, 0.8, 0.1, 0.05, 0.02]
    cm = E.confusion_at(y, p, 0.5)
    assert (cm["tp"], cm["fp"], cm["fn"], cm["tn"]) == (1, 1, 1, 3)
    assert cm["precision"] == 0.5 and cm["recall"] == 0.5
    assert cm["f1"] == pytest.approx(0.5)
    met = E.continuous_metrics(y, p, with_probability_metrics=True)
    assert met["brier"] == pytest.approx(np.mean((np.asarray(p) - np.asarray(y)) ** 2), abs=1e-6)
    assert met["ece_5bin"] is not None
    base = E.continuous_metrics(y, [40.0, 50.0, 30.0, 20.0, 10.0, 5.0],
                                with_probability_metrics=False)
    assert base["roc_auc"] == 1.0 and base["brier"] is None and base["pr_auc"] == 1.0


def test_event_bootstrap_and_paired_delta_are_event_level_and_deterministic():
    y = np.asarray([1, 0, 0, 0, 1, 0, 0, 1, 0, 0])
    groups = np.asarray(["a"] * 4 + ["b"] * 3 + ["c"] * 3)
    s = np.asarray([0.9, 0.2, 0.1, 0.3, 0.8, 0.4, 0.3, 0.7, 0.3, 0.1])
    b = np.asarray([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    ci = E.bootstrap_event_ci(y, s, groups, n_boot=60, seed=7)
    assert ci["unit"] == "independent_event"
    assert ci["n_events"] == 3
    assert ci["roc_auc"]["n_valid_replicates"] == 60
    assert ci["roc_auc"]["ci_low"] <= ci["roc_auc"]["ci_high"]
    # only 2 events -> degenerate bootstrap (few distinct multisets)
    ci2 = E.bootstrap_event_ci(y[:7], s[:7], groups[:7], n_boot=60, seed=7)
    assert ci2["n_unique_event_multisets"] == 3
    assert "pochi" in ci2["note"]
    d1 = E.paired_bootstrap_delta(y, s, b, groups, metric="roc_auc", n_boot=60, seed=7)
    d2 = E.paired_bootstrap_delta(y, s, b, groups, metric="roc_auc", n_boot=60, seed=7)
    assert d1 == d2
    assert d1["mean_delta"] > 0 and d1["ci_low"] > 0


# ---------------------------------------------------------------------------
# Models on repo data: verdicts, never mixed, Doppler experiment, comparison
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def repo_run():
    return E.run_all(REPO, write=False, checkpoints=False, n_boot=30)


def test_repo_run_seed_and_real_verdicts_non_conclusive(repo_run):
    doc = repo_run
    assert doc["schema"] == E.SCHEMA
    assert doc["status"] == "EXPERIMENTAL" and doc["active"] is False
    sd = doc["datasets"]["seed"]
    assert sd["n_cells"] == 108 and sd["n_positives"] == 6
    assert sd["n_event_observations"] == 6 and sd["n_independent_events"] == 5
    assert sd["verdict"]["conclusive"] is False
    assert sd["verdict"]["verdict"] == E.VERDICT_INSUFFICIENT
    ev = sd["evaluation_primary_independent_events"]
    assert ev["n_groups"] == 5
    for m in ("logistic", "mlp"):
        assert ev["models"][m]["roc_auc"] is not None
        assert ev["models"][m]["pr_auc"] is not None
        assert ev["models"][m]["brier"] is not None
        assert ev["models"][m]["confusion_at_0.5"] is not None
        assert ev["models"][m]["bootstrap_event_ci"]["unit"] == "independent_event"
    assert "baseline_max_dbz" in ev["baselines"]
    assert ev["baselines"]["baseline_max_dbz"]["roc_auc"] is not None
    # legacy 6-event LOEO reproduces the pre-F3B legacy numbers on the seed
    leg = sd["evaluation_legacy_6event_non_independent"]
    assert leg["n_groups"] == 6
    assert abs(leg["models"]["logistic"]["roc_auc"] - 0.77451) < 1e-4
    rd = doc["datasets"]["real"]
    assert rd["n_cells"] >= 19 and rd["n_positives"] >= 2
    assert rd["n_event_observations"] >= 2 and rd["n_independent_events"] >= 1
    assert rd["verdict"]["conclusive"] is False
    assert rd["verdict"]["verdict"] == E.VERDICT_INSUFFICIENT
    # LOEO per independent event becomes evaluable once >=2 independent events
    # exist; with the historical 1 event it was not evaluable.
    assert rd["evaluation_independent_event_loeo"]["evaluable"] == (
        rd["n_independent_events"] >= 2)
    # 9 classes never populated, binary L0 only
    cc = doc["class_coverage"]
    assert cc["populated_classes"] == 0 and len(cc["classes"]) == 9
    assert cc["unpopulated_classes"] == 9
    assert "autosupervised" in doc and doc["autosupervised"]["status"].startswith("not_appropriate")


def test_repo_run_doppler_experiment_and_no_distillation(repo_run):
    dd = repo_run["doppler_experiment"]
    cache = REPO / "data" / "structure_ml" / "doppler_features_f3b.json"
    if not cache.exists():
        assert dd["status"] in ("not_executed", "not_available")
        assert dd["distillation_authorized"] is False
        return
    assert dd["status"] == "executed"
    # F3B cache aligns only its original 19 cells; newer recorded cells are
    # outside the F3B Doppler cache and never zero-filled inside it
    assert dd["n_rows_aligned"] == 19
    assert dd["n_rows_complete_case"] == 19
    assert dd["n_rows_excluded_missing_doppler"] == 0
    assert repo_run["datasets"]["real"]["n_cells"] >= 19
    ev = dd["evaluation"]
    for m in ("logistic_dbzh_only", "mlp_dbzh_only",
              "logistic_dbzh_doppler", "mlp_dbzh_doppler"):
        assert m in ev["models"]
    assert "delta_doppler_vs_without" in dd
    assert dd["distillation_authorized"] is False
    tc = dd["teacher_student_comparison"]
    assert tc["training_performed"] is False
    assert tc["teacher_advantage"]["distillation_authorized"] is False
    assert "insufficient_independent_events_or_positives" in tc["teacher_advantage"]["reasons"]
    assert tc["student"]["requires_doppler"] is False
    assert dd["verdict"]["verdict"] == E.VERDICT_INSUFFICIENT


def test_missing_doppler_cache_is_declared_not_invented(tmp_path):
    sp = E.load_split(REPO)
    doc, pack = E.run_doppler_experiment(
        sp["real_rows"], np.asarray([r["event"] for r in sp["real_rows"]]),
        np.asarray([r["event"] for r in sp["real_rows"]]),
        tmp_path / "nope.json", n_boot=10)
    assert doc["status"] == "not_executed"
    assert doc["reason"] == "doppler_feature_cache_missing"
    assert pack is None
    tc = E.build_doppler_teacher_comparison(pack)
    assert tc["distillation_authorized"] is False


# ---------------------------------------------------------------------------
# Checkpoints (experimental, reloadable, legacy untouched)
# ---------------------------------------------------------------------------
def test_checkpoint_save_reload_roundtrip_and_legacy_untouched(tmp_path):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(30, 5))
    y = (X[:, 0] > 0.3).astype(int)
    groups = np.asarray(["g1"] * 15 + ["g2"] * 15)
    ck = E.fit_final(X, y)
    p_log, p_mlp = E.predict_with_checkpoint(ck, X)
    assert p_log.shape == p_mlp.shape == (30,)
    assert np.all((p_log >= 0) & (p_log <= 1))
    info = E.save_checkpoint(
        tmp_path / "exp.json", version="structure_ml_exp_f3b_test",
        created_at="2026-12-31T00:00:00Z", dataset_name="toy", origin="toy",
        rows=[], X=X, y=y, groups=groups, feature_names=["f%d" % i for i in range(5)],
        ckpt=ck)
    doc = json.loads((tmp_path / "exp.json").read_text(encoding="utf-8"))
    assert doc["schema"] == E.SCHEMA_CHECKPOINT
    assert doc["state"] == "EXPERIMENTAL" and doc["active"] is False
    assert doc["model_version"] == "structure_ml_exp_f3b_test"
    assert doc["features"] == ["f%d" % i for i in range(5)]
    p_log2, p_mlp2 = E.predict_with_checkpoint(doc["checkpoint"], X)
    assert np.allclose(p_log, p_log2) and np.allclose(p_mlp, p_mlp2)
    assert info["sha256"] == E.sha256_file(tmp_path / "exp.json")
    # legacy engine checkpoints/artifacts are not touched by this module
    for legacy in ("models/structure_ml/student_latest.json",
                   "models/structure_ml/teacher_latest.json",
                   "metrics/structure_ml/latest.json"):
        assert (REPO / legacy).exists()


def test_verdict_block_thresholds():
    v = E.verdict_block(100, 10, 6, 5)
    assert v["conclusive"] is True and v["verdict"] is None
    v2 = E.verdict_block(19, 2, 2, 1)
    assert v2["conclusive"] is False
    assert v2["verdict"] == E.VERDICT_INSUFFICIENT
    assert "independent_events_1_lt_5" in v2["reasons"]
    assert "positives_2_lt_10" in v2["reasons"]
