# -*- coding: utf-8 -*-
"""Test Fase 3C — ciclo di apprendimento continuo (Motore A e Motore B).

Coprono: configurazione a 6 attivita' con frequenze non hard-coded; due-check e
guardia di frequenza; QC che blocca il training; dataset recente (target
mancanti mai zero); replay storico di interi giorni dal solo TRAIN; checkpoint
immutabile versionato; decisione diagnostica con margine + CI bootstrap e
nessuna promozione automatica; test indipendente non usato per la decisione;
rollback con verifica sha256; drift; shadow read-only; cleanup che preserva
checkpoint e dataset congelati; Motore B senza nuovi dati = skip e con nuovi
dati = esperimento NON CONCLUSIVO senza mixing col seed.
"""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import continuous_cycle as CC  # noqa: E402


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def _synth_dataset(days, per_day=2, seed=0, split_code=0):
    rng = np.random.default_rng(seed)
    n = len(days) * per_day
    X = rng.integers(0, 40, size=(n, 3, 16, 16), dtype=np.uint8)
    Y = rng.integers(0, 40, size=(n, 12, 16, 16), dtype=np.uint8)
    VALID = np.ones((n, 15, 16, 16), dtype=np.uint8)
    LEAD_OBSERVED = np.ones((n, 12), dtype=np.uint8)
    day = np.asarray([d for d in days for _ in range(per_day)], dtype="<U10")
    base_ms = int(CC.iso_to_ms(days[0] + "T10:00:00Z"))
    time_ms = np.arange(n, dtype=np.int64) * 300000 + base_ms
    tile_id = rng.integers(0, 20, size=n).astype(np.int16)
    issue_idx = np.zeros(n, dtype=np.uint8)
    split = np.full(n, split_code, dtype=np.uint8)
    return {"X": X, "Y": Y, "VALID": VALID, "LEAD_OBSERVED": LEAD_OBSERVED,
            "day": day, "time_ms": time_ms, "tile_id": tile_id,
            "issue_idx": issue_idx, "split": split}


def _save_npz(path, ds):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **ds)
    return _sha(path), path.stat().st_size


def _make_frames(root, slots=("2026-12-31T15:00:00Z", "2026-12-31T15:05:00Z",
                              "2026-12-31T15:10:00Z", "2026-12-31T15:15:00Z")):
    from src import radar_archive as RA
    frames_dir = Path(root) / "arch"
    for i, iso in enumerate(slots):
        ms = CC.iso_to_ms(iso)
        q = np.zeros((1400, 1200), dtype=np.uint8)
        q[100:140, 100:140] = np.uint8(10 + i * 5)
        valid = np.ones((1400, 1200), dtype=bool)
        day = iso[:10]
        name = "sri_%s.npz" % iso.replace("-", "").replace(":", "")
        p = frames_dir / "frames" / day / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(RA.encode_frame_bytes(q, valid, ms))
    return frames_dir


def _make_root(tmp_path, name="root", config_overrides=None, add_structure=False):
    root = Path(tmp_path) / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "data" / "nowcast_ml").mkdir(parents=True, exist_ok=True)
    (root / "data" / "nowcast_ml" / "italia_grid.npz").write_bytes(
        (REPO_ROOT / "data" / "nowcast_ml" / "italia_grid.npz").read_bytes())
    # config
    cfg = json.loads((REPO_ROOT / CC.CONFIG_REL).read_text(encoding="utf-8"))
    cfg["nowcast"]["epochs"] = 2
    cfg["nowcast"]["lr"] = 0.01
    cfg["nowcast"]["batch_size"] = 4
    cfg["nowcast"]["recent"].update({"lookback_hours": 1, "tiles_per_issue": 1,
                                     "max_samples": 4, "min_samples": 1})
    cfg["nowcast"]["replay"].update({"fraction_of_frozen_train_days": 0.5,
                                     "max_samples": 8, "seed": 7})
    cfg["nowcast"]["evaluation"].update({"n_boot": 30, "bootstrap_seed": 11})
    cfg["nowcast"]["decision"].update({"min_val_samples": 2, "min_val_days": 2,
                                       "min_val_leads": 2, "margin_rel": 0.0,
                                       "require_ci95_upper_lt_zero": True})
    cfg["qc"].update({"min_recent_samples": 1, "min_input_valid_frac": 0.2})
    cfg["structure"].update({"n_boot": 20, "mlp_epochs": 5})
    if config_overrides:
        for section, vals in config_overrides.items():
            if isinstance(vals, dict):
                cfg[section].update(vals)
            else:
                cfg[section] = vals
    _write_json(root / CC.CONFIG_REL, cfg)
    # frozen datasets
    frozen = {
        "TRAIN": _synth_dataset(["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"], seed=1, split_code=0),
        "VALIDATION": _synth_dataset(["2026-11-10", "2026-11-11", "2026-11-12"], seed=2, split_code=1),
        "TEST": _synth_dataset(["2026-12-01", "2026-12-02"], seed=3, split_code=2),
    }
    files_info = {}
    for key, name_map in (("TRAIN", "REAL_RADAR_TRAIN"), ("VALIDATION", "REAL_RADAR_VALIDATION"),
                          ("TEST", "REAL_RADAR_TEST")):
        sha, size = _save_npz(root / "data" / "datasets" / "real_radar" / (name_map + ".npz"), frozen[key])
        files_info[name_map] = {"file": name_map + ".npz", "sha256": sha, "bytes": size,
                                "n_samples": int(len(frozen[key]["X"])), "n_days": 3}
    manifest = {
        "schema": "meteorisk-real-radar-dataset-v1", "created_at": "2026-10-01T00:00:00Z",
        "split": {"files": files_info},
        "leakage_check": {"n_days_shared": 0, "n_identical_pairs_cross_split_nonzero": 0},
        "sequences": {"missing_target_never_zero": "test fixture"},
    }
    _write_json(root / "data" / "datasets" / "real_radar" / "manifest.json", manifest)
    # archive index + frames
    frames_dir = _make_frames(root)
    _write_json(root / "data" / "radar_archive" / "index.json", {
        "schema": "meteorisk-radar-index-v1",
        "updated_at": "2026-12-31T15:16:00Z",
        "last_valid_slot_utc": "2026-12-31T15:15:00Z",
        "freshness": {"state": "LIVE"},
        "counts": {"ok": 4, "qc_failed": 0, "slot_mismatch": 0, "error": 0, "days": 1},
    })
    # synthetic current champion (phase 3A-like) + untouched legacy files
    from engines.nowcast_ml import multilead as ML
    ver = "nowcast_ml_real-20261001T000000Z"
    ck_rel = "models/nowcast_ml/experimental/real_radar/%s/model.npz" % ver
    ck_path = root / ck_rel
    ck_path.parent.mkdir(parents=True, exist_ok=True)
    model = ML.MultiLeadMLP(seed=123, hidden=(32, 16))
    ML.save_weights(ck_path, model, metadata={"model_version": ver, "status": "EXPERIMENTAL"})
    _write_json(ck_path.parent.parent / "index.json", {
        "schema": "meteorisk-nowcast-ml-real-index-v1",
        "versions": [{"model_version": ver, "created_at": "2026-10-01T00:00:00Z",
                      "status": "EXPERIMENTAL", "active": False,
                      "checkpoint": ck_rel, "checkpoint_sha256": _sha(ck_path),
                      "checkpoint_bytes": ck_path.stat().st_size}],
    })
    (root / "models" / "nowcast_ml").mkdir(parents=True, exist_ok=True)
    (root / "models" / "nowcast_ml" / "latest.npz").write_bytes(b"legacy-seed-latest")
    (root / "models" / "nowcast_ml" / "multilead.npz").write_bytes(b"legacy-seed-multilead")
    (root / "models" / "structure_ml").mkdir(parents=True, exist_ok=True)
    (root / "models" / "structure_ml" / "student_latest.json").write_text("{}\n", encoding="utf-8")
    if add_structure:
        rows = []
        src = (REPO_ROOT / "data" / "structure_ml" / "events" / "2026-12.jsonl").read_text(encoding="utf-8").splitlines()
        base = json.loads(src[0])
        for ev, off, labels in (("evt-a", 0.0, (1, 0)), ("evt-b", 1.0, (0, 1))):
            for i, lab in enumerate(labels):
                r = copy.deepcopy(base)
                r["event"] = ev
                r["event_id"] = ev
                r["label"] = lab
                r["lat"] = float(base["lat"]) + off + i * 0.01
                r["lon"] = float(base["lon"]) + i * 0.01
                r["event_time"] = "2026-12-31T12:45:00" if ev == "evt-a" else "2026-12-31T14:30:00"
                r["site"] = "isn" if ev == "evt-a" else "eis"
                rows.append(r)
        evp = root / "data" / "structure_ml" / "events" / "2026-12.jsonl"
        evp.parent.mkdir(parents=True, exist_ok=True)
        evp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return root, frames_dir


def _fake_eval(mse, n=288, n_days=12, n_leads=10):
    return {"split": "validation", "n": n, "n_days": n_days, "n_events_block_gap1": 1,
            "aggregate": {"n_leads_usable": n_leads, "mse_model_q_mean_leads": mse},
            "leads": []}


def _fake_paired(delta, ci95=(1.0, 2.0)):
    return {"n_days": 12, "delta_mse_q": delta, "ci95": list(ci95),
            "ci90": [ci95[0] - 1, ci95[1] + 1], "method": "paired_day_bootstrap"}


# ---------------------------------------------------------------------------
# Config / frequenze
# ---------------------------------------------------------------------------
def test_config_has_six_activities_and_no_automatic_promotion():
    cfg = CC.load_config(REPO_ROOT)
    assert set(cfg["activities"].keys()) == set(CC.ACTIVITY_ORDER)
    assert len(cfg["activities"]) == 6
    for ac in cfg["activities"].values():
        assert "interval_minutes" in ac and "enabled" in ac
    assert cfg["status_policy"]["automatic_promotion"] is False
    assert cfg["nowcast"]["decision"]["selection_uses_test"] is False
    assert cfg["nowcast"]["evaluation"]["selection_uses_test"] is False
    assert cfg["nowcast"]["replay"]["never_use_splits"] == ["VALIDATION", "TEST"]
    bad = copy.deepcopy(cfg)
    bad["status_policy"]["automatic_promotion"] = True
    with pytest.raises(ValueError):
        CC.validate_config(bad)
    bad2 = copy.deepcopy(cfg)
    del bad2["activities"]["shadow_eval"]
    with pytest.raises(ValueError):
        CC.validate_config(bad2)


def test_activity_due_respects_configured_interval_not_hardcoded():
    now = CC.parse_iso("2026-12-31T12:00:00Z")
    state = {"activities": {"train_nowcast": {"last_run_at": "2026-12-31T11:00:00Z"}}}
    ac = {"enabled": True, "interval_minutes": 90}
    due, reason = CC.activity_due(ac, state, "train_nowcast", now)
    assert due is False and "cooldown" in reason
    ac2 = {"enabled": True, "interval_minutes": 60}
    due2, _ = CC.activity_due(ac2, state, "train_nowcast", now)
    assert due2 is True
    forced, reason = CC.activity_due({"enabled": True, "interval_minutes": 9999},
                                     state, "train_nowcast", now, force=True)
    assert forced is True and reason == "forced"
    disabled, reason = CC.activity_due({"enabled": False, "interval_minutes": 0},
                                       state, "train_nowcast", now)
    assert disabled is False and reason == "disabled"


# ---------------------------------------------------------------------------
# Dataset recente, replay, QC
# ---------------------------------------------------------------------------
def test_build_recent_dataset_observed_only_and_missing_targets_not_zero(tmp_path):
    root, frames = _make_root(tmp_path)
    cfg = CC.load_config(root)
    ds, info = CC.build_recent_dataset(root, frames, cfg, "cont-test")
    assert len(ds["X"]) == 1
    assert info["n_samples_used"] == 1
    # unico target osservato: +5 (slot 15:15); gli altri lead NON osservati restano mascherati
    assert ds["LEAD_OBSERVED"][0][:2].tolist() == [1, 0]
    assert int(ds["LEAD_OBSERVED"][0].sum()) == 1
    assert int(ds["VALID"][0, 3 + 1].sum()) == 0
    # Y e' zero dove manca il target ma LEAD_OBSERVED=0 e VALID=0: mai usato come pioggia zero
    assert info["missing_target_policy"] is not None
    assert not (root / CC.WORK_REL / "recent_cont-test").exists()


def test_replay_whole_days_deterministic_only_train(tmp_path):
    root, _frames = _make_root(tmp_path)
    cfg = CC.load_config(root)
    from engines.nowcast_ml import real_experiments as RE
    tr = RE.load_split(root, "TRAIN")
    va = RE.load_split(root, "VALIDATION")
    te = RE.load_split(root, "TEST")
    ds1, info1 = CC.build_replay(tr, va, te, cfg)
    ds2, info2 = CC.build_replay(tr, va, te, cfg)
    assert info1["days_selected"] == info2["days_selected"]
    assert len(ds1["X"]) == len(ds2["X"]) and len(ds1["X"]) == info1["n_samples"]
    assert np.array_equal(ds1["X"], ds2["X"])
    train_days = set(tr["day"].tolist())
    eval_days = set(va["day"].tolist()) | set(te["day"].tolist())
    assert set(info1["days_selected"]).issubset(train_days)
    assert not (set(info1["days_selected"]) & eval_days)
    assert info1["overlap_with_validation_or_test_days"] == []
    # tutti i campioni del replay provengono da giorni scelti del solo TRAIN
    assert set(ds1["day"].tolist()).issubset(set(info1["days_selected"]))
    assert len(info1["days_selected"]) == 2  # 0.5 * 4 giorni TRAIN


def test_qc_blocks_training_if_frozen_dataset_changed(tmp_path):
    root, frames = _make_root(tmp_path)
    # corrompe il dataset di validazione congelato
    vp = root / "data" / "datasets" / "real_radar" / "REAL_RADAR_VALIDATION.npz"
    vp.write_bytes(vp.read_bytes() + b"tamper")
    rep = CC.run_cycle(root, frames_dir=frames, log=lambda *a: None,
                       now="2026-12-31T16:00:00Z")
    assert rep["status"] == "qc_blocked"
    assert rep["nowcast"]["executed"] is False
    assert rep["nowcast"]["status"] == "blocked_qc_failed"
    assert "frozen_VALIDATION_sha256_mismatch" in rep["qc"]["reasons"]
    assert not (root / "models" / "continuous" / "registry.json").exists()
    st = CC.load_state(root)
    assert st["archive"]["last_processed_slot_ms"] is None
    assert st["runs"]["last_status"] == "qc_blocked"


def test_qc_blocks_on_archive_qc_failed(tmp_path):
    root, frames = _make_root(tmp_path)
    idx_p = root / "data" / "radar_archive" / "index.json"
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    idx["counts"]["qc_failed"] = 3
    _write_json(idx_p, idx)
    rep = CC.run_cycle(root, frames_dir=frames, log=lambda *a: None,
                       now="2026-12-31T16:00:00Z")
    assert rep["status"] == "qc_blocked"
    assert rep["nowcast"]["executed"] is False
    assert "archive_qc_failed_gt_max" in rep["qc"]["reasons"]


# ---------------------------------------------------------------------------
# Decisione (diagnostica, nessuna promozione)
# ---------------------------------------------------------------------------
def test_decision_rule_margin_ci_and_no_promotion():
    cfg = CC.load_config(REPO_ROOT)
    # guard fallisce (validation troppo piccola) -> tiene il corrente
    d = CC.decide_nowcast(_fake_eval(90.0, n=10, n_days=2), _fake_eval(100.0), _fake_paired(3.0), cfg)
    assert d["decision"] == "keep_current_experimental"
    assert d["reason"] == "validation_guard_failed"
    assert d["select_candidate_as_experimental_champion"] is False
    assert d["promoted"] is False and d["automatic_promotion"] is False
    assert d["gate_evaluated"] is False and d["diagnostic_only"] is True
    # guard ok, margine non raggiunto (candidato peggiore)
    d2 = CC.decide_nowcast(_fake_eval(101.0), _fake_eval(100.0), _fake_paired(-1.0, (-2.0, -0.1)), cfg)
    assert d2["decision"] == "keep_current_experimental"
    assert d2["validation_guard_passed"] is True
    assert "margin_not_met" in d2["reasons"]
    # guard ok, margine raggiunto ma CI include 0 -> tiene il corrente
    d3 = CC.decide_nowcast(_fake_eval(95.0), _fake_eval(100.0), _fake_paired(5.0, (-1.0, 9.0)), cfg)
    assert d3["decision"] == "keep_current_experimental"
    assert d3["reason"] == "paired_day_bootstrap_ci95_not_positive"
    assert "ci95_not_positive" in d3["reasons"]
    # guard ok, margine >=1% e CI95 > 0 -> champion sperimentale (mai promosso)
    d4 = CC.decide_nowcast(_fake_eval(95.0), _fake_eval(100.0), _fake_paired(5.0, (1.0, 9.0)), cfg)
    assert d4["decision"] == "select_candidate_experimental"
    assert d4["select_candidate_as_experimental_champion"] is True
    assert d4["promoted"] is False and d4["automatic_promotion"] is False
    assert d4["status_after"] == "EXPERIMENTAL"
    assert d4["test_used_for_decision"] is False
    # il dettaglio della soglia e' letto dalla configurazione, non hard-coded
    cfg2 = copy.deepcopy(cfg)
    cfg2["nowcast"]["decision"]["margin_rel"] = 0.10
    d5 = CC.decide_nowcast(_fake_eval(95.0), _fake_eval(100.0), _fake_paired(5.0, (1.0, 9.0)), cfg2)
    assert d5["decision"] == "keep_current_experimental"


# ---------------------------------------------------------------------------
# Ciclo end-to-end sintetico: checkpoint immutabile, stato, no-op, rollback
# ---------------------------------------------------------------------------
def test_cycle_end_to_end_immutable_experimental_checkpoint_and_noop(tmp_path):
    root, frames = _make_root(tmp_path)
    legacy_sha = {p.name: _sha(p) for p in (root / "models" / "nowcast_ml").glob("*.npz")}
    frozen_sha = {p.name: _sha(p) for p in (root / "data" / "datasets" / "real_radar").glob("*.npz")}
    rep = CC.run_cycle(root, frames_dir=frames, log=lambda *a: None,
                       now="2026-12-31T16:00:00Z")
    assert rep["status"] == "completed"
    assert rep["written"] is True
    nc = rep["nowcast"]
    assert nc["executed"] is True
    assert nc["parent_version"] == "nowcast_ml_real-20261001T000000Z"
    assert nc["decision"]["promoted"] is False
    assert nc["decision"]["automatic_promotion"] is False
    assert nc["decision"]["gate_evaluated"] is False
    assert nc["decision"]["multi_lead_pre_registered_gate_exists"] is False
    assert nc["decision"]["test_used_for_decision"] is False
    # checkpoint versionato immutabile
    ck = root / nc["checkpoint"]
    assert ck.exists() and _sha(ck) == nc["checkpoint_sha256"]
    meta = json.loads((ck.parent / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "EXPERIMENTAL" and meta["level"] == 1
    assert meta["active"] is False and meta["promoted"] is False and meta["production_ready"] is False
    assert meta["training_config"]["seed"] == 20261231
    assert meta["training_config"]["epochs"] == 2
    assert meta["dataset"]["replay"]["n_samples"] == 4
    assert meta["dataset"]["replay"]["n_days_selected"] == 2
    assert meta["dataset"]["recent"]["n_samples_used"] == 1
    assert meta["dataset"]["frozen_datasets_sha256"]["VALIDATION"] == frozen_sha["REAL_RADAR_VALIDATION.npz"]
    # ricaricabile
    from engines.nowcast_ml import multilead as ML
    reloaded, wmeta = ML.load_weights(ck)
    assert reloaded.n_params == meta["architecture"]["n_params"]
    assert wmeta["model_version"] == nc["model_version"]
    # registry append-only
    reg = CC.load_registry(root)
    assert len(reg["entries"]) == 1
    assert reg["entries"][0]["model_version"] == nc["model_version"]
    assert reg["entries"][0]["status"] == "EXPERIMENTAL"
    assert reg["entries"][0]["promoted"] is False
    # immutabilita': stessa versione -> errore, nessuna sovrascrittura
    with pytest.raises(RuntimeError):
        CC.save_nowcast_candidate(root, nc["model_version"], "2026-12-31T16:00:00Z", reloaded, {})
    # file legacy/seed e dataset congelati non toccati
    assert {p.name: _sha(p) for p in (root / "models" / "nowcast_ml").glob("*.npz")} == legacy_sha
    assert {p.name: _sha(p) for p in (root / "data" / "datasets" / "real_radar").glob("*.npz")} == frozen_sha
    # stato: slot processato avanzato
    st = CC.load_state(root)
    assert st["archive"]["last_processed_slot_ms"] == CC.iso_to_ms("2026-12-31T15:15:00Z")
    assert st["structure"]["baseline_initialized"] is True
    # protezioni registrate (8)
    assert len(rep["protections"]) == 8
    assert all(isinstance(v, dict) and v.get("status") for v in rep["protections"].values())
    # secondo run immediato: nessuna attivita' dovuta, nessuna scrittura
    rep2 = CC.run_cycle(root, frames_dir=frames, log=lambda *a: None,
                        now="2026-12-31T16:05:00Z")
    assert rep2["status"] == "noop_no_activity_due"
    assert rep2["written"] is False
    # force: frequenza bypassata ma senza nuovi dati il training NON parte
    rep3 = CC.run_cycle(root, frames_dir=frames, force=True, log=lambda *a: None,
                        now="2026-12-31T16:10:00Z")
    assert rep3["nowcast"]["executed"] is False
    assert rep3["nowcast"]["status"] == "skipped_no_new_data"
    assert len(CC.load_registry(root)["entries"]) == 1
    # nuovi dati + cooldown scaduto: riparte con warm start dal champion sperimentale
    idx_p = root / "data" / "radar_archive" / "index.json"
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    idx["last_valid_slot_utc"] = "2026-12-31T15:20:00Z"
    _write_json(idx_p, idx)
    rep4 = CC.run_cycle(root, frames_dir=frames, log=lambda *a: None,
                        now="2026-12-31T23:00:00Z")
    assert rep4["nowcast"]["executed"] is True
    assert rep4["nowcast"]["parent_version"] in (
        "nowcast_ml_real-20261001T000000Z", nc["model_version"])
    assert len(CC.load_registry(root)["entries"]) == 2


def test_mark_activity_clears_stale_error_after_successful_run(tmp_path):
    """Un errore dell'ultima esecuzione NON deve restare nello stato dopo un run
    riuscito (bug reale: train_nowcast executed con 'error' OverflowError vecchio)."""
    state = {}
    CC.mark_activity(state, "train_nowcast", "error", CC.parse_iso("2026-12-31T22:31:49Z"),
                     {"error": "OverflowError('Python integer 256 out of bounds for uint8')"})
    a = state["activities"]["train_nowcast"]
    assert a["last_status"] == "error" and "OverflowError" in a["error"]
    CC.mark_activity(state, "train_nowcast", "executed", CC.parse_iso("2027-01-01T04:42:00Z"),
                     {"version": "nowcast_cont-20270101T044200Z",
                      "decision": "keep_current_experimental",
                      "selected_as_experimental_champion": False})
    a = state["activities"]["train_nowcast"]
    assert a["last_status"] == "executed"
    assert "error" not in a
    assert a["version"] == "nowcast_cont-20270101T044200Z"
    assert a["decision"] == "keep_current_experimental"
    assert a["last_run_at"] == "2027-01-01T04:42:00Z"
    # anche in un ciclo completo: errore vecchio in state.json -> run riuscito lo rimuove
    root, frames = _make_root(tmp_path)
    st = CC.load_state(root) or CC.default_state()
    CC.mark_activity(st, "train_nowcast", "error", CC.parse_iso("2026-12-30T22:31:49Z"),
                     {"error": "OverflowError('Python integer 256 out of bounds for uint8')"})
    CC.save_state(root, st)
    rep = CC.run_cycle(root, frames_dir=frames, log=lambda *a: None, now="2026-12-31T16:00:00Z")
    assert rep["nowcast"]["executed"] is True
    st2 = CC.load_state(root)
    a2 = st2["activities"]["train_nowcast"]
    assert a2["last_status"] == "executed"
    assert "error" not in a2
    assert a2["version"] == rep["nowcast"]["model_version"]
    assert a2["decision"] == rep["nowcast"]["decision"]["decision"]


def test_rollback_restores_checkpoint_with_sha_and_updates_pointer(tmp_path):
    root, frames = _make_root(tmp_path)
    rep = CC.run_cycle(root, frames_dir=frames, log=lambda *a: None,
                       now="2026-12-31T16:00:00Z")
    version = rep["nowcast"]["model_version"]
    rec = CC.rollback(root, version, set_champion=True)
    assert rec["status"] == "ok" and rec["version"] == version
    dst = root / rec["restored_to"]
    assert dst.exists() and _sha(dst) == rec["source_sha256"] == rep["nowcast"]["checkpoint_sha256"]
    assert CC.rollback(root, version)["restored_to"] == rec["restored_to"]  # idempotente
    st = CC.load_state(root)
    ch = st["champions"]["nowcast"]
    assert ch["source"] == "rollback" and ch["version"] == version
    assert ch["status"] == "EXPERIMENTAL" and ch["active"] is False and ch["promoted"] is False
    log_lines = (root / CC.ROLLBACK_LOG_REL).read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 2
    # non sovrascrive un file di ripristino con contenuto diverso
    other = root / "models" / "continuous" / "nowcast" / "rollback" / "other.npz"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_bytes(b"different")
    with pytest.raises(RuntimeError):
        CC.rollback(root, version, target=str(other))
    with pytest.raises(KeyError):
        CC.rollback(root, "inesistente")


def test_shadow_summary_is_read_only_and_counts(tmp_path):
    root, _ = _make_root(tmp_path)
    store = root / "data" / "datasets" / "LIVE_SHADOW"
    store.mkdir(parents=True, exist_ok=True)
    preds = [{"issue_ms": 1000, "lead_min": 5, "tile_id": 1}, {"issue_ms": 1000, "lead_min": 10, "tile_id": 1},
             {"issue_ms": 1000, "lead_min": 5, "tile_id": 2}]
    vers = [{"issue_ms": 1000, "lead_min": 5, "tile_id": 1, "mse_q2": 4.0, "persistence_mse_q2": 2.0,
             "mae_q": 1.0},
            {"issue_ms": 1000, "lead_min": 10, "tile_id": 1, "mse_q2": 8.0, "persistence_mse_q2": 4.0,
             "mae_q": 2.0}]
    (store / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8")
    (store / "verified.jsonl").write_text("\n".join(json.dumps(x) for x in vers) + "\n", encoding="utf-8")
    _write_json(store / "manifest.json", {"counts": {"predictions_total": 3, "verified_total": 2,
                                                     "pending_total": 1}})
    before = {p.name: _sha(p) for p in store.iterdir()}
    s = CC.summarize_shadow(root)
    assert s["read_only"] is True and s["not_used_for_training"] is True
    assert s["counts"] == {"predictions_total": 3, "verified_total": 2, "pending_total": 1}
    assert s["metrics"]["mse_model_mean_q2"] == 6.0
    assert s["metrics"]["mse_persistence_mean_q2"] == 3.0
    assert s["metrics"]["delta_mean_q2"] == 3.0
    assert s["metrics"]["skill_vs_persistence"] == -1.0
    assert {p.name: _sha(p) for p in store.iterdir()} == before


def test_cleanup_retention_preserves_checkpoints_and_frozen(tmp_path):
    root, _ = _make_root(tmp_path)
    cfg = CC.load_config(root)
    cfg["retention"]["keep_history_files"] = 2
    work = root / CC.WORK_REL / "tmp_stage"
    work.mkdir(parents=True, exist_ok=True)
    (work / "x.bin").write_bytes(b"x")
    hist = root / CC.HISTORY_REL
    hist.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        (hist / ("r%02d.json" % i)).write_text("{}", encoding="utf-8")
    ck = root / "models" / "continuous" / "nowcast" / "v1" / "model.npz"
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(b"checkpoint")
    frozen = root / "data" / "datasets" / "real_radar" / "REAL_RADAR_TRAIN.npz"
    res = CC.cleanup_retention(root, cfg)
    assert not work.exists()
    kept = sorted(p.name for p in hist.glob("*.json"))
    assert kept == ["r03.json", "r04.json"]
    assert res["history_files_kept"] == 2 and res["checkpoints_deleted"] == 0
    assert ck.exists() and frozen.exists()
    assert res["frozen_datasets_touched"] is False


def test_due_check_cli_and_dry_run_no_writes(tmp_path, capsys):
    root, frames = _make_root(tmp_path)
    with pytest.raises(SystemExit) as exc:
        CC.main(["--root", str(root), "--due-check"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    doc = json.loads(out.strip().splitlines()[-1])
    assert doc["due"] is True
    assert doc["activities"]["train_nowcast"]["due"] is True
    assert not (root / CC.STATE_REL).exists()
    rep = CC.run_cycle(root, frames_dir=frames, dry_run=True, log=lambda *a: None,
                       now="2026-12-31T16:00:00Z")
    assert rep["status"] == "dry_run" and rep["written"] is False
    assert not (root / CC.LATEST_REL).exists()
    assert not (root / "models" / "continuous" / "registry.json").exists()


def test_drift_monitoring_and_limits():
    base = {"n_samples": 10, "n_days": 2, "input_valid_fraction": 0.5,
            "wet_fraction_observed_targets": 0.1, "mean_q_valid_input": 5.0}
    recent = dict(base, wet_fraction_observed_targets=0.5, mean_q_valid_input=5.0,
                  input_valid_fraction=0.5)
    cfg = CC.load_config(REPO_ROOT)
    dr = CC.drift_check(recent, base, base, cfg)
    assert dr["status"] == "warning"
    assert any(w["metric"] == "wet_fraction" for w in dr["warnings"])
    dr_ok = CC.drift_check(base, base, base, cfg)
    assert dr_ok["status"] == "ok" and dr_ok["warnings"] == []
    assert "recent_stats" not in dr_ok  # struttura stabile


def test_engine_b_skips_without_new_data_and_new_data_is_non_conclusive(tmp_path):
    root, frames = _make_root(tmp_path)
    # nessun dato struttura: skip senza training
    rep0 = CC.run_cycle(root, frames_dir=frames, log=lambda *a: None,
                        now="2026-12-31T16:00:00Z")
    assert rep0["structure"]["executed"] is False
    assert rep0["structure"]["status"] == "skipped_no_new_data"
    # aggiunge nuovi eventi reali (2 eventi, 4 celle, 2 positivi) -> esperimento B
    root2, frames2 = _make_root(tmp_path, name="root_b", add_structure=True)
    rep = CC.run_cycle(root2, frames_dir=frames2, log=lambda *a: None,
                       now="2026-12-31T16:00:00Z")
    sb = rep["structure"]
    assert sb["executed"] is True, sb
    assert sb["decision"]["decision"] == "keep_current_experimental"
    assert sb["decision"]["reason"] == "non_conclusive_insufficient_samples"
    assert sb["decision"]["promoted"] is False and sb["decision"]["automatic_promotion"] is False
    assert sb["n_cells"] == 4 and sb["n_positives"] == 2
    meta = json.loads((root2 / Path(sb["checkpoint"]).parent / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "EXPERIMENTAL" and meta["active"] is False and meta["promoted"] is False
    assert meta["dataset"]["seed_and_real_mixed"] is False
    assert meta["dataset"]["seed_rows"] == 0
    assert meta["verdict"]["conclusive"] is False
    # registry ha un solo checkpoint B (nessun checkpoint A? A eseguito anche lui -> 2)
    engines = [e["engine"] for e in CC.load_registry(root2)["entries"]]
    assert engines.count("structure_ml") == 1
    # secondo run: B non riparte senza nuovi dati
    st = CC.load_state(root2)
    assert st["structure"]["last_processed_fingerprint"] is not None
    rep2 = CC.run_cycle(root2, frames_dir=frames2, force=True, log=lambda *a: None,
                        now="2026-12-31T16:10:00Z")
    assert rep2["structure"]["executed"] is False
    assert rep2["structure"]["status"] == "skipped_no_new_data"
    assert "no_new_structure_data_since_last_cycle" in rep2["structure"]["reason"]
