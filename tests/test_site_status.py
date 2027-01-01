# -*- coding: utf-8 -*-
"""Fase 3D dashboard tests: status page (13 indicators), lab data (tolerant), static security, no regression."""
import ast
import datetime as dt
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD_PATH = ROOT / "site" / "build.py"
COLORS = {"green", "yellow", "red", "gray"}
STATES = {"Operativo", "Sperimentale", "In validazione", "Non conclusivo", "Non disponibile", "Errore"}
INDICATOR_IDS = [
    "engine_a", "engine_b", "recorder", "data_freshness", "last_training", "last_validation",
    "model_versions", "frames_available", "events_available", "data_coverage", "acquisition_quality",
    "live_shadow", "gates_tests",
]


def load_build():
    spec = importlib.util.spec_from_file_location("mnext_site_build", BUILD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def now_z():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fixture_minimal(root, active_a=False, gate_a=True, status_a="shadow_candidate", active_b=False, gate_b=False, events=6, recorder_errors=0):
    ts = now_z()
    write_json(root / "metrics" / "nowcast_ml" / "latest.json", {
        "schema": "meteorisk-nowcast-ml-metrics-v1", "engine": "nowcast_ml",
        "model_version": "nowcast_ml-20261231T000000Z", "created_at": ts, "active": active_a,
        "status": status_a, "validation": {"n": 288, "n_days": 16, "mse_model_q": 240.0, "mse_persistence_q": 290.0,
                                            "mae_model_q": 8.0, "mae_persistence_q": 8.2, "skill_vs_persistence": 0.17},
        "gate": {"passed": gate_a, "status": "passed" if gate_a else "not_passed",
                 "checks": {"n_val_ge_100": True, "skill_ge_0": gate_a, "relative_skill_ge_2pct": gate_a, "delta_ci90_low_gt_0": gate_a},
                 "reasons": [] if gate_a else ["delta_ci90_low_gt_0"]},
    })
    write_json(root / "metrics" / "structure_ml" / "latest.json", {
        "schema": "meteorisk-structure-ml-metrics-v1", "engine": "structure_ml",
        "model_version": "structure_ml-20261231T000000Z", "created_at": ts, "active": active_b,
        "state": "learned_shadow",
        "dataset": {"n_cells": 108, "n_positives": 6, "n_events": events, "events": [], "days": [], "sources": []},
        "validation": {"n_folds": events, "folds_with_ge10_positives": 0, "folds": [],
                       "pooled": {"n": 108, "positives": 6, "logistic": {"roc_auc": 0.77, "pr_auc": 0.14, "brier": 0.07, "ece_5bin": 0.05},
                                  "mlp": {"roc_auc": 0.51, "pr_auc": 0.06, "brier": 0.09, "ece_5bin": 0.09},
                                  "baseline_max_dbz": {"roc_auc": 0.82, "pr_auc": 0.29}}},
        "gate": {"passed": gate_b, "checks": {"folds_with_ge10_positives_ge_2": gate_b, "candidate_roc_auc_gt_max_dbz": gate_b,
                                              "candidate_pr_auc_gt_max_dbz": gate_b, "calibration_ece_le_0.10": True},
                 "reasons": [] if gate_b else ["folds_with_ge10_positives_ge_2", "candidate_roc_auc_gt_max_dbz"]},
        "teacher_state": "cold_waiting_for_doppler_patches",
    })
    write_json(root / "data" / "structure_ml" / "recorder_state.json", {
        "updated_at": ts, "last_meso_file": "meso_test.xml",
        "last_run": {"errors": recorder_errors, "finished_at": ts},
    })
    write_json(root / "data" / "radar_archive" / "index.json", {
        "freshness": {"state": "LIVE", "age_s": 120.0, "as_of_utc": ts, "thresholds_s": {"live_max_s": 900, "recent_max_s": 1800, "delayed_max_s": 3600}},
        "counts": {"ok": 100, "error": 0, "qc_failed": 0, "missing": 0, "slot_mismatch": 0, "n_gaps": 0, "longest_gap_s": 0},
        "last_attempt": {"at": ts, "status": "ok", "error": None, "slot_utc": ts},
    })
    write_json(root / "data" / "rainviewer" / "2026-12-31.jsonl", {"frame": 1}) if False else (root / "data" / "rainviewer").mkdir(parents=True, exist_ok=True)
    (root / "data" / "rainviewer" / "2026-12-31.jsonl").write_text(json.dumps({"frame_time": 1, "echo_frac": 0.1, "bytes": 10}) + "\n", encoding="utf-8")
    write_json(root / "metrics" / "gate.json", {
        "generated_at": ts, "any_gate_passed": bool(gate_a or gate_b), "activated": False,
        "nowcast_ml": {"passed": gate_a}, "structure_ml": {"passed": gate_b},
        "nowcast_ml_multilead": {"diagnostic_only": True, "passed": None, "gate_evaluated": False},
    })


# ---------------------------------------------------------------------------
# 1. empty root: tolerant build, 13 gray indicators, n.d., no crash
# ---------------------------------------------------------------------------
def test_build_empty_root_status_all_gray_and_nd(tmp_path):
    mod = load_build()
    data = mod.collect_all(tmp_path)
    st = data["status"]
    assert st["count"] == 13 and len(st["indicators"]) == 13
    assert [x["id"] for x in st["indicators"]] == INDICATOR_IDS
    for x in st["indicators"]:
        assert x["color"] == "gray", x["id"]
        assert x["state"] == "Non disponibile", x["id"]
    assert st["summary"]["gray"] == 13 and st["summary"]["green"] == 0
    assert data["lab"]["multilead"]["available"] is False
    assert data["lab"]["extra_files"] == []
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(BUILD_PATH), "--root", str(tmp_path), "--out", str(out), "--quiet"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "n.d." in html
    assert "Stato MeteoRisk Next" in html
    d2 = json.loads((out / "data.json").read_text(encoding="utf-8"))
    assert d2["status"]["count"] == 13 and all(x["color"] == "gray" for x in d2["status"]["indicators"])
    # malformed files are tolerated too
    (tmp_path / "metrics" / "nowcast_ml").mkdir(parents=True, exist_ok=True)
    (tmp_path / "metrics" / "nowcast_ml" / "latest.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "metrics" / "structure_ml_experiments.json").write_text("[broken", encoding="utf-8")
    (tmp_path / "models" / "nowcast_ml").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "nowcast_ml" / "manifest.json").write_text("", encoding="utf-8")
    out2 = tmp_path / "out2"
    r2 = subprocess.run([sys.executable, str(BUILD_PATH), "--root", str(tmp_path), "--out", str(out2), "--quiet"],
                        capture_output=True, text=True, timeout=120)
    assert r2.returncode == 0, r2.stderr[-800:]
    d3 = json.loads((out2 / "data.json").read_text(encoding="utf-8"))
    assert d3["status"]["count"] == 13
    bad = [f for f in d3["lab"]["extra_files"] if f["path"] == "metrics/structure_ml_experiments.json"]
    assert bad and bad[0]["available"] is False


# ---------------------------------------------------------------------------
# 2. real repo snapshot: indicators, colors, states, lab data
# ---------------------------------------------------------------------------
def test_repo_status_rules_and_no_green_for_model_training_only():
    mod = load_build()
    data = mod.collect_all(ROOT)
    st = data["status"]
    assert st["count"] == 13 and len(st["indicators"]) == 13
    by = {x["id"]: x for x in st["indicators"]}
    assert [x["id"] for x in st["indicators"]] == INDICATOR_IDS
    for x in st["indicators"]:
        assert x["color"] in COLORS, (x["id"], x["color"])
        assert x["state"] in STATES, (x["id"], x["state"])
        assert x["label"] and x["value"] and x["detail"] and x["source"]
        assert x["state"] != "Operativo" or x["color"] == "green" or x["id"] in ("frames_available",)
    assert by["engine_a"]["color"] != "green", "training/gate alone must not make Engine A green while active:false"
    assert by["engine_b"]["color"] != "green", "Engine B with few events must never be green"
    assert by["engine_b"]["state"] in ("Non conclusivo", "Sperimentale")
    assert st["freshness"]["state"] in mod.STATUS_FRESHNESS
    assert set(st["legend"]["states"]) == STATES
    assert [c["key"] for c in st["legend"]["colors"]] == ["green", "yellow", "red", "gray"]
    assert sum(st["summary"].values()) == 13
    # lab data
    lab = data["lab"]
    assert lab["multilead"]["available"] is True
    assert [l["lead_min"] for l in lab["multilead"]["leads"]] == [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    assert lab["ontology"]["available"] is True and len(lab["ontology"]["classes"]) == 9
    assert any(c["id"] == "supercell" for c in lab["ontology"]["classes"])
    if lab["ontology"].get("class_coverage"):
        assert lab["ontology"]["classes_populated"] == 0
        assert all(v.get("labeled_examples") == 0 for v in lab["ontology"]["class_coverage"].values())
    ids = [m["id"] for m in lab["models"]["models"]]
    assert "engine_a_legacy" in ids and "engine_a_multilead" in ids and "engine_b_logistic" in ids and "engine_b_mlp" in ids
    assert any(f["role"] == "manifest" for f in lab["extra_files"])
    rr = lab["datasets"]["real_radar"]
    assert rr["available"] is True
    assert {"REAL_RADAR_TRAIN", "REAL_RADAR_VALIDATION", "REAL_RADAR_TEST"}.issubset(set(rr["splits"]))
    assert rr["leads"] and rr["missing_total"] > 0 and rr["observed_total"] > 0
    assert 0 < rr["target_coverage"] < 1
    assert lab["datasets"]["structure_ml"]["recorder"]["rows"] > 0
    ls = lab["datasets"]["live_shadow"]
    if ls.get("verified_file_rows"):
        vs = ls["verified_summary"]
        assert vs["available"] is True and vs["n"] == ls["verified_file_rows"]
        assert vsum_ok(vs)
    if any((ROOT / "metrics").glob("*_real")):
        assert lab["real_experiments"], "metrics/*_real/latest.json must be discovered"
        rx = lab["real_experiments"][0]
        assert rx["active"] is False and rx["status"] in ("EXPERIMENTAL", "SHADOW_VALIDATED", "OPERATIONAL_CANDIDATE")


def test_continuous_cycle_visible_in_status_and_panel(tmp_path):
    """Ultimo training / ultima validazione e scheda Motore A riflettono il ciclo
    continuo (numeri solo dai JSON: state/latest/registry/metadata)."""
    mod = load_build()
    root = tmp_path / "cont"
    fixture_minimal(root)
    cont_at = "2030-01-01T12:00:00Z"
    write_json(root / "metrics" / "continuous" / "latest.json", {
        "schema": "meteorisk-continuous-cycle-report-v1", "run_id": "cont-20300101T120000Z",
        "generated_at": cont_at, "status": "completed", "elapsed_s": 1.5,
        "shadow": {"counts": {"predictions_total": 360, "verified_total": 318, "pending_total": 42},
                   "metrics": {"n_verified": 318, "n_distinct_issues": 8, "mse_model_mean_q2": 56.7,
                               "mse_persistence_mean_q2": 46.6, "skill_vs_persistence": -0.216}},
    })
    write_json(root / "metrics" / "continuous" / "state.json", {
        "schema": "meteorisk-continuous-state-v1", "updated_at": cont_at,
        "activities": {"train_nowcast": {"last_run_at": cont_at, "last_status": "executed",
                                         "version": "nowcast_cont-20300101T120000Z",
                                         "decision": "select_candidate_experimental",
                                         "selected_as_experimental_champion": True,
                                         # errore vecchio: NON va mostrato con last_status executed
                                         "error": "OverflowError('Python integer 256 out of bounds for uint8')"}},
        "champions": {"nowcast": {"version": "nowcast_cont-20300101T120000Z", "source": "continuous_cycle"}},
    })
    write_json(root / "models" / "continuous" / "registry.json", {"entries": [{
        "model_version": "nowcast_cont-20300101T120000Z", "engine": "nowcast_ml", "created_at": cont_at,
        "status": "EXPERIMENTAL", "level": 1, "active": False, "promoted": False,
        "decision": "select_candidate_experimental", "selected_as_experimental_champion": True,
        "metadata_file": "models/continuous/nowcast/nowcast_cont-20300101T120000Z/metadata.json"}]})
    write_json(root / "models" / "continuous" / "nowcast" / "nowcast_cont-20300101T120000Z" / "metadata.json", {
        "model_version": "nowcast_cont-20300101T120000Z", "created_at": cont_at,
        "status": "EXPERIMENTAL", "level": 1, "active": False, "promoted": False,
        "training_config": {"epochs": 10, "lr": 0.001, "batch_size": 32, "n_params": 79760,
                            "losses_q2_per_epoch": [69.4, 33.9]},
        "dataset": {"n_train_combined": 205, "n_days_train_combined": 15, "n_validation": 288,
                    "usable_leads_min": [5, 10], "recent": {"n_samples_used": 77}, "replay": {"n_samples": 128}},
        "validation": {
            "candidate_aggregate": {"n_leads_usable": 10, "mse_model_q_mean_leads": 250.0, "skill_mean_leads": 0.05},
            "current_aggregate": {"mse_model_q_mean_leads": 275.0, "skill_mean_leads": -0.02},
        },
        "decision": {"decision": "select_candidate_experimental", "reason": "beats_current_with_margin",
                     "reasons": [], "validation_guard_passed": True, "beats_current_with_margin": True,
                     "margin_rel": 0.01, "delta_mse_candidate_minus_current": -25.0, "relative_delta": -0.0909,
                     "select_candidate_as_experimental_champion": True,
                     "paired_day_bootstrap_current_minus_candidate": {"ci95": [1.5, 48.0]}},
        "test_diagnostic": {"evaluated": True, "delta_mse_candidate_minus_current": -12.5},
    })
    data = mod.collect_all(root)
    cont = data["summary"]["continuous"]
    assert cont["available"] is True
    assert cont["train_nowcast"]["error"] is None, "errore vecchio non deve comparire dopo un run executed"
    cand = cont["latest_candidate"]
    assert cand["model_version"] == "nowcast_cont-20300101T120000Z"
    assert cand["decision"] == "select_candidate_experimental"
    assert abs(cand["candidate_skill"] - 0.05) < 1e-9
    assert abs(cand["candidate_mse"] - 250.0) < 1e-9
    assert data["continuous"]["latest_candidate"]["n_params"] == 79760
    by = {x["id"]: x for x in data["status"]["indicators"]}
    assert by["last_training"]["value"] == mod.fmt_dt(mod.parse_iso(cont_at)), "Ultimo training = data piu' recente (ciclo continuo)"
    assert "Ciclo continuo: ultimo train A" in by["last_training"]["detail"]
    assert "decisione select_candidate_experimental" in by["last_training"]["detail"]
    assert "skill +5.00%" in by["last_training"]["detail"]
    assert by["last_validation"]["value"] == mod.fmt_dt(mod.parse_iso(cont_at))
    assert "Ciclo continuo A" in by["last_validation"]["detail"]
    assert "skill +5.00%" in by["last_validation"]["detail"]
    assert "select_candidate_experimental" in by["last_validation"]["detail"]
    html = mod.render_page(data)
    assert 'id="a-continuous-card"' in html and 'id="a-continuous"' in html
    appjs = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    assert "Ciclo continuo: ultimo train A" in appjs and "renderContinuous" in appjs
    # errore ATTUALE (last_status=error) invece si vede
    st_path = root / "metrics" / "continuous" / "state.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    st["activities"]["train_nowcast"]["last_status"] = "error"
    write_json(st_path, st)
    data_err = mod.collect_all(root)
    assert data_err["summary"]["continuous"]["train_nowcast"]["error"].startswith("OverflowError")
    by_err = {x["id"]: x for x in data_err["status"]["indicators"]}
    assert "ultimo errore ciclo continuo" in by_err["engine_a"]["detail"]


def test_continuous_cycle_empty_root_is_tolerated(tmp_path):
    mod = load_build()
    data = mod.collect_all(tmp_path)
    assert data["summary"]["continuous"]["available"] is False
    assert data["continuous"]["latest_candidate"] is None
    assert data["status"]["count"] == 13


def vsum_ok(vs):
    return all(("lead_min" in l and "skill" in l and "mse_model_q2" in l) for l in vs["leads"])


def test_repo_html_sections_and_safety_strings():
    mod = load_build()
    data = mod.collect_all(ROOT)
    html = mod.render_page(data)
    for needle in ["panel-stato", "panel-panoramica", "panel-motore-a", "panel-italia", "panel-motore-b",
                   "panel-recorder", "panel-lab", "panel-revisione", "panel-archivio", "panel-ml", "panel-metodo",
                   "mode-simple", "mode-advanced", "SEMPLICE", "AVANZATA", "RESET", "EXPERIMENT LAB",
                   "NON CONCLUSIVO — CAMPIONI INSUFFICIENTI", "Stato MeteoRisk Next", "Revisione manuale",
                   "Archivio revisioni", "Machine Learning", "docs/DASHBOARD.md"]:
        assert needle in html, needle
    # 7 outcomes per engine present as static options
    for o in ["Previsione corretta", "Intensità sovrastimata", "Intensità sottostimata", "Posizione errata",
              "Fenomeno non previsto", "Precipitazione prevista ma non osservata", "Osservazione insufficiente",
              "Classe proposta corretta", "Classe errata", "Classe aggiuntiva", "Classe mancante",
              "UNKNOWN", "UNCERTAIN", "NOT_PRESENT"]:
        assert o in html, o
    low = html.lower()
    assert "supercella confermata" not in low
    assert "supercell confirmed" not in low
    # static only: no external scripts/styles, no network calls, no credentials
    assert not re.search(r"<script[^>]+\bsrc\s*=", html, re.I)
    assert not re.search(r"<link[^>]+href\s*=\s*[\"']https?://", html, re.I)
    for bad in ["fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon", "api.github.com", "github_pat_", "ghp_", "gho_"]:
        assert bad not in html, bad
    for m in re.finditer(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", html, re.S | re.I):
        attrs = m.group("attrs")
        assert "src=" not in attrs
        if "application/json" in attrs:
            json.loads(m.group("body"))
    # no form auto-submission / no GitHub write endpoints
    assert not re.search(r"<form[^>]+action=", html, re.I)
    assert "/git/blobs" not in html and "/git/refs" not in html
    # committed snapshot regenerated with the new sections
    committed = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    assert "panel-stato" in committed and "panel-lab" in committed and "mode-advanced" in committed
    cdata = json.loads((ROOT / "site" / "data.json").read_text(encoding="utf-8"))
    assert cdata.get("status", {}).get("count") == 13


# ---------------------------------------------------------------------------
# 3. colour/state classification logic (never green for training only)
# ---------------------------------------------------------------------------
def test_status_colors_classification(tmp_path):
    mod = load_build()
    # Engine A gate passed but active false -> yellow In validazione
    fixture_minimal(tmp_path / "a", active_a=False, gate_a=True)
    by = {x["id"]: x for x in mod.collect_all(tmp_path / "a")["status"]["indicators"]}
    assert by["engine_a"]["color"] == "yellow" and by["engine_a"]["state"] == "In validazione"
    assert by["engine_b"]["color"] == "yellow" and by["engine_b"]["state"] == "Non conclusivo"
    assert by["data_freshness"]["color"] == "green" and by["data_freshness"]["state"] == "Operativo"
    assert by["recorder"]["color"] == "green"
    assert by["live_shadow"]["color"] == "gray"  # manifest missing -> gray
    assert by["gates_tests"]["color"] == "yellow"
    # Engine A active + gate passed -> green Operativo; Engine B active + gate passed + >=10 events -> green
    fixture_minimal(tmp_path / "b", active_a=True, gate_a=True, active_b=True, gate_b=True, events=20)
    byb = {x["id"]: x for x in mod.collect_all(tmp_path / "b")["status"]["indicators"]}
    assert byb["engine_a"]["color"] == "green" and byb["engine_a"]["state"] == "Operativo"
    assert byb["engine_b"]["color"] == "green" and byb["engine_b"]["state"] == "Operativo"
    # explicit error markers -> red Errore
    fixture_minimal(tmp_path / "c", status_a="failed", recorder_errors=3)
    byc = {x["id"]: x for x in mod.collect_all(tmp_path / "c")["status"]["indicators"]}
    assert byc["engine_a"]["color"] == "red" and byc["engine_a"]["state"] == "Errore"
    assert byc["recorder"]["color"] == "red" and byc["recorder"]["state"] == "Errore"
    # stale freshness -> yellow Not conclusive (never green)
    idx = tmp_path / "c" / "data" / "radar_archive" / "index.json"
    d = json.loads(idx.read_text(encoding="utf-8"))
    d["freshness"]["state"] = "DELAYED"
    idx.write_text(json.dumps(d), encoding="utf-8")
    byc2 = {x["id"]: x for x in mod.collect_all(tmp_path / "c")["status"]["indicators"]}
    assert byc2["data_freshness"]["color"] == "yellow" and byc2["data_freshness"]["state"] == "Sperimentale"


# ---------------------------------------------------------------------------
# 4. tolerant scanning of new 3A/3B JSON files (unknown schemas)
# ---------------------------------------------------------------------------
def test_extra_files_scanning_is_tolerant_to_new_schemas(tmp_path):
    mod = load_build()
    write_json(tmp_path / "metrics" / "structure_ml_experiments.json", {
        "generated_at": "2026-12-31T12:00:00Z", "schema": "something-new",
        "experiments": [{"name": "logistic", "roc_auc": 0.81, "brier": 0.07}, {"name": "mlp", "roc_auc": 0.62}],
        "n_events": 12, "nested": {"deep": {"value": 3.5}}
    })
    write_json(tmp_path / "metrics" / "nowcast_ml_real_radar.json", {"generated_at": "2026-12-31T12:00:00Z", "model_version": "nowcast_ml-real", "status": "shadow_candidate", "skill": 0.05})
    write_json(tmp_path / "models" / "nowcast_ml" / "manifest_v2.json", {"model_version": "nowcast_ml-real", "sha256": "abc", "bytes": 10})
    write_json(tmp_path / "predictions" / "structure_ml" / "experiments.json", {"rows": [{"event": "e1", "auc": 0.9}]})
    (tmp_path / "metrics" / "structure_ml_broken.json").write_text("{oops", encoding="utf-8")
    data = mod.collect_all(tmp_path)
    files = {f["path"]: f for f in data["lab"]["extra_files"]}
    for p in ["metrics/structure_ml_experiments.json", "metrics/nowcast_ml_real_radar.json",
              "models/nowcast_ml/manifest_v2.json", "predictions/structure_ml/experiments.json",
              "metrics/structure_ml_broken.json"]:
        assert p in files, p
    assert files["metrics/structure_ml_experiments.json"]["available"] is True
    keys = [s["key"] for s in files["metrics/structure_ml_experiments.json"]["scalars"]]
    assert any("roc_auc" in k for k in keys) and any("n_events" in k for k in keys)
    assert files["models/nowcast_ml/manifest_v2.json"]["role"] == "manifest"
    assert files["metrics/structure_ml_broken.json"]["available"] is False
    # build with these unknown files does not crash and embeds the list
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(BUILD_PATH), "--root", str(tmp_path), "--out", str(out), "--quiet"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    d = json.loads((out / "data.json").read_text(encoding="utf-8"))
    assert any(f["path"] == "metrics/structure_ml_experiments.json" for f in d["lab"]["extra_files"])


# ---------------------------------------------------------------------------
# 5. missing targets + split separation displayed, never filled with zero
# ---------------------------------------------------------------------------
def test_datasets_missing_targets_and_splits_are_displayed(tmp_path):
    mod = load_build()
    write_json(tmp_path / "data" / "datasets" / "real_radar" / "manifest.json", {
        "created_at": now_z(), "phase": "2C/2D",
        "source": {"n_frames": 810, "n_days": 81, "first_slot_utc": "2026-05-21T10:35:00Z", "last_slot_utc": "2026-12-16T12:30:00Z"},
        "sequences": {"inputs_min": [-10, -5, 0], "leads_min": [5, 10], "tiles_per_issue": 6, "missing_target_never_zero": "missing stays missing"},
        "sample_counts": {"before_dedupe": 100, "after_dedupe": 90},
        "observed_per_lead_after_dedupe": {"5": {"observed_samples": 60, "missing_samples": 30}, "10": {"observed_samples": 30, "missing_samples": 60}},
        "split": {"method": "chronological", "params": {"val_frac": 0.15}, "n_events": 7,
                  "counts": {"REAL_RADAR_TRAIN": {"n_samples": 50, "n_days": 5}, "REAL_RADAR_VALIDATION": {"n_samples": 20, "n_days": 2},
                             "REAL_RADAR_TEST": {"n_samples": 20, "n_days": 2}}},
        "leakage_check": {"leakage": False, "n_days_shared": 0, "n_identical_pairs_cross_split": 0},
    })
    data = mod.collect_all(tmp_path)
    rr = data["lab"]["datasets"]["real_radar"]
    assert rr["available"] is True
    assert rr["observed_total"] == 90 and rr["missing_total"] == 90
    assert abs(rr["target_coverage"] - 0.5) < 1e-9
    assert rr["leakage"] is False
    assert rr["splits"]["REAL_RADAR_TEST"]["n_samples"] == 20
    assert rr["leads"][0]["missing_samples"] == 30
    assert "mancanti 90" in data["status"]["indicators"][9]["detail"]
    d = data["lab"]["models"]["models"]
    assert isinstance(d, list)


# ---------------------------------------------------------------------------
# 6. static generation constraints + pages workflow + no repo writes
# ---------------------------------------------------------------------------
def _hashes(paths):
    out = {}
    for base in paths:
        for p in sorted(base.rglob("*")):
            if p.is_file():
                out[p.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_build_is_read_only_and_stdlib_only(tmp_path):
    src = BUILD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= set(sys.stdlib_module_names) | {"__future__"}, imports
    for bad in ["urllib", "requests", "http.client", "socket", "subprocess", "os.system"]:
        assert bad not in imports, bad
    # build to tmp never touches repo files
    watched = [ROOT / "models", ROOT / "metrics", ROOT / "predictions", ROOT / "data"]
    before = _hashes(watched)
    out = tmp_path / "site_out"
    r = subprocess.run([sys.executable, str(BUILD_PATH), "--root", str(ROOT), "--out", str(out), "--quiet"],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-800:]
    assert _hashes(watched) == before
    assert (out / "index.html").is_file() and (out / "data.json").is_file()
    # no checkpoint/npz is ever written by the build
    assert not list(out.rglob("*.npz"))


def test_github_pages_workflow_compatibility():
    wf = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    for needed in ['"site/**"', '"metrics/**"', '"models/**"', '"data/**"', '"predictions/**"',
                   "python site/build.py --out _site", "upload-pages-artifact", "deploy-pages", "pages: write"]:
        assert needed in wf, needed
    scripts = ["site/app.js", "site/lab_logic.js", "site/lab_ui.js"]
    for rel in scripts:
        src = (ROOT / rel).read_text(encoding="utf-8")
        for bad in ["fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon", "navigator.sendBeacon", "api.github.com",
                    "github_pat_", "ghp_", "gho_"]:
            assert bad not in src, (rel, bad)
    # no token storage keys / credentials in site assets
    assets = "".join((ROOT / "site" / n).read_text(encoding="utf-8") for n in ["build.py", "app.js", "lab_logic.js", "lab_ui.js", "style.css"])
    assert not re.search(r"(github_pat_|ghp_|gho_)[A-Za-z0-9]", assets)
    assert "Authorization" not in assets


def test_node_syntax_and_logic_tests_available():
    node = None
    for cand in ("node", "node.exe"):
        try:
            r = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=20)
            if r.returncode == 0:
                node = cand
                break
        except (OSError, FileNotFoundError):
            continue
    if not node:
        pytest.skip("node non disponibile su questo host")
    for rel in ("site/app.js", "site/lab_logic.js", "site/lab_ui.js"):
        r = subprocess.run([node, "--check", str(ROOT / rel)], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, (rel, r.stderr[-500:])
