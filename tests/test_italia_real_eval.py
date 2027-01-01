# -*- coding: utf-8 -*-
"""Real 3A (REAL_RADAR experimental) Italy evaluation output + dashboard clarity tests.

Scope: verifies the committed evaluation documents (metrics/nowcast_ml_italia_real.json and
predictions/nowcast_ml/italia_case_real.json), their separation from the seed multi-lead
documents, and the multi-model Italia tab + sample caption built by site/build.py."""
import importlib.util
import json
from pathlib import Path

from engines.nowcast_ml import eval_italia as E

ROOT = Path(__file__).resolve().parents[1]
REAL_VERSION = "nowcast_ml_real-20261231T152909Z"
REAL_CKPT = "models/nowcast_ml/experimental/real_radar/%s/model.npz" % REAL_VERSION


def _load_build():
    spec = importlib.util.spec_from_file_location("mnext_build_italia_real", ROOT / "site" / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_real_italia_metrics_and_case_documents():
    mp = ROOT / "metrics" / "nowcast_ml_italia_real.json"
    cp = ROOT / "predictions" / "nowcast_ml" / "italia_case_real.json"
    seed_mp = ROOT / "metrics" / "nowcast_ml_italia.json"
    assert mp.exists() and cp.exists() and seed_mp.exists()
    doc = json.loads(mp.read_text(encoding="utf-8"))
    assert doc["model"]["model_version"] == REAL_VERSION
    assert doc["model"]["context_mode"] == "radar_orog_time"
    assert doc["excluded_leads"] == [50, 55]
    assert doc["model"]["version_matches_declared"] is True
    assert doc["model"]["sha_matches_declared"] is True
    assert doc["model"]["checkpoint"].endswith(REAL_CKPT)
    for per in ("val", "all81", "prod"):
        assert per in doc["periods"], per
        pdoc = doc["periods"][per]
        assert pdoc["n_days"] > 0
        leads = {l["lead_min"]: l for l in pdoc["leads"]}
        assert set(leads) == set(E.LEADS)
        for lead in (50, 55):
            assert leads[lead]["excluded"] is True
            assert leads[lead]["skill_vs_persistence"] is None
            assert leads[lead]["mse_model_q"] is None
        for lead in (5, 15, 30, 45, 60):
            assert leads[lead]["excluded"] is False
            assert leads[lead]["skill_vs_persistence"] is not None
    assert doc["periods"]["val"]["n_days"] == 16
    assert doc["periods"]["all81"]["n_days"] == 81
    pc = doc.get("production_comparison")
    assert pc and pc["n_slots_matched_orog_verified"] == 213
    assert len(pc["table"]) == 9
    assert pc["mean_csi_9cells"]["ml_italia"] is not None
    # split declaration: 53 train / 12 validation / 16 test days from the REAL_RADAR manifest
    split = doc.get("evaluation_split") or {}
    assert split.get("source") == "data/datasets/real_radar/manifest.json"
    by_split = {}
    for v in (split.get("by_day") or {}).values():
        by_split[v] = by_split.get(v, 0) + 1
    assert by_split == {"train": 53, "validation": 12, "test": 16}
    assert any("Lead +50 e +55 esclusi" in x for x in doc["limits"])
    assert any("Contesto del modello reale 3A" in x for x in doc["limits"])
    # case document (tile-mean q per lead, 12 lead arrays, excluded leads flagged)
    case = json.loads(cp.read_text(encoding="utf-8"))
    assert case["model_version"] == REAL_VERSION
    assert case["excluded_leads"] == [50, 55]
    assert case["tiles_ref"] == "metrics/nowcast_ml_italia_real.json tiles"
    assert len(case["pred_b64"]) == 12 and len(case["pred_b64"][0]) > 100
    # seed metrics untouched (still declares the seed model and its old payload)
    seed = json.loads(seed_mp.read_text(encoding="utf-8"))
    assert seed["model"]["model_version"] != REAL_VERSION
    assert "excluded_leads" not in seed


def test_site_build_exposes_both_models_and_clarity_texts():
    mod = _load_build()
    italia = mod.extract_italia(ROOT)
    assert italia["available"] is True
    keys = [m["key"] for m in italia["models"]]
    assert keys == ["seed", "real"]
    by = {m["key"]: m for m in italia["models"]}
    assert by["seed"]["available"] and by["real"]["available"]
    assert italia["default_model"] == "real" and italia["real_available"] is True
    assert by["real"]["excluded_leads"] == [50, 55]
    assert by["real"]["model"]["model_version"] == REAL_VERSION
    assert by["real"]["labels"]["val"] == "Test 16 gg REAL_RADAR (fuori training)"
    assert "val" in by["real"]["periods"] and "prod" in by["real"]["periods"]
    assert by["real"]["production_comparison"]["mean_csi_9cells"]["ml_italia"] is not None
    assert by["seed"]["production_comparison"]["mean_csi_9cells"]["ml_italia"] is not None
    # HTML clarity texts
    data = mod.collect_all(ROOT)
    html = mod.render_page(data)
    for needle in ("A cosa serve questa scheda",
                   "Risponde a:",
                   "verde = ML meglio della persistenza, rosso = peggio",
                   "Modelli valutati",
                   "it-model-select",
                   "Campioni di esempio (non l'intero dataset):",
                   "1.944 campioni",
                   "24 patch/giorno da 16×16 km ≈ 2% della terra italiana",
                   "2.610 tile",
                   "nowcast_ml-20261231T110149Z",
                   "NON</strong> dal modello multi-lead",
                   "modello reale 3A <code>nowcast_ml_real-20261231T152909Z</code>",
                   "Real 3A (20261231T152909Z)",
                   "Seed multi-lead (110156Z)"):
        assert needle in html, needle


def test_extract_italia_seed_only_reports_real_unavailable(tmp_path):
    mod = _load_build()
    (tmp_path / "metrics").mkdir()
    (tmp_path / "predictions" / "nowcast_ml").mkdir(parents=True)
    seed_doc = {"generated_at": "2026-12-31T13:12:39Z", "model": {"model_version": "seed"},
                "periods": {"val": {"label": "val", "leads": [], "n_days": 1, "n_issues": 1, "n_pixels": 1,
                                    "dates": []}},
                "maps": {}, "days": [], "limits": []}
    (tmp_path / "metrics" / "nowcast_ml_italia.json").write_text(json.dumps(seed_doc), encoding="utf-8")
    it = mod.extract_italia(tmp_path)
    assert it["available"] is True and it["default_model"] == "seed"
    assert it["real_available"] is False and it["seed_available"] is True
    by = {m["key"]: m for m in it["models"]}
    assert by["real"]["available"] is False
    assert mod.extract_italia(tmp_path / "nope")["available"] is False
    assert mod.extract_italia(tmp_path / "nope")["default_model"] is None
