# -*- coding: utf-8 -*-
"""Fase 2D — test LIVE_SHADOW: registrazione previsioni, abbinamento al target
osservato, target mancante mai zero, nessun duplicato."""
import json

import numpy as np
import pytest

from src import shadow_eval as SE


def pred_record(**kw):
    rec = {
        "issue_ms": 1798700000000,
        "lead_min": 15,
        "tile_id": 7,
        "r0": 10,
        "c0": 20,
        "model_version": "test-v1",
        "pred_q": np.full((16, 16), 30, int).tolist(),
        "persist_q": np.full((16, 16), 10, int).tolist(),
    }
    rec.update(kw)
    return rec


def test_record_prediction_validation_and_dedup(tmp_path):
    store = tmp_path / "shadow"
    rec = SE.record_prediction(store, pred_record())
    assert rec["schema"] == SE.SCHEMA_PRED
    assert len((store / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    # stesso record -> non duplica
    SE.record_prediction(store, pred_record())
    assert len((store / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    # lead non valido
    with pytest.raises(SE.ShadowError):
        SE.record_prediction(store, pred_record(lead_min=7))
    # forma sbagliata
    with pytest.raises(SE.ShadowError):
        SE.record_prediction(store, pred_record(pred_q=[[0] * 5] * 5))
    # campo mancante
    bad = pred_record()
    del bad["model_version"]
    with pytest.raises(SE.ShadowError):
        SE.record_prediction(store, bad)
    # valore fuori 0..255
    with pytest.raises(SE.ShadowError):
        SE.record_prediction(store, pred_record(tile_id=8, pred_q=np.full((16, 16), 300, int).tolist()))


def test_verify_pending_pairs_with_observed_target_only(tmp_path):
    store = tmp_path / "shadow"
    issue = 1798700000000
    rec = pred_record(issue_ms=issue, lead_min=15, r0=0, c0=0)
    SE.record_prediction(store, rec)
    target_ms = issue + 15 * 60 * 1000
    # target non osservato -> resta pending, nessun record verificato
    s0 = SE.verify_pending(store, lambda ms: None)
    assert s0["verified_new"] == 0 and s0["pending_missing_target"] == 1
    assert not (store / "verified.jsonl").exists()
    # target osservato ma tile tutto invalido -> pending_no_valid_pixels, nessuna metrica inventata
    q = np.zeros((64, 64), np.uint8)
    valid = np.zeros((64, 64), bool)
    s1 = SE.verify_pending(store, lambda ms: {"q": q, "valid": valid} if ms == target_ms else None)
    assert s1["verified_new"] == 0 and s1["pending_no_valid_pixels"] == 1
    # target osservato con alcuni pixel invalidi: metriche solo sui pixel validi
    obs = np.full((64, 64), 20, np.uint8)
    obs[0, 0] = 250      # pixel invalido: deve essere escluso
    valid2 = np.ones((64, 64), bool)
    valid2[0, 0] = False
    s2 = SE.verify_pending(store, lambda ms: {"q": obs, "valid": valid2} if ms == target_ms else None)
    assert s2["verified_new"] == 1 and s2["pending_total"] == 0
    lines = (store / "verified.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    v = json.loads(lines[0])
    assert v["schema"] == SE.SCHEMA_VER
    assert v["n_valid_px"] == 255
    assert v["mse_q2"] == 100.0        # (30-20)^2
    assert v["mae_q"] == 10.0
    assert v["persistence_mse_q2"] == 100.0  # (10-20)^2
    assert v["delta_mse_q2"] == 0.0
    # seconda chiamata: nessun duplicato
    s3 = SE.verify_pending(store, lambda ms: {"q": obs, "valid": valid2})
    assert s3["verified_new"] == 0 and s3["already_verified"] == 1
    assert len((store / "verified.jsonl").read_text(encoding="utf-8").splitlines()) == 1
