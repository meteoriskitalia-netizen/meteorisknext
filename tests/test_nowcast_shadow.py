# -*- coding: utf-8 -*-
"""Fase 3A — test LIVE_SHADOW Motore A: store compatto, guardia previsione
prima del target, verifica differita, qualita'/maschera target, manifest."""
import base64
import datetime as dt
import json
import shutil
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from engines.nowcast_ml import multilead as ML
from engines.nowcast_ml import real_experiments as RE
from engines.nowcast_ml import real_shadow as RS
from src import radar_archive as RA
from src import shadow_eval as SE

ROOT = Path(__file__).resolve().parents[1]


def slot_ms(iso):
    return int(dt.datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


T0 = slot_ms("2026-12-31T15:20:00Z")
SLOT = 5 * 60 * 1000


def _grid(q, valid=None, fill=0):
    arr = np.full((1400, 1200), fill, np.uint8)
    m = np.ones((1400, 1200), bool)
    if valid is not None:
        m[:, :] = valid
    return {"q": arr, "valid": m}


def _make_root(tmp_path, usable=(5, 10, 60), version="ver-test"):
    root = Path(tmp_path)
    (root / "data" / "nowcast_ml").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "data" / "nowcast_ml" / "italia_grid.npz",
                    root / "data" / "nowcast_ml" / "italia_grid.npz")
    base = root / "models" / "nowcast_ml" / "experimental" / "real_radar"
    vdir = base / version
    vdir.mkdir(parents=True, exist_ok=True)
    model = ML.MultiLeadMLP(seed=1, hidden=(8, 4))
    # pesi deterministici piccoli (predizione vicina alla persistenza)
    for k in model.weights:
        model.weights[k] = (model.weights[k] * 0.0).astype(np.float32)
    ML.save_weights(vdir / "model.npz", model, metadata={"model_version": version, "status": "EXPERIMENTAL"})
    (vdir / "metadata.json").write_text(json.dumps({
        "model_version": version, "status": "EXPERIMENTAL", "level": 1, "active": False,
        "usable_leads_min": list(usable), "excluded_leads": [{"lead_min": 50}, {"lead_min": 55}],
    }), encoding="utf-8")
    (base / "index.json").write_text(json.dumps({
        "schema": "meteorisk-nowcast-ml-real-index-v1",
        "versions": [{"model_version": version, "checkpoint": str((vdir / "model.npz").relative_to(root)).replace("\\", "/"),
                      "status": "EXPERIMENTAL", "level": 1, "active": False}],
    }), encoding="utf-8")
    return root


def _ramp_frames(T_ms, valid_mask=None):
    """Frame sintetici con pioggia costante 40 q su tutta la griglia (o pattern)."""
    frames = {}
    for k, off in enumerate((-10, -5, 0)):
        fr = _grid(None)
        fr["q"][:] = np.uint8(40 + k * 5)
        if valid_mask is not None:
            fr["valid"] = valid_mask.copy()
        frames[T_ms + off * 60000] = fr
    return frames


def test_compact_record_decode_batch_and_legacy_compat(tmp_path):
    store = tmp_path / "shadow"
    arr = np.arange(256, dtype=np.uint8).reshape(16, 16)
    enc = SE.encode_q_grid(arr)
    assert np.array_equal(SE.decode_q_grid(enc), arr)
    with pytest.raises(SE.ShadowError):
        SE.encode_q_grid(np.zeros((5, 5), int))
    rec = {"issue_ms": T0, "lead_min": 10, "tile_id": 3, "r0": 16, "c0": 32,
           "model_version": "v1", "pred_q_zlib_b64": enc, "persist_q_zlib_b64": enc,
           "input_frame_ms": [T0 - 2 * SLOT, T0 - SLOT, T0], "recorded_at_ms": T0 + 60000,
           "issue_iso": "2026-12-31T15:20:00Z", "target_after_record": True, "source": "test"}
    r1 = SE.record_predictions_batch(store, [rec, rec])
    assert r1["added"] == 1 and r1["duplicates"] == 1
    r2 = SE.record_predictions_batch(store, [rec])
    assert r2["added"] == 0 and r2["duplicates"] == 1
    lines = (store / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["schema"] == SE.SCHEMA_PRED_COMPACT
    assert "pred_q" not in saved and saved["target_ms"] == T0 + 10 * 60000
    assert saved["input_frame_ms"] == [T0 - 2 * SLOT, T0 - SLOT, T0]
    assert saved["recorded_at_ms"] == T0 + 60000 and saved["target_after_record"] is True
    # forma storica (pred_q lista) ancora accettata e scritta nel formato storico
    legacy = {"issue_ms": T0, "lead_min": 15, "tile_id": 4, "r0": 0, "c0": 0, "model_version": "v1",
              "pred_q": arr.astype(int).tolist(), "persist_q": arr.astype(int).tolist()}
    out = SE.record_prediction(store, legacy)
    assert out["schema"] == SE.SCHEMA_PRED and isinstance(out["pred_q"], list)


def test_verify_compact_with_quality_mask_and_thresholds(tmp_path):
    store = tmp_path / "shadow"
    tile = np.full((16, 16), 40, int)
    enc = SE.encode_q_grid(tile)
    rec = {"issue_ms": T0, "lead_min": 10, "tile_id": 1, "r0": 100, "c0": 200, "model_version": "v1",
           "pred_q_zlib_b64": enc, "persist_q_zlib_b64": enc,
           "input_frame_ms": [T0 - 2 * SLOT, T0 - SLOT, T0], "recorded_at_ms": T0 + 30000,
           "issue_iso": "2026-12-31T15:20:00Z", "target_after_record": True}
    SE.record_predictions_batch(store, [rec])
    target_ms = T0 + 10 * 60000
    q = np.zeros((300, 300), np.uint8)
    q[100:116, 200:216] = 40
    q[105, 205] = 250          # pixel che sara' marcato invalido: deve essere escluso
    valid = np.ones((300, 300), bool)
    valid[105, 205] = False
    lookup = lambda ms: ({"q": q, "valid": valid} if ms == target_ms else None)
    s = SE.verify_pending(store, lookup)
    assert s["verified_new"] == 1 and s["pending_total"] == 0
    v = json.loads((store / "verified.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert v["n_valid_px"] == 255 and v["valid_frac"] == round(255 / 256.0, 4)
    assert v["mse_q2"] == 0.0 and v["mae_q"] == 0.0 and v["persistence_mse_q2"] == 0.0
    assert v["delta_mse_q2"] == 0.0
    assert v["target_quality"]["valid_px"] == 255 and v["target_quality"]["total_px"] == 256
    assert v["input_frame_ms"] == [T0 - 2 * SLOT, T0 - SLOT, T0]
    assert v["recorded_at_ms"] == T0 + 30000 and v["issue_iso"] == "2026-12-31T15:20:00Z"
    assert set(v["thresholds_mmh"].keys()) == {"0.5", "2.0", "5.0"}
    t05 = v["thresholds_mmh"]["0.5"]["model"]
    assert t05["pred_pos"] == 255 and t05["obs_pos"] == 255  # 40 q > soglia 0.5 mm/h (q~22.4)
    # seconda chiamata: nessun duplicato
    s2 = SE.verify_pending(store, lookup)
    assert s2["verified_new"] == 0 and s2["already_verified"] == 1


def test_record_issue_guard_prediction_before_target_and_manifest(tmp_path):
    root = _make_root(tmp_path)
    selected = RS.load_selected_model(root)
    assert selected["model_version"] == "ver-test" and selected["usable_leads_min"] == [5, 10, 60]
    store = root / "data" / "datasets" / "LIVE_SHADOW"
    frames = _ramp_frames(T0)
    # target +5 gia' osservato -> NON deve essere registrato (guardia)
    frames[T0 + 5 * 60000] = _grid(None); frames[T0 + 5 * 60000]["q"][:] = 60
    lookup = lambda ms: frames.get(int(ms))
    now_ms = T0 + 11 * 60000
    summ = RS.record_issue(root, store, selected, T0, lookup, now_ms, tiles=[0, 10])
    assert summ["status"] == "ok"
    assert summ["skipped_target_observed"] == 1
    assert summ["leads_recorded"] == [10, 60]
    assert summ["added"] == 2 * 2
    assert summ["leads_target_time_passed_but_frame_not_observed"] == 1   # +10 (T0+10 < now) non ancora osservato
    assert summ["leads_target_after_record_time"] == 1                     # +60 (T0+60 > now)
    recs = [json.loads(l) for l in (store / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 4
    for r in recs:
        assert r["model_version"] == "ver-test"
        assert r["input_frame_ms"] == [T0 - 2 * SLOT, T0 - SLOT, T0]
        assert r["recorded_at_ms"] == now_ms
        assert r["target_ms"] == r["issue_ms"] + r["lead_min"] * 60000
        assert "pred_q_zlib_b64" in r and "persist_q_zlib_b64" in r
    # idempotente
    summ2 = RS.record_issue(root, store, selected, T0, lookup, now_ms, tiles=[0, 10])
    assert summ2["added"] == 0 and summ2["duplicates"] == 4
    # nessun lead +5 registrato (target gia' visto)
    assert all(r["lead_min"] != 5 for r in recs)
    assert {r["lead_min"] for r in recs} == {10, 60}
    # verifica differita: prima arriva solo +10 -> 2 verificati, 2 pending; poi +60 -> tutti verificati
    t10 = _grid(None); t10["q"][:] = 55
    frames[T0 + 10 * 60000] = t10
    out = RS.run_shadow(root, store_dir=store, manifest_path=store / "manifest.json", record=False, verify=True,
                        now_ms=T0 + 20 * 60000, frame_lookup=lookup, selected=selected)
    assert out["verified"]["verified_new"] == 2 and out["verified"]["pending_total"] == 2
    t60 = _grid(None); t60["q"][:] = 55
    frames[T0 + 60 * 60000] = t60
    out2 = RS.run_shadow(root, store_dir=store, manifest_path=store / "manifest.json", record=False, verify=True,
                         now_ms=T0 + 70 * 60000, frame_lookup=lookup, selected=selected)
    assert out2["verified"]["verified_new"] == 2 and out2["verified"]["pending_total"] == 0
    man = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "active_shadow_predictions"
    assert man["counts"]["predictions_total"] == 4 and man["counts"]["verified_total"] == 4
    assert man["counts"]["pending_total"] == 0
    assert man["model_versions"] == ["ver-test"] and man["leads_recorded"] == [10, 60]
    # tutte le verifiche escludono pixel invalidi e riportano l'errore vs persistenza
    ver = [json.loads(l) for l in (store / "verified.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ver) == 4 and all(v["n_valid_px"] == 256 for v in ver)
    assert all("delta_mse_q2" in v and "thresholds_mmh" in v for v in ver)


def test_run_shadow_records_latest_slot_then_verifies(tmp_path):
    root = _make_root(tmp_path)
    selected = RS.load_selected_model(root)
    store = root / "data" / "datasets" / "LIVE_SHADOW"
    frames = _ramp_frames(T0)
    # slot precedente completo e slot successivo NON completo (non deve essere scelto)
    frames[T0 - SLOT] = frames[T0 - SLOT]  # gia' presente
    for off in (-15, -10, -5, 0):
        if T0 + off * 60000 not in frames:
            frames[T0 + off * 60000] = _grid(None)
    # slot futuro isolato (T0+15m): NON completo (mancano T-5 e T) -> non deve essere scelto
    frames[T0 + 3 * SLOT] = _grid(None)
    slots = {t: "frames/x.npz" for t in frames}
    lookup = lambda ms: frames.get(int(ms))
    now_ms = T0 + 11 * 60000
    out = RS.run_shadow(root, store_dir=store, manifest_path=store / "manifest.json",
                        record=True, verify=True, now_ms=now_ms, k_tiles=1, slots_index=slots,
                        frame_lookup=lookup, selected=selected)
    assert out["recorded"]["status"] == "ok" and out["recorded"]["slot_ms"] == T0
    assert out["recorded"]["added"] == 3                    # 1 tile x (5,10,60)
    assert out["recorded"]["leads_recorded"] == [5, 10, 60]
    assert out["verified"]["verified_new"] == 0 and out["verified"]["pending_total"] == 3
    man = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert man["counts"]["predictions_total"] == 3 and man["counts"]["verified_total"] == 0
    assert man["counts"]["pending_total"] == 3
    # arrivano i target: ora si verificano
    for lead in (5, 10, 60):
        fr = _grid(None); fr["q"][:] = 45
        frames[T0 + lead * 60000] = fr
    out2 = RS.run_shadow(root, store_dir=store, manifest_path=store / "manifest.json",
                         record=False, verify=True, now_ms=T0 + 70 * 60000, frame_lookup=lookup,
                         selected=selected)
    assert out2["verified"]["verified_new"] == 3 and out2["verified"]["pending_total"] == 0
    # run_shadow senza modello sperimentale -> nessun errore, nessuna scrittura
    empty = tmp_path / "empty_root"
    empty.mkdir()
    out3 = RS.run_shadow(empty, log=lambda m: None)
    assert out3["status"] == "no_experimental_model"


def test_manifest_index_and_archive_lookup(tmp_path):
    root = tmp_path / "r"
    mdir = root / "data" / "radar_archive" / "manifests"
    mdir.mkdir(parents=True)
    slots = {}
    for off, iso in ((-10, "2026-12-31T15:10:00Z"), (-5, "2026-12-31T15:15:00Z"),
                     (0, "2026-12-31T15:20:00Z"), (5, "2026-12-31T15:25:00Z")):
        ms = slot_ms(iso)
        slots[iso] = {"status": "ok", "slot_ms": ms, "frame_path": RA.frame_relpath(ms)}
    slots["2026-12-31T15:30:00Z"] = {"status": "error", "slot_ms": slot_ms("2026-12-31T15:30:00Z")}
    (mdir / "2026-12-31.json").write_text(json.dumps({"slots": slots}), encoding="utf-8")
    idx = RS.ManifestIndex(root)
    assert len(idx.slots) == 4
    assert idx.latest_issue_slot() == T0 + 5 * 60000   # T-10,T-5,T,T+5 tutti ok -> ultimo completo T+5

    # ArchiveFrameLookup: filtro sugli slot noti, decode frame, 404 -> None, 500 -> None con errore
    q = np.full((1400, 1200), 7, np.uint8)
    valid = np.ones((1400, 1200), bool)
    data = RA.encode_frame_bytes(q, valid, T0)
    calls = []

    class Resp:
        def __init__(self, b):
            self.b = b

        def read(self):
            return self.b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=30):
        url = req.full_url
        calls.append(url)
        if "T152000Z" in url:
            return Resp(data)
        if "T152500Z" in url:
            raise urllib.error.HTTPError(url, 500, "err", {}, None)
        raise urllib.error.HTTPError(url, 404, "nf", {}, None)

    lk = RS.ArchiveFrameLookup(slots={T0: RA.frame_relpath(T0), T0 + SLOT: RA.frame_relpath(T0 + SLOT)},
                               base_url="https://example.invalid/raw/", opener=opener, log=lambda m: None)
    fr = lk(T0)
    assert fr is not None and fr["q"].shape == (1400, 1200) and int(fr["q"][0, 0]) == 7
    assert lk(T0 - SLOT) is None and len(calls) == 1          # slot non noto: nessuna richiesta HTTP
    assert lk(T0 + SLOT) is None and lk.errors == 1           # 500: None, errore contato, non in cache
    n = len(calls)
    assert lk(T0 + 3 * SLOT) is None and len(calls) == n      # slot non noto -> nessuna richiesta
    assert lk(T0 + SLOT) is None and lk.errors == 2 and len(calls) == n + 1  # 500 non in cache: ritentato
    # slot noto con 404 -> None senza errore
    lk2 = RS.ArchiveFrameLookup(slots={T0 - SLOT: RA.frame_relpath(T0 - SLOT)},
                                base_url="https://example.invalid/raw/", opener=opener, log=lambda m: None)
    assert lk2(T0 - SLOT) is None and lk2.errors == 0


def test_select_shadow_tiles_deterministic_and_prune(tmp_path):
    a = RS.select_shadow_tiles(2610, 4, T0)
    b = RS.select_shadow_tiles(2610, 4, T0)
    c = RS.select_shadow_tiles(2610, 4, T0 + SLOT)
    assert a == b and len(set(a)) == 4 and a != c
    # prune_store rimuove le righe piu' vecchie di retention_days (predizioni e verificate)
    store = tmp_path / "store"
    store.mkdir()
    old = {"issue_ms": T0 - 40 * 86400 * 1000, "lead_min": 5, "tile_id": 1, "model_version": "v"}
    new = {"issue_ms": T0, "lead_min": 5, "tile_id": 1, "model_version": "v"}
    (store / "predictions.jsonl").write_text(json.dumps(old) + "\n" + json.dumps(new) + "\n", encoding="utf-8")
    (store / "verified.jsonl").write_text(json.dumps(old) + "\n" + json.dumps(new) + "\n", encoding="utf-8")
    removed = SE.prune_store(store, retention_days=30, now_ms=T0 + 60 * 1000)
    assert removed == 2
    assert len((store / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert json.loads((store / "verified.jsonl").read_text(encoding="utf-8").splitlines()[0])["issue_ms"] == T0


def test_load_selected_model_skips_missing_checkpoint(tmp_path):
    root = _make_root(tmp_path, version="ver-ok")
    base = root / "models" / "nowcast_ml" / "experimental" / "real_radar"
    idx = json.loads((base / "index.json").read_text(encoding="utf-8"))
    idx["versions"].append({"model_version": "ver-missing", "checkpoint": "models/nowcast_ml/experimental/real_radar/ver-missing/model.npz"})
    (base / "index.json").write_text(json.dumps(idx), encoding="utf-8")
    sel = RS.load_selected_model(root)
    assert sel is not None and sel["model_version"] == "ver-ok" and sel["status"] == "EXPERIMENTAL"
    shutil.rmtree(base / "ver-ok")
    assert RS.load_selected_model(root) is None
