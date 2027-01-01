# -*- coding: utf-8 -*-
"""Tests for complete full-territory metrics v2 (thresholds, FSS, bootstrap,
production comparison, validation epoch selection)."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from engines.nowcast_ml import full_metrics as FM, full_store as FS, full_territory as FT, multilead as ML

ROOT = Path(__file__).resolve().parents[1]
ROWS, COLS = 1400, 1200
PATCH = 16
N_TILES = 6600


def make_full_grid(path):
    r0 = np.repeat(np.arange(88, dtype=np.int16) * 16, 75)
    c0 = np.tile(np.arange(75, dtype=np.int16) * 16, 88)
    w = np.zeros((N_TILES, 256), np.uint8)
    land = np.zeros((N_TILES, 256), np.uint8)
    owned = np.zeros(N_TILES, np.uint16)
    land_cnt = np.zeros(N_TILES, np.uint16)
    for i in range(N_TILES):
        r, c = int(r0[i]), int(c0[i])
        hr = min(16, ROWS - r)
        wc = min(16, COLS - c)
        if hr <= 0 or wc <= 0:
            continue
        own = np.zeros((16, 16), np.uint8)
        own[:hr, :wc] = 1
        w[i] = own.ravel()
        owned[i] = int(own.sum())
        ct = i % 75
        if ct < 10:
            land[i] = own.ravel()
            land_cnt[i] = int(own.sum())
    orog = np.zeros((N_TILES, 6), np.float32)
    orog[:, 5] = land_cnt / np.maximum(owned, 1)
    np.savez_compressed(path, tile_r0=r0, tile_c0=c0,
                        tile_lat=np.zeros(N_TILES, np.float32), tile_lon=np.zeros(N_TILES, np.float32),
                        tile_w_packed=np.packbits(w, axis=1), tile_land_w_packed=np.packbits(land, axis=1),
                        tile_orog_raw=orog, tile_land_count=land_cnt, tile_owned_count=owned,
                        land_packed=np.packbits(land.reshape(88, 75, 16, 16).transpose(0, 2, 1, 3).reshape(-1)[:ROWS * COLS]),
                        shape=np.asarray([ROWS, COLS], np.int32))
    Path(path).with_suffix(".json").write_text(json.dumps({"schema": "test", "n_tiles": N_TILES}), encoding="utf-8")
    return path


def slot_ms(day, hh, mm):
    d = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(hours=hh, minutes=mm)
    return int(d.timestamp() * 1000)


def make_shard(path, day="2026-01-01", n_slots=12, valid_val=30, invalid_q=255, constant=True):
    ts = [slot_ms(day, 0, 5 * i) for i in range(n_slots)]
    q = np.zeros((n_slots, ROWS, COLS), np.uint8)
    valid = np.zeros((n_slots, ROWS, COLS), bool)
    for i in range(n_slots):
        v = np.zeros((ROWS, COLS), bool)
        v[:64, :64] = True
        val = valid_val if constant else (valid_val + 3 * i) % 200
        q[i][:64, :64] = val
        q[i][~v] = invalid_q
        valid[i] = v
    vp = np.packbits(valid.reshape(n_slots, -1), axis=1)
    np.savez_compressed(path, q=q, valid_packed=vp, slot_ms=np.asarray(ts, np.int64),
                        crop_r0=np.int16(0), crop_c0=np.int16(0), source=np.array("dpc_sri_1km"))
    return ts


def zero_model():
    zeros = {
        "W1": np.zeros((ML.IN_DIM, 32), np.float32), "b1": np.zeros(32, np.float32),
        "W2": np.zeros((32, 16), np.float32), "b2": np.zeros(16, np.float32),
        "W3": np.zeros((16, ML.OUT_DIM), np.float32), "b3": np.zeros(ML.OUT_DIM, np.float32),
    }
    return ML.MultiLeadMLP(weights=zeros, hidden=(32, 16))


def _root_and_shards(tmp_path, days=("2026-01-01", "2026-01-02"), n_slots=12, constant=False):
    root = tmp_path / "root"
    grid_path = root / "data" / "nowcast_ml" / "full_grid.npz"
    grid_path.parent.mkdir(parents=True)
    sh = tmp_path / "shards"
    sh.mkdir()
    day_split = {d: (0 if i == 0 else 2) for i, d in enumerate(days)}
    (root / "data" / "datasets" / "real_radar").mkdir(parents=True)
    (root / "data" / "datasets" / "real_radar" / "manifest.json").write_text(
        json.dumps({"split": {"day_split": day_split}}), encoding="utf-8")
    make_full_grid(grid_path)
    for d in days:
        make_shard(sh / ("%s.npz" % d), day=d, n_slots=n_slots, valid_val=30 if d == days[0] else 40,
                   constant=constant)
    return root, sh, grid_path


def test_fss_stats_maps_matches_multilead_fss_score():
    rng = np.random.default_rng(42)
    H, W = 32, 40
    p = (rng.random((H, W)) * 100).astype(np.float32)
    o = (rng.random((H, W)) * 100).astype(np.float32)
    pe = (rng.random((H, W)) * 100).astype(np.float32)
    vm = rng.random((H, W)) > 0.1
    land = rng.random((H, W)) > 0.5
    thr = (0.5, 2.0, 5.0)
    q = [float(ML.q_from_mmh(t)) for t in thr]
    scales = (1, 5)
    fr = FM.fss_stats_maps(p, o, pe, vm, land, q, scales)
    for sc, mask in (("all", vm), ("land", vm & land), ("sea", vm & (~land))):
        for ti, qt in enumerate(q):
            pb = p >= qt
            ob = o >= qt
            peb = pe >= qt
            for si, s in enumerate(scales):
                f_m = ML.fss_score(pb[None], ob[None], mask[None], s)
                f_p = ML.fss_score(peb[None], ob[None], mask[None], s)
                cm = 1 - fr[sc]["num_m"][ti, si] / fr[sc]["den_m"][ti, si] if fr[sc]["den_m"][ti, si] > 0 else None
                cp = 1 - fr[sc]["num_p"][ti, si] / fr[sc]["den_p"][ti, si] if fr[sc]["den_p"][ti, si] > 0 else None
                if f_m is None:
                    assert cm is None
                else:
                    assert round(f_m, 4) == round(cm, 4)
                if f_p is None:
                    assert cp is None
                else:
                    assert round(f_p, 4) == round(cp, 4)


def test_select_issues_times_stride_and_offset(tmp_path):
    root, sh, grid_path = _root_and_shards(tmp_path, days=("2026-01-01",), n_slots=12)
    shard = FS.DayShard(sh / "2026-01-01.npz")
    all_iss = shard.issues()
    assert len(all_iss) == 9
    sel = FM.select_issues(shard, stride=12, offset=0)
    assert len(sel) == 1 and FM.slot_hm(sel[0]["t_ms"]) == "00:10"
    sel_t = FM.select_issues(shard, issue_times=["00:10", "00:15", "23:55"])
    assert [FM.slot_hm(x["t_ms"]) for x in sel_t] == ["00:10", "00:15"]


def test_full_metrics_zero_model_equals_persistence_complete_keys(tmp_path):
    root, sh, grid_path = _root_and_shards(tmp_path, days=("2026-01-01", "2026-01-02"), n_slots=12)
    mp = root / "zero.npz"
    ML.save_weights(mp, zero_model(), metadata={"model_version": "zero-test"})
    doc, _, _ = FM.evaluate_days_v2(root, sh, grid_path, mp, ["2026-01-01", "2026-01-02"],
                                    stride=9, offset=0, per_slot=True, workers=1, log=None)
    assert doc["n_days"] == 2 and doc["n_issues"] == 2
    assert doc["thresholds_mmh"] == [0.5, 2.0, 5.0, 10.0, 20.0, 50.0]
    assert set(doc["aggregate"].keys()) == {"all", "land", "sea"}
    seen_events = False
    for lead in doc["leads"]:
        for sc in ("all", "land", "sea"):
            m = lead["scopes"][sc]
            if m["n_pixels"] == 0:
                continue
            for k in ("mse_model_q", "mse_persistence_q", "rmse_model_q", "mae_model_q", "bias_model_q",
                      "corr_model_obs", "corr_persistence_obs"):
                assert k in m
            assert m["mse_model_q"] == m["mse_persistence_q"]
            assert m["mae_model_q"] == m["mae_persistence_q"]
            assert m["bias_model_q"] == m["bias_persistence_q"]
            assert abs(m["skill_vs_persistence"] or 0.0) < 1e-9
            for tk, th in m["thresholds"].items():
                for f in ("hits", "misses", "false_alarms", "csi", "pod", "far", "precision", "recall", "f1"):
                    assert th["model"][f] == th["persistence"][f], (tk, f)
                sc_m = th["model"]
                if sc_m["observed_events"] > 0:
                    seen_events = True
                    assert sc_m["pod"] is not None and sc_m["recall"] == sc_m["pod"]
                else:
                    assert sc_m["pod"] is None and sc_m["recall"] is None
                if sc_m["f1"] is not None and sc_m["precision"] is not None and sc_m["recall"] is not None:
                    pr = sc_m["precision"] * sc_m["recall"]
                    if sc_m["precision"] + sc_m["recall"] > 0:
                        assert abs(sc_m["f1"] - 2 * pr / (sc_m["precision"] + sc_m["recall"])) < 1e-3
            assert "fss" in m and "5" in m["fss"]["0.5"]
    assert seen_events
    a = doc["aggregate"]["all"]
    assert set(["mse_model_q_mean_leads", "rmse_model_q_mean_leads", "mae_model_q_mean_leads",
                "bias_model_q_mean_leads", "corr_model_obs_mean_leads", "thresholds", "fss"]).issubset(a.keys())
    for tk in ("0.5", "2.0", "5.0", "10.0", "20.0", "50.0"):
        assert tk in a["thresholds"]
        for f in ("csi_mean_leads", "pod_mean_leads", "far_mean_leads", "precision_mean_leads",
                  "recall_mean_leads", "f1_mean_leads"):
            assert f in a["thresholds"][tk]["model"], (tk, f)
        for f in ("n_leads_evaluable_csi", "n_leads_with_observed_events", "gap_note"):
            assert f in a["thresholds"][tk], (tk, f)
    boot = doc["bootstrap"]
    assert boot["unit"] == "day" and boot["n_days"] == 2 and boot["n_boot"] == FM.BOOT_N
    assert "event_bootstrap" in boot
    for sc in ("all", "land", "sea"):
        bs = boot["scopes"][sc]
        assert "skill_mean_leads" in bs and "delta_mse_q_mean_leads" in bs and "per_lead" in bs
        assert "csi_mean_leads_delta_model_minus_persistence_by_threshold" in bs
        assert "5" in bs["per_lead"] and "delta_mse_q" in bs["per_lead"]["5"]
        assert "0.5" in bs["per_lead"]["5"]["csi_delta_model_minus_persistence"]
    assert "2026-01-01T00:10:00Z" in doc["slot_counts"]
    slot = doc["slot_counts"]["2026-01-01T00:10:00Z"]
    assert "5" in slot and "0.5" in slot["5"] and "all" in slot["5"]["0.5"]
    # JSON-serializable without NaN/inf
    out = tmp_path / "doc.json"
    FM.write_json(out, doc)
    reloaded = json.loads(out.read_text(encoding="utf-8"))
    assert reloaded["n_issues"] == 2


def test_full_metrics_missing_issue_time_declared(tmp_path):
    root, sh, grid_path = _root_and_shards(tmp_path, days=("2026-01-01",), n_slots=12)
    mp = root / "zero.npz"
    ML.save_weights(mp, zero_model(), metadata={"model_version": "zero-test"})
    doc, _, _ = FM.evaluate_days_v2(root, sh, grid_path, mp, ["2026-01-01"],
                                    issue_times_by_day={"2026-01-01": ["00:10", "03:00"]}, workers=1, log=None)
    assert doc["n_issues"] == 1
    assert doc["missing_issue_times"] == 1


def test_production_comparison_matches_only_verified_slots(tmp_path):
    slots = ["2026-12-24T08:00:00Z", "2026-12-24T08:05:00Z"]
    leads = ["15", "30", "60"]
    thrs = ["0.5", "2.0", "5.0"]
    slot_counts = {}
    for i, s in enumerate(slots):
        slot_counts[s] = {}
        for l in leads:
            slot_counts[s][l] = {}
            for t in thrs:
                # 10 hits, 2 misses, 3 FA (model), 8/4/5 persistence for each scope
                slot_counts[s][l][t] = {
                    "all": [10 * (i + 1), 2, 3, 8, 4, 5],
                    "land": [5, 1, 1, 4, 2, 2],
                    "sea": [5 * (i + 1), 1, 2, 4, 2, 3],
                }
    prod_doc = {
        "thresholds_mmh": [0.5, 2.0, 5.0],
        "leads": [{"lead_min": 15, "scopes": {"all": {"mse_model_q": 10.0, "mse_persistence_q": 11.0, "skill_vs_persistence": 0.090909},
                                              "land": {"mse_model_q": 9.0, "mse_persistence_q": 10.0, "skill_vs_persistence": 0.1},
                                              "sea": {"mse_model_q": 10.5, "mse_persistence_q": 11.5, "skill_vs_persistence": 0.086957}}},
                 {"lead_min": 30, "scopes": {"all": {"mse_model_q": 12.0, "mse_persistence_q": 12.5, "skill_vs_persistence": 0.04},
                                              "land": {"mse_model_q": 11.0, "mse_persistence_q": 11.5, "skill_vs_persistence": 0.043},
                                              "sea": {"mse_model_q": 12.5, "mse_persistence_q": 13.0, "skill_vs_persistence": 0.038}}},
                 {"lead_min": 60, "scopes": {"all": {"mse_model_q": 20.0, "mse_persistence_q": 21.0, "skill_vs_persistence": 0.047619},
                                              "land": {"mse_model_q": 19.0, "mse_persistence_q": 20.0, "skill_vs_persistence": 0.05},
                                              "sea": {"mse_model_q": 20.5, "mse_persistence_q": 21.5, "skill_vs_persistence": 0.046512}}}],
        "slot_counts": slot_counts,
    }
    rows = []
    # only slot0 has a verified orog row set; slot1 is not_informative (must be excluded)
    for v in ("orog", "no_orog"):
        for l in leads:
            for t in thrs:
                rows.append({"source_slot": slots[0], "variant": v, "status": "verified", "lead_min": int(l),
                             "threshold_mmh": float(t), "hits": 20, "misses": 5, "false_alarms": 7,
                             "hits_persistenza": 15, "misses_persistenza": 8, "false_alarms_persistenza": 9})
        for l in leads:
            for t in thrs:
                rows.append({"source_slot": slots[1], "variant": v, "status": "not_informative", "lead_min": int(l),
                             "threshold_mmh": float(t), "hits": 99, "misses": 99, "false_alarms": 99,
                             "hits_persistenza": 99, "misses_persistenza": 99, "false_alarms_persistenza": 99})
    ver = tmp_path / "verification.json"
    ver.write_text(json.dumps({"series": {"generated_at": "2026-12-30T22:00:00Z", "rows": rows}}), encoding="utf-8")
    cmp_doc = FM.build_production_comparison(prod_doc, ver)
    assert cmp_doc["n_slots_in_full2_eval"] == 2
    assert cmp_doc["n_slots_matched_orog_verified"] == 1
    assert cmp_doc["n_rows_used"] == 2 * 9
    assert cmp_doc["v2_mse_available"] is False
    assert "full2_all" in cmp_doc["mean_csi_9cells"] and "v2_orog" in cmp_doc["mean_csi_9cells"]
    row = cmp_doc["table"][0]
    # our full2 pool uses only slot0 (not slot1): 10 hits / 2 misses / 3 FA
    assert row["full2_all"]["hits"] == 10 and row["full2_all"]["misses"] == 2 and row["full2_all"]["false_alarms"] == 3
    assert row["full2_all"]["n_slots_used"] == 1
    assert row["v2_orog"]["hits"] == 20 and row["v2_orog"]["misses"] == 5
    assert round(row["v2_orog"]["csi"], 4) == round(20 / 32, 4)
    assert cmp_doc["mse_by_lead"]["15"]["all"]["mse_model_q"] == 10.0


def test_pick_best_epoch_and_summary():
    recs = [
        {"epoch": 1, "validation": {"skill_mean_leads_all": 0.10}},
        {"epoch": 2, "validation": {"skill_mean_leads_all": 0.20}},
        {"epoch": 3, "validation": {"skill_mean_leads_all": 0.20}},
        {"epoch": 4, "validation": {"skill_mean_leads_all": None}},
    ]
    assert FT.pick_best_epoch(recs)["epoch"] == 2  # earliest on tie
    assert FT.pick_best_epoch([{"epoch": 1, "validation": {}}]) is None
    res = {"n_days": 12, "n_issues": 36, "elapsed_s": 12.3,
           "aggregate": {"all": {"skill_mean_leads": 0.05, "mse_model_q_mean_leads": 10.0,
                                 "mse_persistence_q_mean_leads": 10.5, "mae_model_q_mean_leads": 1.0,
                                 "mae_persistence_q_mean_leads": 1.1, "csi_mean_leads": {}},
                         "land": {"skill_mean_leads": 0.08}, "sea": {"skill_mean_leads": 0.03}},
           "leads": [{"lead_min": 5, "all": {"skill_vs_persistence": 0.01}}]}
    comp = FT.summarize_eval_compact(res)
    assert comp["skill_mean_leads_all"] == 0.05 and comp["skill_mean_leads_land"] == 0.08
    assert comp["skill_mean_leads_sea"] == 0.03 and comp["leads_skill_all"] == [[5, 0.01]]


def test_train_full_epoch_callback_snapshots_and_selection(tmp_path):
    root, sh, grid_path = _root_and_shards(tmp_path, days=("2026-01-01", "2026-01-02"), n_slots=12)
    snaps = tmp_path / "snaps"
    calls = []

    def cb(ep, model, rec):
        calls.append(ep)
        return {"n_days": 1, "n_issues": 1, "eval_elapsed_s": 0.0,
                "skill_mean_leads_all": 0.01 * ep,
                "skill_mean_leads_land": None, "skill_mean_leads_sea": None,
                "scopes": {"all": {"mse_model_q_mean_leads": 1.0, "mse_persistence_q_mean_leads": 1.0}},
                "leads_skill_all": []}

    model, info = FT.train_full(str(root), str(sh), grid_path, ["2026-01-01"], epochs=2,
                                batch_tiles=8, seed=7, snapshot_dir=str(snaps), epoch_callback=cb, log=None)
    assert calls == [1, 2]
    assert len(info["epochs"]) == 2
    assert info["epochs"][0]["validation"]["skill_mean_leads_all"] == 0.01
    assert info["best_validation_epoch"] == 2
    assert info["val_selection_metric"] == "val_skill_mean_leads_all"
    files = sorted(p.name for p in snaps.glob("*.npz"))
    assert files == ["epoch_01.npz", "epoch_02.npz"]
    for e, fn in zip(info["epochs"], files):
        assert e["snapshot_file"] == fn and e["snapshot_sha256"] == FS.sha256_file(snaps / fn)
    loaded, _ = ML.load_weights(snaps / "epoch_02.npz")
    assert loaded.weights["W1"].shape == model.weights["W1"].shape


def test_cli_select_on_val_saves_immutable_experimental_checkpoint(tmp_path):
    root, sh, grid_path = _root_and_shards(tmp_path, days=("2026-01-01", "2026-01-02"), n_slots=12)
    (root / "data" / "datasets" / "real_radar" / "manifest.json").write_text(
        json.dumps({"split": {"day_split": {"2026-01-01": 0, "2026-01-02": 1}}}), encoding="utf-8")
    snaps = tmp_path / "snaps"
    rc = FT.main(["train", "--root", str(root), "--shards-dir", str(sh),
                  "--grid", "data/nowcast_ml/full_grid.npz", "--epochs", "2",
                  "--batch-tiles", "8", "--lr", "0.001", "--select-on-val",
                  "--val-stride", "12", "--snapshot-dir", str(snaps),
                  "--version", "nowcast_ml_full-selftest", "--save"])
    assert rc == 0
    vdir = root / "models" / "nowcast_ml" / "experimental" / "full_territory" / "nowcast_ml_full-selftest"
    meta = json.loads((vdir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "EXPERIMENTAL" and meta["active"] is False and meta["promoted"] is False
    assert meta["test_used_for_selection"] is False
    sel = meta["selection"]
    assert sel["selection_split"] == "val" and sel["test_used_for_selection"] is False
    assert sel["selected_epoch"] in (1, 2)
    assert len(sel["curve"]) == 2
    assert sel["no_lr_schedule"] is True and sel["no_early_stopping"] is True
    for row in sel["curve"]:
        assert "val_skill_mean_leads_all" in row and "epoch_elapsed_s" in row
        assert row["snapshot_sha256"] == FS.sha256_file(snaps / ("epoch_%02d.npz" % row["epoch"]))
    ckpt = vdir / "model.npz"
    assert FS.sha256_file(ckpt) == meta["checkpoint_sha256"]
    idx = json.loads((root / "models" / "nowcast_ml" / "experimental" / "full_territory" / "index.json").read_text(encoding="utf-8"))
    assert idx["versions"][0]["model_version"] == "nowcast_ml_full-selftest"
    trfile = root / "metrics" / "nowcast_ml_full" / "nowcast_ml_full-selftest.json"
    tr = json.loads(trfile.read_text(encoding="utf-8"))
    assert tr["selection"]["selected_epoch"] == sel["selected_epoch"]
    assert not (root / "models" / "nowcast_ml" / "promotions.jsonl").exists()
