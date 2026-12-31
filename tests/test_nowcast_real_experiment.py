# -*- coding: utf-8 -*-
"""Fase 3A — test Motore A su REAL_RADAR: lead utilizzabili, target mancanti mai zero,
maschera di validita', metriche, advezione, varianti di sbilanciamento,
checkpoint immutabile, nessuna promozione automatica, test valutato una volta."""
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from engines.nowcast_ml import checkpoint_guard as CG
from engines.nowcast_ml import features as F
from engines.nowcast_ml import model as LM
from engines.nowcast_ml import multilead as ML
from engines.nowcast_ml import real_experiments as RE

ROOT = Path(__file__).resolve().parents[1]
OBS_LEADS = [0, 1, 2, 5, 11]  # +5,+10,+15,+30,+60; +50/+55 (idx 9,10) mai osservati


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _split_arrays(n_days, samples_per_day, seed, observed=OBS_LEADS, base_date=dt.date(2026, 5, 1)):
    rng = np.random.default_rng(seed)
    n = n_days * samples_per_day
    X = np.zeros((n, 3, 16, 16), np.uint8)
    Y = np.zeros((n, 12, 16, 16), np.uint8)
    VALID = np.zeros((n, 15, 16, 16), np.uint8)
    LO = np.zeros((n, 12), np.uint8)
    days, tms, tids, iss = [], [], [], []
    for di in range(n_days):
        day = base_date + dt.timedelta(days=2 * di)  # giorni non contigui -> eventi distinti
        dstr = day.isoformat()
        for si in range(samples_per_day):
            i = di * samples_per_day + si
            ts = int(dt.datetime(day.year, day.month, day.day, 10, 45, tzinfo=dt.timezone.utc).timestamp() * 1000) + si * 5 * 60000
            days.append(dstr)
            tms.append(ts)
            tids.append(si % 6)
            iss.append(si)
            # blob in movimento nei 3 frame di input
            for k in range(3):
                X[i, k, 4 + k + si % 3:8 + k + si % 3, 5 + k:9 + k] = np.uint8(60 + 70 * k + 10 * (si % 3))
            valid_in = np.ones((3, 16, 16), np.uint8)
            for k in range(3):
                valid_in[k, 14:16, 14:16] = 0
                X[i, k, 14:16, 14:16] = 0
            VALID[i, :3] = valid_in
            for li in observed:
                vt = np.ones((16, 16), np.uint8)
                vt[0, 0] = 0                       # pixel target invalido
                y = np.zeros((16, 16), np.uint8)
                shift = li + 1
                rr = (4 + shift + si % 3) % 13
                cc = (5 + shift) % 13
                y[rr:rr + 3, cc:cc + 3] = 80
                if li == 0 and si % 2 == 0:
                    y[10:12, 2:6] = 120
                y[vt == 0] = 0
                Y[i, li] = y
                VALID[i, 3 + li] = vt
                LO[i, li] = 1
    arrs = {
        "X": X, "Y": Y, "VALID": VALID, "LEAD_OBSERVED": LO,
        "day": np.asarray(days, dtype="<U10"),
        "time_ms": np.asarray(tms, np.int64),
        "tile_id": np.asarray(tids, np.int16),
        "issue_idx": np.asarray(iss, np.uint8),
        "split": np.zeros(n, np.uint8),
    }
    return arrs


def make_tiny_root(tmp_path):
    root = Path(tmp_path)
    (root / "data" / "datasets" / "real_radar").mkdir(parents=True)
    (root / "data" / "nowcast_ml").mkdir(parents=True)
    (root / "models" / "nowcast_ml").mkdir(parents=True)
    shutil.copyfile(ROOT / "data" / "nowcast_ml" / "italia_grid.npz",
                    root / "data" / "nowcast_ml" / "italia_grid.npz")
    for name, nd, spd, sd, bd in (
        ("TRAIN", 6, 4, 11, dt.date(2026, 5, 1)),
        ("VALIDATION", 4, 4, 12, dt.date(2026, 9, 1)),
        ("TEST", 3, 4, 13, dt.date(2026, 12, 1)),
    ):
        arrs = _split_arrays(nd, spd, sd, base_date=bd)
        np.savez_compressed(root / "data" / "datasets" / "real_radar" / ("REAL_RADAR_%s.npz" % name), **arrs)
    manifest = {
        "schema": "meteorisk-real-radar-dataset-v1", "created_at": "2026-01-01T00:00:00Z",
        "leakage_check": {"n_days_shared": 0, "n_identical_pairs_cross_split_nonzero": 0,
                          "leakage": False},
        "sets": {"REAL_RADAR_TRAIN": "REAL_RADAR_TRAIN.npz"},
    }
    (root / "data" / "datasets" / "real_radar" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # modelli seed minimi (esistenti, da NON toccare)
    legacy = LM.NowcastMLP(seed=1, hidden=(8, 4))
    LM.save_weights(root / "models" / "nowcast_ml" / "latest.npz", legacy,
                    metadata={"model_version": "legacy-test"})
    seed_ml = ML.MultiLeadMLP(seed=2, hidden=(8, 4))
    ML.save_weights(root / "models" / "nowcast_ml" / "multilead.npz", seed_ml,
                    metadata={"model_version": "seed-test"})
    return root


def test_usable_leads_and_missing_targets_never_zero(tmp_path):
    root = make_tiny_root(tmp_path)
    tr = RE.load_split(root, "TRAIN")
    va = RE.load_split(root, "VALIDATION")
    usable, excluded = RE.usable_leads(tr, va)
    assert usable == OBS_LEADS
    assert sorted(e["lead_min"] for e in excluded) == [20, 25, 35, 40, 45, 50, 55]
    ex50 = [e for e in excluded if e["lead_min"] == 50][0]
    assert "no_observed_targets_in_train" in ex50["reason"]
    # mask lead non osservato (idx 9 = +50): VALID target tutto 0, LEAD_OBSERVED 0
    assert np.all(tr["VALID"][:, 3 + 9] == 0) and np.all(tr["LEAD_OBSERVED"][:, 9] == 0)
    # maschera combinata: input valid & target valid & lead osservato & lead utilizzabile
    v4 = RE.valid_mask_4d(tr, usable)
    assert v4.shape == (len(tr["X"]), 12, 16, 16)
    assert not v4[:, 9].any()                       # lead escluso: nessun pixel valido
    assert np.all(v4[:, :, 0, 0] == 0)              # target invalido in (0,0)
    assert np.all(v4[:, :, 14:16, 14:16] == 0)      # input invalido
    # pesi di training: 0 su lead esclusi / pixel invalidi / target mancanti
    w = RE.build_training_weights(tr, usable, "no_correction").reshape(len(tr["X"]), 12, 256)
    assert np.all(w[:, 9, :] == 0.0)
    assert np.all(w[:, :, 0] == 0.0)                # pixel (0,0) invalido nel target
    assert np.all(w[:, 0, 14 * 16 + 14] == 0.0)     # pixel input invalido
    assert np.all(w[:, 0, 5] > 0.0)                 # pixel valido
    # i target mancanti non sono mai trasformati in zero pioggia: Y=0 con VALID=0 e peso 0
    assert np.all(w[:, 9, :] == 0.0)
    assert np.all(tr["Y"][:, 9] == 0)


def test_evaluate_real_masks_invalid_and_undefined_thresholds():
    n = 1
    X = np.zeros((n, 3, 16, 16), np.uint8)
    Y = np.zeros((n, 12, 16, 16), np.uint8)
    VALID = np.zeros((n, 15, 16, 16), np.uint8)
    LO = np.zeros((n, 12), np.uint8)
    VALID[0, :3] = 1
    VALID[0, 3] = 1
    VALID[0, 3, 15, 15] = 0                         # pixel target invalido (valore sentinella)
    Y[0, 0, 15, 15] = 100                           # non deve essere conteggiato
    Y[0, 0, 0:2, 0:5] = 100                         # 10 pixel osservati bagnati (>=0.5 mm/h)
    LO[0, 0] = 1
    ds = {"X": X, "Y": Y, "VALID": VALID, "LEAD_OBSERVED": LO,
          "day": np.asarray(["2026-12-01"]), "time_ms": np.asarray([0], np.int64),
          "tile_id": np.asarray([0], np.int16), "issue_idx": np.asarray([0], np.uint8)}
    pred = np.zeros((n, 12, 16, 16), np.float32)
    pred[0, 0, 0, 0:5] = 80                         # 5 hit
    pred[0, 0, 1, 0] = 80                           # 1 hit (tot 6)
    pred[0, 0, 3:5, 0:2] = 80                       # 4 falsi allarmi
    pred[0, 0, 15, 15] = 250                        # pixel invalido: ignorato
    ev = RE.evaluate_real(pred, ds, [0], split_name="test", bootstrap=True, detailed=True, n_boot=20)
    l0 = ev["leads"][0]
    assert l0["status"] == "ok"
    # MSE solo sui 255 pixel validi: 6*(80-100)^2 + 4*(0-100)^2 + 4*(80-0)^2
    exp_mse = (6 * 20.0 ** 2 + 4 * 100.0 ** 2 + 4 * 80.0 ** 2) / 255.0
    assert abs(l0["mse_model_q"] - round(exp_mse, 4)) < 1e-4
    t05 = l0["thresholds"]["0.5"]["model"]
    assert (t05["hits"], t05["misses"], t05["false_alarms"], t05["correct_negatives"]) == (6, 4, 4, 241)
    assert t05["pod"] == 0.6 and t05["far"] == 0.4 and t05["precision"] == 0.6 and t05["f1"] == 0.6
    assert t05["csi"] == round(6 / 14, 4)
    # soglia 50 mm/h: nessun evento osservato ne' previsto -> None (n.d.), mai 0 inventato
    t50 = l0["thresholds"]["50.0"]["model"]
    assert t50["obs_pos"] == 0 and t50["hits"] == 0 and t50["pod"] is None and t50["csi"] is None
    assert l0["thresholds"]["50.0"]["note"] == "no_observed_events_above_threshold_in_split"
    # lead non utilizzabili: not_trainable, nessuna metrica
    assert ev["leads"][9]["status"] == "not_trainable"
    assert ev["leads"][10]["status"] == "not_trainable"
    assert ev["leads"][1]["status"] == "not_trainable"
    # regimi: l'unico campione ha max 100 q (>5 mm/h) -> intenso
    reg = l0["regimes"]
    assert reg["intense"]["n_samples"] == 1 and reg["dry"]["n_samples"] == 0
    assert reg["intense"]["n_px_valid"] == 255
    # celle: blocco 2x5 osservato (1 componente) vs 6 hit connessi + 2x2 falsi allarmi (2 componenti)
    cells = l0["cells"]
    assert cells["n_obs_wet_samples"] == 1 and cells["n_both_wet_samples"] == 1
    assert cells["obs_components_per_wet_sample"]["mean"] == 1.0
    assert cells["pred_components_per_both_wet_sample"]["mean"] == 2.0
    assert cells["area_ratio_pred_over_obs"]["mean"] == 1.0
    assert cells["intensity_bias_wet_q"]["mean"] == round((6 * -20 + 4 * -100) / 10.0, 4)
    # bootstrap presente (giorno ed evento)
    assert "bootstrap_vs_persistence" in l0
    assert l0["bootstrap_vs_persistence"]["day"]["n_days"] == 1


def test_advection_phase_correlation_recovers_shift():
    yy, xx = np.mgrid[0:16, 0:16]
    prev = np.exp(-((yy - 6.0) ** 2 + (xx - 6.0) ** 2) / 8.0) * 255.0
    prev = np.clip(prev, 0, 255).astype(np.uint8)
    curr = np.roll(prev, shift=(1, 2), axis=(0, 1))   # contenuto spostato di +1 riga, +2 colonne
    dy, dx = RE.estimate_global_shift(prev, curr)
    assert (dy, dx) == (1, 2)
    # nessun movimento -> persistenza esatta
    zeros = np.zeros((16, 16), np.uint8)
    assert RE.estimate_global_shift(zeros, zeros) == (0, 0)
    ds = {"X": np.stack([zeros, prev, curr])[None, :, :, :]}
    pred, shifts = RE.advect_predict_q(ds)
    assert shifts == [[1, 2]]
    from scipy import ndimage as ndi
    for li, lead in enumerate(RE.LEADS):
        frac = lead / 5.0
        exp = np.clip(ndi.shift(curr.astype(np.float64), shift=(1 * frac, 2 * frac), order=1,
                                mode="constant", cval=0.0), 0, 255)
        assert np.allclose(pred[0, li], exp, atol=1e-4)
    # frame costanti -> advezione = persistenza
    ds0 = {"X": np.zeros((1, 3, 16, 16), np.uint8)}
    pred0, sh0 = RE.advect_predict_q(ds0)
    assert sh0 == [[0, 0]] and np.all(pred0 == 0)


def test_fss_fast_matches_multilead_fss():
    rng = np.random.default_rng(0)
    p = rng.random((5, 16, 16)) > 0.7
    o = rng.random((5, 16, 16)) > 0.8
    v = rng.random((5, 16, 16)) > 0.1
    for sc in (1, 5, 10, 20):
        assert RE.fss_fast(p, o, v, sc) == ML.fss_score(p, o, v, sc)


def test_training_variants_weights_finite_and_no_duplication(tmp_path):
    root = make_tiny_root(tmp_path)
    tr = RE.load_split(root, "TRAIN")
    usable, _ = RE.usable_leads(tr, RE.load_split(root, "VALIDATION"))
    ctx = RE.build_context(root, tr["time_ms"], tr["tile_id"])
    # pesi stratificati: somma dei pesi wet = somma dei pesi dry = n/2 (se entrambi presenti)
    sw = RE.variant_sample_weights(tr, usable, "stratified_wet_dry")
    assert abs(float(sw.mean()) - 1.0) < 1e-4
    # pesi per evento: ogni evento (qui ogni giorno) ha peso totale uguale
    swe = RE.variant_sample_weights(tr, usable, "event_balanced")
    assert abs(float(swe.mean()) - 1.0) < 1e-4
    w_none = RE.variant_sample_weights(tr, usable, "no_correction")
    assert w_none is None  # nessun campione duplicato / ri-pesato nella baseline
    for variant in ("no_correction", "lead_weighted_existing", "weighted_pixels",
                    "focal_mse_gamma2", "stratified_wet_dry", "event_balanced",
                    "arch_small_32_16"):
        model, losses = RE.train_variant(tr, ctx, usable, variant, epochs=1, lr=1e-3,
                                         batch_size=8, seed=3)
        assert len(losses) == 1 and np.isfinite(losses[0]) and losses[0] > 0
        pred = RE.model_predict_q(model, tr, ctx)
        assert pred.shape == (len(tr["X"]), 12, 16, 16)
        assert np.isfinite(pred).all() and pred.min() >= 0.0 and pred.max() <= 255.0
    # focal: i pesi non sono statici e il loss resta finito; i pixel/lead invalidi restano peso 0
    w = RE.build_training_weights(tr, usable, "weighted_pixels").reshape(len(tr["X"]), 12, 256)
    assert np.all(w[:, 9, :] == 0.0)
    assert np.all(w[:, :, 0] == 0.0)


def test_run_experiment_immutable_no_promotion_no_touch_and_test_once(tmp_path):
    root = make_tiny_root(tmp_path)
    models = root / "models" / "nowcast_ml"
    before = {n: sha256(models / n) for n in ("latest.npz", "multilead.npz")}
    res = RE.run_experiment(root, epochs=1, variants=["no_correction", "weighted_pixels"],
                            skip_test=False, n_boot=30, log=lambda m: None,
                            created="2026-12-31T16:00:00Z")
    version = res["model_version"]
    assert version == "nowcast_ml_real-20261231T160000Z"
    # checkpoint nuovo, versionato, immutabile, sperimentale
    vdir = models / "experimental" / "real_radar" / version
    assert (vdir / "model.npz").exists() and (vdir / "metadata.json").exists()
    assert (vdir / "variants" / "no_correction.npz").exists()
    assert (vdir / "variants" / "weighted_pixels.npz").exists()
    meta = json.loads((vdir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "EXPERIMENTAL" and meta["level"] == 1
    assert meta["active"] is False and meta["promoted"] is False and meta["production_ready"] is False
    assert meta["test_evaluated"] is True and meta["test_used_for_selection"] is False
    assert meta["usable_leads_min"] == [5, 10, 15, 30, 60]
    assert sorted(e["lead_min"] for e in meta["excluded_leads"]) == [20, 25, 35, 40, 45, 50, 55]
    # i checkpoint seed esistenti NON sono stati toccati
    for n, h in before.items():
        assert sha256(models / n) == h
    assert not (models / "promotions.jsonl").exists()
    # index append-only + metriche complete + latest
    idx = json.loads((models / "experimental" / "real_radar" / "index.json").read_text(encoding="utf-8"))
    assert [v["model_version"] for v in idx["versions"]] == [version]
    assert idx["versions"][0]["status"] == "EXPERIMENTAL" and idx["versions"][0]["test_evaluated"] is True
    m = json.loads((root / "metrics" / "nowcast_ml_real" / (version + ".json")).read_text(encoding="utf-8"))
    assert m["status"] == "EXPERIMENTAL" and m["active"] is False and m["promoted"] is False
    assert m["test_evaluated"] is True and m["test_used_for_selection"] is False
    assert sorted(m["variants_validation"].keys()) == ["no_correction", "weighted_pixels"]
    # test: modello selezionato + 3 baseline + comparison per lead; lead esclusi not_trainable
    assert "selected" in m["test"]
    assert set(m["test"]["baselines"].keys()) == {
        "advection_global_phasecorr", "legacy_plus5_rollout_recursive", "seed_multilead_frozen"}
    assert "comparison_by_lead" in m["test"] and "5" in m["test"]["comparison_by_lead"]["by_lead"]
    assert m["test"]["selected"]["leads"][9]["status"] == "not_trainable"
    latest = json.loads((root / "metrics" / "nowcast_ml_real" / "latest.json").read_text(encoding="utf-8"))
    assert latest["model_version"] == version and latest["active"] is False
    # il test NON e' stato usato per selezionare: la selezione e' la variante con min MSE validation
    vals = {k: v["validation"]["aggregate"]["mse_model_q_mean_leads"] for k, v in m["variants_validation"].items()}
    assert m["selected_variant"] == min(vals, key=vals.get)
    # immutabilita': stessa versione -> errore, nessuna sovrascrittura
    with pytest.raises(RuntimeError):
        RE.run_experiment(root, epochs=1, variants=["no_correction"], skip_test=True,
                          n_boot=10, log=lambda m: None, created="2026-12-31T16:00:00Z")
    # il file della versione precedente e' rimasto identico
    assert sha256(vdir / "model.npz") == meta["checkpoint_sha256"]
    # rollback: il checkpoint archiviato e' ripristinabile via checkpoint_guard
    restored = tmp_path / "restored.npz"
    CG.rollback_checkpoint(restored, vdir / "model.npz")
    assert sha256(restored) == meta["checkpoint_sha256"]
    reloaded, wmeta = ML.load_weights(vdir / "model.npz")
    assert reloaded.n_params == meta["architecture"]["n_params"]
    assert wmeta["status"] == "EXPERIMENTAL"


def test_skip_test_does_not_evaluate_test(tmp_path):
    root = make_tiny_root(tmp_path)
    metrics_test = root / "metrics" / "nowcast_ml_real"
    real_exists = lambda: list(metrics_test.glob("nowcast_ml_real-*.json")) if metrics_test.exists() else []
    test_calls = []
    orig = RE.load_split

    def spy(r, split):
        test_calls.append(split)
        return orig(r, split)

    RE.load_split = spy
    try:
        res = RE.run_experiment(root, epochs=1, variants=["no_correction"], skip_test=True,
                                n_boot=10, log=lambda m: None, created="2026-12-31T16:05:00Z")
    finally:
        RE.load_split = orig
    assert "TEST" not in test_calls
    assert res["test_evaluated"] is False and res["test_selected_aggregate"] is None
    m = json.loads((metrics_test / (res["model_version"] + ".json")).read_text(encoding="utf-8"))
    assert m["test"] is None and m["test_evaluated"] is False
    meta = json.loads((root / "models" / "nowcast_ml" / "experimental" / "real_radar"
                       / res["model_version"] / "metadata.json").read_text(encoding="utf-8"))
    assert meta["test_summary"] is None
