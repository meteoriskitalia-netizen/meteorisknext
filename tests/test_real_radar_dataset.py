# -*- coding: utf-8 -*-
"""Fase 2C/2D — test dataset REAL_RADAR multi-lead: solo coppie osservate,
target mancanti dichiarati (mai zero), nessun futuro nelle feature, split per
giorno/evento senza sovrapposizioni, cinque insiemi separati."""
import datetime as dt
import json
from pathlib import Path

import numpy as np

from pipelines import build_real_radar_datasets as B


def slot_ms(day, hhmm):
    d = dt.datetime.strptime(day + hhmm, "%Y-%m-%d%H%M").replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp() * 1000)


def make_cache_frame(path, t_ms, mmh, valid):
    arr = np.where(valid, mmh, -10000.0).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, arr=arr, valid=np.asarray(valid, dtype=bool), time_ms=np.int64(t_ms))


def make_grid(path, coords):
    np.savez_compressed(path, tile_r0=np.asarray([c[0] for c in coords], np.int32),
                        tile_c0=np.asarray([c[1] for c in coords], np.int32))


class FakeSrc:
    def __init__(self, frames):
        self.frames = frames
        self.slots = sorted(frames)

    def load(self, t_ms):
        return self.frames[int(t_ms)]


def qv(value, shape=(48, 48), valid_rows=40):
    q = np.zeros(shape, np.uint8)
    q[:valid_rows, :] = value
    valid = np.zeros(shape, bool)
    valid[:valid_rows, :] = True
    return q, valid


SLOTS_DAY = ["1035", "1040", "1045", "1050", "1055", "1100", "1115", "1130", "1200", "1230"]


def test_sequences_only_observed_pairs_and_missing_declared():
    day = "2026-01-01"
    frames = {}
    for i, hhmm in enumerate(SLOTS_DAY):
        q, v = qv(10 + i)
        frames[slot_ms(day, hhmm)] = (q, v)
    src = FakeSrc(frames)
    r0 = np.asarray([0, 16, 0, 16], np.int32)
    c0 = np.asarray([0, 0, 16, 16], np.int32)
    arrs, rep = B.build_sequences(src, r0, c0, tiles_per_issue=2, base_seed=7)
    # 4 issue: 10:45, 10:50, 10:55, 11:00; 2 tile ciascuna
    assert rep["issues_total"] == 4
    assert len(arrs["X"]) == 8
    # issue 11:00 (+5=11:05 assente, +10=11:10 assente, +15=11:15 presente, +20=11:20 assente,
    # +25=11:25 assente, +30=11:30 presente, +35..+45 assenti, +50/+55 assenti, +60=12:00 presente)
    m = (arrs["time_ms"] == slot_ms(day, "1100"))
    assert int(m.sum()) == 2
    lo = arrs["LEAD_OBSERVED"][m]
    assert lo.sum(axis=1).tolist() == [3, 3]
    assert lo[0].tolist() == [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
    # target mancanti: VALID=0 e Y=0 (mascherati, mai zero pioggia)
    lead_missing = 0  # +5 per issue 11:00 manca
    assert np.all(arrs["VALID"][m][:, 3 + lead_missing] == 0)
    assert np.all(arrs["Y"][m][:, lead_missing] == 0)
    # target presente: Y valorizzato e VALID=1 dove il frame sorgente e' valido
    lead_ok = 2  # +15 -> 11:15, indice i=6 -> value 16
    assert np.all(arrs["Y"][m][:, lead_ok][:, :40, :] == 16)
    assert np.all(arrs["VALID"][m][:, 3 + lead_ok][:, :40, :] == 1)
    assert np.all(arrs["VALID"][m][:, 3 + lead_ok][:, 40:, :] == 0)
    # input: X = q di T-10,T-5,T (10:50,10:55,11:00 -> valori 13,14,15)
    x = arrs["X"][m]
    assert np.all(x[:, 0] == 13) and np.all(x[:, 1] == 14) and np.all(x[:, 2] == 15)
    # totali per lead: +50 e +55 mai osservati con questa cache (buchi)
    for lead in ("50", "55"):
        assert rep["observed_per_lead_total"][lead] == 0
    # +5 osservato solo per issue 10:45,10:50,10:55 (3 issue x 2 tile = 6); 11:05 manca
    assert rep["observed_per_lead_total"]["5"] == 6


def test_issue_idx_over_255_does_not_overflow_uint8():
    """Un giorno pieno ha 288 slot da 5 min: il 257esimo issue del giorno ha
    indice 256. Con dtype uint8 np.asarray(...) andava in OverflowError con
    NumPy 2.x; ora issue_idx e' int16 e l'indice 256+ e' rappresentabile."""
    day = "2026-12-31"
    frames = {}
    for k in range(288):  # 00:00..23:55 ogni 5 minuti
        hhmm = "%02d%02d" % (k // 12, (k % 12) * 5)
        q, v = qv(k % 200, shape=(16, 16), valid_rows=16)
        frames[slot_ms(day, hhmm)] = (q, v)
    src = FakeSrc(frames)
    r0 = np.asarray([0], np.int32)
    c0 = np.asarray([0], np.int32)
    arrs, rep = B.build_sequences(src, r0, c0, tiles_per_issue=1, base_seed=20261231)
    assert rep["issues_total"] >= 257
    assert arrs["issue_idx"].dtype == np.int16
    assert int(arrs["issue_idx"].max()) >= 256
    assert int(arrs["issue_idx"].min()) == 0
    assert np.array_equal(np.unique(arrs["issue_idx"]), np.arange(rep["issues_total"], dtype=np.int16))
    # il 257esimo issue (indice 256) esiste e ha una sequenza completa
    m = arrs["issue_idx"] == 256
    assert int(m.sum()) == 1
    assert arrs["X"].shape == (rep["issues_total"], 3, 16, 16)
    assert arrs["Y"].shape == (rep["issues_total"], 12, 16, 16)


def test_missing_inputs_skipped_and_no_future_in_features():
    day = "2026-01-01"
    base_frames = {}
    for i, hhmm in enumerate(SLOTS_DAY):
        q, v = qv(5 + i)
        base_frames[slot_ms(day, hhmm)] = (q, v)
    r0 = np.asarray([0, 16], np.int32)
    c0 = np.asarray([0, 0], np.int32)
    arrs1, rep1 = B.build_sequences(FakeSrc(base_frames), r0, c0, tiles_per_issue=2, base_seed=11)
    # sorgente con SOLO frame futuri alterati (stessi slot): X e tile devono essere identici
    alt_frames = {k: (q.copy(), v.copy()) for k, (q, v) in base_frames.items()}
    t_issue = slot_ms(day, "1045")
    for k in alt_frames:
        if k > t_issue:
            q2, v2 = alt_frames[k]
            q2[:] = 250
            alt_frames[k] = (q2, v2)
    arrs2, rep2 = B.build_sequences(FakeSrc(alt_frames), r0, c0, tiles_per_issue=2, base_seed=11)
    assert np.array_equal(arrs1["tile_id"], arrs2["tile_id"])
    m = arrs1["time_ms"] == t_issue
    # per l'issue 10:45 le feature X (T-10,T-5,T) non cambiano anche se i frame futuri sono alterati
    assert np.array_equal(arrs1["X"][m], arrs2["X"][m])
    # Y dei lead osservati dopo l'issue cambia, X no (nessun dato futuro nelle feature)
    assert not np.array_equal(arrs1["Y"][m], arrs2["Y"][m])
    # giorno con soli 2 frame: nessuna issue possibile (mancano T-10/T-5)
    frames2 = {slot_ms(day, "1040"): qv(1)[0:2], slot_ms(day, "1045"): qv(2)[0:2]}
    src2 = FakeSrc(frames2)
    import pytest
    with pytest.raises(SystemExit):
        B.build_sequences(src2, r0, c0, tiles_per_issue=1)
    # sorgente con 10:40,10:45,10:50,10:55 -> 10:45 saltata (manca 10:35);
    # 10:50 valida (target +5=10:55); 10:55 saltata perche' nessun target osservato
    frames3 = {slot_ms(day, h): qv(i + 1) for i, h in enumerate(["1040", "1045", "1050", "1055"])}
    arrs3, rep3 = B.build_sequences(FakeSrc(frames3), r0, c0, tiles_per_issue=1, base_seed=3)
    assert rep3["issues_total"] == 1
    assert rep3["issues_skipped_missing_inputs"] == 2
    assert rep3["issues_skipped_no_target"] == 1
    assert sorted(set(arrs3["time_ms"].tolist())) == [slot_ms(day, "1050")]


def test_select_tiles_uniform_deterministic_not_data_dependent():
    a = B.select_tiles(2610, 6, "2026-12-31", 0, 20261231)
    b = B.select_tiles(2610, 6, "2026-12-31", 0, 20261231)
    c = B.select_tiles(2610, 6, "2026-12-31", 1, 20261231)
    assert a == b and a != c
    assert len(set(a)) == 6 and all(0 <= t < 2610 for t in a)


def test_build_end_to_end_splits_and_five_sets(tmp_path):
    frames_dir = tmp_path / "cache"
    grid = tmp_path / "grid.npz"
    coords = [(0, 0), (16, 0), (0, 16), (16, 16)]
    make_grid(grid, coords)
    days = ["2026-01-%02d" % d for d in range(1, 11)]
    for di, day in enumerate(days):
        slots = list(SLOTS_DAY)
        if di == 3:
            # giorno bucato: mancano frame di input per alcune issue (solo 10:40..10:55)
            slots = ["1040", "1045", "1050", "1055"]
        for si, hhmm in enumerate(slots):
            t = slot_ms(day, hhmm)
            valid = np.ones((48, 48), bool)
            if si % 3 == 0:
                valid[24:, :] = False
            mmh = np.full((48, 48), 0.0 if si % 2 == 0 else 3.0 + di, np.float32)
            if di == 5 and si == 2:
                mmh += 1.0 * (np.arange(48)[None, :] > 30)
            make_cache_frame(frames_dir / ("sri1km_%s_%s.npz" % (day.replace("-", ""), hhmm)), t, mmh, valid)
    out = tmp_path / "datasets"
    manifest, seed_m, shadow_m = B.build(frames_dir, grid, out, tiles_per_issue=2, base_seed=5,
                                         val_frac=0.2, test_frac=0.2, embargo_days=0,
                                         event_gap_days=0)
    names = ["REAL_RADAR_TRAIN", "REAL_RADAR_VALIDATION", "REAL_RADAR_TEST"]
    loaded = {}
    for n in names:
        p = out / "real_radar" / (n + ".npz")
        assert p.exists()
        z = np.load(p, allow_pickle=False)
        loaded[n] = {k: z[k] for k in z.files}
        assert len(loaded[n]["X"]) == manifest["split"]["counts"][n]["n_samples"]
        assert loaded[n]["X"].shape[1:] == (3, 16, 16)
        assert loaded[n]["Y"].shape[1:] == (12, 16, 16)
        assert loaded[n]["VALID"].shape[1:] == (15, 16, 16)
        assert loaded[n]["LEAD_OBSERVED"].shape[1:] == (12,)
        assert loaded[n]["day"].dtype == np.dtype("<U10")
    # nessun giorno condiviso tra train/val/test
    ds = {n: set(str(d) for d in loaded[n]["day"].tolist()) for n in names}
    assert not (ds[names[0]] & ds[names[1]])
    assert not (ds[names[0]] & ds[names[2]])
    assert not (ds[names[1]] & ds[names[2]])
    assert sum(len(v) for v in ds.values()) == 10
    assert manifest["leakage_check"]["n_days_shared"] == 0
    assert manifest["leakage_check"]["n_identical_pairs_cross_split_nonzero"] == 0
    assert manifest["leakage_check"]["leakage"] is False
    assert manifest["sequences"]["only_observed_pairs"] is True
    assert manifest["source"]["n_frames"] == 10 * 10 - 6  # giorno 4 con 4 frame invece di 10
    assert manifest["issues"]["skipped_missing_inputs"] > 0
    # file manifest e cinque insiemi separati
    rm = json.loads((out / "real_radar" / "manifest.json").read_text(encoding="utf-8"))
    assert rm["schema"] == B.SCHEMA
    sm = json.loads((out / "SEED_DATASET" / "manifest.json").read_text(encoding="utf-8"))
    assert sm["set"] == "SEED_DATASET" and sm["mixed_with_real_radar"] is False
    assert sm["files"]  # punta ai seed esistenti del repo
    lm = json.loads((out / "LIVE_SHADOW" / "manifest.json").read_text(encoding="utf-8"))
    assert lm["set"] == "LIVE_SHADOW" and lm["counts"]["predictions_total"] == 0
    assert (out / "README.md").exists()
    # i file REAL_RADAR non contengono nulla del seed (provenienza distinta)
    for n in names:
        assert "seed" not in loaded[n]
    # target mancante mai zero: per ogni lead con LEAD_OBSERVED=0, VALID del lead e' tutto 0
    z = loaded["REAL_RADAR_TRAIN"]
    for l in range(12):
        miss = z["LEAD_OBSERVED"][:, l] == 0
        if miss.any():
            assert np.all(z["VALID"][miss, 3 + l] == 0)
    # i lead +50/+55 non hanno frame nella cache: 0 osservati dichiarati
    assert manifest["observed_per_lead_after_dedupe"]["50"]["observed_samples"] == 0
    assert manifest["observed_per_lead_after_dedupe"]["55"]["observed_samples"] == 0


def test_pair_dedupe_modes_report_vs_global(tmp_path):
    frames_dir = tmp_path / "cache"
    grid = tmp_path / "grid.npz"
    make_grid(grid, [(0, 0), (16, 0)])
    day = "2026-01-02"
    # giorno tutto asciutto: coppie tutte-zero duplicate tra tile/issue
    for si, hhmm in enumerate(SLOTS_DAY):
        t = slot_ms(day, hhmm)
        make_cache_frame(frames_dir / ("sri1km_20260102_%s.npz" % hhmm), t, np.zeros((48, 48), np.float32), np.ones((48, 48), bool))
    out1 = tmp_path / "d1"
    m1, _, _ = B.build(frames_dir, grid, out1, tiles_per_issue=2, base_seed=1,
                       val_frac=0.0, test_frac=0.0, embargo_days=0, event_gap_days=0, pair_dedupe="report")
    assert m1["sample_counts"]["after_dedupe"] == 8  # 4 issue x 2 tile, nessuno scarto
    assert m1["sample_counts"]["dedupe"]["pair_duplicates_before"]["duplicate_occurrences"] == 7
    out2 = tmp_path / "d2"
    m2, _, _ = B.build(frames_dir, grid, out2, tiles_per_issue=2, base_seed=1,
                       val_frac=0.0, test_frac=0.0, embargo_days=0, event_gap_days=0, pair_dedupe="global")
    assert m2["sample_counts"]["after_dedupe"] == 1
    assert m2["sample_counts"]["dedupe"]["removed_total"] == 7
