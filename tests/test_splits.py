# -*- coding: utf-8 -*-
"""Phase 1 correction 6: dedupe, chronological event split, cross-split leakage, event block bootstrap."""
import numpy as np

from engines.nowcast_ml import dataset_splits as DS


def _sample(v):
    X = np.full((3, 16, 16), v, np.uint8)
    Y = np.full((12, 16, 16), v, np.uint8)
    return X, Y


def test_dedupe_indices_keys_and_exact_pairs():
    xs, ys = [], []
    for v in (0, 0, 5, 5, 7, 0):
        x, y = _sample(v)
        xs.append(x)
        ys.append(y)
    X = np.stack(xs)
    Y = np.stack(ys)
    day = np.array(["2026-01-01", "2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02", "2026-01-02"])
    tile = np.array([10, 10, 10, 10, 11, 12])
    issue = np.array([0, 0, 0, 0, 1, 2])
    keep, rep = DS.dedupe_indices(X, Y, day, tile, issue)
    assert rep["n_in"] == 6
    assert rep["key_duplicates"] >= 1  # (day1,tile10,issue0) duplicated
    assert rep["pair_duplicates"] >= 1  # exact duplicate all-zero pair
    # kept pairs are unique and no all-zero pair remains duplicated
    hashes = set()
    for i in keep:
        h = DS._pair_hash(X[i], Y[i])
        assert h not in hashes
        hashes.add(h)
    assert rep["n_out"] == len(keep)
    assert rep["removed_total"] == 6 - len(keep)
    assert rep["trivial_all_zero_pairs"] >= 1


def test_chronological_event_split_no_overlap_and_embargo():
    days = ["2026-01-%02d" % d for d in range(1, 21)]
    sp = DS.chronological_event_split(days, val_frac=0.2, test_frac=0.15, embargo_days=1)
    all_assigned = [d for code in (0, 1, 2, 3) for d in sp["days"][code]]
    assert sorted(all_assigned) == days
    # no day in two splits
    assert len(all_assigned) == len(set(all_assigned))
    # chronological: every train day before every val day before every test day (excluding purged)
    tr = sp["days"][0]
    va = sp["days"][1]
    te = sp["days"][2]
    assert tr and va and te
    assert max(tr) < min(va) < max(va) < min(te)
    # test block is at the end
    assert max(te) == "2026-01-20"
    # whole events: contiguous days in a single split
    for ev in sp["events"]:
        codes = {sp["day_split"][d] for d in ev["days"]}
        assert len(codes) == 1
        assert codes.pop() == ev["split"]
    # embargo: at least one purged day between blocks when embargo_days=1
    assert len(sp["days"][3]) >= 1


def test_event_grouping_contiguous_days():
    days = ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-05", "20260106"]
    ev_default, _ = DS.derive_events(days)
    assert ev_default.tolist() == [0, 1, 2, 2, 3]  # default: one block per distinct day
    ev, _ = DS.derive_events(days, max_gap_days=1)
    assert ev.tolist()[0] == ev.tolist()[1]
    assert ev.tolist()[2] == ev.tolist()[3] == ev.tolist()[4]
    assert ev.tolist()[1] != ev.tolist()[2]


def test_split_with_event_blocks_keeps_events_whole():
    days = ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06", "2026-01-09", "2026-01-10"]
    sp = DS.chronological_event_split(days, val_frac=0.34, test_frac=0.17, embargo_days=0, event_gap_days=1)
    assert len(sp["events"]) == 3
    for ev in sp["events"]:
        codes = {sp["day_split"][d] for d in ev["days"]}
        assert len(codes) == 1
    assert sp["days"][0] and sp["days"][1] and sp["days"][2]


def test_split_codes_for_days_handles_two_formats():
    day_split = {"2026-01-01": 0, "2026-01-02": 1, "2026-01-03": 2}
    codes = DS.split_codes_for_days(np.array(["20260101", "2026-01-02", "2026-01-03", "2026-01-09"]), day_split)
    assert codes.tolist() == [0, 1, 2, 3]  # unknown day -> purged (3), not silently train


def test_find_cross_split_leakage_detects_duplicates_and_shared_days():
    x0, y0 = _sample(0)
    x1, y1 = _sample(1)
    X = np.stack([x0, x0, x1])
    Y = np.stack([y0, y0, y1])
    day = np.array(["2026-01-01", "2026-01-01", "2026-01-02"])
    tile = np.array([0, 0, 1])
    split = np.array([0, 1, 0])
    rep = DS.find_cross_split_leakage(X, Y, day, tile, split)
    assert rep["n_identical_pairs_cross_split"] == 1
    assert rep["n_days_shared"] == 1
    assert rep["leakage"] is True
    # clean split: different day, different tile, different pair
    X2 = np.stack([x0, x1])
    Y2 = np.stack([y0, y1])
    rep2 = DS.find_cross_split_leakage(X2, Y2, np.array(["2026-01-01", "2026-01-02"]),
                                       np.array([0, 1]), np.array([0, 1]))
    assert rep2["n_identical_pairs_cross_split"] == 0
    assert rep2["n_days_shared"] == 0
    assert rep2["leakage"] is False


def test_bootstrap_delta_by_event_blocks_known_values():
    # event A = 2 days both delta 2; event B = 1 day delta 0; event C = 1 day delta 2
    m = np.array([1.0, 1.0, 2.0, 1.0])
    p = np.array([3.0, 3.0, 2.0, 3.0])
    days = np.array(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-10"])
    res = DS.bootstrap_delta_by_event(m, p, days, n_boot=400, seed=1, max_gap_days=1)
    assert res["unit"] == "q^2"
    assert res["n_days"] == 4
    assert res["n_events"] == 2  # 01-01..01-03 contiguous merged (gap 1); 01-10 new event
    assert abs(res["delta_mse_q"] - (2 + 2 + 0 + 2) / 4.0) < 1e-6
    res2 = DS.bootstrap_delta_by_event(m, p, days, n_boot=400, seed=1, max_gap_days=1)
    assert res == res2  # deterministic
    # default max_gap_days=0: each distinct day is its own block
    res_def = DS.bootstrap_delta_by_event(m, p, days, n_boot=100, seed=1)
    assert res_def["n_events"] == 4

    # two events {delta 0, delta 10}: resampling events yields bootstrap values in {0,5,10}
    m2 = np.array([0.0, 0.0])
    p2 = np.array([0.0, 10.0])
    d2 = np.array(["2026-01-01", "2026-01-05"])
    r2 = DS.bootstrap_delta_by_event(m2, p2, d2, n_boot=2000, seed=7)
    assert abs(r2["delta_mse_q"] - 5.0) < 1e-6
    assert r2["ci90"] == [0.0, 10.0]
    assert r2["n_events"] == 2


def test_bootstrap_by_event_non_calendar_labels_fallback():
    m = np.array([1.0, 2.0])
    p = np.array([3.0, 2.0])
    res = DS.bootstrap_delta_by_event(m, p, np.array(["train", "d1"]), n_boot=100)
    assert res["n_events"] == 2
    assert abs(res["delta_mse_q"] - 1.0) < 1e-6
