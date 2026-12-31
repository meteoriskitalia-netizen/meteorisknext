# -*- coding: utf-8 -*-
"""Builder v2 (forward-only): VALID masks, no-target sampling, event_chrono split, dedupe, gap skip."""
import datetime as dt
import json
from pathlib import Path

import numpy as np

from engines.nowcast_ml import dpc, nwp
from pipelines import build_nowcast_multilead_seed as BM

H, W = dpc.ROWS, dpc.COLS


def _frame_path(cache, day, minute_of_day):
    hh, mm = divmod(minute_of_day, 60)
    return cache / ("sri1km_%s_%02d%02d.npz" % (day, hh, mm))


def _write_frame(cache, day, minute_of_day, value, valid_setter=None):
    ts = int(dt.datetime.strptime(day, "%Y%m%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    ts += minute_of_day * 60000
    arr = np.full((H, W), float(value), np.float16)
    # distinct values on the 4 test tiles so samples are not exact duplicates
    for ti, (r, c) in enumerate(((0, 0), (0, 16), (16, 0), (16, 16))):
        arr[r:r + 16, c:c + 16] = float(value + ti * 3)
    valid = np.ones((H, W), bool)
    if valid_setter is not None:
        valid_setter(valid)
    p = _frame_path(cache, day, minute_of_day)
    np.savez_compressed(p, arr=arr, valid=valid, time_ms=np.int64(ts))


def test_multilead_builder_v2_valid_mask_split_and_gap(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    # complete day 1 with two invalid pixels (one input frame, one target frame)
    for k in range(18):
        minute = 10 * 60 + 35 + 5 * k
        val = 5 + k + 1  # distinct frame values -> distinct samples (survive dedupe)

        def setter(v, k=k):
            if k == 0:
                v[0, 0] = False  # 10:35 input frame, pixel (0,0) invalid
            if k == 3:
                v[0, 1] = False  # 10:50 target frame (+5 for issue 10:45), pixel (0,1) invalid

        _write_frame(cache, "20260105", minute, val, setter)
    # complete day 2
    for k in range(18):
        minute = 10 * 60 + 35 + 5 * k
        _write_frame(cache, "20260106", minute, 20 + k + 1)
    # incomplete day 3 (only 5 frames) -> must be skipped, never zero-filled
    for k in range(5):
        minute = 10 * 60 + 35 + 5 * k
        _write_frame(cache, "20260107", minute, 40 + k)

    # tiny grid: 4 tiles inside the 1400x1200 frame
    gridp = tmp_path / "grid.npz"
    r0 = np.array([0, 0, 16, 16], np.int32)
    c0 = np.array([0, 16, 0, 16], np.int32)
    np.savez_compressed(gridp, tile_r0=r0, tile_c0=c0,
                        tile_lat=np.array([42.0, 42.1, 42.2, 42.3], np.float32),
                        tile_lon=np.array([12.0, 12.1, 12.2, 12.3], np.float32),
                        tile_orog_raw=np.zeros((4, 6), np.float32))
    nwp_path = tmp_path / "nwp_empty.npz"
    nwp.save_archive(nwp_path, nwp.empty_archive())
    out = tmp_path / "seed_multilead_v2.npz"

    rc = BM.main(["--sri-cache", str(cache), "--grid", str(gridp), "--nwp", str(nwp_path),
                  "--out", str(out), "--split-mode", "event_chrono", "--val-frac", "0.5",
                  "--test-frac", "0", "--embargo-days", "0", "--sampling", "uniform_no_target"])
    assert rc == 0
    z = np.load(out, allow_pickle=False)
    X, Y, VALID = z["X"], z["Y"], z["VALID"]
    # 2 complete days * 3 issues * 4 tiles = 24 samples; incomplete day skipped
    assert X.shape == (24, 3, 16, 16)
    assert Y.shape == (24, 12, 16, 16)
    assert VALID.shape == (24, 15, 16, 16)
    days = sorted(set(z["day"].tolist()))
    assert days == ["20260105", "20260106"]
    split = z["split"]
    assert set(split.tolist()) == {0, 1}
    # first day train, last day val (chronological event split by day)
    assert set(split[z["day"] == "20260105"].tolist()) == {0}
    assert set(split[z["day"] == "20260106"].tolist()) == {1}
    # invalid pixels preserved in VALID (never conflated with zero rain)
    # find samples of day 20260105, issue 0 (10:45), tile (0,0)
    idx = np.where((z["day"] == "20260105") & (z["issue_idx"] == 0) & (z["tile_id"] == 0))[0]
    assert len(idx) == 1
    i = int(idx[0])
    assert VALID[i, 0, 0, 0] == 0  # 10:35 input frame invalid pixel
    assert VALID[i, 1, 0, 0] == 1  # 10:40 valid
    assert VALID[i, 3, 0, 1] == 0  # +5 target (10:50) invalid pixel
    assert VALID[i, 4, 0, 1] == 1  # +10 target (10:55) valid
    assert VALID[i, 3, 0, 2] == 1
    # other samples untouched
    assert VALID[:, :, 5, 5].all()
    # NWP context missing (empty archive) -> masks 0 in CTX (offset 49:69 = 20 nwp masks)
    ctx = z["CTX"].astype(np.float32)
    assert float(np.abs(ctx[:, 49:69]).sum()) == 0.0

    meta = json.loads(out.with_name(out.stem + "_meta.json").read_text(encoding="utf-8"))
    assert meta["schema"] == "meteorisk-nowcast-multilead-seed-v2"
    assert meta["sampling"] == "uniform_no_target"
    assert meta["valid_mask"]["shape"] == [24, 15, 16, 16]
    assert 0.0 < meta["valid_mask"]["valid_fraction_input"] < 1.0
    assert meta["split"]["mode"] == "event_chrono"
    assert meta["n_purged"] == 0 and meta["n_test"] == 0
    assert meta["leakage_check"]["n_identical_pairs_cross_split"] == 0
    assert meta["dedupe"]["n_in"] == 24 and meta["dedupe"]["n_out"] == 24
    assert "6 coarse points" in meta["nwp"]


def test_legacy_builder_v2_valid_mask_and_last_input_selection(tmp_path):
    from pipelines import build_nowcast_seed as BL
    cache = tmp_path / "cache"
    cache.mkdir()
    # one day, exactly 4 frames 10:35..10:50 -> a single 4-frame sequence (3 in + target)
    for k in range(4):
        minute = 10 * 60 + 35 + 5 * k
        p = _frame_path(cache, "20260105", minute)
        ts = int(dt.datetime.strptime("20260105", "%Y%m%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000) + minute * 60000
        arr = np.zeros((H, W), np.float16)
        # block (0,0) active in last input frame (k=2 -> 10:45) but target (k=3) active in block (1,1)
        if k == 2:
            arr[0:16, 0:16] = 10
        if k == 3:
            arr[16:32, 16:32] = 50
        arr[5, 5] = 0.0
        valid = np.ones((H, W), bool)
        if k == 0:
            valid[0, 0] = False
        np.savez_compressed(p, arr=arr, valid=valid, time_ms=np.int64(ts))
    out = tmp_path / "seed_patches_v2.npz"
    rc = BL.main(["--sri-cache", str(cache), "--out", str(out), "--per-seq", "1",
                  "--selection", "last_input", "--max-val-frac", "0.2"])
    assert rc == 0
    z = np.load(out, allow_pickle=False)
    assert "VALID" in z.files and z["VALID"].shape[1:] == (4, 16, 16)
    assert z["X"].shape[1:] == (3, 16, 16)
    # the selected block comes from the last INPUT frame (10:45, block 0,0), not the target (1,1)
    blocks = [tuple(b) for b in z["blocks"].tolist()]
    assert (0, 0) in blocks
    assert (1, 1) not in blocks
    assert int(z["VALID"][0, 0, 0, 0]) == 0  # invalid pixel kept in mask
