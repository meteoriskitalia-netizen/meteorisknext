# -*- coding: utf-8 -*-
"""Phase 1 correction 5: sampling must NOT look at the target/future frame; RV nowcast excluded."""
import json
from pathlib import Path

import numpy as np

from engines.nowcast_ml import dpc, eval_italia
from pipelines import build_nowcast_multilead_seed as BM
from pipelines import build_nowcast_seed as BL


def _rv_rec(frame_time, kind):
    rec = {k: 0.0 for k in dpc.RV_FEATURES}
    rec["frame_time"] = int(frame_time)
    rec["kind"] = kind
    return rec


def test_rv_context_excludes_nowcast_frames():
    recs = [_rv_rec(1000, "past"), _rv_rec(1100, "nowcast")]
    vec, meta = dpc.rv_context_for_time(None, 1200, max_age_s=600, _cache=recs)
    assert meta["matched"] is True
    assert meta["frame_time"] == 1000
    assert meta["age_s"] == 200
    # only a nowcast frame available -> no observation matched
    vec2, meta2 = dpc.rv_context_for_time(None, 1200, max_age_s=600, _cache=[_rv_rec(1100, "nowcast")])
    assert meta2["matched"] is False
    assert float(np.abs(vec2).sum()) == 0.0
    # future frame never used even if kind is past
    _, meta3 = dpc.rv_context_for_time(None, 900, max_age_s=600, _cache=recs)
    assert meta3["matched"] is False


def test_fetch_live_batch_selection_does_not_depend_on_target(monkeypatch, tmp_path):
    times = [1000 * 1000 + i * 300000 for i in range(4)]
    target_toxic = np.zeros((dpc.ROWS, dpc.COLS), np.uint8)
    target_toxic[3 * 16:4 * 16, 4 * 16:5 * 16] = 255
    target_benign = np.zeros((dpc.ROWS, dpc.COLS), np.uint8)
    inp = [np.zeros((dpc.ROWS, dpc.COLS), np.uint8) for _ in range(3)]
    inp[2][0:16, 0:16] = 40  # last input frame (t-5 min) has one active block

    def fake_fetch(n, step_s, end_time_ms):
        return times, copy_grids(), [{}] * 4

    def copy_grids():
        return [g.copy() for g in inp]

    blocks_seen = []
    for tgt in (target_toxic, target_benign):
        def fake(n, step_s, end_time_ms, tgt=tgt):
            return times, [g.copy() for g in inp] + [tgt.copy()], [{}] * 4
        monkeypatch.setattr(dpc, "fetch_recent_vmi", fake)
        batch = dpc.fetch_live_batch(tmp_path, k=2, rv_records=[])
        blocks_seen.append([tuple(b) for b in batch["blocks"]])
        assert batch["blocks_selection"] == "last_input_frame_no_target"
    assert blocks_seen[0] == blocks_seen[1] == [(0, 0)]


def test_builders_selection_helpers_ignore_target():
    # multi-lead uniform selection is a pure function of (n_tiles, k, seed)
    a = BM.select_tiles_no_target(500, 10, 42)
    b = BM.select_tiles_no_target(500, 10, 42)
    assert a == b and len(a) == 10 and len(set(a)) == 10
    assert all(0 <= t < 500 for t in a)
    # legacy seed selection helper only takes the last input frame (no target argument)
    q_in = np.zeros((dpc.ROWS, dpc.COLS), np.uint8)
    q_in[16:32, 0:16] = 30
    assert BL.select_blocks_no_target(q_in, k=2) == [(1, 0)]
    # tile validity helper keeps the boolean mask (border/NaN style invalid pixels)
    vg = np.ones((40, 40), bool)
    vg[0, :] = False
    tile = BM.tile_valid_mask(vg, 0, 0)
    assert tile.shape == (16, 16) and not bool(tile[0, :].any()) and bool(tile[1:, :].all())


def _tiny_grid(n_tiles=3):
    r0 = np.arange(n_tiles, dtype=np.int32) * 16
    c0 = np.zeros(n_tiles, dtype=np.int32)
    idx_r = r0[:, None] + np.arange(16, dtype=np.int32)[None, :]
    idx_c = c0[:, None] + np.arange(16, dtype=np.int32)[None, :]
    w = np.ones((n_tiles, 256), bool)
    return {"r0": r0, "c0": c0, "idx_r": idx_r, "idx_c": idx_c, "w_bits": w,
            "w_f32": w.astype(np.float32), "n_tile": np.full((n_tiles,), 256.0),
            "orog_norm": np.zeros((n_tiles, 6), np.float32), "lat": np.full((n_tiles,), 42.0, np.float32),
            "lon": np.full((n_tiles,), 12.5, np.float32)}


def test_record_live_issue_selection_independent_of_target(tmp_path):
    grid = _tiny_grid(3)
    H = 3 * 16
    ts = 1798700000000
    in_offs = [-10, -5, 0]
    tgt_offs = [5 * (l + 1) for l in range(12)]
    base = {}
    rng = np.random.default_rng(5)
    for o in in_offs:
        base[o] = {"q": rng.integers(0, 30, (H, 16)).astype(np.uint8), "valid": np.ones((H, 16), bool)}
    toxic = {o: {"q": np.full((H, 16), 255, np.uint8), "valid": np.ones((H, 16), bool)} for o in tgt_offs}
    benign = {o: {"q": np.zeros((H, 16), np.uint8), "valid": np.ones((H, 16), bool)} for o in tgt_offs}
    roots = []
    for name, tgt in (("toxic", toxic), ("benign", benign)):
        root = tmp_path / name
        roots.append(root)
        q_by_off = dict(base)
        q_by_off.update(tgt)
        ok = eval_italia.record_live_issue(root, grid, ts, q_by_off, in_offs, tgt_offs,
                                           {"times_ms": np.zeros((0,), np.int64), "values": np.zeros((0, 1, 20), np.float32),
                                            "mask": np.zeros((0, 1, 20), np.float32), "lat": np.zeros((1,)),
                                            "lon": np.zeros((1,))}, np.zeros((3, 0), np.float32), [])
        assert ok is True
    recs = []
    for root in roots:
        p = root / "data" / "nowcast_ml" / "live_multilead" / "2026-12.jsonl"
        recs.append(json.loads(p.read_text(encoding="utf-8").splitlines()[0]))
    assert recs[0]["tile_ids"] == recs[1]["tile_ids"]
    assert recs[0]["tile_selection"] == "uniform_no_target"
    assert recs[0]["shape_valid"][1:] == [15, 16, 16]
    # idempotent: appending the same issue time again returns False
    q_by_off = dict(base)
    q_by_off.update(toxic)
    assert eval_italia.record_live_issue(roots[0], grid, ts, q_by_off, in_offs, tgt_offs,
                                         {"times_ms": np.zeros((0,), np.int64), "values": np.zeros((0, 1, 20), np.float32),
                                          "mask": np.zeros((0, 1, 20), np.float32), "lat": np.zeros((1,)),
                                          "lon": np.zeros((1,))}, np.zeros((3, 0), np.float32), []) is False
