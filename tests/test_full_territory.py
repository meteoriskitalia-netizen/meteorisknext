# -*- coding: utf-8 -*-
"""Full-territory (land+sea) + all-frames dataset/trainer/evaluator tests.

Covers: full_grid layout (6600 tiles = 1,680,000 px land+sea), day-shard valid
mask handling (invalid pixels never zero), all-frame issue construction
(missing target declared, every frame used), streaming trainer over all tiles,
evaluator masks/zero-model equals persistence, RainViewer context matching,
orphan branch push keeping existing entries + immutability/up-to-date.
"""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from engines.nowcast_ml import full_store as FS, full_territory as FT, multilead as ML

ROOT = Path(__file__).resolve().parents[1]
ROWS, COLS = 1400, 1200
PATCH = 16
N_TILES = 6600


def _git_bin():
    return os.environ.get("MNEXT_GIT_BIN") or shutil.which("git")


def _run(args, cwd=None):
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, (args, r.stderr, r.stdout)
    return r.stdout


def make_full_grid(path):
    """Synthetic full_grid in the exact 88x75 row-major layout used by DayShard."""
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
        # land = first 10 tile columns (rt < 88, ct < 10)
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
        v[:64, :64] = True  # 4096 valid pixels
        val = valid_val if constant else (valid_val + 3 * i) % 200
        q[i][:64, :64] = val
        q[i][~v] = invalid_q  # non-zero rain value in INVALID pixels: must be ignored
        valid[i] = v
    vp = np.packbits(valid.reshape(n_slots, -1), axis=1)
    np.savez_compressed(path, q=q, valid_packed=vp, slot_ms=np.asarray(ts, np.int64),
                        crop_r0=np.int16(0), crop_c0=np.int16(0), source=np.array("dpc_sri_1km"))
    return ts


def test_real_full_grid_layout_land_plus_sea():
    grid = FS.load_full_grid(ROOT / "data" / "nowcast_ml" / "full_grid.npz")
    assert grid["n_tiles"] == 6600 == 88 * 75
    assert grid["w_bits"].sum() == 1400 * 1200 == 1680000
    assert grid["land_bits"].sum() == 304935
    assert grid["sea_bits"].sum() == 1680000 - 304935 == 1375065
    assert not (grid["land_bits"] & grid["sea_bits"]).any()
    assert (grid["land_bits"] | grid["sea_bits"]).sum() == grid["w_bits"].sum()
    assert int((grid["land_count"] > 0).sum()) == 1474  # tiles with >=1 land px (sea-only tiles 5126)
    meta = grid["meta"]
    assert meta["grid_pixels"] == 1680000 and meta["coverage_of_grid"] == 1.0
    assert meta["land_pixels"] == 304935 and meta["sea_pixels"] == 1375065
    # old land-only grid untouched
    old = json.loads((ROOT / "data" / "nowcast_ml" / "italia_grid.json").read_text(encoding="utf-8"))
    assert old["n_tiles"] == 2610 and old["land_pixels"] == 304935


def test_day_shard_issues_all_frames_and_missing_targets(tmp_path):
    grid = FS.load_full_grid(make_full_grid(tmp_path / "fg.npz"))
    p = tmp_path / "2026-01-01.npz"
    ts = make_shard(p, n_slots=12)
    sh = FS.DayShard(p)
    issues = sh.issues()
    # 12 slots (00:00..00:55): issues at 00:10..00:50 = 9 (00:55 has no target)
    assert len(issues) == 9
    assert issues[0]["t_ms"] == ts[2] and issues[-1]["t_ms"] == ts[10]
    # lead counts: +5 at all 9 issues; +60 never (00:10+60=01:10 not in day)
    assert sum(1 for x in issues if x["lead_obs"][0]) == 9
    assert sum(1 for x in issues if x["lead_obs"][-1]) == 0
    assert sum(1 for x in issues if x["lead_obs"][1]) == 8  # +10: 00:10 -> 00:20 yes ... 00:40 -> 00:50 yes, 00:50 -> 01:00 no
    # missing target declared as -1 and lead_obs False (never zero rain)
    last = issues[-1]
    assert last["tgt_idx"][0] == 11 and last["tgt_idx"][1:] == (-1,) * 11
    # every frame of the day is used as input and/or target
    used_in, used_tgt = set(), set()
    for it in issues:
        used_in.update(it["in_idx"])
        used_tgt.update(j for j in it["tgt_idx"] if j >= 0)
    assert used_in | used_tgt == set(range(12))
    assert used_in == set(range(0, 11)) and used_tgt == set(range(3, 12))
    # valid mask preserved: valid pixels 64x64 = 4096, invalid non-zero q ignored
    all_idx = np.arange(N_TILES, dtype=np.int32)
    vq = sh.tiles_q(grid, 0, all_idx)
    vv = sh.tiles_valid(grid, 0, all_idx)
    assert int((vv & grid["w_bits"].reshape(N_TILES, 16, 16)).sum()) == 4096
    assert int(vq[vv].min()) == 30 and int(vq[vv].max()) == 30
    # invalid pixels carry q=255 in the shard but are masked out
    inv = (~vv) & (grid["w_bits"].reshape(N_TILES, 16, 16))
    assert int(vq[inv].max()) == 255


def test_streaming_train_uses_all_tiles_subsets_and_valid_mask(tmp_path):
    grid_path = make_full_grid(tmp_path / "fg.npz")
    p = tmp_path / "2026-01-01.npz"
    make_shard(p, n_slots=12)
    model, info = FT.train_full(str(tmp_path), str(tmp_path), grid_path, ["2026-01-01"], epochs=1,
                                batch_tiles=32, max_issues=20, seed=7, log=None)
    ep = info["epochs"][0]
    assert ep["issues"] == 9 and ep["samples"] == 9 * 32
    assert ep["tiles_covered"] > 0 and ep["tiles_covered"] <= N_TILES
    assert ep["frames_used_any"] == 12 and ep["frames_total"] == 12
    assert ep["mean_loss"] >= 0.0 and np.isfinite(ep["mean_loss"])
    for k, v in model.weights.items():
        assert np.all(np.isfinite(v)), k
    # model got non-zero gradients (weights changed from init)
    assert float(np.abs(model.weights["W3"]).max()) > 0.0
    assert float(np.abs(model.weights["W1"]).max()) > 0.0


def test_evaluate_zero_model_equals_persistence_and_masks(tmp_path):
    grid_path = make_full_grid(tmp_path / "fg.npz")
    p = tmp_path / "2026-01-01.npz"
    make_shard(p, n_slots=12, valid_val=30, invalid_q=255, constant=True)
    # zero residual model -> prediction == persistence exactly (clip of q/255 in [0,1])
    zeros = {
        "W1": np.zeros((ML.IN_DIM, 32), np.float32), "b1": np.zeros(32, np.float32),
        "W2": np.zeros((32, 16), np.float32), "b2": np.zeros(16, np.float32),
        "W3": np.zeros((16, ML.OUT_DIM), np.float32), "b3": np.zeros(ML.OUT_DIM, np.float32),
    }
    model = ML.MultiLeadMLP(weights=zeros, hidden=(32, 16))
    res = FT.evaluate_days(str(tmp_path), str(tmp_path), grid_path, model, ["2026-01-01"],
                           stride=1, offset=0, rv={"times": [], "recs": [], "vecs": []}, log=None)
    assert res["n_issues"] == 9
    for l in res["leads"]:
        for sc in ("all", "land", "sea"):
            m = l[sc]
            if m["n_pixels"] == 0:
                continue
            # constant frame: obs == persistence -> zero error for both model and persistence
            assert m["mse_model_q"] == 0.0 and m["mse_persistence_q"] == 0.0, (l["lead_min"], sc, m)
            assert m["skill_vs_persistence"] is None or abs(m["skill_vs_persistence"]) < 1e-9
            for t in ("0.5", "2.0", "5.0"):
                th = m["thresholds"][t]
                # zero-residual model == persistence: identical hits/misses/false alarms, no FA
                assert th["ml"]["false_alarms"] == 0 and th["persistence"]["false_alarms"] == 0
                assert th["ml"]["hits"] == th["persistence"]["hits"]
                assert th["ml"]["misses"] == th["persistence"]["misses"]
    # only valid owned pixels counted: 4096 valid px per issue where lead observed
    l5 = res["leads"][0]
    assert l5["all"]["n_pixels"] == 9 * 4096
    # land = tiles ct<10 covering cols 0..159, but valid region is cols 0..63 -> all valid px are land
    assert l5["land"]["n_pixels"] == 9 * 4096
    assert l5["sea"]["n_pixels"] == 0
    assert res["aggregate"]["all"]["skill_mean_leads"] is None or abs(res["aggregate"]["all"]["skill_mean_leads"]) < 1e-9


def test_rv_context_matched_and_nowcast_excluded(tmp_path):
    rvd = tmp_path / "data" / "rainviewer"
    rvd.mkdir(parents=True)
    base = {"schema": "meteorisk-rainviewer-frame-v1", "rv_echo_frac_domain": 0.2,
            "rv_west_near": 0.5, "rv_approach": 0.1, "rv_upstream_mass": 100.0}
    rec1 = dict(base, frame_time=1000000, kind="past")
    rec2 = dict(base, frame_time=1000600, kind="nowcast")  # forecast -> never an observation
    (rvd / "2026-01-01.jsonl").write_text("\n".join(json.dumps(r) for r in (rec1, rec2)) + "\n", encoding="utf-8")
    rv = FT.prepare_rv(str(tmp_path))
    v, matched = FT.rv_context(rv, (1000000 + 300) * 1000)  # 300 s after rec1
    assert matched is True and float(v[0]) >= 0.0
    _, matched_late = FT.rv_context(rv, (1000000 + 601) * 1000)
    assert matched_late is False  # > 600 s -> mask 0, zeros
    # at 1000600 only the nowcast record is newer, but the past record at 1000000 is age 600 -> matched (uses past)
    v_nc, matched_nc = FT.rv_context(rv, 1000600 * 1000)
    assert matched_nc is True and np.array_equal(v_nc, v)
    # a root with ONLY a nowcast record has no observed context -> mask 0
    root2 = tmp_path / "only_nowcast"
    (root2 / "data" / "rainviewer").mkdir(parents=True)
    (root2 / "data" / "rainviewer" / "2026-01-01.jsonl").write_text(json.dumps(rec2) + "\n", encoding="utf-8")
    rv2 = FT.prepare_rv(str(root2))
    assert rv2["times"] == []
    _, matched_only_nc = FT.rv_context(rv2, 1000600 * 1000)
    assert matched_only_nc is False
    v0, m0 = FT.rv_context({"times": [], "recs": [], "vecs": []}, 1000000)
    assert m0 is False and np.all(v0 == 0)


def test_push_full_shards_keeps_existing_entries(tmp_path):
    git = _git_bin()
    if not git:
        pytest.skip("git non disponibile")
    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    _run([git, "init", "--bare", str(remote)])
    _run([git, "--git-dir", str(remote), "config", "uploadpack.allowFilter", "true"])
    _run([git, "init", str(work)])
    _run([git, "-C", str(work), "remote", "add", "origin", str(remote)])
    # seed existing orphan branch with a frames/ entry (simulating the live recorder)
    (work / "frames" / "2026-12-31").mkdir(parents=True)
    (work / "frames" / "2026-12-31" / "sri_20261231T000000Z.npz").write_bytes(b"live-frame")
    _run([git, "-C", str(work), "add", "frames"])
    tree = _run([git, "-C", str(work), "write-tree"]).strip()
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@e", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@e")
    c0 = subprocess.run([git, "-C", str(work), "commit-tree", tree, "-m", "seed"], capture_output=True, text=True, env=env).stdout.strip()
    _run([git, "-C", str(work), "push", "origin", c0 + ":refs/heads/radar-archive"])
    shards = tmp_path / "shards"
    shards.mkdir()
    (shards / "2026-01-01.npz").write_bytes(b"shard-day-1")
    r1 = FS.push_full_shards(work, shards, branch="radar-archive", git_bin=git,
                             now_ms=int(dt.datetime(2026, 12, 31, 18, 0, tzinfo=dt.timezone.utc).timestamp() * 1000))
    assert r1["pushed"] is True and r1["n_added"] == 1 and r1["parent"] == c0
    names = sorted(_run([git, "--git-dir", str(remote), "ls-tree", "-r", "--name-only", "refs/heads/radar-archive"]).split())
    assert names == ["frames/2026-12-31/sri_20261231T000000Z.npz", "full/2026-01-01.npz"]
    body = _run([git, "--git-dir", str(remote), "cat-file", "-p", r1["commit"]])
    assert "\nparent " not in "\n" + body  # orphan single-commit branch
    # second push same content -> up_to_date
    r2 = FS.push_full_shards(work, shards, branch="radar-archive", git_bin=git)
    assert r2["pushed"] is False and r2["reason"] == "up_to_date"
    # add a second day -> parent is r1 commit, old entries kept, no retention pruning of full/
    (shards / "2026-01-02.npz").write_bytes(b"shard-day-2")
    r3 = FS.push_full_shards(work, shards, branch="radar-archive", git_bin=git)
    assert r3["pushed"] is True and r3["parent"] == r1["commit"] and r3["n_added"] == 1
    names3 = sorted(_run([git, "--git-dir", str(remote), "ls-tree", "-r", "--name-only", "refs/heads/radar-archive"]).split())
    assert names3 == ["frames/2026-12-31/sri_20261231T000000Z.npz", "full/2026-01-01.npz", "full/2026-01-02.npz"]


def test_experimental_checkpoint_immutable_no_promotion(tmp_path):
    model = ML.MultiLeadMLP(seed=1, hidden=(32, 16))
    meta = {"created_at": "2026-12-31T23:00:00Z"}
    saved = FT.save_experimental_checkpoint(tmp_path, model, "nowcast_ml_full-test", meta)
    assert saved["status"] == "EXPERIMENTAL" and saved["active"] is False and saved["promoted"] is False
    assert saved["level"] == 1 and saved["test_used_for_selection"] is False
    ck = tmp_path / saved["checkpoint"]
    assert ck.exists() and saved["checkpoint_sha256"] == FS.sha256_file(ck)
    idx = json.loads((tmp_path / "models" / "nowcast_ml" / "experimental" / "full_territory" / "index.json").read_text(encoding="utf-8"))
    assert [v["model_version"] for v in idx["versions"]] == ["nowcast_ml_full-test"]
    with pytest.raises(RuntimeError):
        FT.save_experimental_checkpoint(tmp_path, model, "nowcast_ml_full-test", meta)
    # no promotion log written, existing production/seed checkpoints untouched
    assert not (tmp_path / "models" / "nowcast_ml" / "promotions.jsonl").exists()
