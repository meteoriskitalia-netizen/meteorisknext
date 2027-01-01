# -*- coding: utf-8 -*-
"""Full-territory (land + sea) radar grid, day-shard store and branch push.

Grid: full_grid.npz (6,600 tiles 16x16 km, 88x75, covering the whole DPC SRI
1400x1200 1 km grid = 1,680,000 km2: 304,935 land px + 1,375,065 sea px).

Day shards (branch orphan `radar-archive`, prefix `full/`):
  full/YYYY-MM-DD.npz : q (N,1400,1200) uint8, valid_packed (N,210000) uint8
                        (packbits of valid.ravel()), slot_ms (N,) int64,
                        crop_r0/crop_c0=0, source='dpc_sri_1km'
  (existing per-frame `frames/` files of the live recorder stay untouched)
Main carries only the dataset manifest/index (no frames).

`DayShard` loads one day in memory (~0.5 GB q + 60 MB packed valid) and
extracts tiles on demand. Pixels with valid=False are NEVER converted to zero
rain: the validity mask is returned alongside q and used in loss/metrics.
"""
import datetime as dt
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from engines.nowcast_ml import features as F

ROWS, COLS = 1400, 1200
PATCH = 16
TILE_ROWS, TILE_COLS = 88, 75
N_TILES = TILE_ROWS * TILE_COLS          # 6600
LEADS_MIN = tuple(range(5, 61, 5))
N_LEADS = len(LEADS_MIN)
SLOT_MS = 300000


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_full_grid(path):
    z = np.load(path, allow_pickle=False)
    r0 = z["tile_r0"].astype(np.int32)
    c0 = z["tile_c0"].astype(np.int32)
    w_bits = np.unpackbits(z["tile_w_packed"], axis=1)[:, :PATCH * PATCH].astype(bool)
    l_bits = np.unpackbits(z["tile_land_w_packed"], axis=1)[:, :PATCH * PATCH].astype(bool)
    meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    idx_r = r0[:, None] + np.arange(PATCH, dtype=np.int32)[None, :]
    idx_c = c0[:, None] + np.arange(PATCH, dtype=np.int32)[None, :]
    # DayShard tiles are built by reshaping the padded frame (88,16,75,16) ->
    # row-major tile index rt*75+ct; require the grid to follow that layout.
    exp_r = np.repeat(np.arange(TILE_ROWS, dtype=np.int32) * PATCH, TILE_COLS)
    exp_c = np.tile(np.arange(TILE_COLS, dtype=np.int32) * PATCH, TILE_ROWS)
    if len(r0) != N_TILES or not np.array_equal(r0, exp_r) or not np.array_equal(c0, exp_c):
        raise ValueError("full_grid layout must be 88x75 row-major 16x16 tiles (re-run pipelines/build_full_grid.py)")
    return {
        "r0": r0, "c0": c0,
        "lat": z["tile_lat"].astype(np.float32), "lon": z["tile_lon"].astype(np.float32),
        "orog_norm": F.normalize_orog(z["tile_orog_raw"]).astype(np.float32),
        "w_bits": w_bits,                      # owned pixels (6600,256)
        "land_bits": l_bits,                   # owned land pixels (6600,256)
        "sea_bits": w_bits & (~l_bits),        # owned sea pixels
        "n_tiles": int(len(r0)),
        "idx_r": idx_r, "idx_c": idx_c,
        "land_count": z["tile_land_count"].astype(np.int32),
        "land_packed": z["land_packed"],
        "meta": meta,
    }


class DayShard:
    """One UTC day of 5-min SRI frames (full 1400x1200 grid)."""

    def __init__(self, path, day=None):
        self.path = Path(path)
        z = np.load(self.path, allow_pickle=False)
        self.q = np.asarray(z["q"], dtype=np.uint8)                 # (N,1400,1200)
        self.valid_packed = np.asarray(z["valid_packed"], dtype=np.uint8)  # (N,210000)
        self.slot_ms = np.asarray(z["slot_ms"], dtype=np.int64)     # (N,)
        self.n_frames = int(len(self.slot_ms))
        self.day = day or self.path.stem
        self.slot_index = {int(t): i for i, t in enumerate(self.slot_ms)}
        self._tiles_q = None
        self._valid_tiles_packed = None

    def tiles_q_all(self):
        """(N,6600,256) uint8 tile view of the padded 1408x1200 frame (lazy)."""
        if self._tiles_q is None:
            n = self.n_frames
            p = np.zeros((n, ROWS + 8, COLS), np.uint8)
            p[:, :ROWS, :] = self.q
            tiles = p.reshape(n, TILE_ROWS, PATCH, TILE_COLS, PATCH).transpose(0, 1, 3, 2, 4).reshape(n, N_TILES, PATCH * PATCH)
            self._tiles_q = np.ascontiguousarray(tiles)
            self.q = None
        return self._tiles_q

    def valid_tiles_packed(self, grid=None):
        """(N_frames, 6600, 32) uint8 packbits of valid tile pixels (lazy once per day)."""
        if self._valid_tiles_packed is not None:
            return self._valid_tiles_packed
        n = self.n_frames
        out = np.zeros((n, N_TILES, 32), np.uint8)
        for s in range(0, n, 24):
            e = min(n, s + 24)
            v = np.unpackbits(self.valid_packed[s:e]).reshape(e - s, ROWS, COLS).astype(bool)
            vp = np.zeros((e - s, ROWS + 8, COLS), bool)
            vp[:, :ROWS, :] = v
            vt = vp.reshape(e - s, TILE_ROWS, PATCH, TILE_COLS, PATCH).transpose(0, 1, 3, 2, 4).reshape(e - s, N_TILES, PATCH * PATCH)
            out[s:e] = np.packbits(vt, axis=2)
        self._valid_tiles_packed = out
        return out

    def tiles_q(self, grid, frame_i, tile_idx):
        tq = self.tiles_q_all()
        if tile_idx is None:
            return tq[int(frame_i)].reshape(N_TILES, PATCH, PATCH)
        return tq[int(frame_i)][tile_idx].reshape(len(tile_idx), PATCH, PATCH)

    def tiles_q_flat(self, frame_i):
        """(6600,256) uint8 view of all tiles of a frame (no copy)."""
        return self.tiles_q_all()[int(frame_i)]

    def tiles_valid(self, grid, frame_i, tile_idx):
        vp = self.valid_tiles_packed(grid)
        if tile_idx is None:
            return np.unpackbits(vp[int(frame_i)], axis=1)[:, :PATCH * PATCH].astype(bool).reshape(N_TILES, PATCH, PATCH)
        packed = vp[int(frame_i)][tile_idx]           # (B,32)
        bits = np.unpackbits(packed, axis=1)[:, :PATCH * PATCH]
        return bits.astype(bool).reshape(len(tile_idx), PATCH, PATCH)

    def tiles_valid_flat(self, frame_i, grid=None):
        vp = self.valid_tiles_packed(grid)
        return np.unpackbits(vp[int(frame_i)], axis=1)[:, :PATCH * PATCH].astype(bool)

    def issues(self):
        """All valid issues of the day: inputs T-10,T-5,T present; >=1 target present.

        Yields dict(t_ms, in_idx=(i0,i1,i2), tgt_idx=(12 ints, -1 missing), lead_obs=(12,) bool).
        Day-local (inputs/targets must be inside the same UTC day) exactly like the
        Phase-2 builder. Issues are ordered by T (causal).
        """
        slots = self.slots
        idx = self.slot_index
        out = []
        for T in slots:
            i0 = idx.get(int(T) - 2 * SLOT_MS)
            i1 = idx.get(int(T) - SLOT_MS)
            i2 = idx.get(int(T))
            if i0 is None or i1 is None or i2 is None:
                continue
            tgt = []
            obs = []
            for l in LEADS_MIN:
                j = idx.get(int(T) + l * 60000)
                tgt.append(j if j is not None else -1)
                obs.append(j is not None)
            if not any(obs):
                continue
            out.append({"t_ms": int(T), "in_idx": (int(i0), int(i1), int(i2)),
                        "tgt_idx": tuple(int(x) for x in tgt), "lead_obs": obs})
        return out

    @property
    def slots(self):
        return [int(t) for t in self.slot_ms]


def select_tiles_for_issue(issue_counter, epoch, n_tiles=N_TILES, batch_tiles=256, seed=20261231):
    """Deterministic uniform random subset of ALL tiles (no geographic exclusion)."""
    rng = np.random.default_rng(int(seed) + int(epoch) * 1_000_003 + int(issue_counter) * 7919)
    k = min(int(batch_tiles), int(n_tiles))
    return np.sort(rng.choice(int(n_tiles), size=k, replace=False)).astype(np.int32)


# ---------------------------------------------------------------------------#
# Push day shards to orphan branch (preserves existing frames/ and full/ entries)
# ---------------------------------------------------------------------------#
def _run(args, cwd, env=None, input_bytes=None, check=True):
    r = subprocess.run(args, cwd=str(cwd), env=env, input=input_bytes, capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError("cmd failed (%d): %s\n%s" % (
            r.returncode, " ".join(args[:6]), (r.stderr or r.stdout).decode("utf-8", "replace")[-800:]))
    return r


def push_full_shards(repo_dir, shards_dir, branch="radar-archive", message=None,
                     git_bin="git", now_ms=None, log=None):
    """Add/replace `full/*.npz` day shards in the orphan branch, keeping all
    other entries (e.g. live `frames/YYYY-MM-DD/*.npz`) intact. No retention
    pruning is applied to `full/` (historic archive)."""
    repo_dir = Path(repo_dir).resolve()
    shards_dir = Path(shards_dir).resolve()
    files = sorted(shards_dir.glob("*.npz"))
    if not files:
        return {"pushed": False, "reason": "no_shards"}
    now_dt = dt.datetime.fromtimestamp((now_ms if now_ms else 1_000 * dt.datetime.now(dt.timezone.utc).timestamp()) / 1000.0,
                                       dt.timezone.utc)
    msg = message or ("radar-archive: full-territory shards %s" % now_dt.strftime("%Y-%m-%dT%H:%MZ"))
    git = [git_bin, "-C", str(repo_dir)]
    tmp_ref = "refs/full-push-tmp/%s" % branch
    r = _run(git + ["ls-remote", "--heads", "origin", branch], repo_dir)
    parent = r.stdout.decode().split()[0] if r.stdout.strip() else None
    entries = {}
    if parent:
        _run(git + ["fetch", "--no-tags", "--filter=blob:none", "origin",
                    "refs/heads/%s:%s" % (branch, tmp_ref)], repo_dir)
        parent = _run(git + ["rev-parse", tmp_ref], repo_dir).stdout.decode().strip()
        raw = subprocess.run(git + ["ls-tree", "-r", "-z", parent], cwd=str(repo_dir),
                             capture_output=True).stdout
        for item in raw.split(b"\0"):
            if not item:
                continue
            meta, path = item.split(b"\t", 1)
            mode, typ, sha = meta.decode("ascii").split(" ")
            if typ == "blob":
                entries[path.decode("utf-8")] = (mode, sha)
        _run(git + ["update-ref", "-d", tmp_ref], repo_dir, check=False)
    added, replaced, unchanged = [], [], []
    for f in files:
        rel = "full/%s" % f.name
        sha = _run(git + ["hash-object", "-w", str(f)], repo_dir).stdout.decode().strip()
        old = entries.get(rel)
        if old and old[1] == sha:
            unchanged.append(rel)
            continue
        if old:
            replaced.append(rel)
        else:
            added.append(rel)
        entries[rel] = ("100644", sha)
    if not added and not replaced:
        return {"pushed": False, "reason": "up_to_date", "branch": branch, "parent": parent,
                "unchanged": len(unchanged)}
    lines = "".join("%s %s\t%s\n" % (m, s, p) for p, (m, s) in sorted(entries.items()))
    with tempfile.TemporaryDirectory(prefix="full-branch-idx-") as td:
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = os.path.join(td, "index")
        _run(git + ["update-index", "--add", "--index-info"], repo_dir, env=env,
             input_bytes=lines.encode("utf-8"))
        tree = _run(git + ["write-tree", "--missing-ok"], repo_dir, env=env).stdout.decode().strip()
    cenv = dict(os.environ)
    cenv.setdefault("GIT_AUTHOR_NAME", "github-actions[bot]")
    cenv.setdefault("GIT_AUTHOR_EMAIL", "actions@users.noreply.github.com")
    cenv.setdefault("GIT_COMMITTER_NAME", cenv["GIT_AUTHOR_NAME"])
    cenv.setdefault("GIT_COMMITTER_EMAIL", cenv["GIT_AUTHOR_EMAIL"])
    cenv["GIT_AUTHOR_DATE"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cenv["GIT_COMMITTER_DATE"] = cenv["GIT_AUTHOR_DATE"]
    commit = _run(git + ["commit-tree", tree, "-m", msg], repo_dir, env=cenv).stdout.decode().strip()
    if parent:
        push = git + ["push", "--no-progress",
                      "--force-with-lease=refs/heads/%s:%s" % (branch, parent),
                      "origin", "%s:refs/heads/%s" % (commit, branch)]
    else:
        push = git + ["push", "--no-progress", "origin", "%s:refs/heads/%s" % (commit, branch)]
    _run(push, repo_dir)
    total_bytes = int(sum(f.stat().st_size for f in files))
    if log:
        log("radar-archive: pushed %s full shards: +%d replaced %d unchanged %d, total tree entries %d" % (
            commit[:10], len(added), len(replaced), len(unchanged), len(entries)))
    return {"pushed": True, "branch": branch, "commit": commit, "parent": parent, "tree": tree,
            "n_added": len(added), "n_replaced": len(replaced), "n_unchanged": len(unchanged),
            "n_tree_entries": len(entries), "shards_bytes": total_bytes,
            "pushed_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")}
