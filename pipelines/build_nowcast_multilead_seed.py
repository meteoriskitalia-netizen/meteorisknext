# -*- coding: utf-8 -*-
"""Build the compact multi-lead seed (+5..+60) for Engine A from SRI 1 km cache.

Per day: 3 issue times (10:45, 10:50, 10:55 UTC) from 5-min SRI frames
(10:35..12:00 complete). Per issue: 3 input frames -> 12 target frames
(+5..+60 min). Patch selection on the fixed Italy tile lattice
(data/nowcast_ml/italia_grid.npz, 16x16 px stride 12): top-6 tiles by mean
target rain mass + 2 deterministic pseudo-random land tiles (dry/quiet/birth
coverage). Context per sample: orography (6) + cyclic time (4) + NWP 20 fields
and 20 masks from data/nowcast_ml/nwp/nwp_context.npz; RainViewer context is
mask 0 in the historical seed (no historical RainViewer coverage for these days).

Output: data/nowcast_ml/seed_multilead.npz (compact; X/Y uint8, CTX float16).
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.nowcast_ml import dpc, features as F, nwp, sri_fetch  # noqa: E402

ISSUE_TIMES = ("10:45", "10:50", "10:55")
K_ACTIVE = 4
K_RANDOM = 6


def parse_day(d):
    return dt.datetime.strptime(d, "%Y%m%d").replace(tzinfo=dt.timezone.utc)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build multi-lead seed for Engine A")
    ap.add_argument("--sri-cache", required=True)
    ap.add_argument("--grid", default=str(ROOT / "data" / "nowcast_ml" / "italia_grid.npz"))
    ap.add_argument("--nwp", default=str(ROOT / "data" / "nowcast_ml" / "nwp" / "nwp_context.npz"))
    ap.add_argument("--out", default=str(ROOT / "data" / "nowcast_ml" / "seed_multilead.npz"))
    ap.add_argument("--max-val-frac", type=float, default=0.2)
    args = ap.parse_args(argv)

    cache = Path(args.sri_cache)
    days = sorted({os.path.basename(p).split("_")[1] for p in glob.glob(str(cache / "sri1km_*.npz"))})
    if not days:
        raise SystemExit("no sri1km_*.npz days in %s" % cache)

    g = np.load(args.grid, allow_pickle=False)
    tile_r0 = g["tile_r0"].astype(np.int32)
    tile_c0 = g["tile_c0"].astype(np.int32)
    orog_norm = F.normalize_orog(g["tile_orog_raw"])
    n_tiles = len(tile_r0)
    arch = nwp.load_archive(args.nwp)
    W = nwp.idw_matrix(np.stack([arch["lat"], arch["lon"]], axis=1),
                       np.stack([g["tile_lat"], g["tile_lon"]], axis=1), k=4)

    # chronological split: last 20% of distinct days held out (same rule as legacy seed)
    n_val_days = max(1, int(round(len(days) * args.max_val_frac))) if len(days) > 2 else 0
    val_days = set(days[-n_val_days:]) if n_val_days else set()
    print("days", len(days), "val_days", len(val_days), val_days and sorted(val_days)[0], "tiles", n_tiles)

    Xs, Ys, CTXs, DAYs, TMs, SPLITs, TILEs, ISSUEs = [], [], [], [], [], [], [], []
    for day in days:
        d0 = parse_day(day)
        base_ms = int(d0.timestamp() * 1000)
        frames = {}
        for k in range(0, 18):  # 10:35 + 5*k minutes, 10:35..12:00
            ts = base_ms + (10 * 60 + 35) * 60000 + k * 300000
            p = sri_fetch.find_cache_file(cache, ts)
            if p is None:
                frames = None
                break
            frames[ts] = sri_fetch.load_frame(p)["q"]
        if not frames:
            print("skip day (incomplete frames)", day)
            continue
        q_by_offset = {int((ts - base_ms) // 60000): q for ts, q in frames.items()}
        # per-day tile window sums (int32 integral image) once per target frame
        r1, c1 = tile_r0 + dpc.PATCH, tile_c0 + dpc.PATCH
        tgt_union = sorted({(int(h.split(":")[0]) * 60 + int(h.split(":")[1])) + 5 * (l + 1)
                            for h in ISSUE_TIMES for l in range(12)})
        tile_sum = {}
        for o in tgt_union:
            q = q_by_offset[o].astype(np.int32)
            csum = np.zeros((q.shape[0] + 1, q.shape[1] + 1), np.int32)
            csum[1:, 1:] = q.cumsum(0).cumsum(1)
            tile_sum[o] = (csum[r1, c1] - csum[tile_r0, c1] - csum[r1, tile_c0] + csum[tile_r0, tile_c0]).astype(np.float64)
        for ii, hhmm in enumerate(ISSUE_TIMES):
            hh, mm = [int(x) for x in hhmm.split(":")]
            t_min = hh * 60 + mm
            in_offs = [t_min - 10, t_min - 5, t_min]
            tgt_offs = [t_min + 5 * (l + 1) for l in range(12)]
            if any(o not in q_by_offset for o in in_offs + tgt_offs):
                continue
            issue_ms = base_ms + t_min * 60000
            score = np.zeros(n_tiles, np.float64)
            for o in tgt_offs:
                score += tile_sum[o]
            order = np.argsort(score, kind="stable")[::-1]
            active = [int(t) for t in order if score[t] > 0][:K_ACTIVE]
            rng = np.random.default_rng(20261230 + (int(day) % 1000000) * 10 + ii * 17)
            rand = [int(t) for t in rng.choice(n_tiles, size=min(K_RANDOM, n_tiles), replace=False)]
            chosen = active + rand
            if not chosen:
                continue
            nwp_vals, nwp_mask = nwp.features_at(arch, issue_ms, W)
            ctx_all = F.build_context(n_tiles, issue_ms, orog_norm, nwp_vals, nwp_mask, None, False)
            for ti in chosen:
                r0, c0 = int(tile_r0[ti]), int(tile_c0[ti])
                x = np.stack([q_by_offset[o][r0:r0 + dpc.PATCH, c0:c0 + dpc.PATCH] for o in in_offs]).astype(np.uint8)
                y = np.stack([q_by_offset[o][r0:r0 + dpc.PATCH, c0:c0 + dpc.PATCH] for o in tgt_offs]).astype(np.uint8)
                Xs.append(x)
                Ys.append(y)
                CTXs.append(ctx_all[ti].astype(np.float16))
                DAYs.append(day)
                TMs.append(issue_ms)
                SPLITs.append(1 if day in val_days else 0)
                TILEs.append(ti)
                ISSUEs.append(ii)
    if not Xs:
        raise SystemExit("no multi-lead sequences built")
    X = np.stack(Xs).astype(np.uint8)
    Y = np.stack(Ys).astype(np.uint8)
    CTX = np.stack(CTXs).astype(np.float16)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, Y=Y, CTX=CTX,
                        day=np.asarray(DAYs, dtype="<U10"),
                        time_ms=np.asarray(TMs, np.int64),
                        split=np.asarray(SPLITs, np.uint8),
                        tile_id=np.asarray(TILEs, np.int16),
                        issue_idx=np.asarray(ISSUEs, np.uint8))
    meta = {
        "schema": "meteorisk-nowcast-multilead-seed-v1",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "DPC SRI 1 km cache (81 days, 5-min frames 10:35-12:00 UTC)",
        "issue_times_utc": list(ISSUE_TIMES),
        "leads_min": list(range(5, 61, 5)),
        "n_samples": int(len(X)),
        "n_train": int((np.asarray(SPLITs) == 0).sum()),
        "n_val": int((np.asarray(SPLITs) == 1).sum()),
        "n_days": int(len(set(DAYs))),
        "val_days": sorted(val_days),
        "k_active": K_ACTIVE, "k_random": K_RANDOM,
        "patch_px": dpc.PATCH, "frames_in": dpc.N_IN,
        "grid": "italia_grid stride 12",
        "nwp": "Open-Meteo historical-forecast-api 12 coarse points IDW; hour 11 UTC (nearest to issue)",
        "rv_context": "mask 0 in seed (no historical RainViewer)",
        "features_dim": int(CTX.shape[1]),
        "seed_file": out.name,
        "seed_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "seed_bytes": out.stat().st_size,
    }
    out.with_name(out.stem + "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes; samples", len(X), "train", meta["n_train"], "val", meta["n_val"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
