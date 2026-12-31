# -*- coding: utf-8 -*-
"""Build the compact multi-lead seed (+5..+60) for Engine A from SRI 1 km cache.

Phase 1 (forward-only, NEW datasets): the existing data/nowcast_ml/seed_multilead.npz
is frozen and is NOT rewritten. This builder now emits a v2 file with:
  - tile sampling WITHOUT looking at the target/future frames (`uniform_no_target`
    default: deterministic pseudo-random land tiles; the legacy target-scored
    selection remains available with --sampling legacy_target for reproducing
    the old seed);
  - per-pixel validity masks `VALID` (N, 15, 16, 16) = 3 input frames + 12 target
    leads (1 = valid pixel, 0 = invalid/outside coverage). Invalid pixels are
    never silently treated as zero rain: they are excluded by the consumers;
  - deduplication of (day, tile, issue) keys and exact (X,Y) pairs (`--dedupe`,
    default on) with a report;
  - chronological split aligned on contiguous-day event blocks with purge
    embargo (`--split-mode event_chrono` default, splits 0=train, 1=val,
    2=test, 3=purged; `legacy_val` keeps the old last-20%-of-days train/val
    split for reproduction);
  - NWP context from the causal `nwp.features_at` (only archive hours <= issue
    time within 3 h; missing fields have mask 0).

Per day: 3 issue times (10:45, 10:50, 10:55 UTC) from 5-min SRI frames
(10:35..12:00 complete). Per issue: 3 input frames -> 12 target frames
(+5..+60 min). Output default: data/nowcast_ml/seed_multilead_v2.npz.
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

from engines.nowcast_ml import dataset_splits as DS, dpc, features as F, nwp, sri_fetch  # noqa: E402

ISSUE_TIMES = ("10:45", "10:50", "10:55")
K_ACTIVE = 4
K_RANDOM = 6
K_UNIFORM = K_ACTIVE + K_RANDOM


def parse_day(d):
    return dt.datetime.strptime(d, "%Y%m%d").replace(tzinfo=dt.timezone.utc)


def select_tiles_no_target(n_tiles, k, seed):
    """Deterministic uniform tile selection independent of any target/future frame."""
    rng = np.random.default_rng(int(seed))
    kk = min(int(k), int(n_tiles))
    return [int(t) for t in rng.choice(int(n_tiles), size=kk, replace=False)]


def select_tiles_target_legacy(tile_sum, tgt_offs, n_tiles, seed, k_active=K_ACTIVE, k_random=K_RANDOM):
    """Legacy (audit P1) target-scored selection, kept only for reproducing the old seed."""
    score = np.zeros(n_tiles, np.float64)
    for o in tgt_offs:
        score += tile_sum[o]
    order = np.argsort(score, kind="stable")[::-1]
    active = [int(t) for t in order if score[t] > 0][:k_active]
    rng = np.random.default_rng(int(seed))
    rand = [int(t) for t in rng.choice(n_tiles, size=min(k_random, n_tiles), replace=False)]
    return active + rand


def tile_valid_mask(valid_grid, r0, c0, patch=dpc.PATCH):
    """Extract a boolean validity tile from a full-grid valid mask."""
    return np.asarray(valid_grid[r0:r0 + patch, c0:c0 + patch], dtype=bool)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build multi-lead seed for Engine A")
    ap.add_argument("--sri-cache", required=True)
    ap.add_argument("--grid", default=str(ROOT / "data" / "nowcast_ml" / "italia_grid.npz"))
    ap.add_argument("--nwp", default=str(ROOT / "data" / "nowcast_ml" / "nwp" / "nwp_context.npz"))
    ap.add_argument("--out", default=str(ROOT / "data" / "nowcast_ml" / "seed_multilead_v2.npz"))
    ap.add_argument("--max-val-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--embargo-days", type=int, default=1)
    ap.add_argument("--event-gap-days", type=int, default=0,
                    help="0 = one event block per day; 1 = merge contiguous calendar days into one event block")
    ap.add_argument("--split-mode", choices=("event_chrono", "legacy_val"), default="event_chrono")
    ap.add_argument("--sampling", choices=("uniform_no_target", "legacy_target"), default="uniform_no_target")
    ap.add_argument("--dedupe", dest="dedupe", action="store_true", default=True)
    ap.add_argument("--no-dedupe", dest="dedupe", action="store_false")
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

    # legacy split: last 20% of distinct days held out
    n_val_days = max(1, int(round(len(days) * args.max_val_frac))) if len(days) > 2 else 0
    val_days = set(days[-n_val_days:]) if n_val_days else set()
    print("days", len(days), "val_days", len(val_days), val_days and sorted(val_days)[0], "tiles", n_tiles)

    Xs, Ys, VALIDs, CTXs, DAYs, TMs, TILEs, ISSUEs = [], [], [], [], [], [], [], []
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
            fr = sri_fetch.load_frame(p)
            frames[ts] = (fr["q"], fr["valid"])
        if not frames:
            print("skip day (incomplete frames)", day)
            continue
        q_by_offset = {int((ts - base_ms) // 60000): q for ts, (q, _v) in frames.items()}
        v_by_offset = {int((ts - base_ms) // 60000): v for ts, (_q, v) in frames.items()}
        r1, c1 = tile_r0 + dpc.PATCH, tile_c0 + dpc.PATCH
        tgt_union = sorted({(int(h.split(":")[0]) * 60 + int(h.split(":")[1])) + 5 * (l + 1)
                            for h in ISSUE_TIMES for l in range(12)})
        tile_sum = {}
        if args.sampling == "legacy_target":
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
            sel_seed = 20261230 + (int(day) % 1000000) * 10 + ii * 17
            if args.sampling == "uniform_no_target":
                chosen = select_tiles_no_target(n_tiles, K_UNIFORM, sel_seed)
            else:
                chosen = select_tiles_target_legacy(tile_sum, tgt_offs, n_tiles, sel_seed)
            # remove duplicates inside the same issue (active and random may overlap)
            chosen = list(dict.fromkeys(int(t) for t in chosen))
            if not chosen:
                continue
            nwp_vals, nwp_mask = nwp.features_at(arch, issue_ms, W)
            ctx_all = F.build_context(n_tiles, issue_ms, orog_norm, nwp_vals, nwp_mask, None, False)
            for ti in chosen:
                r0, c0 = int(tile_r0[ti]), int(tile_c0[ti])
                x = np.stack([q_by_offset[o][r0:r0 + dpc.PATCH, c0:c0 + dpc.PATCH] for o in in_offs]).astype(np.uint8)
                y = np.stack([q_by_offset[o][r0:r0 + dpc.PATCH, c0:c0 + dpc.PATCH] for o in tgt_offs]).astype(np.uint8)
                vin = np.stack([tile_valid_mask(v_by_offset[o], r0, c0) for o in in_offs]).astype(np.uint8)
                vtgt = np.stack([tile_valid_mask(v_by_offset[o], r0, c0) for o in tgt_offs]).astype(np.uint8)
                Xs.append(x)
                Ys.append(y)
                VALIDs.append(np.concatenate([vin, vtgt], axis=0))
                CTXs.append(ctx_all[ti].astype(np.float16))
                DAYs.append(day)
                TMs.append(issue_ms)
                TILEs.append(ti)
                ISSUEs.append(ii)
    if not Xs:
        raise SystemExit("no multi-lead sequences built")
    X = np.stack(Xs).astype(np.uint8)
    Y = np.stack(Ys).astype(np.uint8)
    VALID = np.stack(VALIDs).astype(np.uint8)
    CTX = np.stack(CTXs).astype(np.float16)
    day_arr = np.asarray(DAYs, dtype="<U10")
    tile_arr = np.asarray(TILEs, np.int16)
    issue_arr = np.asarray(ISSUEs, np.uint8)
    tm_arr = np.asarray(TMs, np.int64)

    dedupe_report = None
    if args.dedupe:
        keep, dedupe_report = DS.dedupe_indices(X, Y, day_arr, tile_arr, issue_arr)
        X, Y, VALID, CTX = X[keep], Y[keep], VALID[keep], CTX[keep]
        day_arr, tm_arr, tile_arr, issue_arr = day_arr[keep], tm_arr[keep], tile_arr[keep], issue_arr[keep]

    if args.split_mode == "legacy_val":
        split_arr = np.asarray([1 if str(d) in val_days else 0 for d in day_arr], np.uint8)
        split_info = {"mode": "legacy_val", "val_days": sorted(val_days)}
    else:
        sp = DS.chronological_event_split(sorted(set(str(d) for d in day_arr)),
                                          val_frac=args.val_frac, test_frac=args.test_frac,
                                          embargo_days=args.embargo_days, event_gap_days=args.event_gap_days)
        split_arr = DS.split_codes_for_days(day_arr, sp["day_split"])
        split_info = {"mode": "event_chrono", "params": sp["params"],
                      "days": {str(k): v for k, v in sp["days"].items()},
                      "events": sp["events"], "val_days": sp["days"][1]}
    leakage = DS.find_cross_split_leakage(X, Y, day_arr, tile_arr, split_arr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, Y=Y, VALID=VALID, CTX=CTX,
                        day=day_arr, time_ms=tm_arr, split=split_arr,
                        tile_id=tile_arr, issue_idx=issue_arr)
    valid_in = VALID[:, :3].astype(np.float32)
    valid_tgt = VALID[:, 3:].astype(np.float32)
    meta = {
        "schema": "meteorisk-nowcast-multilead-seed-v2",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "DPC SRI 1 km cache (5-min frames 10:35-12:00 UTC)",
        "issue_times_utc": list(ISSUE_TIMES),
        "leads_min": list(range(5, 61, 5)),
        "n_samples": int(len(X)),
        "n_train": int((split_arr == 0).sum()),
        "n_val": int((split_arr == 1).sum()),
        "n_test": int((split_arr == 2).sum()),
        "n_purged": int((split_arr == 3).sum()),
        "n_days": int(len(set(day_arr.tolist()))),
        "patch_px": dpc.PATCH, "frames_in": dpc.N_IN,
        "sampling": args.sampling,
        "sampling_note": ("uniform deterministic pseudo-random tiles, independent of target/future frames"
                          if args.sampling == "uniform_no_target" else "LEGACY target-scored selection (audit P1)"),
        "valid_mask": {
            "array": "VALID", "shape": list(VALID.shape),
            "layout": "N,15,16,16 = 3 input frames + 12 target leads (+5..+60); 1=valid, 0=invalid/outside coverage",
            "valid_fraction_input": round(float(valid_in.mean()), 6),
            "valid_fraction_target": round(float(valid_tgt.mean()), 6),
        },
        "dedupe": dedupe_report,
        "split": split_info,
        "leakage_check": leakage,
        "grid": "italia_grid stride 12",
        "nwp": "Open-Meteo historical-forecast-api 6 coarse points IDW; causal hour <= issue time within 3h; masks from actual availability",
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
