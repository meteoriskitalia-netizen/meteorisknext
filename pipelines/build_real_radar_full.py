# -*- coding: utf-8 -*-
"""REAL_RADAR_FULL - full-territory (land+sea) + all 5-min frames dataset manifest.

This does NOT overwrite REAL_RADAR_{TRAIN,VALIDATION,TEST}; it describes a new
dataset built from the daily full-resolution shards stored on the orphan branch
`radar-archive` under `full/YYYY-MM-DD.npz` (frames NEVER go on main).

Design
  - Grid: data/nowcast_ml/full_grid.npz -> 6,600 tiles 16x16 km (88x75) covering
    the entire SRI 1400x1200 1 km grid (land 304,935 px + sea 1,375,065 px).
  - Time: ALL 5-min SRI slots of every day (up to 288/day). An issue is every
    slot T with T-10, T-5, T present and at least one target T+5..T+60 present
    (day-local). Every frame of a day is used as input and/or target.
  - Split: same day split as REAL_RADAR (train 53 / val 12 / test 16, 0 shared
    days); days available outside the 81-day split (2026-12-30/31) go to
    `extra` (RainViewer-covered days, used only as extra RV training context).
  - Never materialises tile samples: the materialised size would be >1.5 TB.
    Training/eval stream tiles from the day shards on the fly.
  - Missing targets: LEAD_OBSERVED=0 and excluded from loss/metrics (never 0).
  - Valid mask: preserved per pixel; invalid radar pixels excluded (never 0).
  - RainViewer external context: mask=1 only where archived observed frames
    exist (data/rainviewer/*.jsonl, max age 600 s); mask=0 otherwise.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.nowcast_ml import full_store as FS, dpc  # noqa: E402

LEADS = list(range(5, 61, 5))
SLOT_MS = 300000
SCHEMA = "meteorisk-real-radar-full-dataset-v1"


def sha256_file(path):
    return FS.sha256_file(path)


def issues_from_slots(slots_ms):
    s = set(int(x) for x in slots_ms)
    out = []
    for T in sorted(s):
        if (T - 2 * SLOT_MS) not in s or (T - SLOT_MS) not in s:
            continue
        obs = [(T + l * 60000) in s for l in LEADS]
        if not any(obs):
            continue
        out.append({"t_ms": T, "lead_obs": obs})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build REAL_RADAR_FULL manifest (frames on branch, manifest on main)")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--meta-dir", required=True, help="local cache/meta dir with per-day meta json (slots, shard sha)")
    ap.add_argument("--shards-dir", default="", help="optional local full/ dir to confirm shard files")
    ap.add_argument("--grid", default="data/nowcast_ml/full_grid.npz")
    ap.add_argument("--out", default="data/datasets/real_radar_full/manifest.json")
    ap.add_argument("--branch", default="radar-archive")
    ap.add_argument("--branch-commit", default="")
    ap.add_argument("--created-at", default="")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    meta_dir = Path(args.meta_dir)
    grid_path = root / args.grid
    grid = FS.load_full_grid(grid_path)
    grid_meta = grid["meta"]
    n_tiles = grid["n_tiles"]

    split_doc = json.loads((root / "data" / "datasets" / "real_radar" / "manifest.json").read_text(encoding="utf-8"))
    day_split = split_doc["split"]["day_split"]
    name_map = {0: "train", 1: "val", 2: "test"}
    rv_recs = dpc.load_rainviewer_records(root)

    days = []
    for mp in sorted(meta_dir.glob("*.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        if not m.get("complete") or not m.get("shard_sha256"):
            continue
        day = m["day"]
        slots_ms = sorted(int(dt.datetime.fromisoformat(k.replace("Z", "+00:00")).timestamp() * 1000)
                          for k in (m.get("ok_metrics") or {}).keys())
        issues = issues_from_slots(slots_ms)
        obs_counts = {str(l): 0 for l in LEADS}
        rv_matched = 0
        for it in issues:
            for l, ok in zip(LEADS, it["lead_obs"]):
                if ok:
                    obs_counts[str(l)] += 1
            _vec, meta_rv = dpc.rv_context_for_time(root, int(it["t_ms"] // 1000), _cache=rv_recs)
            if meta_rv.get("matched"):
                rv_matched += 1
        used_in = set()
        used_tgt = set()
        s = set(slots_ms)
        for it in issues:
            T = it["t_ms"]
            for d in (-2, -1, 0):
                j = T + d * SLOT_MS
                if j in s:
                    used_in.add(j)
            for l, ok in zip(LEADS, it["lead_obs"]):
                j = T + l * 60000
                if ok and j in s:
                    used_tgt.add(j)
        sp = name_map.get(int(day_split[day]), "extra") if day in day_split else "extra"
        days.append({
            "day": day, "split": sp,
            "shard": "full/%s.npz" % day, "shard_bytes": int(m["shard_bytes"]),
            "shard_sha256": m["shard_sha256"],
            "n_frames": int(m["n_ok"]), "n_slots_expected": int(m.get("n_expected_slots", 288)),
            "n_slots_non_ok": int(len(m.get("non_ok") or [])),
            "first_slot_utc": m.get("first_slot_utc"), "last_slot_utc": m.get("last_slot_utc"),
            "tiff_bytes_total": int(m.get("tiff_bytes_total") or 0),
            "n_issues": len(issues),
            "issues_observed_per_lead": obs_counts,
            "frames_used_as_input": len(used_in), "frames_used_as_target": len(used_tgt),
            "frames_used_any": len(used_in | used_tgt),
            "issues_rv_context_matched": int(rv_matched),
        })

    by_split = {}
    for sp in ("train", "val", "test", "extra"):
        ds = [d for d in days if d["split"] == sp]
        obs = {str(l): int(sum(d["issues_observed_per_lead"][str(l)] for d in ds)) for l in LEADS}
        by_split[sp] = {
            "n_days": len(ds), "days": [d["day"] for d in ds],
            "n_frames": int(sum(d["n_frames"] for d in ds)),
            "n_issues": int(sum(d["n_issues"] for d in ds)),
            "tile_samples": int(sum(d["n_issues"] for d in ds) * n_tiles),
            "observed_per_lead_issues": obs,
            "issues_rv_context_matched": int(sum(d["issues_rv_context_matched"] for d in ds)),
            "shard_bytes": int(sum(d["shard_bytes"] for d in ds)),
            "tiff_bytes_total": int(sum(d["tiff_bytes_total"] for d in ds)),
        }

    day_sets = [set(d["day"] for d in days if d["split"] == sp) for sp in ("train", "val", "test")]
    shared = (len(day_sets[0] & day_sets[1]) + len(day_sets[0] & day_sets[2]) + len(day_sets[1] & day_sets[2]))
    tot_issues = int(sum(d["n_issues"] for d in days))
    # materialised sample estimate: X 3*256 + Y 12*256 + VALID 15*256 bytes + ctx 69*4 bytes
    per_tile_sample_bytes = 3 * 256 + 12 * 256 + 15 * 256 + 69 * 4
    manifest = {
        "schema": SCHEMA,
        "created_at": args.created_at or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": "REAL_RADAR_FULL",
        "source": {
            "product": "DPC SRI 1 km (radar-api.protezionecivile.it), frame ogni 5 minuti UTC",
            "attribution": "DPC Radar API pubblica; opera derivata CC BY-SA 4.0",
            "frames_branch": args.branch, "frames_prefix": "full/",
            "branch_commit": args.branch_commit or None,
            "format": "npz: q uint8 (N,1400,1200) + valid_packed uint8 (N,210000 packbits) + slot_ms int64 + source",
            "frames_on_main": False,
        },
        "grid": {
            "path": args.grid, "sha256": sha256_file(grid_path), "schema": grid_meta.get("schema"),
            "n_tiles": n_tiles, "patch_px": 16, "tile_rows": 88, "tile_cols": 75,
            "grid_rows": 1400, "grid_cols": 1200,
            "grid_pixels": 1680000, "land_pixels": int(grid_meta.get("land_pixels") or 304935),
            "sea_pixels": int(grid_meta.get("sea_pixels") or 1375065),
            "coverage": "ENTIRE 1400x1200 SRI grid: land + sea (not only the 2610 land tiles of italia_grid.npz)",
            "old_grid_untouched": "data/nowcast_ml/italia_grid.npz (2610 land tiles)",
        },
        "issue_definition": {
            "slots": "all available 5-min UTC slots of the day (up to 288/day)",
            "inputs": "T-10, T-5, T minutes (same UTC day)",
            "targets": "T+5..T+60 minutes (12 leads, same UTC day)",
            "issue_valid_if": "3 inputs present and >=1 target present",
            "missing_target": "LEAD_OBSERVED=0, excluded from loss/metrics, never zero rain",
            "valid_mask": "per-pixel radar valid mask preserved; invalid pixels excluded, never zero",
            "sampling": "NONE: every available frame and every tile (all 6600) is part of the dataset; no target-based selection",
        },
        "features": {
            "spec": "engines/nowcast_ml/features.py (843 dims: radar 3x16x16 q/255, activity 6, RainViewer 18+mask, orography 6, time 4, NWP 20+20 mask)",
            "nwp_mask": "always 0 (no historical NWP archive for 2026-05..12; never invented)",
            "rainviewer": {
                "source": "data/rainviewer/*.jsonl (observed past frames only, max_age 600s)",
                "coverage": "active only on 2026-12-30 (from 18:40Z) and 2026-12-31 (recorder archive); mask=0 on the 81-day 2026-05-21..12-16 archive days (no historical RainViewer)",
                "issues_matched_total": int(sum(d["issues_rv_context_matched"] for d in days)),
            },
            "leakage": "features use ONLY frames T-10,T-5,T + static orography/time + RV observed <= T; no target/future frame in inputs; tile sampling independent of targets",
        },
        "splits": {
            "source": "data/datasets/real_radar/manifest.json split.day_split (same 81-day split as REAL_RADAR)",
            "train": by_split["train"], "val": by_split["val"], "test": by_split["test"],
            "extra": by_split["extra"],
            "n_shared_days_between_train_val_test": int(shared),
            "leakage": shared == 0,
        },
        "days": days,
        "totals": {
            "n_days": len(days), "n_frames_total": int(sum(d["n_frames"] for d in days)),
            "n_frames_expected_full": int(len(days) * 288),
            "n_issues_total": tot_issues,
            "tile_samples_total": int(tot_issues * n_tiles),
            "shard_bytes_total": int(sum(d["shard_bytes"] for d in days)),
            "tiff_bytes_source_total": int(sum(d["tiff_bytes_total"] for d in days)),
            "materialized_estimate_bytes": int(tot_issues * n_tiles * per_tile_sample_bytes),
            "materialized_per_tile_sample_bytes": per_tile_sample_bytes,
            "note": "tile_samples = issues x 6600 tiles; materialised arrays would be ~1.5 TB, so samples are streamed on the fly from day shards.",
        },
        "code": {
            "builder": "pipelines/build_real_radar_full.py",
            "grid_builder": "pipelines/build_full_grid.py",
            "store": "engines/nowcast_ml/full_store.py",
            "trainer_eval": "engines/nowcast_ml/full_territory.py",
        },
        "notes": [
            "REAL_RADAR_FULL does not overwrite REAL_RADAR_{TRAIN,VALIDATION,TEST} (old 6-tile/issue, 4 issues/day dataset kept for comparison).",
            "SEED datasets are never mixed into REAL_RADAR_FULL.",
            "2026-12-30/31 are available public days outside the 81-day split -> split 'extra' (RainViewer-covered); 2026-12-31 frames after the archive download cutoff are missing and declared.",
        ],
    }
    outp = root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", outp, outp.stat().st_size, "bytes; days", len(days), "frames", manifest["totals"]["n_frames_total"],
          "issues", tot_issues, "tile_samples", manifest["totals"]["tile_samples_total"],
          "shard_bytes", manifest["totals"]["shard_bytes_total"],
          "materialized_est_GB", round(manifest["totals"]["materialized_estimate_bytes"] / 1e9, 1),
          "splits", {k: (by_split[k]["n_days"], by_split[k]["n_frames"], by_split[k]["n_issues"]) for k in ("train", "val", "test", "extra")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
