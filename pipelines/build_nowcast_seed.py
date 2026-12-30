# -*- coding: utf-8 -*-
"""Build the compact warm-start seed for Engine A from local SRI 1 km caches.

Source corpus used in the workspace: work_enscal/cache/sri1km_*.npz
(81 days x 10 frames/day, 1400x1200 float16 mm/h, 1 km DPC grid).
Sequences of 4 consecutive frames at 5-minute spacing are converted to
uint8 quantised rain-rate patches 16x16 px (1 km): 3 input frames -> target.
The last 20% of distinct days (chronological) are held out as validation.
No GB of cache is committed: only this compact .npz seed.

Usage:
  python pipelines/build_nowcast_seed.py \
      --sri-cache ../work_enscal/cache \
      --out data/nowcast_ml/seed_patches.npz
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

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.nowcast_ml import dpc  # noqa: E402

SEED_SCHEMA = "meteorisk-nowcast-seed-v1"


def parse_name(path):
    base = os.path.basename(path)
    # sri1km_YYYYMMDD_HHMM.npz
    parts = base.replace(".npz", "").split("_")
    return parts[1], parts[2]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build compact nowcast_ml seed from SRI 1 km cache")
    ap.add_argument("--sri-cache", default=str(ROOT_DEFAULT.parent / "work_enscal" / "cache"))
    ap.add_argument("--out", default=str(ROOT_DEFAULT / "data" / "nowcast_ml" / "seed_patches.npz"))
    ap.add_argument("--per-seq", type=int, default=6, help="patches per 4-frame sequence")
    ap.add_argument("--max-val-frac", type=float, default=0.2)
    args = ap.parse_args(argv)

    cache = Path(args.sri_cache)
    files = sorted(glob.glob(str(cache / "sri1km_*.npz")))
    if not files:
        raise SystemExit("no sri1km_*.npz files in %s" % cache)

    by_day = {}
    for f in files:
        day, hhmm = parse_name(f)
        t = dt.datetime.strptime(day + hhmm, "%Y%m%d%H%M").replace(tzinfo=dt.timezone.utc)
        by_day.setdefault(day, []).append((int(t.timestamp() * 1000), f))
    for d in by_day:
        by_day[d].sort()

    days = sorted(by_day)
    n_val_days = max(1, int(round(len(days) * args.max_val_frac))) if len(days) > 2 else 0
    val_days = set(days[-n_val_days:]) if n_val_days else set()

    Xs, Ys, DAYs, TMs, SPLITs, BLOCKs = [], [], [], [], [], []
    n_seq = 0
    for day in days:
        frames = by_day[day]
        # find 4-frame sequences with exact 5-minute spacing
        cache_q = {}
        for i in range(len(frames) - 3):
            win = frames[i:i + 4]
            if any(win[j + 1][0] - win[j][0] != 300000 for j in range(3)):
                continue
            qs = []
            for tm, fp in win:
                if fp not in cache_q:
                    z = np.load(fp)
                    arr = z["arr"].astype(np.float32)
                    cache_q[fp] = dpc.sri_mmh_to_q(arr)
                qs.append(cache_q[fp])
            target = qs[-1]
            blocks = dpc.choose_blocks(target, k=args.per_seq, min_sum=1)
            if not blocks:
                continue
            x, y = dpc.extract_patches(qs, blocks)
            n_seq += 1
            for k in range(len(blocks)):
                Xs.append(x[k])
                Ys.append(y[k])
                DAYs.append(day)
                TMs.append(win[-1][0])
                SPLITs.append(1 if day in val_days else 0)
                BLOCKs.append(blocks[k])
            cache_q.clear()

    if not Xs:
        raise SystemExit("no 5-minute 4-frame sequences found in cache")

    X = np.stack(Xs).astype(np.uint8)
    Y = np.stack(Ys).astype(np.uint8)
    RV = np.zeros((len(Xs), dpc.RV_DIM), np.float32)  # no historical RainViewer coverage in seed
    day_arr = np.asarray(DAYs, dtype="<U10")
    time_ms = np.asarray(TMs, np.int64)
    split = np.asarray(SPLITs, np.uint8)
    blocks_arr = np.asarray(BLOCKs, np.int16)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, X=X, Y=Y, RV=RV, day=day_arr, time_ms=time_ms,
        split=split, blocks=blocks_arr,
    )
    meta = {
        "schema": SEED_SCHEMA,
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "work_enscal/cache/sri1km_*.npz (DPC SRI 1 km cache, local workspace corpus)",
        "source_files": len(files),
        "source_days": len(days),
        "sequences": n_seq,
        "n_samples": int(len(Xs)),
        "n_train": int((split == 0).sum()),
        "n_val": int((split == 1).sum()),
        "val_days": sorted(val_days),
        "patch_px": dpc.PATCH,
        "frames_in": dpc.N_IN,
        "frame_spacing_s": dpc.STEP_S,
        "lead_min": dpc.LEAD_MIN,
        "quantisation": "q = round(255*log1p(clip(R_mmh,0,100))/log1p(100))",
        "rv_context": "zeros in seed (no historical RainViewer for these days); live batches join real RainViewer context",
        "seed_file": str(out.name),
        "seed_sha256": sha256_file(out),
        "seed_bytes": out.stat().st_size,
        "note": "compact warm-start seed; cache completa NON committata. Rigenerabile con pipelines/build_nowcast_seed.py",
    }
    meta_path = out.with_name("seed_meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes; samples", len(Xs),
          "train", int((split == 0).sum()), "val", int((split == 1).sum()),
          "days", len(days), "val_days", sorted(val_days), flush=True)
    print("seed_sha256", meta["seed_sha256"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
