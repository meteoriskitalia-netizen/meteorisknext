# -*- coding: utf-8 -*-
"""RainViewer recorder: compact per-frame context features in JSONL by UTC day.

Usage:
  python src/recorder_rainviewer.py --root . [--max-new 13] [--soft-fail]

Each new API frame (past 2 h + nowcast if any) is reduced to a 0.5-degree
echo-fraction grid, its 18 upstream context features are computed and one
compact JSON line is appended to data/rainviewer/YYYY-MM-DD.jsonl.
Already archived timestamps are skipped (idempotent). No PNG/tile is kept.

Weather data by RainViewer - https://www.rainviewer.com/
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import rainviewer_lib as rv

SCHEMA = "meteorisk-rainviewer-frame-v1"
DEFAULT_MAX_NEW = 13


def iso(ts):
    return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_archive(archive):
    """Return {frame_time: record}, duplicate count, malformed count."""
    records = {}
    dup = 0
    bad = 0
    if not archive.exists():
        return records, dup, bad
    for path in sorted(archive.glob("*.jsonl")):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    ts = int(rec["frame_time"])
                except Exception:
                    bad += 1
                    continue
                if ts in records:
                    dup += 1
                    continue
                records[ts] = rec
    return records, dup, bad


def append_record(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush()


def make_record(ts, kind, frame_path, api_generated, current, ctx, tiles_bytes, n_tiles, grid_meta=None):
    rec = {
        "schema": SCHEMA,
        "source": "rainviewer_public_weather_maps",
        "attribution": rv.ATTRIBUTION,
        "frame_time": int(ts),
        "frame_iso": iso(ts),
        "kind": kind,
        "api_generated": api_generated,
        "frame_path": frame_path,
        "tiles_bytes": int(tiles_bytes),
        "n_tiles": int(n_tiles),
        "echo_frac": current.get("rv_echo_frac_domain"),
    }
    if grid_meta:
        rec["grid_echo_frac"] = grid_meta.get("echo_frac")
    rec.update(ctx)
    return rec


def run(root, max_new=DEFAULT_MAX_NEW, soft_fail=False, timeout=40, pause=0.12):
    root = Path(root)
    archive = root / "data" / "rainviewer"
    archive.mkdir(parents=True, exist_ok=True)
    try:
        doc = rv.get_index(timeout=timeout)
    except Exception as exc:
        print("ERROR rainviewer index:", repr(exc), flush=True)
        return 0 if soft_fail else 2

    generated = doc.get("generated")
    radar = doc.get("radar") or {}
    frames = {}
    for f in radar.get("past") or []:
        if "time" in f and "path" in f:
            frames[int(f["time"])] = ("past", f["path"])
    for f in radar.get("nowcast") or []:
        if "time" in f and "path" in f and int(f["time"]) not in frames:
            frames[int(f["time"])] = ("nowcast", f["path"])

    records, dup, bad = load_archive(archive)
    seen = set(records.keys())
    todo = [(ts, kind, path) for ts, (kind, path) in sorted(frames.items()) if ts not in seen]
    if max_new is not None and max_new >= 0:
        todo = todo[-int(max_new):] if max_new > 0 else []

    history = {
        ts: {k: rec.get(k) for k in rv.SECTOR_FIELDS if isinstance(rec.get(k), (int, float))}
        for ts, rec in records.items()
    }
    print(
        "API generated=%s past=%d nowcast=%d archived=%d dup=%d bad=%d new=%d" % (
            iso(generated) if generated else None,
            len(radar.get("past") or []),
            len(radar.get("nowcast") or []),
            len(seen), dup, bad, len(todo),
        ),
        flush=True,
    )

    ok = 0
    failed = 0
    for ts, kind, frame_path in todo:
        try:
            grid, meta = rv.fetch_frame_grid(doc, {"time": ts, "path": frame_path}, timeout=timeout, pause=pause)
        except Exception as exc:
            failed += 1
            print("SKIP", iso(ts), repr(exc), flush=True)
            continue
        current = rv.current_features(grid)
        history[ts] = {k: current[k] for k in rv.SECTOR_FIELDS}
        ctx = rv.context_features(ts, current, history)
        rec = make_record(ts, kind, frame_path, generated, current, ctx,
                          meta["tiles_bytes"], meta["n_tiles"], meta)
        day = dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d")
        # Re-check idempotence right before append (cheap, protects concurrent local runs).
        existing, _, _ = load_archive(archive)
        if ts in existing:
            continue
        append_record(archive / (day + ".jsonl"), rec)
        ok += 1
        print("OK", iso(ts), kind, "tiles_bytes", meta["tiles_bytes"],
              "echo_frac", current["rv_echo_frac_domain"], flush=True)

    print("DONE archived_new=%d failed=%d archive=%s" % (ok, failed, archive), flush=True)
    if soft_fail:
        return 0
    if failed and ok == 0 and todo:
        return 1
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="RainViewer compact context recorder")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW)
    ap.add_argument("--timeout", type=int, default=40)
    ap.add_argument("--pause", type=float, default=0.12)
    ap.add_argument("--soft-fail", action="store_true",
                    help="exit 0 even if RainViewer is unreachable (log the error)")
    args = ap.parse_args(argv)
    return run(Path(args.root), max_new=args.max_new, soft_fail=args.soft_fail,
               timeout=args.timeout, pause=args.pause)


if __name__ == "__main__":
    sys.exit(main())
