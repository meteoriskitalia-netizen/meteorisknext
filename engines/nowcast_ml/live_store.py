# -*- coding: utf-8 -*-
"""Compact live archive for multi-lead Engine A (bounded growth).

One JSONL record per evaluated issue time (3 inputs -> 12 observed targets at
+5..+60 min) with a small deterministic subset of tiles (top-6 rain tiles +
2 pseudo-random land tiles). Arrays are zlib+base64 uint8/float16. Monthly
files under data/nowcast_ml/live_multilead/YYYY-MM.jsonl; retention 30 days
(pruned on append, same spirit as the v2 ledger) so the repository stays light.
"""
import base64
import datetime as dt
import json
import zlib
from pathlib import Path

import numpy as np

SCHEMA = "meteorisk-nowcast-live-multilead-v1"
RETENTION_DAYS = 30


def _pack_u8(arr):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(arr, np.uint8).tobytes(), 9)).decode("ascii")


def _unpack_u8(text, shape):
    raw = zlib.decompress(base64.b64decode(text.encode("ascii")))
    return np.frombuffer(raw, np.uint8).reshape(shape).copy()


def _pack_f16(arr):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(np.asarray(arr, np.float16)).tobytes(), 9)).decode("ascii")


def _unpack_f16(text, shape):
    raw = zlib.decompress(base64.b64decode(text.encode("ascii")))
    return np.frombuffer(raw, np.float16).reshape(shape).copy()


def live_dir(root):
    return Path(root) / "data" / "nowcast_ml" / "live_multilead"


def _existing_issue_times(root):
    out = set()
    for p in sorted(live_dir(root).glob("*.jsonl")):
        try:
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.add(int(json.loads(line)["time_ms"]))
                    except Exception:  # noqa: BLE001
                        continue
        except OSError:
            continue
    return out


def prune_old(root, now_ms=None, retention_days=RETENTION_DAYS):
    d = live_dir(root)
    if not d.exists():
        return 0
    cutoff = (now_ms if now_ms is not None else int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)) - retention_days * 86400 * 1000
    removed = 0
    for p in sorted(d.glob("*.jsonl")):
        keep = []
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    if int(json.loads(s)["time_ms"]) >= cutoff:
                        keep.append(s)
                    else:
                        removed += 1
                except Exception:  # noqa: BLE001
                    removed += 1
        if keep:
            p.write_text("\n".join(keep) + "\n", encoding="utf-8", newline="\n")
        else:
            p.unlink()
    return removed


def append_record(root, record):
    """Append one issue-time record (idempotent by time_ms); prune >30 days."""
    if int(record["time_ms"]) in _existing_issue_times(root):
        return False
    d = live_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    day = dt.datetime.fromtimestamp(int(record["time_ms"]) / 1000.0, dt.timezone.utc)
    path = d / (day.strftime("%Y-%m") + ".jsonl")
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    prune_old(root)
    return True


def make_record(time_ms, tile_ids, X, Y, ctx, model_version=None, valid=None, selection=None):
    rec = {
        "schema": SCHEMA,
        "time_ms": int(time_ms),
        "time_iso": dt.datetime.fromtimestamp(int(time_ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": model_version,
        "n": int(len(tile_ids)),
        "tile_ids": [int(t) for t in tile_ids],
        "shape_x": list(np.asarray(X).shape),
        "shape_y": list(np.asarray(Y).shape),
        "shape_ctx": list(np.asarray(ctx).shape),
        "X_zlib_b64": _pack_u8(X),
        "Y_zlib_b64": _pack_u8(Y),
        "CTX_f16_zlib_b64": _pack_f16(ctx),
    }
    if selection is not None:
        rec["tile_selection"] = selection
    if valid is not None:
        rec["shape_valid"] = list(np.asarray(valid).shape)
        rec["VALID_zlib_b64"] = _pack_u8(np.asarray(valid, np.uint8))
        rec["valid_layout"] = "N,15,16,16 = 3 input frames + 12 target leads (+5..+60); 1=valid, 0=invalid"
    return rec


def load_records(root):
    xs, ys, ctxs, days, tms, valids = [], [], [], [], [], []
    all_have_valid = True
    for p in sorted(live_dir(root).glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    X = _unpack_u8(r["X_zlib_b64"], tuple(r["shape_x"]))
                    Y = _unpack_u8(r["Y_zlib_b64"], tuple(r["shape_y"]))
                    C = _unpack_f16(r["CTX_f16_zlib_b64"], tuple(r["shape_ctx"]))
                except Exception:  # noqa: BLE001
                    continue
                n = len(X)
                if n == 0:
                    continue
                xs.append(X)
                ys.append(Y)
                ctxs.append(C.astype(np.float32))
                days.extend([str(r.get("time_iso", ""))[:10]] * n)
                tms.extend([int(r["time_ms"])] * n)
                if "VALID_zlib_b64" in r and "shape_valid" in r:
                    valids.append(_unpack_u8(r["VALID_zlib_b64"], tuple(r["shape_valid"])).astype(bool))
                else:
                    all_have_valid = False
    if not xs:
        return None
    out = {
        "X": np.concatenate(xs, 0).astype(np.uint8),
        "Y": np.concatenate(ys, 0).astype(np.uint8),
        "CTX": np.concatenate(ctxs, 0).astype(np.float32),
        "day": np.asarray(days),
        "time_ms": np.asarray(tms, np.int64),
    }
    if all_have_valid and valids:
        out["VALID"] = np.concatenate(valids, 0)
    return out
