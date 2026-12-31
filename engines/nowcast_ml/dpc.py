# -*- coding: utf-8 -*-
"""DPC VMI public API + compact 1 km patch extraction + RainViewer context join.

DPC Radar API (public, no credentials):
  GET  https://radar-api.protezionecivile.it/findLastProductByType?type=VMI
  POST https://radar-api.protezionecivile.it/downloadProduct {"productType":"VMI","productDate":<ms>}
The VMI GeoTIFF is 1400x1200 float32 dBZ on the 1 km Italian mosaic grid
(sentinels -9999 / -9998; echo values ~10..60 dBZ).

No raw grid is stored in the repo: only compact 16x16 px (1 km) patch
sequences of 3 input frames -> next frame (lead +5 min) plus the 18
RainViewer context features at the latest input time.
"""
import base64
import datetime as dt
import io
import json
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from src.rainviewer_lib import RV_FEATURES

API_BASE = "https://radar-api.protezionecivile.it"
UA = {"User-Agent": "MeteoRisk-Learn/meteorisknext (non-commercial research)"}

PATCH = 16          # 16 px at 1 km = 16 km
N_IN = 3            # three past frames
STEP_S = 300        # 5 min (DPC VMI cadence PT5M)
LEAD_MIN = 5
RAIN_CLIP = 100.0   # mm/h upper clip for quantisation
RV_DIM = len(RV_FEATURES)

ROWS, COLS = 1400, 1200
NBY, NBX = ROWS // PATCH, COLS // PATCH  # 87 x 75 full blocks


class DpcError(RuntimeError):
    pass


def quantize_rain(mmh):
    """mm/h -> uint8 q = round(255*log1p(clip(R,0,100))/log1p(100))."""
    r = np.clip(np.asarray(mmh, np.float32), 0.0, RAIN_CLIP)
    q = np.round(255.0 * np.log1p(r) / np.log1p(RAIN_CLIP))
    return np.clip(q, 0, 255).astype(np.uint8)


def dbz_to_rain(dbz):
    """Marshall-Palmer Z=200 R^1.6 (approximate conversion, declared)."""
    z = np.asarray(dbz, np.float32)
    valid = z > -9000.0
    zz = np.where(valid, np.maximum(z, 0.0), 0.0)
    r = np.power(np.power(10.0, zz / 10.0) / 200.0, 1.0 / 1.6)
    r = np.where(valid & (zz >= 5.0), r, 0.0)
    return np.clip(r, 0.0, RAIN_CLIP).astype(np.float32)


def vmi_dbz_to_q(arr):
    """VMI float32 dBZ -> uint8 quantised rain-rate grid (sentinels -> 0)."""
    a = np.asarray(arr, np.float32)
    if a.shape != (ROWS, COLS):
        raise DpcError("unexpected VMI shape %r" % (a.shape,))
    return quantize_rain(dbz_to_rain(a))


def sri_mmh_to_q(arr):
    """SRI mm/h (SRI cache) -> uint8 quantised grid; invalid/sentinel -> 0."""
    a = np.asarray(arr, np.float32)
    a = np.where(a < 0.0, 0.0, a)
    return quantize_rain(a)


def decode_vmi_tiff(body):
    im = Image.open(io.BytesIO(body))
    im.load()
    a = np.asarray(im, dtype=np.float32)
    if a.ndim != 2:
        raise DpcError("unexpected TIFF bands shape %r" % (a.shape,))
    return vmi_dbz_to_q(a)


def _http(url, method="GET", body=None, timeout=30):
    req = urllib.request.Request(url, method=method, headers=UA)
    if body is not None:
        req.data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def find_latest_vmi(api_base=API_BASE, timeout=30):
    raw = _http(api_base + "/findLastProductByType?type=VMI", timeout=timeout)
    doc = json.loads(raw.decode("utf-8"))
    items = doc.get("lastProducts") or []
    if not items:
        raise DpcError("no VMI product returned")
    return int(items[0]["time"]), items[0]


def download_vmi(product_time_ms, api_base=API_BASE, timeout=30, download_timeout=60, retries=2):
    """Download one VMI product and return (q_grid uint8, meta dict)."""
    raw = _http(api_base + "/downloadProduct", method="POST",
                body={"productType": "VMI", "productDate": int(product_time_ms)}, timeout=timeout)
    doc = json.loads(raw.decode("utf-8"))
    url, key = doc.get("url"), doc.get("key")
    if not url or not key:
        raise DpcError("downloadProduct response missing url/key")
    last = None
    for attempt in range(1 + retries):
        try:
            body = _http(url, timeout=download_timeout)
            q = decode_vmi_tiff(body)
            return q, {"key": key, "bytes": len(body), "product_time_ms": int(product_time_ms)}
        except Exception as exc:
            last = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise DpcError("VMI %s download failed: %r" % (product_time_ms, last))


def fetch_recent_vmi(n=4, step_s=STEP_S, end_time_ms=None, api_base=API_BASE, timeout=30):
    """Fetch n consecutive VMI frames ending at latest (or end_time_ms)."""
    if end_time_ms is None:
        end_time_ms, _ = find_latest_vmi(api_base=api_base, timeout=timeout)
    end_time_ms = int(end_time_ms)
    times = [end_time_ms - (n - 1 - i) * step_s * 1000 for i in range(n)]
    grids, metas = [], []
    for t in times:
        q, meta = download_vmi(t, api_base=api_base, timeout=timeout)
        grids.append(q)
        metas.append(meta)
    return times, grids, metas


def choose_blocks(target_q, k=4, patch=PATCH, min_sum=1):
    """Top-k non-overlapping patch blocks by target rain mass (deterministic)."""
    ny, nx = ROWS // patch, COLS // patch
    t = target_q[:ny * patch, :nx * patch].astype(np.uint32).reshape(ny, patch, nx, patch)
    sums = t.sum(axis=(1, 3))
    # descending order with deterministic tie-break (stable ascending reversed)
    flat = np.argsort(sums.ravel(), kind="stable")[::-1]
    out = []
    for idx in flat:
        by, bx = divmod(int(idx), nx)
        if sums[by, bx] < min_sum:
            break
        out.append((by, bx))
        if len(out) >= k:
            break
    return out


def extract_patches(frames_q, blocks, patch=PATCH, n_in=N_IN):
    """frames_q: list of n_in+1 uint8 grids; returns X (n,n_in,P,P), Y (n,P,P)."""
    if len(frames_q) != n_in + 1:
        raise DpcError("expected %d frames, got %d" % (n_in + 1, len(frames_q)))
    xs, ys = [], []
    for by, bx in blocks:
        r0, c0 = by * patch, bx * patch
        if r0 + patch > ROWS or c0 + patch > COLS:
            continue
        xs.append(np.stack([f[r0:r0 + patch, c0:c0 + patch] for f in frames_q[:n_in]]))
        ys.append(frames_q[-1][r0:r0 + patch, c0:c0 + patch].copy())
    if not xs:
        return np.zeros((0, n_in, patch, patch), np.uint8), np.zeros((0, patch, patch), np.uint8)
    return np.stack(xs).astype(np.uint8), np.stack(ys).astype(np.uint8)


# ---------------------------------------------------------------------------
# RainViewer context -> model vector
# ---------------------------------------------------------------------------
def load_rainviewer_records(root):
    archive = Path(root) / "data" / "rainviewer"
    recs = []
    for p in sorted(archive.glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    int(r["frame_time"])
                except Exception:
                    continue
                recs.append(r)
    recs.sort(key=lambda r: int(r["frame_time"]))
    return recs


def rv_record_to_vec(rec):
    """18 RainViewer features -> float vector roughly in [0,1] (d60 can be -1..1)."""
    vals = []
    for k in RV_FEATURES:
        v = rec.get(k) if rec else None
        if not isinstance(v, (int, float)):
            if k == "rv_upstream_centroid_lon":
                v = -22.5  # -> 0 when no echo
            elif k == "rv_upstream_centroid_lat":
                v = 22.0
            else:
                v = 0.0
        v = float(v)
        if k.endswith("_d60"):
            v = float(np.clip(v, -1.0, 1.0))
        elif k == "rv_approach":
            v = float(np.clip(v, -1.0, 1.0))
        elif k == "rv_upstream_centroid_lon":
            v = (v + 22.5) / 67.5
        elif k == "rv_upstream_centroid_lat":
            v = (v - 22.0) / 34.0
        elif k == "rv_upstream_mass":
            v = float(np.log1p(max(0.0, v)) / 7.0)
        else:
            v = float(np.clip(v, 0.0, 1.0))
        vals.append(round(v, 5))
    return np.asarray(vals, np.float32)


def is_rv_observation(rec):
    """True for observed RainViewer frames; forecast frames (kind=nowcast) are never observations."""
    if not isinstance(rec, dict):
        return False
    return str(rec.get("kind") or "past").strip().lower() != "nowcast"


def rv_context_for_time(root, ts, max_age_s=600, _cache=None):
    """Latest observed RainViewer frame at or before ts (age <= max_age_s); else zeros.

    Records with kind == "nowcast" are forecast frames and are excluded from
    the context (leakage guard: never use a nowcast frame as an observation).
    """
    recs = _cache if _cache is not None else load_rainviewer_records(root)
    best = None
    for r in recs:
        if not is_rv_observation(r):
            continue
        t = int(r["frame_time"])
        if t <= ts and (best is None or t > int(best["frame_time"])):
            best = r
    if best is None or ts - int(best["frame_time"]) > max_age_s:
        return np.zeros(RV_DIM, np.float32), {"matched": False, "frame_time": None, "age_s": None}
    return rv_record_to_vec(best), {
        "matched": True,
        "frame_time": int(best["frame_time"]),
        "age_s": int(ts - int(best["frame_time"])),
    }


# ---------------------------------------------------------------------------
# Live batch packing / archive (compact JSONL)
# ---------------------------------------------------------------------------
def _pack_uint8(arr):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(arr, np.uint8).tobytes(), 9)).decode("ascii")


def _unpack_uint8(text, shape):
    raw = zlib.decompress(base64.b64decode(text.encode("ascii")))
    return np.frombuffer(raw, np.uint8).reshape(shape).copy()


def iso_ms(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_live_batch(root, k=4, step_s=STEP_S, end_time_ms=None, rv_records=None):
    """Fetch latest n_in+1 VMI frames, extract k patches and join RV context.

    Patch selection uses ONLY the last INPUT frame (grids[-2], t-5 min); the
    target frame (grids[-1], future) is never inspected for selection
    (Phase 1 fix: no sampling conditioned on the target/Y).
    """
    times, grids, metas = fetch_recent_vmi(n=N_IN + 1, step_s=step_s, end_time_ms=end_time_ms)
    blocks = choose_blocks(grids[-2], k=k)
    X, Y = extract_patches(grids, blocks)
    if X.shape[0] == 0:
        return {"target_time_ms": int(times[-1]), "X": X, "Y": Y, "blocks": [],
                "rv": np.zeros((0, RV_DIM), np.float32), "rv_meta": {}}
    rv_input_ts = int(times[-2] // 1000)  # context available at latest input frame
    recs = rv_records if rv_records is not None else load_rainviewer_records(root)
    rv, rv_meta = rv_context_for_time(root, rv_input_ts, _cache=recs)
    rv_all = np.repeat(rv[None, :], X.shape[0], axis=0)
    return {
        "schema": "meteorisk-nowcast-live-batch-v1",
        "target_time_ms": int(times[-1]),
        "target_time_iso": iso_ms(times[-1]),
        "frame_times_ms": [int(t) for t in times],
        "blocks": [[int(a), int(b)] for a, b in blocks],
        "X": X, "Y": Y, "rv": rv_all.astype(np.float32),
        "rv_meta": rv_meta,
        "blocks_selection": "last_input_frame_no_target",
        "source": "dpc_vmi_public+rainviewer_context",
    }


def batch_to_record(batch):
    return {
        "schema": batch.get("schema", "meteorisk-nowcast-live-batch-v1"),
        "target_time_ms": int(batch["target_time_ms"]),
        "target_time_iso": iso_ms(batch["target_time_ms"]),
        "frame_times_ms": batch.get("frame_times_ms"),
        "blocks": batch["blocks"],
        "n": int(batch["X"].shape[0]),
        "shape_x": list(batch["X"].shape),
        "shape_y": list(batch["Y"].shape),
        "X_zlib_b64": _pack_uint8(batch["X"]),
        "Y_zlib_b64": _pack_uint8(batch["Y"]),
        "rv": [round(float(v), 5) for v in np.asarray(batch["rv"])[0]] if len(batch["rv"]) else [],
        "rv_meta": batch.get("rv_meta") or {},
        "blocks_selection": batch.get("blocks_selection"),
        "source": batch.get("source", "dpc_vmi_public+rainviewer_context"),
    }


def record_to_batch(rec):
    sx = tuple(rec["shape_x"])
    sy = tuple(rec["shape_y"])
    X = _unpack_uint8(rec["X_zlib_b64"], sx) if int(np.prod(sx)) else np.zeros(sx, np.uint8)
    Y = _unpack_uint8(rec["Y_zlib_b64"], sy) if int(np.prod(sy)) else np.zeros(sy, np.uint8)
    rv1 = np.asarray(rec.get("rv") or [0.0] * RV_DIM, np.float32)
    rv = np.repeat(rv1[None, :], X.shape[0], axis=0) if X.shape[0] else np.zeros((0, RV_DIM), np.float32)
    return {
        "target_time_ms": int(rec["target_time_ms"]),
        "target_time_iso": rec.get("target_time_iso") or iso_ms(rec["target_time_ms"]),
        "frame_times_ms": rec.get("frame_times_ms"),
        "blocks": rec.get("blocks") or [],
        "blocks_selection": rec.get("blocks_selection"),
        "X": X, "Y": Y, "rv": rv, "rv_meta": rec.get("rv_meta") or {},
    }


def live_archive_dir(root):
    return Path(root) / "data" / "nowcast_ml" / "live"


def live_target_times(root):
    out = set()
    for p in sorted(live_archive_dir(root).glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.add(int(json.loads(line)["target_time_ms"]))
                except Exception:
                    continue
    return out


def append_live_batch(root, batch):
    """Append batch to data/nowcast_ml/live/YYYY-MM.jsonl if target_time is new."""
    if batch["X"].shape[0] == 0:
        return False
    existing = live_target_times(root)
    if int(batch["target_time_ms"]) in existing:
        return False
    d = dt.datetime.fromtimestamp(int(batch["target_time_ms"]) / 1000.0, dt.timezone.utc)
    path = live_archive_dir(root) / (d.strftime("%Y-%m") + ".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(batch_to_record(batch), ensure_ascii=False, separators=(",", ":")) + "\n")
    return True


def load_live_batches(root):
    batches = []
    for p in sorted(live_archive_dir(root).glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    batches.append(record_to_batch(json.loads(line)))
                except Exception:
                    continue
    batches.sort(key=lambda b: b["target_time_ms"])
    return batches
