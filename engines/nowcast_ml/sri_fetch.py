# -*- coding: utf-8 -*-
"""DPC SRI 1 km archive fetch (public, no credentials) with compact npz cache.

DPC Radar API (public):
  POST https://radar-api.protezionecivile.it/downloadProduct
       {"productType": "SRI", "productDate": <ms UTC>} -> pre-signed S3 url + key
  The GeoTIFF is 1400x1200 float32 mm/h on the 1 km Italian mosaic grid
  (same grid as VMI: transform x0=-600000, y0=650000, pixel 1000 m, TM lat0=42
  lon0=12.5). Sentinel outside coverage: -9999 (values < -9000 treated invalid).
Only compact per-frame npz (float16 arr + valid mask) is cached locally; no raw
frame is committed to the repository.
"""
import concurrent.futures as cf
import datetime as dt
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

API_BASE = "https://radar-api.protezionecivile.it"
UA = {"User-Agent": "MeteoRisk-Learn/meteorisknext (non-commercial research)"}
ROWS, COLS = 1400, 1200
STEP_S = 300


class SriError(RuntimeError):
    pass


def iso_ms(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_ms(iso):
    s = str(iso).strip()
    if s.endswith("Z"):
        s = s[:-1]
    d = dt.datetime.fromisoformat(s.replace(" ", "T"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp() * 1000)


def cache_name(ts_ms):
    return "sri_%s.npz" % dt.datetime.fromtimestamp(int(ts_ms) / 1000.0, dt.timezone.utc).strftime("%Y%m%d_%H%M")


def legacy_cache_name(ts_ms):
    return "sri1km_%s.npz" % dt.datetime.fromtimestamp(int(ts_ms) / 1000.0, dt.timezone.utc).strftime("%Y%m%d_%H%M")


def _http_json(url, body, timeout=30, retries=3):
    data = json.dumps(body).encode("utf-8")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, method="POST",
                                         headers={**UA, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0 + attempt * 1.5)
    raise SriError("downloadProduct failed: %r" % (last,))


def decode_sri_tiff(body):
    """GeoTIFF bytes -> (arr float16 mm/h, valid bool)."""
    im = Image.open(io.BytesIO(body))
    im.load()
    a = np.asarray(im, dtype=np.float32)
    if a.ndim != 2 or a.shape != (ROWS, COLS):
        raise SriError("unexpected SRI TIFF shape %r" % (a.shape,))
    valid = np.isfinite(a) & (a > -9000.0)
    arr = np.where(valid, np.maximum(a, 0.0), -10000.0).astype(np.float16)
    return arr, valid


def download_sri(ts_ms, timeout=30, retries=3, download_timeout=90):
    """Download one SRI frame -> (arr float16, valid bool, key)."""
    ts_ms = int(ts_ms)
    doc = _http_json(API_BASE + "/downloadProduct",
                     {"productType": "SRI", "productDate": ts_ms}, timeout=timeout, retries=retries)
    url, key = doc.get("url"), doc.get("key")
    if not url or not key:
        raise SriError("downloadProduct missing url/key: %r" % (doc,))
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=download_timeout) as resp:
                body = resp.read()
            arr, valid = decode_sri_tiff(body)
            return arr, valid, key
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise SriError("SRI %s download failed: %r" % (iso_ms(ts_ms), last))


def find_cache_file(cache_dir, ts_ms):
    for name in (cache_name(ts_ms), legacy_cache_name(ts_ms)):
        p = Path(cache_dir) / name
        if p.exists():
            return p
    return None


_Q_LUT = None


def _q_lut():
    """float16 bit-pattern -> uint8 q lookup table (mm/h sentinel/neg -> 0)."""
    global _Q_LUT
    if _Q_LUT is None:
        from engines.nowcast_ml import dpc
        bits = np.arange(65536, dtype=np.uint16)
        vals = bits.view(np.float16).astype(np.float32)
        vals = np.where(np.isfinite(vals) & (vals > -9000.0), np.maximum(vals, 0.0), 0.0)
        _Q_LUT = dpc.sri_mmh_to_q(vals)
    return _Q_LUT


def load_frame(path):
    """Load compact npz frame -> dict(q uint8, valid bool, time_ms int)."""
    z = np.load(path, allow_pickle=False)
    arr16 = np.asarray(z["arr"], np.float16)
    valid = z["valid"].astype(bool) if "valid" in z.files else (arr16.astype(np.float32) > -9000.0)
    q = _q_lut()[arr16.view(np.uint16)]
    t = int(z["time_ms"]) if "time_ms" in z.files else None
    return {"q": q, "valid": valid, "time_ms": t, "path": str(path)}


def fetch_frame(ts_ms, cache_dir, workers_lock=None, retries=3):
    """Ensure a compact npz cache for ts_ms exists; download from DPC if needed."""
    ts_ms = int(ts_ms)
    p = find_cache_file(cache_dir, ts_ms)
    if p is None:
        arr, valid, key = download_sri(ts_ms, retries=retries)
        p = Path(cache_dir) / cache_name(ts_ms)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, arr=arr, valid=valid, time_ms=np.int64(ts_ms), key=np.array(str(key)))
        tmp.replace(p)
    return p


def fetch_many(times_ms, cache_dir, workers=8, retries=3, log=None):
    times_ms = [int(t) for t in times_ms]
    todo = [t for t in times_ms if find_cache_file(cache_dir, t) is None]
    errors = []
    done = 0
    if todo:
        with cf.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = {ex.submit(fetch_frame, t, cache_dir, None, retries): t for t in todo}
            for fut in cf.as_completed(futs):
                t = futs[fut]
                try:
                    fut.result()
                    done += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append({"time_ms": t, "iso": iso_ms(t), "error": repr(exc)[:200]})
                if log and done and done % 25 == 0:
                    log("sri_fetch: %d/%d scaricati" % (done, len(todo)))
    return {"requested": len(times_ms), "cached": len(times_ms) - len(todo), "downloaded": done, "errors": errors}


def load_stack(times_ms, cache_dir):
    """Load q grids for consecutive timestamps. Returns list of dict(q, valid) or raises."""
    out = []
    for t in times_ms:
        p = find_cache_file(cache_dir, int(t))
        if p is None:
            raise SriError("missing cached frame %s (%s)" % (iso_ms(t), cache_name(t)))
        out.append(load_frame(p))
    return out
