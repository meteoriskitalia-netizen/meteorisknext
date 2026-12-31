# -*- coding: utf-8 -*-
"""NWP context for Engine A: historical Open-Meteo archive + live v2 points.

Two sources, both public and key-less:
  (a) Open-Meteo historical-forecast-api (best_match, hourly): used to build
      the compact historical archive `data/nowcast_ml/nwp/nwp_context.npz`
      (only the hours actually evaluated, 6 coarse points over Italy). Live
      eval/training can extend it on the fly (single-point requests, cached).
  (b) `MeteoRisk-Light-v2` public `data/latest/meteorisk-points.json` (306
      points, best_match + ecmwf_ifs): live context at forecast hours; fields
      missing in a model (e.g. ECMWF partial) are zeroed with mask 0.

Spatial mapping: inverse-distance-squared weights (k nearest coarse points)
computed once per tile set. Temporal mapping (causal): nearest archive hour
whose valid_time is <= issue time, within MAX_AGE_MS (3 h); otherwise the
context is missing (mask 0). Never uses future valid times.
"""
import datetime as dt
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from engines.nowcast_ml import features as F

HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
V2_POINTS_RAW = "https://raw.githubusercontent.com/meteoriskitalia-netizen/MeteoRisk-Light-v2/main/data/latest/meteorisk-points.json"
UA = {"User-Agent": "MeteoRisk-Learn/meteorisknext (non-commercial research)"}

# 6 coarse points over Italy used for the historical archive (Open-Meteo free
# tier rate-limits concurrent requests: sequential fetch, 1 point/request).
POINTS = [(45.8, 8.0), (45.8, 12.5), (42.5, 12.5), (40.5, 15.5), (37.5, 14.5), (40.0, 9.0)]

ARCHIVE_SCHEMA = "meteorisk-nowcast-nwp-archive/1"


def iso_ms(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def day_bounds_ms(day_str):
    d = dt.datetime.strptime(day_str, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp() * 1000)


def _http_json(url, timeout=60, retries=5):
    last = None
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            code = getattr(exc, "code", None)
            if code == 429:
                time.sleep(8.0 + a * 6.0)
            else:
                time.sleep(1.0 + a * 1.5)
    raise RuntimeError("http failed %s: %r" % (url[:80], last))


def fetch_historical_day_point(day_str, lat, lon, timeout=60):
    """One point, one day (24 h) from Open-Meteo historical forecast. Returns hourly list."""
    vars_csv = ",".join(F.NWP_RAW_VARS)
    url = ("%s?latitude=%.3f&longitude=%.3f&start_date=%s&end_date=%s&hourly=%s&timezone=GMT"
           % (HIST_URL, lat, lon, day_str, day_str, vars_csv))
    doc = _http_json(url, timeout=timeout)
    if isinstance(doc, list):
        doc = doc[0]
    h = doc.get("hourly") or {}
    times = h.get("time") or []
    rows = []
    for i, t in enumerate(times):
        vals = {}
        for name in F.NWP_RAW_VARS:
            arr = h.get(name)
            vals[name] = arr[i] if isinstance(arr, list) and i < len(arr) else None
        rows.append((t, vals))
    return rows


def _rows_to_point_features(rows_by_hour):
    """dict hour->raw vals -> (24,20) values, (24,20) masks keyed by hour int."""
    out = {}
    for hh, vals in rows_by_hour.items():
        v, m = F.raw_values_to_features(vals)
        out[hh] = (v, m)
    return out


def empty_archive():
    return {
        "schema": ARCHIVE_SCHEMA,
        "lat": np.asarray([p[0] for p in POINTS], np.float32),
        "lon": np.asarray([p[1] for p in POINTS], np.float32),
        "times_ms": np.zeros((0,), np.int64),
        "values": np.zeros((0, len(POINTS), F.NWP_DIM), np.float32),
        "mask": np.zeros((0, len(POINTS), F.NWP_DIM), np.float32),
        "meta": {"schema": ARCHIVE_SCHEMA, "source": "open-meteo historical-forecast-api", "points": len(POINTS)},
    }


def load_archive(path):
    p = Path(path)
    if not p.exists():
        return empty_archive()
    z = np.load(p, allow_pickle=False)
    meta = {}
    if "meta_json" in z.files:
        try:
            meta = json.loads(str(z["meta_json"]))
        except Exception:  # noqa: BLE001
            meta = {}
    return {
        "schema": ARCHIVE_SCHEMA,
        "lat": z["lat"].astype(np.float32), "lon": z["lon"].astype(np.float32),
        "times_ms": z["times_ms"].astype(np.int64),
        "values": z["values"].astype(np.float32),
        "mask": z["mask"].astype(np.float32),
        "meta": meta or {"schema": ARCHIVE_SCHEMA},
    }


def save_archive(path, arch):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(arch.get("meta") or {})
    meta["schema"] = ARCHIVE_SCHEMA
    meta["n_times"] = int(len(arch["times_ms"]))
    meta["saved_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, lat=arch["lat"].astype(np.float32), lon=arch["lon"].astype(np.float32),
                        times_ms=arch["times_ms"].astype(np.int64),
                        values=arch["values"].astype(np.float32), mask=arch["mask"].astype(np.float32),
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    tmp.replace(p)


def extend_archive(arch, day_hours, workers=1, log=None):
    """Fetch (day, hours) for all POINTS and merge into archive. day_hours: {YYYY-MM-DD: set(hours)}."""
    import concurrent.futures as cf
    tasks = []
    for day, hours in day_hours.items():
        hours = sorted(set(int(h) for h in hours))
        if not hours:
            continue
        for pi, (lat, lon) in enumerate(POINTS):
            tasks.append((day, hours, pi, lat, lon))
    results = {}
    if int(workers) <= 1:
        # Open-Meteo free tier: sequential requests with a small gap (no 429)
        for day, hours, pi, lat, lon in tasks:
            try:
                rows = fetch_historical_day_point(day, lat, lon, 60)
                byh = {}
                for t, vals in rows:
                    hh = int(t[11:13])
                    if hh in hours:
                        byh[hh] = vals
                results[(day, pi)] = byh
            except Exception as exc:  # noqa: BLE001
                if log:
                    log("nwp fetch failed %s point %d: %r" % (day, pi, exc))
                results[(day, pi)] = {}
            time.sleep(0.9)
    else:
        with cf.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = {ex.submit(fetch_historical_day_point, day, lat, lon, 60): (day, pi, hours) for day, hours, pi, lat, lon in tasks}
            for fut in cf.as_completed(futs):
                day, pi, hours = futs[fut]
                try:
                    rows = fut.result()
                    byh = {}
                    for t, vals in rows:
                        hh = int(t[11:13])
                        if hh in hours:
                            byh[hh] = vals
                    results[(day, pi)] = byh
                except Exception as exc:  # noqa: BLE001
                    if log:
                        log("nwp fetch failed %s point %d: %r" % (day, pi, exc))
                    results[(day, pi)] = {}
    # merge
    have = {}
    for i, t in enumerate(arch["times_ms"].tolist()):
        have[int(t)] = i
    times = arch["times_ms"].tolist()
    vals = [arch["values"][i] for i in range(len(times))]
    masks = [arch["mask"][i] for i in range(len(times))]
    added = 0
    for day, hours in day_hours.items():
        base = day_bounds_ms(day)
        for hh in sorted(set(int(h) for h in hours)):
            ts = base + hh * 3600 * 1000
            if ts in have:
                continue
            v_row = np.zeros((len(POINTS), F.NWP_DIM), np.float32)
            m_row = np.zeros((len(POINTS), F.NWP_DIM), np.float32)
            n_ok = 0
            for pi in range(len(POINTS)):
                raw = results.get((day, pi), {}).get(hh)
                if raw:
                    v, m = F.raw_values_to_features(raw)
                    v_row[pi] = v
                    m_row[pi] = m
                    n_ok += 1
            if n_ok == 0:
                continue
            times.append(ts)
            vals.append(v_row)
            masks.append(m_row)
            added += 1
    order = np.argsort(np.asarray(times, np.int64))
    arch["times_ms"] = np.asarray(times, np.int64)[order]
    arch["values"] = np.stack(vals).astype(np.float32)[order] if vals else np.zeros((0, len(POINTS), F.NWP_DIM), np.float32)
    arch["mask"] = np.stack(masks).astype(np.float32)[order] if masks else np.zeros((0, len(POINTS), F.NWP_DIM), np.float32)
    arch["lat"] = np.asarray([p[0] for p in POINTS], np.float32)
    arch["lon"] = np.asarray([p[1] for p in POINTS], np.float32)
    return arch, added


def idw_matrix(points_latlon, tile_latlon, k=4, power=2.0):
    """IDW weights (n_tiles, n_points) sparse (k nearest points per tile)."""
    pl = np.asarray(points_latlon, np.float64)
    tl = np.asarray(tile_latlon, np.float64)
    n_t, n_p = len(tl), len(pl)
    k = min(k, n_p)
    lat0 = np.deg2rad(0.5 * (tl[:, 0].mean() + pl[:, 0].mean()))
    # equirectangular km-like distance
    dx = (tl[:, None, 1] - pl[None, :, 1]) * np.cos(lat0) * 111.32
    dy = (tl[:, None, 0] - pl[None, :, 0]) * 110.57
    d = np.sqrt(dx * dx + dy * dy)
    idx = np.argsort(d, axis=1)[:, :k]
    dk = np.take_along_axis(d, idx, axis=1)
    w = 1.0 / (dk ** power + 1.0)
    w = w / w.sum(axis=1, keepdims=True)
    W = np.zeros((n_t, n_p), np.float32)
    rows = np.repeat(np.arange(n_t), k)
    W[rows, idx.ravel()] = w.ravel().astype(np.float32)
    return W


MAX_AGE_MS = 3 * 3600 * 1000  # declared tolerance for the nearest PAST archive hour


def features_at(arch, ts_ms, W):
    """Archive + IDW matrix -> (n_tiles, 20) values, (n_tiles, 20) masks.

    Causal lookup only: uses archive rows with valid_time <= ts_ms. The nearest
    past hour is used only when it is within MAX_AGE_MS (3 h); otherwise the
    context is missing (values 0, masks 0). Never clamps to the first/last
    archive row, never uses a future valid_time, never returns another day's
    vector with mask 1. (Before Phase 1 a ts before times[0] returned
    archive[0] with mask 1 for 58/81 seed days: fixed.)
    """
    n_t = W.shape[0]
    zeros_v = np.zeros((n_t, F.NWP_DIM), np.float32)
    zeros_m = np.zeros((n_t, F.NWP_DIM), np.float32)
    times = np.asarray(arch["times_ms"], np.int64)
    if len(times) == 0:
        return zeros_v, zeros_m
    ts = int(ts_ms)
    j = int(np.searchsorted(times, ts, side="right")) - 1  # last row with time <= ts
    if j < 0:
        return zeros_v, zeros_m
    if ts - int(times[j]) > MAX_AGE_MS:
        return zeros_v, zeros_m
    v, m = arch["values"][j], arch["mask"][j]
    vals = W @ v
    masks = W @ m
    # a missing field (mask 0) never carries a value
    vals = np.where(masks > 0.0, vals, 0.0)
    return vals.astype(np.float32), masks.astype(np.float32)


# ---------------------------------------------------------------------------
# Live v2 public points (data/latest/meteorisk-points.json, 306 points)
# ---------------------------------------------------------------------------
def load_v2_points(source):
    if isinstance(source, (str, Path)) and str(source).startswith("http"):
        return _http_json(str(source), timeout=45)
    if isinstance(source, (bytes, bytearray)):
        return json.loads(bytes(source).decode("utf-8"))
    with open(source, "r", encoding="utf-8") as fh:
        return json.load(fh)


def v2_points_to_matrix(doc, ts_ms, model="best_match"):
    """Parse v2 points document -> (points_latlon (P,2), values (P,20), mask (P,20))."""
    pts = doc.get("points") or []
    day0 = str(doc.get("day0") or "")
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(str(doc.get("timezone") or "Europe/Rome"))
    except Exception:  # noqa: BLE001
        tz = dt.timezone.utc
    d0 = dt.datetime.strptime(day0, "%Y-%m-%d").replace(tzinfo=tz)
    local = dt.datetime.fromtimestamp(int(ts_ms) / 1000.0, tz)
    # causal hour: floor to the hour starting at or before the issue time (never the next hour)
    idx = int((local - d0).total_seconds() // 3600.0)
    latlon, vals, masks = [], [], []
    for p in pts:
        mod = ((p.get("models") or {}).get(model) or {})
        h = mod.get("hourly") or {}
        raw = {}
        for k, v in h.items():
            if not isinstance(v, list) or idx < 0 or idx >= len(v):
                continue
            canon = F.RAW_ALIASES.get(k, k)
            if canon in F.NWP_RAW_VARS:
                raw[canon] = v[idx]
        v, m = F.raw_values_to_features(raw)
        latlon.append((float(p.get("lat")), float(p.get("lon"))))
        vals.append(v)
        masks.append(m)
    if not latlon:
        return np.zeros((0, 2), np.float32), np.zeros((0, F.NWP_DIM), np.float32), np.zeros((0, F.NWP_DIM), np.float32)
    return np.asarray(latlon, np.float32), np.asarray(vals, np.float32), np.asarray(masks, np.float32)


def live_nwp_for_tiles(root, tile_latlon, ts_ms, W_points=None, cache_dir=None):
    """Best-effort live NWP context: local/remote v2 points document if it covers ts.

    Returns (values (n_tiles,20), mask (n_tiles,20), meta). On miss returns zeros/mask 0.
    """
    n_t = len(tile_latlon)
    zeros = (np.zeros((n_t, F.NWP_DIM), np.float32), np.zeros((n_t, F.NWP_DIM), np.float32))
    candidates = []
    if root is not None:
        candidates.append(Path(root) / "data" / "latest" / "meteorisk-points.json")
    if cache_dir is not None:
        cp = Path(cache_dir) / "meteorisk-points.json"
        if not cp.exists():
            try:
                req = urllib.request.Request(V2_POINTS_RAW, headers=UA)
                with urllib.request.urlopen(req, timeout=45) as r:
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    cp.write_bytes(r.read())
            except Exception:  # noqa: BLE001
                pass
        candidates.append(cp)
    for src in candidates:
        if not Path(src).exists():
            continue
        try:
            doc = load_v2_points(src)
        except Exception:  # noqa: BLE001
            continue
        # check coverage window roughly: day0 local midnight to +72h
        day0 = str(doc.get("day0") or "")
        if not day0:
            continue
        base = day_bounds_ms(day0) - 12 * 3600 * 1000  # generous for tz
        ts = int(ts_ms)
        if not (base <= ts <= base + 96 * 3600 * 1000):
            continue
        try:
            pll, pvals, pmasks = v2_points_to_matrix(doc, ts)
        except Exception:  # noqa: BLE001
            continue
        if len(pll) == 0:
            continue
        W = W_points if (W_points is not None and W_points.shape[1] == len(pll)) else idw_matrix(pll, tile_latlon, k=6)
        return W @ pvals, W @ pmasks, {"source": "v2_points", "model": "best_match", "n_points": int(len(pll)), "generated_at": doc.get("generated_at")}
    return zeros[0], zeros[1], {"source": None, "reason": "v2_points_not_covering_or_unavailable"}
