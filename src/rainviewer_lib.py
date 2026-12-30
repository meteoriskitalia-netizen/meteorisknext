# -*- coding: utf-8 -*-
"""RainViewer public Weather Maps API helper.

Compact 0.5-degree grid over Europe / eastern Atlantic / Mediterranean:
lon -22.5..45.0 (135 cells), lat 22.0..56.0 (68 cells, j=0 is 22.0..22.5).
The stored value is the fraction of pixels with echo (alpha>0) in each cell,
uint8 0..255. It is NOT a calibrated rainfall rate (mm/h).

Attribution required by RainViewer terms: "Weather data by RainViewer"
with a visible link to https://www.rainviewer.com/
"""
import io
import json
import time
import urllib.request

import numpy as np
from PIL import Image

API_URL = "https://api.rainviewer.com/public/weather-maps.json"
ATTRIBUTION = "Weather data by RainViewer - https://www.rainviewer.com/"
USER_AGENT = "MeteoRisk-Learn/meteorisknext (non-commercial research; RainViewer attribution)"

LON0, LON1, LAT0, LAT1 = -22.5, 45.0, 22.0, 56.0
CELL = 0.5
NLON = int(round((LON1 - LON0) / CELL))  # 135
NLAT = int(round((LAT1 - LAT0) / CELL))  # 68
Z = 4
TX = (7, 8, 9)
TY = (5, 6)
WORLD = 256 * (2 ** Z)  # 4096
COLOR = 2
OPTIONS = "1_1"

SECTORS = {
    # context boxes outside the Italian domain (lat 36..47.5, lon 6..18.5)
    "west_near": (-2.0, 6.0, 36.0, 48.0),
    "west_far": (-15.0, -2.0, 34.0, 50.0),
    "north_near": (6.0, 20.0, 47.5, 52.0),
    "north_far": (2.0, 22.0, 52.0, 56.0),
    "nw": (-10.0, 6.0, 47.5, 56.0),
    "sw": (-10.0, 8.0, 30.0, 38.0),
}
SECTOR_NAMES = list(SECTORS.keys())
SECTOR_FIELDS = ["rv_" + name for name in SECTOR_NAMES]
RV_FEATURES = (
    [f for name in SECTOR_NAMES for f in ("rv_" + name, "rv_" + name + "_d60")]
    + [
        "rv_upstream_total",
        "rv_approach",
        "rv_upstream_centroid_lon",
        "rv_upstream_centroid_lat",
        "rv_upstream_mass",
        "rv_echo_frac_domain",
    ]
)


class FetchError(RuntimeError):
    pass


def fetch(url, timeout=40, retries=3, user_agent=None):
    """HTTP GET with small retry/backoff; returns (status, bytes)."""
    headers = {"User-Agent": user_agent or USER_AGENT}
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except Exception as exc:  # network/HTTP errors
            last = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    raise FetchError("fetch failed %s: %r" % (url, last))


def get_index(timeout=40):
    status, body = fetch(API_URL, timeout=timeout, retries=2)
    if status != 200:
        raise FetchError("weather-maps HTTP %s" % status)
    doc = json.loads(body.decode("utf-8"))
    if not isinstance(doc.get("radar"), dict):
        raise FetchError("weather-maps response without radar section")
    return doc


def decode_tile_png(body):
    im = Image.open(io.BytesIO(body)).convert("RGBA")
    arr = np.asarray(im)
    return arr[..., 3] > 0  # echo = visible pixel (transparent background)


def build_grid(tile_masks):
    """tile_masks {(x,y): bool 256x256} -> (echo_frac uint8 68x135, stats)."""
    h, w = len(TY) * 256, len(TX) * 256
    vis = np.zeros((h, w), bool)
    for (x, y), mask in tile_masks.items():
        vis[(y - TY[0]) * 256:(y - TY[0] + 1) * 256,
            (x - TX[0]) * 256:(x - TX[0] + 1) * 256] = mask
    gx = TX[0] * 256 + np.arange(w) + 0.5
    gy = TY[0] * 256 + np.arange(h) + 0.5
    lon = gx / WORLD * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * gy / WORLD))))
    ci = np.floor((lon - LON0) / CELL).astype(np.int64)
    rj = np.floor((lat - LAT0) / CELL).astype(np.int64)
    ok_c = (ci >= 0) & (ci < NLON)
    ok_r = (rj >= 0) & (rj < NLAT)
    ci = ci[ok_c]
    rj = rj[ok_r]
    sub = vis[np.ix_(ok_r, ok_c)]
    tot = np.zeros((NLAT, NLON), np.float64)
    cnt = np.zeros((NLAT, NLON), np.float64)
    np.add.at(tot, (np.repeat(rj, len(ci)), np.tile(ci, len(rj))), sub.astype(np.float64).ravel())
    np.add.at(cnt, (np.repeat(rj, len(ci)), np.tile(ci, len(rj))), 1.0)
    frac = np.divide(tot, cnt, out=np.zeros_like(tot), where=cnt > 0)
    grid = np.round(frac * 255.0).astype(np.uint8)
    meta = {
        "lon": [LON0, LON1], "lat": [LAT0, LAT1], "cell_deg": CELL,
        "shape": [NLAT, NLON], "echo_frac": round(float(vis.mean()), 5),
    }
    return grid, meta


def fetch_frame_grid(doc, frame, timeout=40, pause=0.12):
    host = doc["host"].rstrip("/")
    path = frame["path"]
    masks = {}
    total = 0
    for x in TX:
        for y in TY:
            url = "%s%s/256/%d/%d/%d/%d/%s.png" % (host, path, Z, x, y, COLOR, OPTIONS)
            status, body = fetch(url, timeout=timeout, retries=3)
            if status != 200:
                raise FetchError("tile HTTP %s %s" % (status, url))
            masks[(x, y)] = decode_tile_png(body)
            total += len(body)
            if pause:
                time.sleep(pause)
    grid, meta = build_grid(masks)
    meta["tiles_bytes"] = total
    meta["n_tiles"] = len(masks)
    return grid, meta


def _lat_idx(lat):
    return int(round((lat - LAT0) / CELL))


def _lon_idx(lon):
    return int(round((lon - LON0) / CELL))


def _box(grid, lon_a, lon_b, lat_a, lat_b):
    i0, i1 = max(0, _lon_idx(lon_a)), min(NLON, _lon_idx(lon_b))
    j0, j1 = max(0, _lat_idx(lat_a)), min(NLAT, _lat_idx(lat_b))
    if i1 <= i0 or j1 <= j0:
        return 0.0
    return float(grid[j0:j1, i0:i1].mean() / 255.0)


def _centroid(grid, lon_a, lon_b, lat_a, lat_b, thr=0.05):
    i0, i1 = max(0, _lon_idx(lon_a)), min(NLON, _lon_idx(lon_b))
    j0, j1 = max(0, _lat_idx(lat_a)), min(NLAT, _lat_idx(lat_b))
    sub = grid[j0:j1, i0:i1].astype(np.float64) / 255.0
    w = np.where(sub >= thr, sub, 0.0)
    s = float(w.sum())
    if s <= 0:
        return None, None, 0.0
    lons = LON0 + (np.arange(i0, i1) + 0.5) * CELL
    lats = LAT0 + (np.arange(j0, j1) + 0.5) * CELL
    return (
        float((w.sum(axis=0) * lons).sum() / s),
        float((w.sum(axis=1) * lats).sum() / s),
        s,
    )


def current_features(grid):
    """Features that depend only on the current frame."""
    out = {}
    for name, (la, lb, aa, ab) in SECTORS.items():
        out["rv_%s" % name] = round(_box(grid, la, lb, aa, ab), 5)
    out["rv_upstream_total"] = round(_box(grid, -15.0, 6.0, 36.0, 56.0), 5)
    out["rv_approach"] = round(
        _box(grid, 0.0, 6.0, 36.0, 48.0) - _box(grid, -10.0, 0.0, 34.0, 50.0), 5
    )
    lonc, latc, mass = _centroid(grid, -15.0, 6.0, 34.0, 56.0)
    out["rv_upstream_centroid_lon"] = None if lonc is None else round(lonc, 3)
    out["rv_upstream_centroid_lat"] = None if latc is None else round(latc, 3)
    out["rv_upstream_mass"] = round(mass, 4)
    out["rv_echo_frac_domain"] = round(float(grid.mean() / 255.0), 5)
    return out


def context_features(ts, current, history_sectors):
    """Full context vector for frame `ts`.

    current: dict from current_features(grid).
    history_sectors: {frame_time: {sector_field: value}} with frames <= ts.
    d60 compares with the nearest frame <= ts around ts-3600s (0 if none).
    """
    feats = {}
    for name in SECTOR_NAMES:
        key = "rv_" + name
        cur = float(current[key])
        feats[key] = cur
        target = ts - 3600
        prev_t = None
        prev_val = cur
        best = None
        for t, sec in history_sectors.items():
            if t > ts or key not in sec:
                continue
            dist = abs(int(t) - target)
            if best is None or dist < best:
                best = dist
                prev_t = t
                prev_val = float(sec[key])
        d60 = cur - prev_val if prev_t is not None else 0.0
        if abs(d60) < 1e-12:
            d60 = 0.0
        feats[key + "_d60"] = round(d60, 5)
    for key in (
        "rv_upstream_total", "rv_approach", "rv_upstream_centroid_lon",
        "rv_upstream_centroid_lat", "rv_upstream_mass", "rv_echo_frac_domain",
    ):
        feats[key] = current[key]
    lo = ts - 7200
    feats["n_frames_window"] = sum(1 for t in history_sectors if lo <= int(t) <= ts)
    return {k: feats[k] for k in RV_FEATURES + ["n_frames_window"]}
