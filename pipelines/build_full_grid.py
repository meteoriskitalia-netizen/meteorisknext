# -*- coding: utf-8 -*-
"""Build the FULL coverage tile grid (land + sea) for Engine A full-territory.

The legacy `italia_grid.npz` keeps only tiles containing >=1 land pixel
(2,610 tiles, 304,935 land pixels). This builder covers the ENTIRE DPC SRI
1400x1200 1 km grid (1,680,000 km2, land + surrounding seas) with 16x16 km
tiles: 88 rows x 75 cols = 6,600 tiles. Tiles are non-overlapping on the grid;
the last row (r0=1392) extends 8 rows outside the 1400-row frame and is
owned only in its in-grid part (rows 1392..1399); those pixels exist in the
grid but are outside the radar mosaic coverage in the archive (valid=False),
so they stay masked missing, never zero.

Outputs (new files; the historical italia_grid.* is NOT touched):
  data/nowcast_ml/full_grid.npz
  data/nowcast_ml/full_grid.json

Contents of full_grid.npz:
  tile_r0, tile_c0          (6600,) int16
  tile_lat, tile_lon        (6600,) float32   tile centre WGS84
  tile_w_packed             (6600, 32) uint8  packbits ownership mask (16x16, 1=owned by tile)
  tile_land_w_packed        (6600, 32) uint8  packbits ownership AND land mask
  tile_orog_raw             (6600, 6) float32 [mean_m, std_m, max_m, slope_e m/km, slope_n m/km, land_frac]
  tile_land_count           (6600,) uint16    land pixels inside tile
  tile_owned_count          (6600,) uint16    in-grid pixels owned by tile
  land_packed               (210000,) uint8   packbits land mask 1400x1200 (row-major)
  shape                     [1400, 1200]
"""
import argparse
import base64
import datetime as dt
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
ROWS, COLS = 1400, 1200
PATCH = 16
TILE_ROWS = 88   # 88 * 16 = 1408 -> last row covers rows 1392..1399 (8 in-grid rows)
TILE_COLS = 75   # 75 * 16 = 1200 exact
N_TILES = TILE_ROWS * TILE_COLS  # 6600


def decode_orography(doc):
    """Support both orography formats: old (encoding/elevations_m base64 lzma)
    and meteorisk.orography/1 (elevations_m list/array, int16, metres, row-major lat increasing)."""
    grid = doc["grid"]
    ny, nx = int(grid["ny"]), int(grid["nx"])
    if "encoding" in doc and isinstance(doc.get("elevations_m"), str):
        enc = doc["encoding"]
        raw = base64.b64decode(doc["elevations_m"])
        buf = lzma.decompress(raw)
        arr = np.frombuffer(buf, np.uint8).reshape(ny, nx)
        return np.flipud(arr).astype(np.float32) * float(enc.get("scale_m", 20.0)) + float(enc.get("offset_m", 0.0))
    arr = np.asarray(doc["elevations_m"], dtype=np.float32).reshape(ny, nx)  # lat increasing
    return np.flipud(arr)  # north-up


def wkt_proj():
    # Transverse Mercator WGS84 lat0=42 lon0=12.5 k=1 FE=0 FN=0 (same grid as DPC SRI)
    return "+proj=tmerc +lat_0=42 +lon_0=12.5 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"


def land_mask(geojson_path, tr):
    gj = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
    img = Image.new("L", (COLS, ROWS), 0)
    drw = ImageDraw.Draw(img)

    def proj_ring(ring):
        xs, ys = tr.transform([p[0] for p in ring], [p[1] for p in ring])
        return [((x + 600000.0) / 1000.0, (650000.0 - y) / 1000.0) for x, y in zip(xs, ys)]

    for f in gj.get("features") or []:
        g = f.get("geometry") or {}
        t = g.get("type")
        polys = [g.get("coordinates")] if t == "Polygon" else (g.get("coordinates") if t == "MultiPolygon" else [])
        for poly in polys or []:
            if not poly:
                continue
            drw.polygon(proj_ring(poly[0]), fill=1)
            for hole in poly[1:]:
                drw.polygon(proj_ring(hole), fill=0)
    return np.asarray(img, dtype=bool)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build full land+sea 16 km tile grid for Engine A")
    ap.add_argument("--geojson", required=True)
    ap.add_argument("--orography", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "nowcast_ml" / "full_grid.npz"))
    ap.add_argument("--meta-out", default=None)
    args = ap.parse_args(argv)

    out = Path(args.out)
    meta_out = Path(args.meta_out) if args.meta_out else out.with_suffix(".json")

    wkt = wkt_proj()
    tr = Transformer.from_crs("EPSG:4326", wkt, always_xy=True)
    inv = Transformer.from_crs(wkt, "EPSG:4326", always_xy=True)

    mask = land_mask(args.geojson, tr)
    land_px = int(mask.sum())

    r0a = np.repeat(np.arange(TILE_ROWS, dtype=np.int16) * PATCH, TILE_COLS)
    c0a = np.tile(np.arange(TILE_COLS, dtype=np.int16) * PATCH, TILE_ROWS)
    n_t = len(r0a)
    assert n_t == N_TILES

    cx = -600000.0 + (c0a.astype(np.float64) + PATCH / 2.0) * 1000.0
    cy = 650000.0 - (r0a.astype(np.float64) + PATCH / 2.0) * 1000.0
    lon, lat = inv.transform(cx, cy)

    # orography on the 1 km grid (same DEM resampling as build_italia_grid)
    from scipy.ndimage import map_coordinates
    odoc = json.loads(Path(args.orography).read_text(encoding="utf-8"))
    dem = decode_orography(odoc)
    g = odoc["grid"]
    nyd, nxd = dem.shape
    rr1, cc1 = np.meshgrid(np.arange(ROWS, dtype=np.float64) + 0.5, np.arange(COLS, dtype=np.float64) + 0.5, indexing="ij")
    px = -600000.0 + cc1.ravel() * 1000.0
    py = 650000.0 - rr1.ravel() * 1000.0
    lon1, lat1 = inv.transform(px, py)
    lat_top = float(g.get("lat1", float(g["lat0"]) + (nyd - 1) * float(g["dlat"])))
    fx = (lon1 - float(g["lon0"])) / float(g["dlon"]) - 0.5
    fy = (lat_top - lat1) / float(g["dlat"]) - 0.5
    okp = (fx >= 0) & (fx <= nxd - 1) & (fy >= 0) & (fy <= nyd - 1)
    elev = np.zeros(ROWS * COLS, np.float32)
    elev[okp] = map_coordinates(dem.astype(np.float32), [fy[okp], fx[okp]], order=1, mode="nearest")
    elev = elev.reshape(ROWS, COLS)
    gy, gx = np.gradient(elev, 1000.0)
    slope_n = -gy
    slope_e = gx

    w_bits = np.zeros((n_t, PATCH * PATCH), np.uint8)
    lw_bits = np.zeros((n_t, PATCH * PATCH), np.uint8)
    orog_raw = np.zeros((n_t, 6), np.float32)
    land_count = np.zeros((n_t,), np.uint16)
    owned_count = np.zeros((n_t,), np.uint16)
    for i in range(n_t):
        r0, c0 = int(r0a[i]), int(c0a[i])
        hr = min(PATCH, ROWS - r0)
        wc = min(PATCH, COLS - c0)
        if hr <= 0 or wc <= 0:
            continue
        own = np.zeros((PATCH, PATCH), np.uint8)
        own[:hr, :wc] = 1
        lm = np.zeros((PATCH, PATCH), np.uint8)
        lm[:hr, :wc] = mask[r0:r0 + hr, c0:c0 + wc].astype(np.uint8)
        w_bits[i] = own.ravel()
        lw_bits[i] = (own & lm).ravel()
        n_px = int(own.sum())
        owned_count[i] = n_px
        land_count[i] = int(lm.sum())
        e = elev[r0:r0 + hr, c0:c0 + wc]
        se = slope_e[r0:r0 + hr, c0:c0 + wc]
        sn = slope_n[r0:r0 + hr, c0:c0 + wc]
        orog_raw[i] = [float(e.mean()), float(e.std()), float(e.max()),
                       float(se.mean()), float(sn.mean()), float(lm.sum()) / float(n_px)]

    assert int(owned_count.sum()) == ROWS * COLS, int(owned_count.sum())
    assert int(land_count.sum()) == land_px
    w_packed = np.packbits(w_bits, axis=1)
    lw_packed = np.packbits(lw_bits, axis=1)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out,
                        tile_r0=r0a, tile_c0=c0a, tile_lat=lat.astype(np.float32), tile_lon=lon.astype(np.float32),
                        tile_w_packed=w_packed, tile_land_w_packed=lw_packed,
                        tile_orog_raw=orog_raw, tile_land_count=land_count, tile_owned_count=owned_count,
                        land_packed=np.packbits(mask.reshape(-1)), shape=np.asarray([ROWS, COLS], np.int32))
    meta = {
        "schema": "meteorisk-nowcast-full-grid/1",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": ROWS, "cols": COLS, "pixel_km": 1.0,
        "transform": [1000.0, 0.0, -600000.0, 0.0, -1000.0, 650000.0],
        "crs": "Transverse Mercator WGS84 lat0=42 lon0=12.5 k=1 FE=0 FN=0",
        "geojson_source": Path(args.geojson).name,
        "orography_source": Path(args.orography).name,
        "patch_px": PATCH,
        "tile_rows": TILE_ROWS, "tile_cols": TILE_COLS,
        "n_tiles": n_t,
        "grid_pixels": ROWS * COLS,
        "grid_area_km2": float(ROWS * COLS),
        "land_pixels": land_px,
        "land_area_km2": float(land_px),
        "sea_pixels": ROWS * COLS - land_px,
        "sea_area_km2": float(ROWS * COLS - land_px),
        "owned_pixels": int(owned_count.sum()),
        "coverage_of_grid": 1.0,
        "tiles_with_land": int((land_count > 0).sum()),
        "tiles_fully_sea": int((land_count == 0).sum()),
        "note": ("Copertura INTERA griglia SRI 1400x1200 (terra + mare): 6600 tile 16x16 km non sovrapposti "
                 "(88x75; l'ultima riga r0=1392 ha 8 righe in griglia e 8 fuori). I pixel fuori copertura radar "
                 "restano valid=False nei frame (mai zero). La vecchia italia_grid.* (2610 tile di terra) resta invariata."),
    }
    meta["grid_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    meta["grid_bytes"] = out.stat().st_size
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes; tiles", n_t, "land_px", land_px, "sea_px", ROWS * COLS - land_px,
          "tiles_land", meta["tiles_with_land"], "sea_tiles", meta["tiles_fully_sea"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
