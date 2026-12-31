# -*- coding: utf-8 -*-
"""Build the fixed Italy tile grid + land mask + static orography for Engine A.

Outputs (compact, committed):
  data/nowcast_ml/italia_grid.npz   (~60-90 KB compressed)
  data/nowcast_ml/italia_grid.json  (metadata)
Inputs (not all committed; passed by CLI):
  --geojson  province_italiane.geojson (ISTAT provinces, WGS84)
  --orography orography_it_0p05.json (MeteoRisk-Light-v2 public DEM 0.02 deg,
              SRTM-derived, public domain; path historical)
Grid: DPC SRI 1 km mosaic 1400x1200, transform x0=-600000 y0=650000 px 1000 m,
Transverse Mercator lat0=42 lon0=12.5 (WGS84).
Tiles: 16x16 px (16x16 km), stride 12 px (overlap 4 km), selected if the tile
contains >= --min-land land pixels; every land pixel is assigned to the nearest
selected tile centre (Voronoi ownership mask stored packed, 16x16 per tile) so
national metrics count every land pixel exactly once.
"""
import argparse
import base64
import datetime as dt
import json
import lzma
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
ROWS, COLS = 1400, 1200
PATCH = 16
STRIDE = 12


def decode_orography(doc):
    enc = doc["encoding"]
    grid = doc["grid"]
    raw = base64.b64decode(doc["elevations_m"])
    buf = lzma.decompress(raw)  # xz container carries the delta1 filter
    arr = np.frombuffer(buf, np.uint8).reshape(int(grid["ny"]), int(grid["nx"]))
    # row-major, lat increasing -> north-up
    return np.flipud(arr).astype(np.float32) * float(enc.get("scale_m", 20.0)) + float(enc.get("offset_m", 0.0))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build Italy tile grid for nowcast_ml eval")
    ap.add_argument("--geojson", required=True)
    ap.add_argument("--orography", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "nowcast_ml" / "italia_grid.npz"))
    ap.add_argument("--meta-out", default=None)
    ap.add_argument("--min-land", type=int, default=1)
    args = ap.parse_args(argv)

    out = Path(args.out)
    meta_out = Path(args.meta_out) if args.meta_out else out.with_suffix(".json")

    # 1) land mask on the 1400x1200 1 km TM grid
    wkt = ('PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
           'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],'
           'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],'
           'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",42],'
           'PARAMETER["central_meridian",12.5],PARAMETER["scale_factor",1],'
           'PARAMETER["false_easting",0],PARAMETER["false_northing",0],'
           'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH]]')
    tr = Transformer.from_crs("EPSG:4326", wkt, always_xy=True)
    inv = Transformer.from_crs(wkt, "EPSG:4326", always_xy=True)

    gj = json.loads(Path(args.geojson).read_text(encoding="utf-8"))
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
    mask = np.asarray(img, dtype=bool)  # (ROWS, COLS)
    land_px = int(mask.sum())

    # 2) tile lattice
    r0s, c0s, counts = [], [], []
    for r0 in range(0, ROWS - PATCH + 1, STRIDE):
        for c0 in range(0, COLS - PATCH + 1, STRIDE):
            cnt = int(mask[r0:r0 + PATCH, c0:c0 + PATCH].sum())
            if cnt >= int(args.min_land):
                r0s.append(r0)
                c0s.append(c0)
                counts.append(cnt)
    r0a = np.asarray(r0s, np.int16)
    c0a = np.asarray(c0s, np.int16)
    n_t = len(r0a)
    if n_t == 0:
        raise SystemExit("no tiles selected")

    # 3) Voronoi ownership of land pixels -> nearest selected tile centre
    centers = np.stack([r0a.astype(np.float64) + PATCH / 2.0, c0a.astype(np.float64) + PATCH / 2.0], axis=1)
    land_rc = np.argwhere(mask)  # (N,2) row,col
    tree = cKDTree(centers)
    _, owner = tree.query(land_rc.astype(np.float64), k=1)
    w_bits = np.zeros((n_t, PATCH * PATCH), np.uint8)
    rr = (land_rc[:, 0] - r0a[owner]).astype(np.int32)
    cc = (land_rc[:, 1] - c0a[owner]).astype(np.int32)
    inside = (rr >= 0) & (rr < PATCH) & (cc >= 0) & (cc < PATCH)
    if not inside.all():
        # land pixels further than the tile half-width from any selected tile
        # can only happen when min-land > 1 drops small coastal tiles; keep the
        # metric honest by counting them as unowned (coverage < 1 reported).
        owner = owner[inside]
        rr = rr[inside]
        cc = cc[inside]
    w_bits[owner, rr * PATCH + cc] = 1
    w_packed = np.packbits(w_bits, axis=1)  # (n_t, 32)
    owned_px = int(w_bits.sum())

    # 4) tile centres lat/lon (TM -> WGS84)
    cx = -600000.0 + (c0a.astype(np.float64) + PATCH / 2.0) * 1000.0
    cy = 650000.0 - (r0a.astype(np.float64) + PATCH / 2.0) * 1000.0
    lon, lat = inv.transform(cx, cy)

    # 5) orography 0.02 deg DEM -> 1 km pixel grid (bilinear on pixel centres)
    from scipy.ndimage import map_coordinates
    odoc = json.loads(Path(args.orography).read_text(encoding="utf-8"))
    dem = decode_orography(odoc)  # north-up: row 0 = highest lat
    g = odoc["grid"]
    nyd, nxd = dem.shape
    rr1, cc1 = np.meshgrid(np.arange(ROWS, dtype=np.float64) + 0.5, np.arange(COLS, dtype=np.float64) + 0.5, indexing="ij")
    px = -600000.0 + cc1.ravel() * 1000.0
    py = 650000.0 - rr1.ravel() * 1000.0
    lon1, lat1 = inv.transform(px, py)
    fx = (lon1 - float(g["lon0"])) / float(g["dlon"]) - 0.5
    fy = (float(g["lat1"]) - lat1) / float(g["dlat"]) - 0.5
    okp = (fx >= 0) & (fx <= nxd - 1) & (fy >= 0) & (fy <= nyd - 1)
    elev = np.zeros(ROWS * COLS, np.float32)
    elev[okp] = map_coordinates(dem.astype(np.float32), [fy[okp], fx[okp]], order=1, mode="nearest")
    elev = elev.reshape(ROWS, COLS)
    elev_s = elev
    gy, gx = np.gradient(elev_s, 1000.0)  # d/drow (south+), d/dcol (east+)
    slope_n = -gy  # north positive (row decreases north)
    slope_e = gx
    orog_raw = np.zeros((n_t, 6), np.float32)
    for i in range(n_t):
        r0, c0 = int(r0a[i]), int(c0a[i])
        e = elev_s[r0:r0 + PATCH, c0:c0 + PATCH]
        se = slope_e[r0:r0 + PATCH, c0:c0 + PATCH]
        sn = slope_n[r0:r0 + PATCH, c0:c0 + PATCH]
        orog_raw[i] = [float(e.mean()), float(e.std()), float(e.max()),
                       float(se.mean()), float(sn.mean()), float(counts[i]) / 256.0]

    # verify DEM orientation on declared samples
    val_pts = odoc.get("validation_samples") or {}
    dem_check = {}
    for name in ("etna_vetta", "monte_bianco_vetta", "pianura_padana", "adriatico_medio"):
        if name in val_pts:
            v = val_pts[name]
            x, y = tr.transform(float(v["lon"]), float(v["lat"]))
            c = int(round((x + 600000.0) / 1000.0))
            r = int(round((650000.0 - y) / 1000.0))
            dem_check[name] = {"declared_m": v.get("elevation_m"), "grid_m": float(elev_s[r, c]) if 0 <= r < ROWS and 0 <= c < COLS else None}

    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": "meteorisk-nowcast-italia-grid/1",
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": ROWS, "cols": COLS, "pixel_km": 1.0,
        "transform": [1000.0, 0.0, -600000.0, 0.0, -1000.0, 650000.0],
        "crs": "Transverse Mercator WGS84 lat0=42 lon0=12.5 k=1 FE=0 FN=0",
        "geojson_source": Path(args.geojson).name,
        "orography_source": Path(args.orography).name,
        "orography_decoded_checks": dem_check,
        "land_pixels": land_px,
        "land_area_km2": float(land_px * 1.0),
        "patch_px": PATCH,
        "stride_px": STRIDE,
        "min_land_px": int(args.min_land),
        "n_tiles": n_t,
        "owned_pixels": owned_px,
        "coverage_of_land": round(owned_px / max(1, land_px), 6),
    }
    np.savez_compressed(out,
                        mask_packed=np.packbits(mask.reshape(-1)),
                        tile_r0=r0a, tile_c0=c0a, tile_lat=lat.astype(np.float32), tile_lon=lon.astype(np.float32),
                        tile_w_packed=w_packed, tile_orog_raw=orog_raw,
                        tile_land_count=np.asarray(counts, np.uint16))
    meta["grid_sha256"] = __import__("hashlib").sha256(out.read_bytes()).hexdigest()
    meta["grid_bytes"] = out.stat().st_size
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes; tiles", n_t, "land_px", land_px, "owned", owned_px,
          "coverage", meta["coverage_of_land"], "dem_checks", dem_check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
