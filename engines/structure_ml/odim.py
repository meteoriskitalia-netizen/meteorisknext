# -*- coding: utf-8 -*-
"""Minimal ODIM HDF5 decoder + 2D cell extraction for DWD radar volumes.

Adapted from the verified workspace prototype work_euro_tracker/proto_doppler_learn.py
(load_scan, sample_polar, build_grid, object_features, volume_cells).
Dependencies: numpy, scipy, h5py (installed only for structure_ml recorder/training).
"""
import math
import re

import numpy as np
from scipy import ndimage


def _sval(v):
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray) and v.size == 1:
        return _sval(v.reshape(-1)[0])
    return v


def _iso_utc(date_s, time_s):
    """ODIM date (YYYYMMDD) + time (HHMMSS) -> ISO8601 UTC or None."""
    if not date_s or not time_s:
        return None
    d, t = str(date_s), str(time_s)
    if len(d) != 8 or len(t) < 6:
        return None
    return "%s-%s-%sT%s:%s:%sZ" % (d[0:4], d[4:6], d[6:8], t[0:2], t[2:4], t[4:6])


def _parse_source(source):
    """ODIM `what/source` like 'WMO:10950,NOD:demem' -> (wmo, node, site)."""
    wmo = node = site = None
    for part in str(source or "").replace(";", ",").split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        k, v = k.strip().upper(), v.strip()
        if k == "WMO":
            wmo = v
        elif k == "NOD":
            node = v
            m = re.match(r"^([a-z]{2})([a-z0-9]+)$", v.lower())
            site = m.group(2) if m else v.lower()
    return wmo, node, site


def load_scan(path):
    """Decode one ODIM_H5 SCAN file (single elevation) into arrays + metadata.

    Legacy keys are preserved; B2A adds radar/ODIM metadata used by the event
    manifest and the Doppler pipeline (nyquist, wavelength, source, ISO times,
    center azimuth, gain/offset/nodata/undetect). Missing optional attributes
    are returned as None instead of raising.
    """
    import h5py
    with h5py.File(path, "r") as f:
        g = f["dataset1"]
        w = g["data1/what"].attrs
        raw = g["data1/data"][:]
        q = _sval(w["quantity"])
        gain = float(_sval(w.get("gain", 1.0)))
        offset = float(_sval(w.get("offset", 0.0)))
        nodata = float(_sval(w.get("nodata", 255.0)))
        undetect = float(_sval(w.get("undetect", 0.0)))
        val = raw.astype("float32") * gain + offset
        valid = (raw != nodata) & (raw != undetect)
        wg = g["where"].attrs
        nr, nb = int(_sval(wg["nrays"])), int(_sval(wg["nbins"]))
        a1 = int(_sval(wg.get("a1gate", 0)))
        hg = g["how"].attrs if "how" in g else {}
        az_start = np.array(hg["startazA"], dtype=float) if "startazA" in hg else None
        if az_start is None or len(az_start) != nr:
            az_start = ((np.arange(nr) + a1) % nr) * 360.0 / nr
            az_center = az_start.copy()
        else:
            if "stopazA" in hg and len(hg["stopazA"]) == nr:
                az_center = ((az_start + np.array(hg["stopazA"], dtype=float)) / 2.0) % 360.0
            else:
                az_center = az_start
        dw = g["what"].attrs
        start = _sval(dw.get("starttime", ""))
        end = _sval(dw.get("endtime", ""))
        start_date = _sval(dw.get("startdate", ""))
        end_date = _sval(dw.get("enddate", ""))
        fw = f["where"].attrs
        rw = f["what"].attrs if "what" in f else {}
        rh = f["how"].attrs if "how" in f else {}
        src_raw = _sval(rw.get("source", ""))
        wmo, node, site = _parse_source(src_raw)
        ni = hg.get("NI") if "NI" in hg else None
        ni_source = "dataset1/how/NI" if ni is not None else None
        if ni is None and "NI" in rh:
            ni = rh.get("NI")
            ni_source = "how/NI"
        ni = float(ni) if ni is not None and np.isfinite(float(ni)) else None
        wl = hg.get("wavelength", rh.get("wavelength"))
        wl = float(wl) if wl is not None else None
        return {
            # legacy keys (unchanged semantics)
            "q": q, "el": float(_sval(wg["elangle"])), "az": az_start, "nb": nb, "nr": nr,
            "r0": float(_sval(wg.get("rstart", 0.0))), "rs": float(_sval(wg["rscale"])),
            "val": val, "valid": valid,
            "t": start, "end": end, "lat": float(_sval(fw["lat"])), "lon": float(_sval(fw["lon"])),
            "h": float(_sval(fw.get("height", 0.0))),
            # B2A metadata
            "a1gate": a1, "az_center": az_center, "az_start": az_start,
            "t_start_utc": _iso_utc(start_date, start),
            "t_end_utc": _iso_utc(end_date, end),
            "t_volume_utc": _iso_utc(rw.get("date"), rw.get("time")),
            "product": _sval(dw.get("product", "")),
            "source": src_raw, "wmo": wmo, "node": node, "site": site,
            "gain": gain, "offset": offset, "nodata": nodata, "undetect": undetect,
            "ni": ni, "ni_source": ni_source, "wavelength_cm": wl,
            "highprf": float(_sval(hg.get("highprf"))) if hg.get("highprf") is not None else None,
            "lowprf": float(_sval(hg.get("lowprf"))) if hg.get("lowprf") is not None else None,
            "scan_index": int(_sval(hg.get("scan_index"))) if hg.get("scan_index") is not None else None,
            "task": _sval(hg.get("task", "")),
        }


def scan_metadata(scan):
    """Compact JSON-safe metadata summary of a decoded scan (no arrays)."""
    val = scan["val"]
    valid = scan["valid"]
    n = int(valid.size)
    nv = int(valid.sum())
    if nv:
        vmin = float(val[valid].min())
        vmax = float(val[valid].max())
    else:
        vmin = vmax = None
    return {
        "quantity": scan.get("q"),
        "elevation_deg": round(float(scan.get("el", 0.0)), 4),
        "nrays": int(scan.get("nr", 0)),
        "nbins": int(scan.get("nb", 0)),
        "rstart_m": float(scan.get("r0", 0.0)),
        "rscale_m": float(scan.get("rs", 0.0)),
        "timestamp_start_utc": scan.get("t_start_utc"),
        "timestamp_end_utc": scan.get("t_end_utc"),
        "radar_site": scan.get("site"),
        "source": scan.get("source"),
        "gain": scan.get("gain"),
        "offset": scan.get("offset"),
        "nodata": scan.get("nodata"),
        "undetect": scan.get("undetect"),
        "nyquist": scan.get("ni"),
        "nyquist_source": scan.get("ni_source"),
        "scan_index": scan.get("scan_index"),
        "product": scan.get("product"),
        "task": scan.get("task"),
        "n_valid": nv,
        "valid_fraction": round(nv / n, 6) if n else 0.0,
        "value_min": None if vmin is None else round(vmin, 3),
        "value_max": None if vmax is None else round(vmax, 3),
    }


def sec(t):
    return int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:6])


def azdiff(a, b):
    return ((a - b + 180.0) % 360.0) - 180.0


def dest_point(lat, lon, brg_deg, dist_km):
    r = 6371.0
    p1 = math.radians(lat)
    l1 = math.radians(lon)
    b = math.radians(brg_deg)
    dr = dist_km / r
    p2 = math.asin(math.sin(p1) * math.cos(dr) + math.cos(p1) * math.sin(dr) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(dr) * math.cos(p1), math.cos(dr) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), math.degrees(l2)


def sample_polar(scan, az_grid, r_km):
    nr, nb = scan["nr"], scan["nb"]
    az = scan["az"]
    if len(az) > 1 and np.allclose(az, az[0] + np.arange(nr) * (az[1] - az[0]), atol=1e-2) and (az[1] - az[0]) > 0:
        step = az[1] - az[0]
        ri = np.rint(((az_grid - az[0]) % 360.0) / step).astype(int) % nr
    else:
        order = np.argsort(az)
        azs = az[order]
        pos = np.searchsorted(azs, az_grid % 360.0)
        i1 = pos % nr
        i0 = (pos - 1) % nr
        d0 = np.abs(azdiff(az_grid, azs[i0]))
        d1 = np.abs(azdiff(az_grid, azs[i1]))
        ri = order[np.where(d0 <= d1, i0, i1)]
    bf = (r_km * 1000.0 - scan["r0"]) / scan["rs"]
    bi = np.rint(bf).astype(int)
    ok = (bi >= 0) & (bi < nb)
    bic = np.clip(bi, 0, nb - 1)
    val = scan["val"][ri, bic]
    valid = scan["valid"][ri, bic] & ok
    return val, valid


def build_grid(zscans, lat0, lat1, lon0, lon1, step_km=0.5):
    latc = 0.5 * (lat0 + lat1)
    dlat = step_km / 111.195
    dlon = step_km / (111.195 * math.cos(math.radians(latc)))
    lats = np.arange(lat1, lat0 - 1e-9, -dlat)
    lons = np.arange(lon0, lon1 + 1e-9, dlon)
    LON, LAT = np.meshgrid(lons, lats)
    rlat, rlon = zscans[0]["lat"], zscans[0]["lon"]
    p1 = math.radians(rlat)
    p2 = np.radians(LAT)
    dl = np.radians(LON - rlon)
    brg = (np.degrees(np.arctan2(np.sin(dl) * np.cos(p2),
                                 np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) + 360.0) % 360.0
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    rng = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    Z = np.full(LAT.shape, np.nan, dtype="float32")
    pix_km2 = (dlat * 111.195) * (dlon * 111.195 * math.cos(math.radians(latc)))
    for sc in zscans:
        v, ok = sample_polar(sc, brg, rng)
        lay = np.where(ok, v, np.nan)
        Z = np.fmax(Z, lay)
    return {"lats": lats, "lons": lons, "LON": LON, "LAT": LAT, "BRG": brg, "RNG": rng,
            "Z": Z, "pix_km2": pix_km2, "latc": latc, "dlon": dlon, "dlat": dlat}


def object_features(grid, lab, idx):
    mask = lab == idx
    pix = grid["pix_km2"]
    Y, X = np.where(mask)
    Z = grid["Z"]
    zv = Z[mask]
    zv = zv[np.isfinite(zv)]
    area = mask.sum() * pix
    w = np.clip(zv - 20.0, 0, None)
    latc = float(np.average(grid["LAT"][mask], weights=w)) if w.sum() > 0 else float(grid["LAT"][mask].mean())
    lonc = float(np.average(grid["LON"][mask], weights=w)) if w.sum() > 0 else float(grid["LON"][mask].mean())
    ys = slice(max(0, Y.min() - 3), min(Z.shape[0], Y.max() + 4))
    xs = slice(max(0, X.min() - 3), min(Z.shape[1], X.max() + 4))
    sub = np.where(np.isfinite(Z[ys, xs]), Z[ys, xs], 0.0)
    msub = mask[ys, xs]
    gy, gx = np.gradient(sub, 0.5, 0.5)
    grad = np.hypot(gx, gy)[msub]
    yy = (Y - Y.mean()) * (grid["dlat"] * 111.195)
    xx = (X - X.mean()) * (grid["dlon"] * 111.195 * math.cos(math.radians(grid["latc"])))
    cov = np.cov(np.vstack([xx, yy])) if len(xx) > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))
    l1, l2 = max(ev[1], 1e-6), max(ev[0], 0.0)
    ecc = math.sqrt(max(0.0, 1.0 - l2 / l1))
    major = 4 * math.sqrt(l1)
    minor = 4 * math.sqrt(l2)
    per = ndimage.generate_binary_structure(2, 1)
    edge = mask & ~ndimage.binary_erosion(mask, structure=per)
    compact = 4 * math.pi * area / (edge.sum() ** 2) if edge.sum() > 0 else 0.0
    core45 = mask & (Z >= 45)
    _, n45 = ndimage.label(core45, structure=np.ones((3, 3)))
    return {
        "area_km2": round(float(area), 2), "max_dbz": round(float(zv.max()), 1),
        "mean_dbz": round(float(zv.mean()), 1), "p95_dbz": round(float(np.percentile(zv, 95)), 1),
        "area45_km2": round(float(core45.sum() * pix), 2),
        "frac45": round(float(core45.sum() / max(1, mask.sum())), 3), "n_core45": int(n45),
        "grad95_dbz_km": round(float(np.percentile(grad, 95)), 2),
        "texture_dbz": round(float(zv.std()), 2), "compactness": round(float(compact), 3),
        "eccentricity": round(float(ecc), 3), "major_km": round(float(major), 2),
        "minor_km": round(float(minor), 2), "lat": round(latc, 4), "lon": round(lonc, 4),
        "range_km": round(float(grid["RNG"][mask].mean()), 1),
    }


def gc_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(x))


def volume_cells(zscans, event_lat, event_lon, thr=35.0, min_area=3.0, step_km=0.5):
    """Extract 2D cells around a radar (same half-window as the verified prototype)."""
    rlat, rlon = zscans[0]["lat"], zscans[0]["lon"]
    grid = build_grid(zscans, rlat - 1.8, rlat + 1.8, rlon - 2.8, rlon + 2.8, step_km=step_km)
    evdist = np.sqrt(((grid["LAT"] - event_lat) * 111.195) ** 2 +
                     ((grid["LON"] - event_lon) * 111.195 * math.cos(math.radians(event_lat))) ** 2)
    mask = np.isfinite(grid["Z"]) & (grid["Z"] >= thr)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    cells = []
    for idx in range(1, n + 1):
        feats = object_features(grid, lab, idx)
        if feats["area_km2"] < min_area:
            continue
        dmin = float(evdist[lab == idx].min())
        centd = gc_km(feats["lat"], feats["lon"], event_lat, event_lon)
        cells.append(dict(feats, dmin_km=round(dmin, 2), centdist_km=round(centd, 2), label=0))
    if cells:
        best = min(cells, key=lambda r: r["dmin_km"])
        if best["dmin_km"] <= 5.0:
            best["label"] = 1
    return cells
