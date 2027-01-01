# -*- coding: utf-8 -*-
"""Doppler (VRADH) pipeline for Motore B - B2A.

Reuse + improvement of the read-only MeteoRisk-Light-v2 module
`scripts/radar_engine/doppler.py` (`read_vradh`, `decode_vradh`,
`dealias_region_based`, `azimuthal_shear`, `beam_height_km`, geometry).
Improvements in B2A:
  * NO hidden scientific thresholds: every threshold-like parameter is an
    explicit keyword argument (fold_fraction, jump_factor, k_range,
    near_nyquist_fraction, window_rays, max_dt_min, max_dist_km) and is
    documented in schemas/doppler_params_v1.json as UNCALIBRATED placeholder
    values to be chosen after the analysis of real data and radar geometry;
  * quality, aliasing, dealiasing, geometry, shear, rotation-signal and
    persistence are exposed as MEASUREMENTS (dicts of numbers/flags), not as
    "supercell"/"rotation confirmed" verdicts;
  * works on DWD `sweep_vol_v` ODIM SCAN files (colorado dual-PRF NI from
    dataset1/how/NI) and on already-decoded `odim.load_scan` dicts.

The functions return NaN where the measurement is not defined (no invented
numbers). This module does not assign any ontology class: it produces
evidence for the L0/L1 pipeline only.
"""
import datetime as dt
import math
import re

import numpy as np

DEALIAS_METHOD = "region_based_v2_adapted"
EFFECTIVE_EARTH_RADIUS_KM = 4.0 / 3.0 * 6371.0  # standard 4/3 refraction


def _attr(attrs, key, default=None):
    v = attrs.get(key, default)
    if isinstance(v, (bytes, np.bytes_)):
        v = v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.size == 1:
        v = v.reshape(-1)[0]
    if isinstance(v, np.generic):
        v = v.item()
    return v


def _iso(date_s, time_s):
    if not date_s or not time_s:
        return None
    d, t = str(date_s), str(time_s)
    if len(d) != 8 or len(t) < 6:
        return None
    return "%s-%s-%sT%s:%s:%sZ" % (d[:4], d[4:6], d[6:8], t[:2], t[2:4], t[4:6])


def _site_from_source(src):
    for part in str(src or "").replace(";", ",").split(","):
        if part.strip().upper().startswith("NOD:"):
            node = part.split(":", 1)[1].strip().lower()
            m = re.match(r"^([a-z]{2})([a-z0-9]+)$", node)
            return node, (m.group(2) if m else node)
    return None, None


def nyquist_from_radar(prf_hz, wavelength_m):
    """Single-PRF Nyquist velocity (m/s): Vn = PRF * lambda / 4 (SI units).

    For dual-PRF schemes the published NI can be larger (DWD: NI = 2x this
    single-PRF value); prefer the ODIM `NI` attribute when present.
    """
    if prf_hz is None or wavelength_m is None:
        return None
    return float(prf_hz) * float(wavelength_m) / 4.0


def decode_velocity(raw, gain, offset, nodata, undetect):
    """raw ODIM codes -> m/s float32 with NaN on nodata/undetect."""
    a = np.asarray(raw)
    v = a.astype("float32") * float(gain) + float(offset)
    bad = np.zeros(a.shape, dtype=bool)
    if nodata is not None and np.isfinite(float(nodata)):
        bad |= (a == nodata)
    if undetect is not None and np.isfinite(float(undetect)):
        bad |= (a == undetect)
    v = v.astype("float64")
    v[bad] = np.nan
    return v


def read_vradh_file(path):
    """Read one ODIM_H5 SCAN file and return the decoded VRADH field + meta.

    Adapted from MeteoRisk-Light-v2 doppler.read_vradh: reads NI from root
    `how` or `dataset1/how` (DWD), falls back to PRF*lambda/4 only when NI is
    missing (declared in nyquist_source), uses the center azimuth
    (mean of startazA/stopazA) and decodes NaN on nodata/undetect.
    """
    import h5py
    with h5py.File(path, "r") as f:
        rwhat = f["what"].attrs if "what" in f else {}
        rwhere = f["where"].attrs if "where" in f else {}
        rhow = f["how"].attrs if "how" in f else {}
        d1 = f["dataset1"]
        dw = d1["where"].attrs
        node = None
        for name in d1.keys():
            if not str(name).startswith("data"):
                continue
            if _attr(d1[name]["what"].attrs, "quantity", "") == "VRADH":
                node = d1[name]
                break
        if node is None:
            raise ValueError("vradh_dataset_missing")
        what = node["what"].attrs
        gain = float(_attr(what, "gain", 1.0))
        offset = float(_attr(what, "offset", 0.0))
        nodata = float(_attr(what, "nodata", 255.0))
        undetect = float(_attr(what, "undetect", -1.0))
        nrays = int(_attr(dw, "nrays"))
        nbins = int(_attr(dw, "nbins"))
        rscale = float(_attr(dw, "rscale"))
        rstart = float(_attr(dw, "rstart", 0.0))
        a1gate = int(_attr(dw, "a1gate", 0))
        elangle = float(_attr(dw, "elangle", 0.0))
        ni = _attr(rhow, "NI") if "NI" in rhow else None
        ni_source = "how/NI" if ni is not None else None
        if ni is None and "how" in d1 and "NI" in d1["how"].attrs:
            ni = _attr(d1["how"].attrs, "NI")
            ni_source = "dataset1/how/NI"
        wavelength_cm = _attr(rhow, "wavelength", _attr(d1["how"].attrs, "wavelength", None))
        prf = _attr(rhow, "highprf", None)
        wavelength_cm = float(wavelength_cm) if wavelength_cm is not None else None
        prf = float(prf) if prf is not None else None
        if ni is None and prf and wavelength_cm:
            # ODIM wavelength is in cm -> m
            ni = nyquist_from_radar(prf, wavelength_cm / 100.0)
            ni_source = "prf*wavelength/4_single_prf"
        ni = float(ni) if ni is not None and np.isfinite(float(ni)) else None
        az_start = None
        if "how" in d1 and "startazA" in d1["how"].attrs:
            az_start = np.asarray(d1["how"].attrs["startazA"], dtype=float)
            if len(az_start) != nrays:
                az_start = None
        if az_start is None:
            az_start = ((np.arange(nrays) + a1gate) % nrays) * 360.0 / nrays
            az_center = az_start.copy()
        else:
            if "stopazA" in d1["how"].attrs and len(d1["how"].attrs["stopazA"]) == nrays:
                az_center = ((az_start + np.asarray(d1["how"].attrs["stopazA"], dtype=float))
                             / 2.0) % 360.0
            else:
                az_center = az_start
        raw = np.asarray(node["data"][...])
        vrad = decode_velocity(raw, gain, offset, nodata, undetect)
        dwhat = d1["what"].attrs if "what" in d1 else {}
        valid_time = _iso(_attr(dwhat, "startdate", _attr(rwhat, "date")),
                          _attr(dwhat, "starttime", _attr(rwhat, "time")))
        node_code, site = _site_from_source(_attr(rwhat, "source", ""))
        return {
            "site": site,
            "node": node_code,
            "lat": float(_attr(rwhere, "lat")),
            "lon": float(_attr(rwhere, "lon")),
            "height_m": float(_attr(rwhere, "height", 0.0)),
            "valid_time": valid_time,
            "elangle_deg": elangle,
            "nrays": nrays, "nbins": nbins,
            "rstart_m": rstart, "rscale_m": rscale, "a1gate": a1gate,
            "az_deg": az_center, "az_start_deg": az_start,
            "vrad": vrad,
            "nyquist": ni, "nyquist_source": ni_source,
            "gain": gain, "offset": offset, "nodata": nodata, "undetect": undetect,
            "wavelength_cm": wavelength_cm, "prf_hz": prf,
            "quantity": "VRADH",
        }


def read_vradh_scan(scan):
    """Adapt an `odim.load_scan` dict (quantity must be VRADH) to the
    Doppler pipeline structure (same keys as read_vradh_file)."""
    if scan.get("q") != "VRADH":
        raise ValueError("scan quantity is %r, expected VRADH" % (scan.get("q"),))
    v = scan["val"].astype("float64")
    v[~scan["valid"]] = np.nan
    return {
        "site": scan.get("site"),
        "node": scan.get("node"),
        "lat": float(scan["lat"]), "lon": float(scan["lon"]),
        "height_m": float(scan["h"]),
        "valid_time": scan.get("t_start_utc"),
        "elangle_deg": float(scan["el"]),
        "nrays": int(scan["nr"]), "nbins": int(scan["nb"]),
        "rstart_m": float(scan["r0"]), "rscale_m": float(scan["rs"]),
        "a1gate": int(scan.get("a1gate", 0)),
        "az_deg": np.asarray(scan.get("az_center", scan["az"]), dtype=float),
        "az_start_deg": np.asarray(scan["az"], dtype=float),
        "vrad": v,
        "nyquist": scan.get("ni"),
        "nyquist_source": scan.get("ni_source"),
        "gain": scan.get("gain"), "offset": scan.get("offset"),
        "nodata": scan.get("nodata"), "undetect": scan.get("undetect"),
        "wavelength_cm": scan.get("wavelength_cm"),
        "prf_hz": scan.get("highprf"),
        "quantity": "VRADH",
    }


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def beam_height_km(range_km, elevation_deg, *, site_height_m=0.0,
                   effective_earth_radius_km=EFFECTIVE_EARTH_RADIUS_KM):
    """Beam height (km ASL) with 4/3 refraction:
    h = sqrt(r^2 + kRe^2 + 2*r*kRe*sin(el)) - kRe + site_height_km."""
    r = np.asarray(range_km, dtype="float64")
    th = np.deg2rad(np.asarray(elevation_deg, dtype="float64"))
    k = float(effective_earth_radius_km)
    h = np.sqrt(r * r + k * k + 2.0 * r * k * np.sin(th)) - k
    return h + float(site_height_m) / 1000.0


def range_at_beam_height(height_km, elevation_deg, *, site_height_m=0.0,
                         effective_earth_radius_km=EFFECTIVE_EARTH_RADIUS_KM):
    """Range (km) where the beam reaches `height_km` (inverse of beam_height_km)."""
    k = float(effective_earth_radius_km)
    th = math.radians(float(elevation_deg))
    a = float(height_km) + k - float(site_height_m) / 1000.0
    disc = (k * math.sin(th)) ** 2 + a * a - k * k
    if disc <= 0.0:
        return float("inf")
    return -k * math.sin(th) + math.sqrt(disc)


def destination_point(lat, lon, bearing_deg, dist_km):
    """Point at `dist_km` and bearing `bearing_deg` from (lat, lon)."""
    r = 6371.0088
    b = math.radians(bearing_deg)
    la1 = math.radians(lat)
    lo1 = math.radians(lon)
    la2 = math.asin(math.sin(la1) * math.cos(dist_km / r)
                    + math.cos(la1) * math.sin(dist_km / r) * math.cos(b))
    lo2 = lo1 + math.atan2(math.sin(b) * math.sin(dist_km / r) * math.cos(la1),
                           math.cos(dist_km / r) - math.sin(la1) * math.sin(la2))
    return math.degrees(lo2), math.degrees(la2)


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = (math.sin(dp / 2.0) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2)
    return 2.0 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def gate_range_km(scan, gate_idx=None):
    nb = int(scan["nbins"] if "nbins" in scan else scan["nb"])
    g = np.arange(nb) if gate_idx is None else np.asarray(gate_idx, dtype=int)
    return (float(scan["rstart_m"]) + (g + 0.5) * float(scan["rscale_m"])) / 1000.0


def gate_latlon(scan, ray_idx, gate_idx):
    rng_km = (float(scan["rstart_m"]) + (int(gate_idx) + 0.5) * float(scan["rscale_m"])) / 1000.0
    az = float(np.asarray(scan["az_deg"])[int(ray_idx)]) % 360.0
    lon, lat = destination_point(float(scan["lat"]), float(scan["lon"]), az, rng_km)
    return lat, lon


# ---------------------------------------------------------------------------
# Quality / aliasing / dealiasing (region-based, adapted from v2)
# ---------------------------------------------------------------------------
def qc_measurements(vrad, nyquist, *, near_nyquist_fraction):
    """Basic VRADH quality measurements (no pass/fail verdict)."""
    v = np.asarray(vrad, dtype="float64")
    finite = np.isfinite(v)
    n = int(v.size)
    nv = int(finite.sum())
    out = {
        "n_total": n, "n_valid": nv,
        "valid_fraction": round(nv / n, 6) if n else 0.0,
        "value_min": None, "value_max": None,
        "nyquist": None if nyquist is None else float(nyquist),
        "near_nyquist_fraction": None,
        "near_nyquist_gates": None,
    }
    if nv:
        out["value_min"] = round(float(v[finite].min()), 3)
        out["value_max"] = round(float(v[finite].max()), 3)
        if nyquist is not None and np.isfinite(float(nyquist)) and float(nyquist) > 0:
            thr = float(near_nyquist_fraction) * float(nyquist)
            near = finite & (np.abs(v) >= thr)
            out["near_nyquist_gates"] = int(near.sum())
            out["near_nyquist_fraction"] = round(float(near.sum()) / nv, 6)
    return out


def _label_regions(mask):
    from scipy import ndimage
    if not mask.any():
        return np.zeros(mask.shape, dtype="int32")
    doubled = np.concatenate([mask, mask], axis=0)
    lab, _n = ndimage.label(doubled, structure=np.ones((3, 3), dtype=bool))
    return lab[:mask.shape[0]].astype("int32")


def _region_labels(mask):
    """8-connected regions with azimuth (0/360) periodicity."""
    labels = _label_regions(mask)
    if not mask.any():
        return labels
    top, bottom = labels[0], labels[-1]
    pairs = set()
    for a, b in zip(top, bottom):
        if a and b and a != b:
            pairs.add((min(a, b), max(a, b)))
    if pairs:
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        for a, b in pairs:
            union(a, b)
        # vectorised root remap (same result as remapping each pixel one by one,
        # much faster than a Python loop over ~260k gates)
        uniq = np.unique(labels)
        lut = np.zeros(int(uniq.max()) + 1, dtype="int32") if uniq.size else np.zeros(1, dtype="int32")
        for val in uniq:
            if val:
                lut[int(val)] = find(int(val))
        labels = lut[labels]
    return labels


def dealias_region_based(vrad, nyquist, *, fold_fraction, jump_factor, k_range,
                         max_iterations=4, min_reference_gates=4):
    """Region-based azimuthal unfolding (adapted from v2 doppler.py).

    Parameters fold_fraction, jump_factor, k_range, min_reference_gates are
    explicit (NO hidden scientific threshold). Output dict:
      vrad (unfolded, NaN on unresolved), method, status in ok|no_nyquist|unresolved,
      regions, folded_gates, unresolved_gates, notes.
    """
    v = np.array(vrad, dtype="float64", copy=True)
    out = {"vrad": v, "method": DEALIAS_METHOD, "status": "ok",
           "regions": 0, "folded_gates": 0, "unresolved_gates": 0, "notes": []}
    if nyquist is None or not np.isfinite(float(nyquist)) or float(nyquist) <= 0:
        out["status"] = "no_nyquist"
        out["notes"].append("nyquist_missing")
        return out
    if not (0.0 < float(fold_fraction) <= 1.0):
        raise ValueError("fold_fraction must be in (0, 1]")
    if int(k_range) < 1:
        raise ValueError("k_range must be >= 1")
    ni = float(nyquist)
    interval = 2.0 * ni
    finite = np.isfinite(v)
    folded = finite & (np.abs(v) > float(fold_fraction) * ni)
    out["folded_gates"] = int(folded.sum())
    if not folded.any():
        return out

    unresolved = np.zeros(v.shape, dtype=bool)
    ids = []
    for _ in range(int(max_iterations)):
        labels = _region_labels(folded)
        ids = [i for i in np.unique(labels) if i > 0]
        if not ids:
            break
        ids.sort(key=lambda i: -int((labels == i).sum()))
        changed = 0
        from scipy import ndimage as _ndi
        nbr8 = np.ones((3, 3), dtype=bool)
        # azimuth-wrapped padded view (row wrap, range edges invalid) built once
        # per iteration; each region is processed on its bounding-box slice so
        # the cost is proportional to the folded area, not to regions * grid.
        H, W = v.shape
        padded_lab = np.zeros((H + 2, W + 2), dtype=labels.dtype)
        padded_lab[1:-1, 1:-1] = labels
        padded_lab[0, 1:-1] = labels[-1]
        padded_lab[-1, 1:-1] = labels[0]
        padded_v = np.full((H + 2, W + 2), np.nan, dtype="float64")
        padded_v[1:-1, 1:-1] = v
        padded_v[0, 1:-1] = v[-1]
        padded_v[-1, 1:-1] = v[0]
        objects = _ndi.find_objects(labels)
        for rid in ids:
            sl = objects[rid - 1] if rid - 1 < len(objects) else None
            if sl is None:
                region = labels == rid
                r0, r1, c0, c1 = 0, H, 0, W
                sub_lab, sub_v = labels, v
            else:
                r0, r1 = sl[0].start, sl[0].stop
                c0, c1 = sl[1].start, sl[1].stop
                sub_lab = padded_lab[r0:r1 + 2, c0:c1 + 2]
                sub_v = padded_v[r0:r1 + 2, c0:c1 + 2]
            region = (sub_lab == rid)
            grown = _ndi.binary_dilation(region, structure=nbr8)
            neigh = grown & ~region & np.isfinite(sub_v)
            ref_vals = sub_v[neigh]
            ref_vals = ref_vals[np.isfinite(ref_vals)]
            if ref_vals.size < int(min_reference_gates):
                if sl is None:
                    unresolved |= region
                else:
                    unresolved[r0:r1, c0:c1] |= region[1:-1, 1:-1]
                out["notes"].append("region_%d_no_reference" % int(rid))
                continue
            ref = float(np.median(ref_vals))
            if sl is None:
                cur = v[region]
            else:
                # original coordinates inside the bbox: sub index (i,j) maps to
                # original (r0 + i - 1, c0 + j - 1)
                ri, ci = np.where(region)
                orow = r0 + ri - 1
                ocol = c0 + ci - 1
                ok = (orow >= 0) & (orow < H) & (ocol >= 0) & (ocol < W)
                ri, ci, orow, ocol = ri[ok], ci[ok], orow[ok], ocol[ok]
                cur = v[orow, ocol]
            cur = cur[np.isfinite(cur)]
            if cur.size == 0:
                continue
            best_k, best_d = 0, None
            for k in range(-int(k_range), int(k_range) + 1):
                d = abs(float(np.median(cur + k * interval)) - ref)
                if best_d is None or d < best_d:
                    best_k, best_d = k, d
            if best_k and cur.size:
                if sl is None:
                    v[region] = v[region] + best_k * interval
                else:
                    v[orow, ocol] = v[orow, ocol] + best_k * interval
                    padded_v[orow + 1, ocol + 1] = v[orow, ocol]
                    # keep wrapped duplicate rows in sync
                    at_bottom = orow == H - 1
                    at_top = orow == 0
                    padded_v[0, ocol[at_bottom] + 1] = v[H - 1, ocol[at_bottom]]
                    padded_v[H + 1, ocol[at_top] + 1] = v[0, ocol[at_top]]
                changed += 1
        new_folded = finite & (np.abs(v) > float(fold_fraction) * ni) & ~unresolved
        if not changed and np.array_equal(new_folded, folded):
            break
        folded = new_folded
        if not folded.any():
            break

    dv = np.abs(np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0))
    jump = np.isfinite(dv) & (dv > float(jump_factor) * ni)
    unresolved |= jump
    if unresolved.any():
        v[unresolved] = np.nan
        out["notes"].append("unresolved_fold_jumps")
    out["vrad"] = v
    out["regions"] = int(len(ids))
    out["unresolved_gates"] = int(unresolved.sum())
    if unresolved.any():
        out["status"] = "unresolved"
    return out


# ---------------------------------------------------------------------------
# Azimuthal shear / rotation-signal measurements
# ---------------------------------------------------------------------------
def azimuthal_shear(vrad, rstart_m, rscale_m, *, window_rays):
    """Azimuthal shear (m/s)/km on constant-range rings.

    For ray i and gate j:
      shear = (v[i+w, j] - v[i-w, j]) / (2*w*daz_rad*r_j), w=window_rays
    (same formula as v2 doppler.azimuthal_shear, parallel rays via roll).
    Returns (shear, range_km) with NaN where an endpoint is invalid.
    """
    v = np.asarray(vrad, dtype="float64")
    nrays, nbins = v.shape
    w = int(window_rays)
    if w < 1:
        raise ValueError("window_rays must be >= 1")
    r_km = (float(rstart_m) + (np.arange(nbins, dtype="float64") + 0.5)
            * float(rscale_m)) / 1000.0
    daz = np.deg2rad(2.0 * w * (360.0 / float(nrays)))
    ds_km = daz * r_km
    a = np.roll(v, -w, axis=0)
    b = np.roll(v, w, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        shear = (a - b) / ds_km[None, :]
    shear[~np.isfinite(shear)] = np.nan
    return shear, r_km


def couplet_measurements(vrad, rstart_m, rscale_m, *, ray_center, gate_center,
                         half_window_rays, half_window_gates, shear_window_rays):
    """Measurements in a window around a candidate gate (NO verdict/threshold).

    Returns max/min velocity, span (max-min), rot_vel_est = span/2,
    sign_change (both positive and negative values with |v|>0 present),
    max/min azimuthal shear in the window and window coverage.
    """
    v = np.asarray(vrad, dtype="float64")
    nrays, nbins = v.shape
    rr = int(ray_center)
    gg = int(gate_center)
    if half_window_rays < 0 or half_window_gates < 0:
        raise ValueError("half-window sizes must be >= 0")
    rays = (np.arange(rr - int(half_window_rays), rr + int(half_window_rays) + 1)) % nrays
    g0 = max(0, gg - int(half_window_gates))
    g1 = min(nbins, gg + int(half_window_gates) + 1)
    win = v[np.ix_(rays, np.arange(g0, g1))]
    finite = np.isfinite(win)
    n_total = int(win.size)
    n_valid = int(finite.sum())
    out = {
        "n_valid": n_valid, "n_total": n_total,
        "valid_fraction": round(n_valid / n_total, 6) if n_total else 0.0,
        "vmax": None, "vmin": None, "span": None, "rot_vel_est": None,
        "sign_change": None,
        "max_shear": None, "min_shear": None, "abs_shear_max": None,
        "window": {"ray_center": rr, "gate_center": gg,
                   "half_window_rays": int(half_window_rays),
                   "half_window_gates": int(half_window_gates)},
    }
    if n_valid == 0:
        return out
    vals = win[finite]
    vmax = float(vals.max())
    vmin = float(vals.min())
    out["vmax"] = round(vmax, 3)
    out["vmin"] = round(vmin, 3)
    out["span"] = round(vmax - vmin, 3)
    out["rot_vel_est"] = round((vmax - vmin) / 2.0, 3)
    out["sign_change"] = bool(vmax > 0.0 and vmin < 0.0)
    shear, _r = azimuthal_shear(v, rstart_m, rscale_m, window_rays=shear_window_rays)
    sw = shear[np.ix_(rays, np.arange(g0, g1))]
    sf = sw[np.isfinite(sw)]
    if sf.size:
        out["max_shear"] = round(float(sf.max()), 4)
        out["min_shear"] = round(float(sf.min()), 4)
        out["abs_shear_max"] = round(float(np.abs(sf).max()), 4)
    return out


def rotation_persistence_tracks(detections, *, max_dt_min, max_dist_km):
    """Link rotation-signal detections over time into persistent tracks.

    Each detection dict needs time_utc, lat, lon (optional id/payload).
    Linking gate is explicit (max_dt_min, max_dist_km); greedy nearest link.
    Returns list of tracks with persistent track_id, n_scans, detections.
    """
    def parse_t(t):
        s = str(t).strip()
        if s.endswith("Z"):
            s = s[:-1]
        return dt.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(
            tzinfo=dt.timezone.utc)

    dets = sorted(detections, key=lambda d: parse_t(d["time_utc"]))
    tracks = []
    for d in dets:
        t = parse_t(d["time_utc"])
        lat, lon = float(d["lat"]), float(d["lon"])
        best = None
        best_dist = None
        for tr in tracks:
            last = tr["detections"][-1]
            dt_min = abs((t - parse_t(last["time_utc"])).total_seconds()) / 60.0
            if dt_min > float(max_dt_min):
                continue
            dist = haversine_km(lat, lon, float(last["lat"]), float(last["lon"]))
            if dist <= float(max_dist_km) and (best_dist is None or dist < best_dist):
                best, best_dist = tr, dist
        if best is None:
            tr = {"track_id": "rot-%04d" % (len(tracks) + 1), "detections": [d]}
            tracks.append(tr)
        else:
            best["detections"].append(d)
    out = []
    for tr in tracks:
        ds = tr["detections"]
        out.append({
            "track_id": tr["track_id"],
            "n_scans": len(ds),
            "first_seen_utc": ds[0]["time_utc"],
            "last_seen_utc": ds[-1]["time_utc"],
            "detections": ds,
        })
    return out


def params_example():
    from engines.structure_ml import labels as labels_mod
    return labels_mod.load_doppler_params_example()
