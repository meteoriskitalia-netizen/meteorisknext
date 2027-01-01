# -*- coding: utf-8 -*-
"""Motore B (Fase 3B): per-cell Doppler features from real VRADH volumes.

Experimental feature extraction only: measurements (coverage, velocity span,
azimuthal shear, centroid-window couplet measurements) computed with the B2A
`doppler` pipeline on real DWD VRADH scans, restricted to the DBZH cell
footprints of `odim.volume_cells` (same grid, same 35 dBZ / 3 km2 rule).

Rules:
  * no ontology class and no rotation verdict is produced here; these are
    numeric features for the exploratory ML experiments of Fase 3B;
  * dealiasing / shear parameters come from `schemas/doppler_params_v1.json`
    (UNCALIBRATED placeholders); the window/counter parameters below are
    EXPLORATORY feature-extraction choices, not scientific thresholds;
  * missing data stays missing: features are None/NaN when there are not
    enough valid VRADH gates (never 0). Coverage fractions are measured
    fractions (0.0 means genuinely no valid gate inside the cell footprint).
"""
import json
import math

import numpy as np
from scipy import ndimage

from engines.structure_ml import doppler, odim

SCHEMA = "motore_b_doppler_cell_features_v1"
SCHEMA_DIR = __import__("pathlib").Path(__file__).resolve().parent / "schemas"
DOPPLER_PARAMS_PATH = SCHEMA_DIR / "doppler_params_v1.json"

# Exploratory feature-extraction windows (not calibrated, not a verdict).
DEFAULT_FEATURE_PARAMS = {
    "thr_dbz": 35.0,           # same cell threshold as odim.volume_cells
    "min_area_km2": 3.0,       # same cell minimum area as odim.volume_cells
    "step_km": 0.5,            # same grid step as odim.volume_cells
    "min_valid_gates_for_stats": 3,   # velocity/shear stats need >= 3 valid gates
    "couplet_half_window_rays": 5,    # centroid window (11 rays ~ 11 deg at 1 deg/ray)
    "couplet_half_window_gates": 4,   # centroid window (9 range gates = 2.25 km)
    "shear_window_rays": 1,           # passed to doppler.azimuthal_shear
}

FEATURE_NAMES = [
    "dop_low_coverage",
    "dop_mean_coverage",
    "dop_low_vmin",
    "dop_low_vmax",
    "dop_low_span",
    "dop_low_rot_vel_est",
    "dop_low_abs_shear_max",
    "dop_low_abs_shear_p95",
    "dop_any_el_abs_shear_max",
    "dop_couplet_span",
    "dop_couplet_abs_shear_max",
    "dop_couplet_sign_change",
]
# Features that are always defined measurements (coverage fractions) when at
# least one VRADH scan is available; the others stay None when there are not
# enough valid gates.
COVERAGE_FEATURES = ("dop_low_coverage", "dop_mean_coverage")


def load_doppler_params(path=None):
    p = DOPPLER_PARAMS_PATH if path is None else path
    return json.loads(open(p, "r", encoding="utf-8").read())["params"]


def _round_or_none(x, n=4):
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, n)


def cell_footprints(zscans, event_lat, event_lon, *, thr=None, min_area=None,
                    step_km=None):
    """Rebuild the exact `odim.volume_cells` grid/labels (same cell order).

    Returns (grid, labels, cell_ids). `cell_ids` are the connected-component
    ids in the same order as `odim.volume_cells` returns cells (area filter).
    """
    p = DEFAULT_FEATURE_PARAMS
    thr = p["thr_dbz"] if thr is None else float(thr)
    min_area = p["min_area_km2"] if min_area is None else float(min_area)
    step_km = p["step_km"] if step_km is None else float(step_km)
    rlat, rlon = zscans[0]["lat"], zscans[0]["lon"]
    grid = odim.build_grid(zscans, rlat - 1.8, rlat + 1.8, rlon - 2.8, rlon + 2.8,
                           step_km=step_km)
    mask = np.isfinite(grid["Z"]) & (grid["Z"] >= thr)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    pix = grid["pix_km2"]
    # odim.object_features rounds area_km2 to 2 decimals before the min_area
    # filter: apply the same rounding here so cell order/count matches
    # odim.volume_cells exactly (measured B2A/F3B edge case 2.995 -> 3.0 km2).
    cell_ids = [idx for idx in range(1, n + 1)
                if round(float((lab == idx).sum()) * pix, 2) >= min_area]
    return grid, lab, cell_ids


def _grid_ray_gate(scan_meta, grid):
    """Nearest ray/gate indices of `grid` pixels for a VRADH scan dict."""
    nr = int(scan_meta["nrays"])
    nb = int(scan_meta["nbins"])
    az = np.asarray(scan_meta["az_deg"], dtype=float)
    brg = grid["BRG"]
    rng_km = grid["RNG"]
    if len(az) > 1 and abs(az[1] - az[0]) > 0 and abs(az[-1] - az[0]) < 360.0:
        step = az[1] - az[0]
        if np.allclose(az, az[0] + np.arange(nr) * step, atol=1e-2):
            ri = np.rint(((brg - az[0]) % 360.0) / step).astype(int) % nr
        else:
            ri = _nearest_azimuth(az, brg)
    elif len(az) == 1:
        ri = np.zeros(brg.shape, dtype=int)
    else:
        ri = _nearest_azimuth(az, brg)
    bi = np.rint((rng_km * 1000.0 - float(scan_meta["rstart_m"]))
                 / float(scan_meta["rscale_m"])).astype(int)
    ok = (bi >= 0) & (bi < nb)
    return ri, np.clip(bi, 0, nb - 1), ok


def _nearest_azimuth(az, brg):
    az = np.asarray(az, dtype=float)
    nr = len(az)
    order = np.argsort(az)
    azs = az[order]
    b = brg % 360.0
    pos = np.searchsorted(azs, b)
    i1 = pos % nr
    i0 = (pos - 1) % nr
    d0 = np.abs(((b - azs[i0] + 180.0) % 360.0) - 180.0)
    d1 = np.abs(((b - azs[i1] + 180.0) % 360.0) - 180.0)
    return order[np.where(d0 <= d1, i0, i1)]


def _sample_field(field, scan_meta, grid):
    ri, bi, ok = _grid_ray_gate(scan_meta, grid)
    vals = np.asarray(field, dtype="float64")[ri, bi]
    return np.where(ok, vals, np.nan)


def cell_centroid(cell_mask, grid, z_grid):
    """Intensity-weighted cell centroid (same weights as odim.object_features)."""
    zv = z_grid[cell_mask]
    zv = zv[np.isfinite(zv)]
    w = np.clip(zv - 20.0, 0.0, None)
    lat = grid["LAT"][cell_mask]
    lon = grid["LON"][cell_mask]
    if w.sum() > 0:
        return float(np.average(lat, weights=w)), float(np.average(lon, weights=w))
    return float(lat.mean()), float(lon.mean())


def _centroid_ray_gate(cell_mask, grid, scan_meta, z_grid):
    """Cell centroid -> (ray_index, gate_index, range_km, centroid_lat, centroid_lon)."""
    clat, clon = cell_centroid(cell_mask, grid, z_grid)
    rlat = float(grid.get("radar_lat", float("nan")))
    rlon = float(grid.get("radar_lon", float("nan")))
    if not (math.isfinite(rlat) and math.isfinite(rlon)):
        return None
    rho_lat = math.radians(rlat)
    p2 = math.radians(clat)
    dl = math.radians(clon - rlon)
    brg = (math.degrees(math.atan2(
        math.sin(dl) * math.cos(p2),
        math.cos(rho_lat) * math.sin(p2) - math.sin(rho_lat) * math.cos(p2) * math.cos(dl)))
        + 360.0) % 360.0
    a = (math.sin((p2 - rho_lat) / 2.0) ** 2
         + math.cos(rho_lat) * math.cos(p2) * math.sin(dl / 2.0) ** 2)
    rng_km = 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))
    az = np.asarray(scan_meta["az_deg"], dtype=float)
    nr = int(scan_meta["nrays"])
    nb = int(scan_meta["nbins"])
    if len(az) > 1 and abs(az[1] - az[0]) > 0 and abs(az[-1] - az[0]) < 360.0 \
            and np.allclose(az, az[0] + np.arange(nr) * (az[1] - az[0]), atol=1e-2):
        step = az[1] - az[0]
        ri = int(np.rint(((brg - az[0]) % 360.0) / step)) % nr
    else:
        ri = int(_nearest_azimuth(az, np.asarray([brg]))[0])
    gi = int(np.rint((rng_km * 1000.0 - float(scan_meta["rstart_m"]))
                     / float(scan_meta["rscale_m"])))
    gi = max(0, min(nb - 1, gi))
    return ri, gi, rng_km, clat, clon


def scan_doppler_measurements(vscan, params=None):
    """Run the B2A Doppler pipeline on one VRADH scan (decode, dealias, shear)."""
    p = load_doppler_params() if params is None else params
    vh = doppler.read_vradh_scan(vscan)
    deal = doppler.dealias_region_based(
        vh["vrad"], vh["nyquist"],
        fold_fraction=p["dealias"]["fold_fraction"],
        jump_factor=p["dealias"]["jump_factor"],
        k_range=p["dealias"]["k_range"],
        max_iterations=p["dealias"].get("max_iterations", 4),
        min_reference_gates=p["dealias"].get("min_reference_gates", 4))
    vel = deal["vrad"]
    shear, _ = doppler.azimuthal_shear(
        vel, vh["rstart_m"], vh["rscale_m"],
        window_rays=p.get("shear", {}).get("window_rays", 1))
    finite = np.isfinite(vel)
    finite_shear = np.isfinite(shear)
    return vh, vel, shear, {
        "elevation_deg": round(float(vh["elangle_deg"]), 3),
        "valid_time_utc": vh["valid_time"],
        "nyquist": _round_or_none(vh.get("nyquist"), 3),
        "nyquist_source": vh.get("nyquist_source"),
        "dealias_status": deal["status"],
        "dealias_regions": int(deal["regions"]),
        "dealias_folded_gates": int(deal["folded_gates"]),
        "dealias_unresolved_gates": int(deal["unresolved_gates"]),
        "valid_fraction_scan": round(float(finite.mean()), 6) if finite.size else 0.0,
        "shear_valid_fraction_scan": round(float(finite_shear.mean()), 6) if finite_shear.size else 0.0,
        "shear_p50": _round_or_none(np.nanpercentile(shear, 50) if finite_shear.any() else None, 3),
        "shear_p99": _round_or_none(np.nanpercentile(np.abs(shear), 99) if finite_shear.any() else None, 3),
    }


def extract_volume_doppler_features(zscans, vscans, event_lat, event_lon,
                                    cells=None, params=None,
                                    feature_params=None):
    """Compute per-cell Doppler features for one event volume.

    zscans/vscans: lists of `odim.load_scan` dicts (DBZH / VRADH).
    cells: optional list from odim.volume_cells (used only to check count).
    Returns {"features": [dict per cell, same order as odim.volume_cells],
             "scans": [...], "parameters": {...}}.
    """
    p = load_doppler_params() if params is None else params
    fp = dict(DEFAULT_FEATURE_PARAMS)
    if feature_params:
        fp.update(feature_params)
    zscans = sorted(zscans, key=lambda s: (odim.sec(s["t"]), s["el"]))
    # lowest elevation first: the "low" Doppler features always come from the
    # minimum-elevation VRADH scan (DWD 0.5 deg), not from the first timestamp.
    vscans = sorted(vscans, key=lambda s: (float(s["el"]), odim.sec(s["t"])))
    grid, lab, cell_ids = cell_footprints(
        zscans, event_lat, event_lon, thr=fp["thr_dbz"],
        min_area=fp["min_area_km2"], step_km=fp["step_km"])
    grid["radar_lat"] = float(zscans[0]["lat"])
    grid["radar_lon"] = float(zscans[0]["lon"])
    if cells is not None and len(cells) != len(cell_ids):
        raise ValueError("cell count mismatch: volume_cells=%d grids=%d"
                         % (len(cells), len(cell_ids)))
    masks = {cid: (lab == cid) for cid in cell_ids}
    n_pix = {cid: int(m.sum()) for cid, m in masks.items()}

    # per-cell accumulators
    cells_out = []
    for cid in cell_ids:
        clat, clon = cell_centroid(masks[cid], grid, grid["Z"])
        cells_out.append({
            "grid_label": int(cid),
            "n_pixels": n_pix[cid],
            "area_km2": round(float(n_pix[cid] * grid["pix_km2"]), 2),
            "centroid_lat": round(clat, 4),
            "centroid_lon": round(clon, 4),
            "features": {}, "missing": [],
        })

    low_done = False
    mean_cov_acc = {cid: [] for cid in cell_ids}
    any_el_shear = {cid: [] for cid in cell_ids}
    scan_summaries = []
    min_gates = int(fp["min_valid_gates_for_stats"])

    for v_idx, vsc in enumerate(vscans):
        vh, vel, shear, summ = scan_doppler_measurements(vsc, p)
        summ["scan_index"] = v_idx
        scan_summaries.append(summ)
        vel_grid = _sample_field(vel, vh, grid)
        shear_grid = _sample_field(shear, vh, grid)
        is_low = (not low_done)
        for k, cid in enumerate(cell_ids):
            m = masks[cid]
            vv = vel_grid[m]
            vv_f = vv[np.isfinite(vv)]
            ss = shear_grid[m]
            ss_f = ss[np.isfinite(ss)]
            cov = float(vv_f.size) / float(m.sum()) if m.sum() else 0.0
            mean_cov_acc[cid].append(cov)
            if ss_f.size >= min_gates:
                any_el_shear[cid].append(float(np.abs(ss_f).max()))
            if is_low:
                out = cells_out[k]
                out["features"]["dop_low_coverage"] = round(cov, 4)
                if vv_f.size >= 1:
                    out["features"]["dop_low_vmin"] = round(float(vv_f.min()), 3)
                    out["features"]["dop_low_vmax"] = round(float(vv_f.max()), 3)
                if vv_f.size >= min_gates:
                    span = float(vv_f.max() - vv_f.min())
                    out["features"]["dop_low_span"] = round(span, 3)
                    out["features"]["dop_low_rot_vel_est"] = round(span / 2.0, 3)
                if ss_f.size >= min_gates:
                    out["features"]["dop_low_abs_shear_max"] = round(float(np.abs(ss_f).max()), 3)
                    out["features"]["dop_low_abs_shear_p95"] = round(float(np.percentile(np.abs(ss_f), 95)), 3)
                # centroid-window couplet measurements (lowest elevation)
                ctr = _centroid_ray_gate(m, grid, vh, grid["Z"])
                if ctr is not None:
                    ri, gi = ctr[0], ctr[1]
                    cp = doppler.couplet_measurements(
                        vel, vh["rstart_m"], vh["rscale_m"],
                        ray_center=ri, gate_center=gi,
                        half_window_rays=int(fp["couplet_half_window_rays"]),
                        half_window_gates=int(fp["couplet_half_window_gates"]),
                        shear_window_rays=int(fp["shear_window_rays"]))
                    out["couplet"] = {
                        "ray": int(ri), "gate": int(gi),
                        "valid_fraction": cp.get("valid_fraction"),
                        "n_valid": cp.get("n_valid"), "n_total": cp.get("n_total"),
                        "span": cp.get("span"), "rot_vel_est": cp.get("rot_vel_est"),
                        "sign_change": cp.get("sign_change"),
                        "max_shear": cp.get("max_shear"),
                        "min_shear": cp.get("min_shear"),
                        "abs_shear_max": cp.get("abs_shear_max"),
                    }
                    if cp.get("valid_fraction", 0.0) > 0.0:
                        out["features"]["dop_couplet_span"] = cp.get("span")
                        out["features"]["dop_couplet_abs_shear_max"] = cp.get("abs_shear_max")
                        if cp.get("sign_change") is not None:
                            out["features"]["dop_couplet_sign_change"] = 1.0 if cp["sign_change"] else 0.0
        if is_low:
            low_done = True

    for k, cid in enumerate(cell_ids):
        out = cells_out[k]
        covs = mean_cov_acc[cid]
        out["features"]["dop_mean_coverage"] = round(float(np.mean(covs)), 4) if covs else None
        sh = any_el_shear[cid]
        out["features"]["dop_any_el_abs_shear_max"] = round(float(max(sh)), 3) if sh else None
        # normalise: every FEATURE_NAME present with None when missing
        feats = {}
        missing = []
        for name in FEATURE_NAMES:
            val = out["features"].get(name)
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                feats[name] = None
                missing.append(name)
            else:
                feats[name] = val
        out["features"] = feats
        out["missing"] = missing

    return {
        "schema": SCHEMA,
        "features": cells_out,
        "scans": scan_summaries,
        "parameters": {
            "doppler_params": p,
            "feature_params": fp,
            "doppler_params_status": "UNCALIBRATED_PLACEHOLDER_PENDING_REAL_DATA_ANALYSIS",
        },
    }


def features_matrix(cells_features):
    """(X, mask_missing) for cells_features list from extract_volume_doppler_features.

    Missing stays NaN (never 0)."""
    X = np.full((len(cells_features), len(FEATURE_NAMES)), np.nan, dtype="float64")
    for i, cf in enumerate(cells_features):
        f = cf.get("features", cf)
        for j, name in enumerate(FEATURE_NAMES):
            v = f.get(name)
            if v is not None:
                X[i, j] = float(v)
    return X, ~np.isfinite(X)


# ---------------------------------------------------------------------------
# Cache builder: from local ODIM sample dirs -> compact JSON cache (no raw volumes)
# ---------------------------------------------------------------------------
CACHE_SCHEMA = "motore_b_doppler_cell_features_f3b_v1"
DWD_LICENSE = "DWD Open Data (Deutscher Wetterdienst), CC BY 4.0"
DWD_ATTRIBUTION = "Deutscher Wetterdienst (DWD) Open Data"


def _now_iso():
    import datetime as dt
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cache(root, sample_dir, out_path, events=None):
    """Read local ODIM files (same files downloaded by the B2A recorder) and
    write the compact Doppler feature cache used by the F3B experiments.

    Only the compact features are written to the repo; raw HDF5 stays local.
    """
    import json as _json
    from pathlib import Path as _Path
    root = _Path(root)
    sample_dir = _Path(sample_dir)
    rows_by_event = {}
    for p in sorted((root / "data" / "structure_ml" / "events").glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = _json.loads(line)
                if "label" in r and "event" in r:
                    rows_by_event.setdefault(str(r["event"]), []).append(r)
    doc = {
        "schema": CACHE_SCHEMA,
        "generated_at_utc": _now_iso(),
        "engine": "structure_ml",
        "label_level": "L0",
        "license": DWD_LICENSE,
        "attribution": DWD_ATTRIBUTION,
        "feature_names": list(FEATURE_NAMES),
        "parameters": {
            "doppler_params_status": "UNCALIBRATED_PLACEHOLDER_PENDING_REAL_DATA_ANALYSIS",
            "feature_params": dict(DEFAULT_FEATURE_PARAMS),
        },
        "note": ("feature Doppler sperimentali per cella (VRADH dealiasato con parametri "
                 "PLACEHOLDER + shear azimutale + finestra couplet al centroide); nessuna "
                 "classe di ontologia e nessun verdetto di rotazione; i volumi HDF5 grezzi "
                 "restano in locale e non sono committati"),
        "source_events": {},
        "cells": [],
    }
    selected = sorted(rows_by_event.keys())
    if events:
        selected = [e for e in selected if e in set(events)]
    for key in selected:
        edir = sample_dir / key
        if not edir.is_dir():
            continue
        man_path = root / "data" / "structure_ml" / "events" / "manifests" / (key + ".json")
        man = {}
        if man_path.exists():
            man = _json.loads(man_path.read_text(encoding="utf-8"))
        ev = man.get("event_point") or {}
        if not ev:
            rr = rows_by_event[key]
            ev = {"lat": rr[0]["lat"], "lon": rr[0]["lon"]}
        expected = {f["name"]: f for f in (man.get("files") or [])}
        zscans, vscans = [], []
        file_meta = []
        for p in sorted(edir.iterdir()):
            if not p.is_file():
                continue
            sha = _sha256_file(p)
            exp = expected.get(p.name)
            file_meta.append({
                "name": p.name, "bytes": p.stat().st_size, "sha256": sha,
                "kind": ("dbzh" if exp.get("kind") == "dbzh" else
                         ("vradh" if exp.get("kind") == "vradh" else
                          ("dbzh" if "_dbzh_" in p.name else "vradh"))),
                "matches_manifest_sha256": (None if exp is None else (sha == exp.get("sha256"))),
            })
            sc = odim.load_scan(str(p))
            (zscans if sc["q"] == "DBZH" else vscans).append(sc)
        if not zscans or not vscans:
            continue
        res = extract_volume_doppler_features(zscans, vscans, float(ev["lat"]),
                                              float(ev["lon"]))
        rows_ev = rows_by_event[key]
        # align features to recorded rows by centroid distance
        used = set()
        for cf in res["features"]:
            best_i, best_d = None, None
            for i, r in enumerate(rows_ev):
                if i in used:
                    continue
                d = math.hypot((float(r["lat"]) - cf["centroid_lat"]) * 111.195,
                               (float(r["lon"]) - cf["centroid_lon"]) * 111.195
                               * math.cos(math.radians(float(r["lat"]))))
                if best_d is None or d < best_d:
                    best_i, best_d = i, d
            if best_i is None or best_d is None or best_d > 1.0:
                raise ValueError("cannot align doppler cell to recorded row for %s "
                                 "(nearest %.3f km)" % (key, -1.0 if best_d is None else best_d))
            used.add(best_i)
            r = rows_ev[best_i]
            doc["cells"].append({
                "event": key,
                "cell_index": int(best_i),
                "lat": r["lat"], "lon": r["lon"],
                "label": int(r["label"]),
                "max_dbz": r.get("max_dbz"),
                "centroid_distance_km": round(float(best_d), 4),
                "grid_label": cf["grid_label"],
                "n_pixels": cf["n_pixels"],
                "area_km2": cf["area_km2"],
                "centroid_lat": cf["centroid_lat"],
                "centroid_lon": cf["centroid_lon"],
                "features": cf["features"],
                "missing": cf["missing"],
                "couplet": cf.get("couplet"),
            })
        doc["source_events"][key] = {
            "site": man.get("site"),
            "event_time_utc": man.get("event_time_utc"),
            "event_point": ev,
            "manifest_status": man.get("status"),
            "n_cells": len(res["features"]),
            "n_recorded_rows": len(rows_ev),
            "n_scans_dbzh": len(zscans),
            "n_scans_vradh": len(vscans),
            "files": file_meta,
            "all_hashes_match_manifest": all(
                f["matches_manifest_sha256"] is not False for f in file_meta),
            "scans": res["scans"],
            "doppler_params": res["parameters"]["doppler_params"],
            "feature_params": res["parameters"]["feature_params"],
        }
    out_path = _Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    return doc


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="Motore B F3B: build Doppler per-cell feature cache from local ODIM sample")
    ap.add_argument("--root", default=str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    ap.add_argument("--sample-dir", required=True,
                    help="local dir with one subdir per event key containing the ODIM files")
    ap.add_argument("--out", default=None,
                    help="default: <root>/data/structure_ml/doppler_features_f3b.json")
    ap.add_argument("--event", action="append", default=None)
    args = ap.parse_args(argv)
    root = __import__("pathlib").Path(args.root).resolve()
    out = args.out or str(root / "data" / "structure_ml" / "doppler_features_f3b.json")
    doc = build_cache(root, args.sample_dir, out, events=args.event)
    print("doppler cache: %s (%d cells, %d events)" % (
        out, len(doc["cells"]), len(doc["source_events"])))
    return 0


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(main())
