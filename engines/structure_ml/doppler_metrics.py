# -*- coding: utf-8 -*-
"""Per-cell Doppler measurements for weak L0 labels (Motore B revival).

Extends the B2A `doppler` pipeline (region-based dealiasing + azimuthal
shear + couplet window) to the DBZH cell footprints of `odim.volume_cells`.

Design rules (documented in docs/STRUCTURE_REVIVAL.md):
  * NO universal physical shear/velocity threshold is hard-coded here:
    the per-scan thresholds are QUANTILES of the observed VRADH field
    (|azimuthal shear| and adjacent-ray |delta v|) outside `min_range_km`,
    read from `schemas/label_config_v1.json` (versioned configuration).
  * `min_range_km` is a geometric exclusion of the near-radar cone where
    beam broadening / range-gate geometry inflates azimuthal shear; it is
    stored in config and reported, not a meteorological threshold.
  * Missing data stays missing (None/NaN), never zero. Coverage is measured.
  * Only the lowest `max_elevations` VRADH scans are processed for metrics
    (vertical consistency); all downloaded raw files are archived elsewhere.
"""
import json
import math
from pathlib import Path

import numpy as np

from engines.structure_ml import doppler, doppler_features, odim

SCHEMA = "motore_b_doppler_cell_metrics_v1"
SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
LABEL_CONFIG_PATH = SCHEMA_DIR / "label_config_v1.json"

DEFAULT_QUANTILES = (0.5, 0.9, 0.95, 0.99, 0.995, 0.999)


def load_label_config(path=None):
    p = LABEL_CONFIG_PATH if path is None else Path(path)
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _round_or_none(x, n=4):
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, n)


def _scan_gate_range_km(vh):
    r0 = float(vh["rstart_m"])
    rs = float(vh["rscale_m"])
    nb = int(np.asarray(vh["vrad"]).shape[1])
    return (r0 + (np.arange(nb, dtype="float64") + 0.5) * rs) / 1000.0


def scan_background_quantiles(vel, shear, vh, min_range_km, quantiles=DEFAULT_QUANTILES):
    """Observed quantiles of |shear| and adjacent-ray |dv| on one VRADH scan.

    Gates with range < min_range_km are excluded (geometric near-radar cone).
    Returns counts + {q_str: value} maps (None when no valid gate).
    """
    r_km = _scan_gate_range_km(vh)
    far = r_km >= float(min_range_km)
    fin_s = np.isfinite(shear) & far[None, :]
    fin_v = np.isfinite(vel) & far[None, :]
    shear_vals = np.abs(shear[fin_s])
    # adjacent-ray velocity difference on the same range ring (no dealiased
    # outliers: both endpoints must be finite and outside min_range)
    v = np.asarray(vel, dtype="float64")
    nxt = np.roll(v, -1, axis=0)
    pair_ok = fin_v & np.roll(fin_v, -1, axis=0)
    dv_vals = np.abs(nxt[pair_ok] - v[pair_ok])
    out = {
        "n_gates_far": int(fin_v.sum()),
        "n_shear_gates_far": int(fin_s.sum()),
        "n_dv_pairs_far": int(pair_ok.sum()),
        "shear_abs_quantiles": {},
        "dv_adjacent_quantiles": {},
    }
    for q in quantiles:
        ks = "%.4f" % float(q)
        out["shear_abs_quantiles"][ks] = (
            _round_or_none(np.percentile(shear_vals, 100.0 * float(q)), 4)
            if shear_vals.size else None)
        out["dv_adjacent_quantiles"][ks] = (
            _round_or_none(np.percentile(dv_vals, 100.0 * float(q)), 4)
            if dv_vals.size else None)
    return out


def _cell_couplet_at_max_shear(vh, vel, shear, grid, cell_mask, fp, min_range_km):
    """Couplet measurements around the strongest |shear| gate inside the cell."""
    shear_grid = doppler_features._sample_field(shear, vh, grid)
    rng_grid = grid["RNG"]
    ok = cell_mask & np.isfinite(shear_grid) & (rng_grid >= float(min_range_km))
    if not ok.any():
        return None
    # pixel of maximum |shear| inside the cell (outside the near-radar cone)
    masked = np.where(ok, np.abs(shear_grid), np.nan)
    flat = int(np.nanargmax(masked))
    iy, ix = np.unravel_index(flat, masked.shape)
    ri_all, bi_all, ok_all = doppler_features._grid_ray_gate(vh, grid)
    if not ok_all[iy, ix]:
        return None
    ri = int(ri_all[iy, ix])
    bi = int(bi_all[iy, ix])
    cp = doppler.couplet_measurements(
        vel, vh["rstart_m"], vh["rscale_m"],
        ray_center=ri, gate_center=bi,
        half_window_rays=int(fp["couplet_half_window_rays"]),
        half_window_gates=int(fp["couplet_half_window_gates"]),
        shear_window_rays=int(fp["shear_window_rays"]))
    range_km = (float(vh["rstart_m"]) + (bi + 0.5) * float(vh["rscale_m"])) / 1000.0
    cp["gate_range_km"] = round(range_km, 3)
    cp["elevation_deg"] = round(float(vh.get("elangle_deg", float("nan"))), 3)
    cp["grid_pixel"] = [int(iy), int(ix)]
    # robust statistics of the same native-scan window: max-min is very
    # sensitive to single dealiasing outliers; p90-p10 and the fraction of
    # gates of each sign are recorded and used by the weak-label rule.
    nrays, nbins = np.asarray(vel).shape
    rays = (np.arange(ri - int(fp["couplet_half_window_rays"]),
                      ri + int(fp["couplet_half_window_rays"]) + 1)) % nrays
    g0 = max(0, bi - int(fp["couplet_half_window_gates"]))
    g1 = min(nbins, bi + int(fp["couplet_half_window_gates"]) + 1)
    win = np.asarray(vel, dtype="float64")[np.ix_(rays, np.arange(g0, g1))]
    wv = win[np.isfinite(win)]
    if wv.size:
        cp["robust_span_p90_p10"] = round(float(np.percentile(wv, 90) - np.percentile(wv, 10)), 3)
        cp["p10"] = round(float(np.percentile(wv, 10)), 3)
        cp["p90"] = round(float(np.percentile(wv, 90)), 3)
        cp["pos_fraction"] = round(float((wv > 0).sum()) / wv.size, 4)
        cp["neg_fraction"] = round(float((wv < 0).sum()) / wv.size, 4)
    else:
        cp["robust_span_p90_p10"] = None
        cp["pos_fraction"] = 0.0
        cp["neg_fraction"] = 0.0
    cp["nyquist"] = _round_or_none(vh.get("nyquist"), 3)
    return cp


def extract_cell_doppler_metrics(zscans, vscans, event_lat, event_lon, cells=None,
                                 label_config=None, doppler_params=None,
                                 feature_params=None):
    """Measure Doppler quantities per DBZH cell on the event volume.

    Returns dict with per-cell metrics (same order as `odim.volume_cells`),
    per-scan summaries/background quantiles, and the configuration used.
    """
    cfg = load_label_config() if label_config is None else label_config
    dcfg = cfg["doppler"]
    p = (label_config["doppler_engine"] if label_config is not None and
         "doppler_engine" in label_config else None)
    if p is None:
        from engines.structure_ml import doppler_features as DF
        p = DF.load_doppler_params()
    if doppler_params is not None:
        p = doppler_params
    fp = dict(doppler_features.DEFAULT_FEATURE_PARAMS)
    # configurable couplet/cell windows (same defaults as F3B when absent)
    for k in ("couplet_half_window_rays", "couplet_half_window_gates",
              "shear_window_rays", "min_valid_gates_for_stats"):
        if k in dcfg:
            fp[k] = dcfg[k]
    if feature_params:
        fp.update(feature_params)
    min_range = float(dcfg["min_range_km"])
    quantiles = tuple(dcfg.get("calibration_quantiles", DEFAULT_QUANTILES))
    max_el = int(dcfg.get("max_elevations", 4))

    zscans = sorted(zscans, key=lambda s: (odim.sec(s["t"]), s["el"]))
    if not zscans:
        raise ValueError("no DBZH scans")
    # lowest elevations first (0.5, 1.5, ...); one scan per elevation selected
    v_sorted = sorted(vscans, key=lambda s: (float(s["el"]), odim.sec(s["t"])))
    chosen, seen_el = [], set()
    for s in v_sorted:
        key_el = round(float(s["el"]), 2)
        if key_el in seen_el:
            continue
        seen_el.add(key_el)
        chosen.append(s)
        if len(chosen) >= max_el:
            break
    grid, lab, cell_ids = doppler_features.cell_footprints(
        zscans, event_lat, event_lon,
        thr=fp["thr_dbz"], min_area=fp["min_area_km2"], step_km=fp["step_km"])
    grid["radar_lat"] = float(zscans[0]["lat"])
    grid["radar_lon"] = float(zscans[0]["lon"])
    if cells is not None and len(cells) != len(cell_ids):
        raise ValueError("cell count mismatch: volume_cells=%d grid_cells=%d"
                         % (len(cells), len(cell_ids)))
    masks = {cid: (lab == cid) for cid in cell_ids}
    n_pix = {cid: int(masks[cid].sum()) for cid in cell_ids}
    min_gates = int(fp["min_valid_gates_for_stats"])

    cells_out = []
    for cid in cell_ids:
        clat, clon = doppler_features.cell_centroid(masks[cid], grid, grid["Z"])
        cells_out.append({
            "grid_label": int(cid),
            "n_pixels": n_pix[cid],
            "area_km2": round(float(n_pix[cid] * grid["pix_km2"]), 2),
            "centroid_lat": round(clat, 4),
            "centroid_lon": round(clon, 4),
            "elevations": {},      # per-elevation measurements (lowest first)
            "low": None,
            "vertical_couplet_hits": 0,
            "vertical_shear_hits": 0,
            "n_elevations_processed": 0,
        })

    scans_out = []
    low_done = False
    for v_idx, vsc in enumerate(chosen):
        vh, vel, shear, summ = doppler_features.scan_doppler_measurements(vsc, p)
        bg = scan_background_quantiles(vel, shear, vh, min_range, quantiles)
        elev = round(float(vh.get("elangle_deg", float("nan"))), 3)
        is_low = not low_done
        # thresholds from the observed scan distribution
        q_shear = str(float(dcfg["shear_quantile"]))
        # handle key formatting (quantiles keys use %.4f)
        q_key = "%.4f" % float(dcfg["shear_quantile"])
        q_dv_key = "%.4f" % float(dcfg["dv_quantile"])
        sh_thr = bg["shear_abs_quantiles"].get(q_key)
        dv_thr = bg["dv_adjacent_quantiles"].get(q_dv_key)
        vel_grid = doppler_features._sample_field(vel, vh, grid)
        shear_grid = doppler_features._sample_field(shear, vh, grid)
        far_grid = grid["RNG"] >= min_range
        s_out = dict(summ)
        s_out.update({
            "scan_index": v_idx,
            "is_lowest": bool(is_low),
            "elevation_deg": elev,
            "background": bg,
            "thresholds": {
                "shear_quantile": float(dcfg["shear_quantile"]),
                "dv_quantile": float(dcfg["dv_quantile"]),
                "shear_abs_threshold": sh_thr,
                "dv_adjacent_threshold": dv_thr,
                "min_range_km": min_range,
            },
        })
        scans_out.append(s_out)

        for k, cid in enumerate(cell_ids):
            m = masks[cid] & far_grid
            vv = vel_grid[m]
            vv = vv[np.isfinite(vv)]
            ss = shear_grid[m]
            ss = ss[np.isfinite(ss)]
            cov = float(vv.size) / float(n_pix[cid]) if n_pix[cid] else 0.0
            el_out = {
                "elevation_deg": elev,
                "valid_fraction_cell": round(cov, 4),
                "n_valid_gates": int(vv.size),
                "n_shear_gates": int(ss.size),
                "vmin": _round_or_none(vv.min(), 3) if vv.size else None,
                "vmax": _round_or_none(vv.max(), 3) if vv.size else None,
                "span": (_round_or_none(float(vv.max() - vv.min()), 3)
                         if vv.size >= min_gates else None),
                "rot_vel_est": (_round_or_none(float(vv.max() - vv.min()) / 2.0, 3)
                                if vv.size >= min_gates else None),
                "abs_shear_max": (_round_or_none(np.abs(ss).max(), 3)
                                  if ss.size >= min_gates else None),
                "abs_shear_p95": (_round_or_none(np.percentile(np.abs(ss), 95), 3)
                                  if ss.size >= min_gates else None),
                "couplet": None,
            }
            cp = _cell_couplet_at_max_shear(vh, vel, shear, grid, masks[cid], fp,
                                            min_range)
            cp_c = None
            if cp is not None:
                cp_c = {
                    kk: cp.get(kk) for kk in (
                        "n_valid", "n_total", "valid_fraction", "vmax", "vmin",
                        "span", "rot_vel_est", "sign_change", "max_shear",
                        "min_shear", "abs_shear_max", "gate_range_km",
                        "elevation_deg", "window", "robust_span_p90_p10",
                        "p10", "p90", "pos_fraction", "neg_fraction", "nyquist")
                }
                el_out["couplet"] = cp_c
            # judge couplet against the per-scan observed quantiles + dealias QC
            kval = None
            couplet_flag = False
            if cp_c is not None:
                nyq = cp_c.get("nyquist")
                max_span_factor = float(dcfg.get("max_span_nyquist_factor", 2.0))
                min_sign_frac = float(dcfg.get("min_sign_fraction", 0.1))
                min_cov = float(dcfg.get("min_couplet_valid_fraction", 0.5))
                span_ok = (cp_c.get("span") is not None and nyq is not None
                           and float(cp_c["span"]) <= max_span_factor * float(nyq))
                cover_ok = (cp_c.get("valid_fraction") is not None
                            and float(cp_c["valid_fraction"]) >= min_cov)
                signs_ok = (cp_c.get("pos_fraction", 0.0) >= min_sign_frac
                            and cp_c.get("neg_fraction", 0.0) >= min_sign_frac)
                if not span_ok:
                    kval = "ambiguous_dealias_span_gt_%.1fx_nyquist" % max_span_factor
                elif not cover_ok:
                    kval = "couplet_window_coverage_below_%.2f" % min_cov
                elif not signs_ok:
                    kval = "couplet_sign_fractions_below_%.2f" % min_sign_frac
                else:
                    kval = "ok"
                couplet_flag = bool(
                    kval == "ok"
                    and cp_c.get("sign_change") is True
                    and cp_c.get("abs_shear_max") is not None and sh_thr is not None
                    and float(cp_c["abs_shear_max"]) > float(sh_thr)
                    and cp_c.get("robust_span_p90_p10") is not None and dv_thr is not None
                    and float(cp_c["robust_span_p90_p10"]) > float(dv_thr))
            shear_flag = bool(
                el_out["abs_shear_p95"] is not None and sh_thr is not None
                and float(el_out["abs_shear_p95"]) > float(sh_thr))
            el_out["flags"] = {"couplet": couplet_flag, "shear": shear_flag,
                               "couplet_quality": kval}
            co = cells_out[k]
            co["elevations"][str(elev)] = el_out
            co["n_elevations_processed"] += 1
            if couplet_flag:
                co["vertical_couplet_hits"] += 1
            if shear_flag:
                co["vertical_shear_hits"] += 1
            if is_low:
                co["low"] = el_out
        if is_low:
            low_done = True

    return {
        "schema": SCHEMA,
        "cells": cells_out,
        "scans": scans_out,
        "parameters": {
            "label_config_version": cfg.get("version"),
            "min_range_km": min_range,
            "shear_quantile": float(dcfg["shear_quantile"]),
            "dv_quantile": float(dcfg["dv_quantile"]),
            "max_elevations": max_el,
            "feature_params": fp,
            "calibration_quantiles": list(quantiles),
        },
    }
