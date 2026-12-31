# -*- coding: utf-8 -*-
"""Fase 3B tests: per-cell Doppler features (synthetic scans, no network)."""
import math

import numpy as np
import pytest

from engines.structure_ml import doppler_features as DF


def _zscan(lat0=45.0, lon0=10.0, nr=360, nb=200):
    """Synthetic DBZH scan with two high-reflectivity sectors (10-13 km N and S)."""
    val = np.full((nr, nb), -10.0, dtype="float32")
    valid = np.ones((nr, nb), dtype=bool)
    # north sector: rays 0..9 (0-10 deg), bins 36..48 (range 9-12 km)
    val[0:10, 36:49] = 50.0
    # south sector: rays 180..189, bins 36..48
    val[180:190, 36:49] = 50.0
    return {
        "q": "DBZH", "el": 0.5, "nr": nr, "nb": nb, "r0": 0.0, "rs": 250.0,
        "az": np.arange(nr, dtype=float), "val": val, "valid": valid,
        "t": "120000", "lat": lat0, "lon": lon0, "h": 100.0,
        "t_start_utc": "2026-12-31T12:00:00Z",
    }


def _vscan(lat0=45.0, lon0=10.0, nr=360, nb=200, north_valid=True,
           vval=5.0, ni=32.0, el=0.5):
    val = np.full((nr, nb), float(vval), dtype="float32")
    valid = np.ones((nr, nb), dtype=bool)
    if not north_valid:
        # invalidate all gates covering the north cell sector
        valid[0:12, 34:51] = False
    return {
        "q": "VRADH", "el": el, "nr": nr, "nb": nb, "r0": 0.0, "rs": 250.0,
        "az": np.arange(nr, dtype=float), "az_center": np.arange(nr, dtype=float),
        "val": val, "valid": valid, "t": "120000", "lat": lat0, "lon": lon0,
        "h": 100.0, "a1gate": 0, "t_start_utc": "2026-12-31T12:00:00Z",
        "ni": ni, "ni_source": "dataset1/how/NI", "gain": 1.0, "offset": 0.0,
        "nodata": 255.0, "undetect": 0.0, "wavelength_cm": 5.32, "highprf": 1200.0,
    }


def test_cell_footprints_match_odim_volume_cells():
    from engines.structure_ml import odim
    z = [_zscan()]
    cells = odim.volume_cells(z, 45.09, 10.0, step_km=0.5)
    grid, lab, cell_ids = DF.cell_footprints(z, 45.09, 10.0, step_km=0.5)
    assert len(cell_ids) == len(cells) == 2
    # cell order and areas match volume_cells
    for cid, c in zip(cell_ids, cells):
        area = float((lab == cid).sum()) * grid["pix_km2"]
        assert area == pytest.approx(c["area_km2"], abs=0.02)


def test_doppler_features_uniform_flow_and_missing_never_zero():
    z = [_zscan()]
    v = [_vscan(north_valid=False)]
    res = DF.extract_volume_doppler_features(z, v, 45.09, 10.0)
    assert res["schema"] == DF.SCHEMA
    assert len(res["features"]) == 2
    north, south = res["features"]
    # north cell: no valid VRADH gates -> coverage measured 0.0, stats missing (None)
    assert north["features"]["dop_low_coverage"] == 0.0
    assert north["features"]["dop_mean_coverage"] == 0.0
    for name in DF.FEATURE_NAMES:
        if name in DF.COVERAGE_FEATURES:
            continue
        assert north["features"][name] is None, name
        assert name in north["missing"]
    # south cell: uniform 5 m/s -> coverage 1, span 0, shear 0, sign_change False (0.0)
    fs = south["features"]
    assert fs["dop_low_coverage"] == 1.0
    assert fs["dop_low_vmin"] == 5.0 and fs["dop_low_vmax"] == 5.0
    assert fs["dop_low_span"] == 0.0
    assert fs["dop_low_abs_shear_max"] == 0.0
    assert fs["dop_couplet_sign_change"] == 0.0
    assert south["missing"] == []
    # missing stays NaN in the matrix, never 0
    X, miss = DF.features_matrix(res["features"])
    assert miss[0].any()
    assert np.isnan(X[0, DF.FEATURE_NAMES.index("dop_low_span")])
    assert not miss[1].any()
    assert X[1, DF.FEATURE_NAMES.index("dop_low_span")] == 0.0


def test_doppler_features_couplet_detects_sign_change_and_span():
    # velocity varies with azimuth: -8 m/s on one side, +8 on the other ->
    # the centroid window sees both signs and a positive span
    sc = _vscan()
    nr = sc["nr"]
    vals = np.zeros((nr, sc["nb"]), dtype="float32")
    for r in range(nr):
        # sin profile around east/west: positive in the north cell sector
        vals[r, :] = 8.0 * math.sin(math.radians(r * 1.0))
    sc["val"] = vals
    z = [_zscan()]
    res = DF.extract_volume_doppler_features(z, [sc], 45.09, 10.0)
    cps = [c.get("couplet") for c in res["features"]]
    assert all(cp is not None for cp in cps)
    any_sign = any(cp.get("sign_change") for cp in cps)
    assert any_sign is True
    assert all(cp.get("span") is not None and cp.get("span") >= 0.0 for cp in cps)


def test_scan_doppler_measurements_uses_placeholder_params():
    v = _vscan()
    vh, vel, shear, summ = DF.scan_doppler_measurements(v)
    assert summ["elevation_deg"] == 0.5
    assert summ["nyquist"] == 32.0
    assert summ["nyquist_source"] == "dataset1/how/NI"
    assert summ["dealias_status"] in ("ok", "unresolved", "no_nyquist")
    assert summ["valid_fraction_scan"] == pytest.approx(1.0)
    # uniform field -> zero shear
    assert np.nanmax(np.abs(shear)) == pytest.approx(0.0)


def test_real_doppler_cache_structure_if_present():
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data" / "structure_ml" / "doppler_features_f3b.json"
    if not p.exists():
        pytest.skip("doppler cache not present")
    import json
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["schema"] == DF.CACHE_SCHEMA
    assert doc["feature_names"] == DF.FEATURE_NAMES
    assert len(doc["cells"]) >= 19
    for c in doc["cells"]:
        assert set(c["features"].keys()) == set(DF.FEATURE_NAMES)
        for k, v in c["features"].items():
            if k in c["missing"]:
                assert v is None
            else:
                assert v is not None and math.isfinite(float(v))
    for k, ev in doc["source_events"].items():
        assert ev["all_hashes_match_manifest"] is True
        assert ev["n_scans_dbzh"] == 10 and ev["n_scans_vradh"] == 10
        assert ev["doppler_params"]["dealias"]["fold_fraction"] == 0.9
