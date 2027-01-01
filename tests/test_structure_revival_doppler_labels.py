# -*- coding: utf-8 -*-
"""Revival tests: Doppler percentile metrics + weak L0 labels (synthetic)."""
import copy
import math

import numpy as np
import pytest

from engines.structure_ml import doppler_metrics as DM
from engines.structure_ml import labels as L
from engines.structure_ml import weak_labels as WL


def _zscan(lat0=45.0, lon0=10.0, nr=360, nb=200):
    val = np.full((nr, nb), -10.0, dtype="float32")
    valid = np.ones((nr, nb), dtype=bool)
    val[0:10, 36:49] = 50.0
    return {"q": "DBZH", "el": 0.5, "nr": nr, "nb": nb, "r0": 0.0, "rs": 250.0,
            "az": np.arange(nr, dtype=float), "val": val, "valid": valid,
            "t": "120000", "lat": lat0, "lon": lon0, "h": 100.0,
            "t_start_utc": "2026-12-31T12:00:00Z"}


def _vscan(vals=None, el=0.5, nyquist=32.0, lat0=45.0, lon0=10.0,
           nr=360, nb=200):
    if vals is None:
        val = np.full((nr, nb), 2.0, dtype="float32")
    else:
        val = np.asarray(vals, dtype="float32")
    valid = np.ones((nr, nb), dtype=bool)
    return {"q": "VRADH", "el": el, "nr": nr, "nb": nb, "r0": 0.0, "rs": 250.0,
            "az": np.arange(nr, dtype=float), "az_center": np.arange(nr, dtype=float),
            "val": val, "valid": valid, "t": "120000", "lat": lat0, "lon": lon0,
            "h": 100.0, "a1gate": 0, "t_start_utc": "2026-12-31T12:00:00Z",
            "ni": nyquist, "ni_source": "dataset1/how/NI", "gain": 1.0,
            "offset": 0.0, "nodata": 255.0, "undetect": 0.0,
            "wavelength_cm": 5.32, "highprf": 1200.0}


def _cfg(**overrides):
    cfg = copy.deepcopy(DM.load_label_config())
    for k, v in overrides.items():
        if k == "doppler":
            cfg["doppler"].update(v)
        elif k == "dbzh":
            cfg["dbzh"].update(v)
        else:
            cfg[k] = v
    return cfg


def _couplet_field(nr=360, nb=200, sign=15.0):
    # smooth non-rotating background flow (nonzero, spatially varying shear
    # everywhere so the percentile thresholds are meaningful) + a synthetic
    # couplet in the north cell sector (rays 0..9, bins 36..48)
    vals = np.zeros((nr, nb), dtype="float32")
    for r in range(nr):
        vals[r, :] = 6.0 * math.sin(math.radians(r * 2.0))
    vals[0:5, 36:49] = sign
    vals[5:10, 36:49] = -sign
    return vals


def test_doppler_metrics_percentile_thresholds_and_couplet():
    z = [_zscan()]
    v = [_vscan(_couplet_field()), _vscan(_couplet_field(), el=1.5)]
    cfg = _cfg(doppler={"shear_quantile": 0.9, "dv_quantile": 0.9,
                        "max_elevations": 2, "min_valid_fraction": 0.2})
    res = DM.extract_cell_doppler_metrics(z, v, 45.09, 10.0, label_config=cfg)
    assert res["schema"] == DM.SCHEMA
    assert len(res["cells"]) == 1
    cell = res["cells"][0]
    low = cell["low"]
    assert low["elevation_deg"] == 0.5
    assert low["valid_fraction_cell"] > 0.5
    assert low["couplet"]["sign_change"] is True
    assert low["couplet"]["span"] >= 25.0
    assert low["flags"]["couplet"] is True
    assert cell["vertical_couplet_hits"] == 2
    assert cell["n_elevations_processed"] == 2
    # thresholds are quantiles of the observed scan background, not constants
    scan0 = res["scans"][0]
    bg = scan0["background"]
    assert scan0["thresholds"]["shear_abs_threshold"] == bg["shear_abs_quantiles"]["0.9000"]
    assert scan0["thresholds"]["dv_adjacent_threshold"] == bg["dv_adjacent_quantiles"]["0.9000"]
    assert scan0["thresholds"]["min_range_km"] == cfg["doppler"]["min_range_km"]
    # changing the quantile changes the threshold (no hard-coded physical cutoff)
    cfg2 = _cfg(doppler={"shear_quantile": 0.5, "dv_quantile": 0.5,
                         "max_elevations": 1, "min_valid_fraction": 0.2})
    res2 = DM.extract_cell_doppler_metrics(z, v, 45.09, 10.0, label_config=cfg2)
    assert res2["scans"][0]["thresholds"]["shear_abs_threshold"] < \
        scan0["thresholds"]["shear_abs_threshold"]


def test_doppler_metrics_uniform_flow_and_missing_vradh():
    z = [_zscan()]
    cfg = _cfg(doppler={"max_elevations": 1, "shear_quantile": 0.9, "dv_quantile": 0.9})
    res = DM.extract_cell_doppler_metrics(z, [_vscan()], 45.09, 10.0, label_config=cfg)
    low = res["cells"][0]["low"]
    assert low["flags"]["couplet"] is False
    assert low["flags"]["shear"] is False
    assert low["abs_shear_max"] == 0.0
    # no VRADH scans -> cells still returned, Doppler "low" is None (missing,
    # never a fake value), no scan summaries
    res_none = DM.extract_cell_doppler_metrics(z, [], 45.09, 10.0, label_config=cfg)
    assert len(res_none["cells"]) == 1
    assert res_none["cells"][0]["low"] is None
    assert res_none["cells"][0]["n_elevations_processed"] == 0
    assert res_none["scans"] == []


def _cell_row(**kw):
    r = {"area_km2": 12.0, "max_dbz": 52.0, "mean_dbz": 40.0, "p95_dbz": 47.0,
         "area45_km2": 2.0, "frac45": 0.2, "n_core45": 1, "grad95_dbz_km": 8.0,
         "texture_dbz": 5.0, "compactness": 0.6, "eccentricity": 0.8,
         "major_km": 8.0, "minor_km": 3.0, "range_km": 40.0,
         "dmin_km": 1.0, "centdist_km": 2.0, "label": 1,
         "lat": 45.09, "lon": 10.0}
    r.update(kw)
    return r


def test_weak_labels_valid_ontology_and_no_forced_classes():
    cfg = _cfg(doppler={"shear_quantile": 0.9, "dv_quantile": 0.9,
                        "max_elevations": 2, "min_valid_fraction": 0.2})
    z = [_zscan()]
    v = [_vscan(_couplet_field()), _vscan(_couplet_field(), el=1.5)]
    dm = DM.extract_cell_doppler_metrics(z, v, 45.09, 10.0, label_config=cfg)
    rows = [_cell_row()]
    meta = {"event_key": "dwd-test-1", "event_time_utc": "2026-12-31T12:00:00",
            "site": "test"}
    cluster = {"event_id": "indep-test-1", "n_observations": 2,
               "first_seen_utc": "2026-12-31T12:00:00Z",
               "last_seen_utc": "2026-12-31T12:05:00Z"}
    out = WL.build_weak_labels_for_event(rows, dm, meta, cluster, cfg=cfg,
                                         scan_info=dm["scans"][0])
    rec = out["records"][0]
    assert L.validate_label_record(rec) == []
    assert rec["reliability_level"] == "L0"
    assert rec["event_id"] == "indep-test-1"
    assert rec["labels"]["convective_cell"] == "PRESENT"
    assert rec["labels"]["intense_convective_cell"] == "PRESENT"
    assert rec["labels"]["rotation_signature"] == "PRESENT"
    assert rec["labels"]["supercell"] == "PRESENT"  # rotation + vertical 2 + persistence 2 (L0 weak)
    for cid in ("bow_echo", "hail_potential", "dissipation"):
        assert rec["labels"][cid] == "UNKNOWN"  # no product -> never forced
    # missing Doppler -> rotation/supercell UNKNOWN, DBZH classes still valid
    dm_none = DM.extract_cell_doppler_metrics(z, [], 45.09, 10.0, label_config=cfg)
    out2 = WL.build_weak_labels_for_event(rows, dm_none, meta,
                                          {"event_id": "indep-test-2", "n_observations": 1},
                                          cfg=cfg)
    rec2 = out2["records"][0]
    assert L.validate_label_record(rec2) == []
    assert rec2["labels"]["rotation_signature"] == "UNKNOWN"
    assert rec2["labels"]["supercell"] == "UNKNOWN"


def test_linear_cluster_members():
    cfg = _cfg()
    cells = [{"lat": 45.0, "lon": 10.0}, {"lat": 45.0, "lon": 10.2},
             {"lat": 45.0, "lon": 10.4}, {"lat": 45.4, "lon": 10.0}]
    members, groups = WL.linear_cluster_members(cells, cfg)
    assert {0, 1, 2} <= members
    assert 3 not in members
    assert any(set(g) >= {0, 1, 2} for g in groups)
    # only 2 collinear cells -> no cluster
    members2, _ = WL.linear_cluster_members(cells[:2], cfg)
    assert members2 == set()


def test_cluster_context_resolves_and_persists(tmp_path):
    from pathlib import Path
    from engines.structure_ml import recorder
    xml_dir = tmp_path / "data" / "structure_ml" / "meso_xml" / "2026" / "12"
    xml_dir.mkdir(parents=True)
    src = Path(__file__).parent / "fixtures" / "structure_b2a" / "meso_20261231_1245_real.xml"
    body = src.read_bytes()
    (xml_dir / "meso_20261231_1245.xml").write_bytes(body)
    doc = recorder.parse_meso_document(body, "meso_20261231_1245.xml")
    ev0 = doc["events"][0]
    # second detection of the same storm 5 min later, ~1 km away
    import datetime as dt
    t0 = dt.datetime.strptime(ev0["time"], "%Y-%m-%dT%H:%M:%S") + dt.timedelta(minutes=5)
    ev = {"time": t0.strftime("%Y-%m-%dT%H:%M:%S"), "lat": float(ev0["lat"]) + 0.01,
          "lon": float(ev0["lon"]) + 0.01, "site": ev0["site"],
          "sites": ev0.get("sites") or [ev0["site"]], "id": "99", "intensity": 1.0}
    ctx, rep = WL.build_cluster_context(tmp_path, ev)
    k1 = recorder.event_key_for(ev0)
    k2 = recorder.event_key_for(ev)
    assert k1 in ctx and k2 in ctx
    assert ctx[k1]["event_id"] == ctx[k2]["event_id"]
    assert ctx[k1]["n_observations"] == 2
    assert rep["n_independent_events"] == 1
