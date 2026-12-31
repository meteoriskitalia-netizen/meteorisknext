# -*- coding: utf-8 -*-
"""B2A tests: independent events + Doppler pipeline (geometry, dealiasing, shear)."""
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from engines.structure_ml import doppler, events, odim

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "fixtures" / "structure_b2a"


# ---------------------------------------------------------------------------
# Independent events
# ---------------------------------------------------------------------------
def test_seed_events_merge_into_five_independent_events():
    obs = events.observations_from_seed(ROOT / "data" / "structure_ml" / "seed_cells_108.json")
    assert len(obs) == 6
    rep = events.resolve_independent_events(obs, link_km=20.0, link_min=30.0)
    assert rep["n_observations"] == 6
    assert rep["n_independent_events"] == 5
    merged = [e for e in rep["events"] if e["n_observations"] == 2]
    assert len(merged) == 1
    keys = sorted(m["key"] for m in merged[0]["members"])
    assert keys == ["2_20261229T125500_ros", "3_20261229T130000_ros"]
    # DWD ID is not persistent: ID 2 is reused by 3 independent seed events
    assert "2" in rep["dwd_id_audit"]["ids_reused_across_independent_events"]
    # persistent id anchored to earliest observation
    assert merged[0]["event_id"].startswith("indep-20261229T125500Z-ros-")


def test_event_resolver_persistent_id_merges_and_ignores_dwd_id_reuse():
    r = events.EventResolver(link_km=20.0, link_min=30.0)
    id1 = r.add({"key": "a1", "source": "dwd_meso_xml", "dwd_event_id": "9",
                 "time_utc": "2026-12-31T12:00:00", "lat": 48.0, "lon": 11.0,
                 "site": "mem", "file": "f1"})
    # next observation 5 min later, ~3.3 km away, different DWD id -> same event id
    id2 = r.add({"key": "a2", "source": "dwd_meso_xml", "dwd_event_id": "8",
                 "time_utc": "2026-12-31T12:05:00", "lat": 48.03, "lon": 11.0,
                 "site": "mem", "file": "f2"})
    assert id2 == id1
    # same DWD id "9" but far away (different place) -> a different event
    id3 = r.add({"key": "b1", "source": "dwd_meso_xml", "dwd_event_id": "9",
                 "time_utc": "2026-12-31T12:20:00", "lat": 50.0, "lon": 12.0,
                 "site": "eis", "file": "f3"})
    assert id3 != id1
    # duplicate key is ignored
    again = r.add({"key": "a1", "time_utc": "2026-12-31T12:00:00", "lat": 48.0,
                   "lon": 11.0, "site": "mem"})
    assert again == id1
    rep = r.full_report()
    assert rep["n_independent_events"] == 2
    ev1 = [e for e in rep["events"] if e["event_id"] == id1][0]
    assert ev1["n_observations"] == 2
    assert ev1["dwd_id_changes_within_event"] == 1
    assert ev1["sites"] == ["mem"]


def test_event_resolver_merge_relation_and_persistence_of_earlier_id():
    r = events.EventResolver(link_km=20.0, link_min=30.0)
    ida = r.add({"key": "A", "time_utc": "2026-12-31T10:00:00",
                 "lat": 50.0, "lon": 10.0, "site": "a"})
    idb = r.add({"key": "B", "time_utc": "2026-12-31T10:00:00",
                 "lat": 50.2, "lon": 10.2, "site": "b"})
    assert ida != idb  # ~26 km apart, same time > link_km
    # bridge observation links both clusters -> merge into the earlier one
    idc = r.add({"key": "C", "time_utc": "2026-12-31T10:10:00",
                 "lat": 50.1, "lon": 10.1, "site": "a"})
    assert idc == ida
    rep = r.full_report()
    assert rep["n_independent_events"] == 1
    assert len(rep["merge_relations"]) == 1
    m = rep["merge_relations"][0]
    assert m["type"] == "merge" and m["into"] == ida
    assert m["merged_event_ids"] == [idb]
    assert rep["events"][0]["n_observations"] == 3


def test_event_links_require_explicit_gate_and_exclude_outside_gate():
    r = events.EventResolver(link_km=20.0, link_min=30.0)
    id1 = r.add({"key": "1", "time_utc": "2026-12-31T10:00:00",
                 "lat": 50.0, "lon": 10.0, "site": "a"})
    # 31 min later, same place -> outside time gate
    id2 = r.add({"key": "2", "time_utc": "2026-12-31T10:31:00",
                 "lat": 50.0, "lon": 10.0, "site": "a"})
    assert id2 != id1
    # 10 min later, ~25 km -> outside space gate
    id3 = r.add({"key": "3", "time_utc": "2026-12-31T10:10:00",
                 "lat": 50.225, "lon": 10.0, "site": "a"})
    assert id3 != id1 and id3 != id2
    with pytest.raises(ValueError):
        events.EventResolver(link_km=0, link_min=30)
    assert events.DEFAULT_B2A_EVENT_RULE["status"].startswith("provisional")


def test_observations_from_xml_dir_uses_fixed_parser():
    obs = events.observations_from_xml_dir(str(FIX))
    assert len(obs) == 5  # 4 real event XML (one with 2 events), empty XML skipped
    rep = events.resolve_independent_events(obs, link_km=20.0, link_min=30.0)
    assert rep["n_independent_events"] == 5
    assert rep["parameters"]["link_km"] == 20.0 and rep["parameters"]["link_min"] == 30.0


# ---------------------------------------------------------------------------
# Doppler: geometry, decoding, quality
# ---------------------------------------------------------------------------
def test_geometry_beam_height_inverse_destination_haversine():
    assert float(doppler.beam_height_km(0.0, 5.0, site_height_m=100.0)) == pytest.approx(0.1)
    h = float(doppler.beam_height_km(200.0, 0.0, site_height_m=0.0))
    k = doppler.EFFECTIVE_EARTH_RADIUS_KM
    assert h == pytest.approx(math.sqrt(200.0 ** 2 + k ** 2) - k)
    assert h == pytest.approx(2.354, abs=0.01)
    r = doppler.range_at_beam_height(3.0, 0.5, site_height_m=0.0)
    h2 = float(doppler.beam_height_km(r, 0.5, site_height_m=0.0))
    assert h2 == pytest.approx(3.0, abs=1e-6)
    # near-horizontal 0.5 deg beam reaches 3 km ASL at ~164 km (4/3 earth)
    assert 150.0 < r < 175.0
    lon, lat = doppler.destination_point(50.0, 10.0, 0.0, 111.19)
    assert lat == pytest.approx(51.0, abs=0.01)
    assert lon == pytest.approx(10.0, abs=0.01)
    lon_e, lat_e = doppler.destination_point(50.0, 10.0, 90.0, 71.0)
    assert lat_e == pytest.approx(50.0, abs=0.01)
    assert lon_e > 10.9
    assert doppler.haversine_km(50.0, 10.0, 51.0, 10.0) == pytest.approx(111.19, abs=0.2)


def test_nyquist_and_decode_velocity():
    assert doppler.nyquist_from_radar(1200.0, 0.05323313) == pytest.approx(15.9699, rel=1e-4)
    raw = np.array([[0, 100, 200, 65535]], dtype=np.uint16)
    v = doppler.decode_velocity(raw, gain=0.5, offset=-128.0, nodata=65535.0, undetect=0.0)
    assert math.isnan(v[0, 0]) and math.isnan(v[0, 3])
    assert v[0, 1] == pytest.approx(-78.0)
    assert v[0, 2] == pytest.approx(-28.0)


def test_gate_range_latlon_geometry():
    scan = {"nrays": 360, "nbins": 10, "rstart_m": 0.0, "rscale_m": 1000.0,
            "lat": 50.0, "lon": 10.0,
            "az_deg": np.arange(360) * 1.0}
    r = doppler.gate_range_km(scan)
    assert r.shape == (10,) and r[0] == pytest.approx(0.5) and r[9] == pytest.approx(9.5)
    lat, lon = doppler.gate_latlon(scan, 90, 0)  # 90 deg = east, 0.5 km
    assert lat == pytest.approx(50.0, abs=0.001)
    assert lon > 10.0 and lon < 10.01


def test_qc_measurements_no_verdict_only_numbers():
    v = np.array([0.0, 5.0, np.nan, 29.0, -28.0, np.nan])
    q = doppler.qc_measurements(v, 30.0, near_nyquist_fraction=0.9)
    assert q["n_total"] == 6 and q["n_valid"] == 4
    assert q["valid_fraction"] == pytest.approx(4 / 6, abs=1e-6)
    assert q["near_nyquist_gates"] == 2
    assert q["near_nyquist_fraction"] == pytest.approx(2 / 4, abs=1e-6)
    assert q["value_min"] == -28.0 and q["value_max"] == 29.0
    q2 = doppler.qc_measurements(v, None, near_nyquist_fraction=0.9)
    assert q2["near_nyquist_fraction"] is None


# ---------------------------------------------------------------------------
# Doppler: dealiasing, shear, couplet, persistence, explicit params
# ---------------------------------------------------------------------------
def test_dealias_region_based_cases():
    # 1) no folded gates -> unchanged, ok
    v = np.full((8, 4), 5.0)
    out = doppler.dealias_region_based(v, 20.0, fold_fraction=0.9,
                                       jump_factor=1.5, k_range=2)
    assert out["status"] == "ok" and out["folded_gates"] == 0
    assert np.allclose(out["vrad"], v)
    # 2) missing/invalid nyquist -> status no_nyquist, field untouched
    o2 = doppler.dealias_region_based(np.ones((4, 3)), None, fold_fraction=0.9,
                                      jump_factor=1.5, k_range=2)
    assert o2["status"] == "no_nyquist" and "nyquist_missing" in o2["notes"]
    o3 = doppler.dealias_region_based(np.ones((4, 3)), 0.0, fold_fraction=0.9,
                                      jump_factor=1.5, k_range=2)
    assert o3["status"] == "no_nyquist"
    # 3) folded patch: background 2 m/s, 2x2 patch -19.5 (true +20.5, folded with NI=20)
    arr = np.full((8, 5), 2.0)
    arr[3:5, 2:4] = -19.5
    d = doppler.dealias_region_based(arr, 20.0, fold_fraction=0.9,
                                     jump_factor=1.5, k_range=2)
    assert d["folded_gates"] == 4
    assert d["regions"] >= 1
    assert float(d["vrad"][3, 2]) == pytest.approx(20.5)
    assert float(d["vrad"][4, 3]) == pytest.approx(20.5)
    assert float(d["vrad"][0, 0]) == pytest.approx(2.0)
    assert d["method"] == doppler.DEALIAS_METHOD
    # 4) entire field folded -> no reference -> unresolved, NaN (no invented values)
    allf = np.full((6, 4), 19.5)
    d4 = doppler.dealias_region_based(allf, 20.0, fold_fraction=0.9,
                                      jump_factor=1.5, k_range=2)
    assert d4["status"] == "unresolved"
    assert np.all(np.isnan(d4["vrad"]))
    assert d4["unresolved_gates"] == 24


def test_dealias_params_are_explicit_and_validated():
    v = np.ones((4, 3))
    with pytest.raises(TypeError):
        doppler.dealias_region_based(v, 20.0)  # missing explicit thresholds
    with pytest.raises(ValueError):
        doppler.dealias_region_based(v, 20.0, fold_fraction=1.5,
                                     jump_factor=1.5, k_range=2)
    with pytest.raises(ValueError):
        doppler.dealias_region_based(v, 20.0, fold_fraction=0.9,
                                     jump_factor=1.5, k_range=0)
    ex = doppler.params_example()
    assert ex["status"].startswith("UNCALIBRATED")
    assert "fold_fraction" in ex["params"]["dealias"]


def test_azimuthal_shear_synthetic_sinusoid():
    nr, nb = 36, 4
    az = np.arange(nr) * (360.0 / nr)
    v = 10.0 * np.sin(np.deg2rad(az))[:, None] * np.ones((1, nb))
    shear, r_km = doppler.azimuthal_shear(v, 0.0, 250.0, window_rays=1)
    assert shear.shape == (nr, nb)
    # analytic: dv/ds = 10*cos(az)/r  (m/s per km)
    for j in (0, 3):
        expected = 10.0 / r_km[j]
        assert shear[0, j] == pytest.approx(expected, rel=0.02)
        assert shear[9, j] == pytest.approx(0.0, abs=0.05)
    with pytest.raises(TypeError):
        doppler.azimuthal_shear(v, 0.0, 250.0)
    with pytest.raises(ValueError):
        doppler.azimuthal_shear(v, 0.0, 250.0, window_rays=0)


def test_couplet_measurements_synthetic_rotation_signature():
    nr, nb = 36, 20
    v = np.zeros((nr, nb))
    # window around ray 0, gate 10 includes rays 34,35,0,1,2: +15 then -15
    v[34, 8:13] = 15.0
    v[35, 8:13] = 15.0
    v[0, 8:13] = -15.0
    v[1, 8:13] = -15.0
    v[2, 8:13] = -15.0
    c = doppler.couplet_measurements(v, 0.0, 1000.0, ray_center=0, gate_center=10,
                                     half_window_rays=2, half_window_gates=2,
                                     shear_window_rays=1)
    assert c["n_valid"] == 25 and c["valid_fraction"] == 1.0
    assert c["vmax"] == 15.0 and c["vmin"] == -15.0
    assert c["span"] == 30.0 and c["rot_vel_est"] == 15.0
    assert c["sign_change"] is True
    assert c["max_shear"] > 0.0 and c["min_shear"] < 0.0
    assert c["abs_shear_max"] >= max(c["max_shear"], abs(c["min_shear"])) - 1e-9
    # missing Doppler data -> no invented numbers
    v_nan = np.full((nr, nb), np.nan)
    c2 = doppler.couplet_measurements(v_nan, 0.0, 1000.0, ray_center=0, gate_center=10,
                                      half_window_rays=2, half_window_gates=2,
                                      shear_window_rays=1)
    assert c2["n_valid"] == 0 and c2["vmax"] is None and c2["span"] is None
    with pytest.raises(TypeError):
        doppler.couplet_measurements(v, 0.0, 1000.0)


def test_rotation_persistence_tracks():
    dets = [
        {"time_utc": "2026-12-31T12:00:00Z", "lat": 48.0, "lon": 11.0},
        {"time_utc": "2026-12-31T12:05:00Z", "lat": 48.03, "lon": 11.02},  # ~3.6 km
        {"time_utc": "2026-12-31T12:10:00Z", "lat": 48.06, "lon": 11.04},
        {"time_utc": "2026-12-31T12:05:00Z", "lat": 49.5, "lon": 12.5},   # far
        {"time_utc": "2026-12-31T13:00:00Z", "lat": 48.06, "lon": 11.04},  # >50 min
    ]
    tracks = doppler.rotation_persistence_tracks(dets, max_dt_min=10.0,
                                                 max_dist_km=25.0)
    assert len(tracks) == 3
    counts = sorted(t["n_scans"] for t in tracks)
    assert counts == [1, 1, 3]
    tr3 = [t for t in tracks if t["n_scans"] == 3][0]
    assert tr3["track_id"].startswith("rot-")
    assert tr3["first_seen_utc"] == "2026-12-31T12:00:00Z"
    assert tr3["last_seen_utc"] == "2026-12-31T12:10:00Z"
    with pytest.raises(TypeError):
        doppler.rotation_persistence_tracks(dets)


# ---------------------------------------------------------------------------
# Doppler: read VRADH from ODIM HDF5 (synthetic file)
# ---------------------------------------------------------------------------
def _write_vradh(path, quantity="VRADH"):
    raw = np.array([[100, 200, 300, 0, 65535, 400],
                    [120, 220, 320, 20, 65535, 0],
                    [140, 240, 340, 40, 0, 65535],
                    [160, 260, 360, 60, 80, 65535]], dtype=np.uint16)
    with h5py.File(path, "w") as f:
        f.attrs["Conventions"] = "ODIM_H5/V2_2"
        f.create_group("what").attrs.update({"source": "WMO:10950,NOD:demem",
                                             "date": "20261231", "time": "135520"})
        f.create_group("where").attrs.update({"lat": 48.042145, "lon": 10.219222,
                                              "height": 724.4})
        g = f.create_group("dataset1")
        g.create_group("what").attrs.update({
            "startdate": "20261231", "starttime": "135851",
            "enddate": "20261231", "endtime": "135908", "product": "SCAN"})
        g.create_group("where").attrs.update({
            "nrays": 4, "nbins": 6, "a1gate": 0, "elangle": 5.5,
            "rstart": 0.0, "rscale": 250.0})
        g.create_group("how").attrs.update({
            "startazA": [0.0, 90.0, 180.0, 270.0],
            "stopazA": [90.0, 180.0, 270.0, 360.0],
            "NI": 31.94, "wavelength": 5.323313450014728, "highprf": 1200.0})
        d = g.create_group("data1")
        d.create_group("what").attrs.update({
            "quantity": quantity, "gain": 0.5, "offset": -128.0,
            "nodata": 65535.0, "undetect": 0.0})
        d.create_dataset("data", data=raw)


def test_read_vradh_file_decodes_nan_nyquist_and_center_azimuth(tmp_path):
    p = tmp_path / "vradh.h5"
    _write_vradh(p)
    v = doppler.read_vradh_file(str(p))
    assert v["site"] == "mem" and v["node"] == "demem"
    assert v["quantity"] == "VRADH"
    assert v["nyquist"] == pytest.approx(31.94)
    assert v["nyquist_source"] == "dataset1/how/NI"
    assert v["elangle_deg"] == pytest.approx(5.5)
    assert v["valid_time"] == "2026-12-31T13:58:51Z"
    assert v["az_deg"][0] == pytest.approx(45.0)
    assert v["az_deg"][1] == pytest.approx(135.0)
    assert v["rstart_m"] == 0.0 and v["rscale_m"] == 250.0
    assert math.isnan(v["vrad"][0, 3]) and math.isnan(v["vrad"][0, 4])
    assert v["vrad"][0, 0] == pytest.approx(-78.0)
    assert v["vrad"][0, 1] == pytest.approx(-28.0)
    assert v["vrad"][0, 2] == pytest.approx(22.0)
    # DBZH file is rejected by the VRADH reader
    p2 = tmp_path / "dbzh.h5"
    _write_vradh(p2, quantity="DBZH")
    with pytest.raises(ValueError):
        doppler.read_vradh_file(str(p2))
    # odim.load_scan -> read_vradh_scan gives the same field
    sc = odim.load_scan(str(p))
    v2 = doppler.read_vradh_scan(sc)
    assert v2["nyquist"] == pytest.approx(31.94)
    assert np.allclose(v2["vrad"], v["vrad"], equal_nan=True)
    assert v2["az_deg"][0] == pytest.approx(45.0)
    sc_dbzh = odim.load_scan(str(p2))
    with pytest.raises(ValueError):
        doppler.read_vradh_scan(sc_dbzh)
