# -*- coding: utf-8 -*-
"""B2A tests: ontology/9 classes, reliability levels L0-L3, archive manifest."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from engines.structure_ml import archive, labels, odim

ROOT = Path(__file__).resolve().parents[1]


def test_ontology_has_nine_classes_and_abstention_states():
    ont = labels.load_ontology()
    assert ont["multilabel"] is True
    assert ont["classes_may_overlap"] is True
    assert ont["one_hot_forbidden"] is True
    assert set(ont["state_values"]) == {"NOT_PRESENT", "UNCERTAIN", "UNKNOWN", "PRESENT"}
    assert labels.class_ids() == list(labels.EXPECTED_CLASS_IDS)
    assert len(ont["classes"]) == 9
    for c in ont["classes"]:
        assert c["id"] and c["name_it"] and c["name_en"] and c["definition"]
        req = c["present_requires_automatic"]
        assert req["min_distinct_evidence_kinds"] >= 2
        assert req["must_include_any_of"]
    # rotation/supercell require doppler; squall line/bow echo require morphology/temporal
    cm = labels.class_map()
    assert "doppler" in cm["supercell"]["present_requires_automatic"]["must_include_any_of"]
    assert "doppler" in cm["rotation_signature"]["present_requires_automatic"]["must_include_any_of"]
    assert "temporal" in cm["squall_line"]["present_requires_automatic"]["must_include_any_of"]
    assert cm["bow_echo"]["present_requires_automatic"]["min_distinct_evidence_kinds"] >= 2


def _rec(**over):
    base = labels.make_label_record(
        label_id="lbl-1", event_id="indep-test", timestamp_utc="2026-12-31T12:00:00Z",
        source="dwd_mesocyclone_xml", level="L0", method="xml_parser",
        labels=labels.empty_labels("UNKNOWN"),
        evidence=[{"kind": "reflectivity", "detail": "cell echo"}],
    )
    base.update(over)
    return base


def test_label_record_valid_l0_unknown_default_and_required_fields():
    rec = _rec()
    assert labels.validate_label_record(rec) == []
    # missing class key is rejected
    bad = _rec(labels=dict(labels.empty_labels("UNKNOWN"), extra_error="PRESENT"))
    assert any("unknown classes" in e for e in labels.validate_label_record(bad))
    bad2 = _rec(labels={k: v for k, v in labels.empty_labels().items()
                        if k != "supercell"})
    assert any("missing classes" in e for e in labels.validate_label_record(bad2))
    # invalid state rejected
    bad3 = _rec(labels=dict(labels.empty_labels(), supercell="MAYBE"))
    assert any("invalid state" in e for e in labels.validate_label_record(bad3))


def test_l0_single_feature_cannot_assign_present():
    l0 = _rec()
    l0["labels"]["convective_cell"] = "PRESENT"
    l0["class_evidence"] = {"convective_cell": [
        {"kind": "reflectivity", "detail": "one scalar max_dbz"}]}
    errs = labels.validate_label_record(l0)
    assert any("distinct evidence kinds" in e for e in errs)
    # two distinct kinds, includes reflectivity -> valid
    l0b = _rec()
    l0b["labels"]["convective_cell"] = "PRESENT"
    l0b["class_evidence"] = {"convective_cell": [
        {"kind": "reflectivity", "detail": "core"},
        {"kind": "temporal", "detail": "persists 2 frames"}]}
    assert labels.validate_label_record(l0b) == []
    # two kinds but missing the mandatory kind for supercell (no doppler)
    sc = _rec()
    sc["labels"]["supercell"] = "PRESENT"
    sc["class_evidence"] = {"supercell": [
        {"kind": "reflectivity", "detail": "hook-like echo"},
        {"kind": "morphology", "detail": "hook"}]}
    assert any("needs at least one of" in e for e in labels.validate_label_record(sc))


def test_classes_can_overlap_multilabel():
    rec = _rec()
    rec["labels"]["convective_cell"] = "PRESENT"
    rec["labels"]["rotation_signature"] = "PRESENT"
    rec["labels"]["supercell"] = "UNCERTAIN"
    rec["class_evidence"] = {
        "convective_cell": [{"kind": "reflectivity", "detail": "core"},
                            {"kind": "radar_geometry", "detail": "beam height"}],
        "rotation_signature": [{"kind": "doppler", "detail": "shear couplet"},
                               {"kind": "temporal", "detail": "2 scans"},
                               {"kind": "radar_geometry", "detail": "below 3 km"}],
        "supercell": [{"kind": "doppler", "detail": "couplet only at one elevation"}],
    }
    assert labels.validate_label_record(rec) == []


def test_l1_requires_radar_evidence():
    rec = _rec(reliability_level="L1")
    rec["labels"]["hail_potential"] = "PRESENT"
    rec["class_evidence"] = {"hail_potential": [
        {"kind": "reflectivity", "detail": "core"},
        {"kind": "temporal", "detail": "persistent"}]}
    assert labels.validate_label_record(rec) == []
    rec2 = _rec(reliability_level="L1")
    rec2["evidence"] = [{"kind": "model", "detail": "classifier score only"}]
    rec2["labels"]["hail_potential"] = "PRESENT"
    rec2["class_evidence"] = {"hail_potential": [
        {"kind": "environment", "detail": "cape"},
        {"kind": "model", "detail": "score"}]}
    errs = labels.validate_label_record(rec2)
    assert any("L1 requires at least one radar evidence" in e for e in errs)


def test_l2_expert_review_and_l3_independent_confirmation():
    l2 = _rec(reliability_level="L2")
    assert any("L2 requires review" in e for e in labels.validate_label_record(l2))
    l2["review"] = {"reviewer": "expert-A", "reviewed_at": "2026-12-31T13:00:00Z",
                    "decision": "confirmed"}
    assert labels.validate_label_record(l2) == []
    l2bad = dict(l2, review={"reviewer": "", "reviewed_at": "bad", "decision": "x"})
    errs = labels.validate_label_record(l2bad)
    assert any("reviewer" in e for e in errs) and any("reviewed_at" in e for e in errs)

    l3 = _rec(reliability_level="L3", source="dwd_mesocyclone_xml")
    assert any("L3 requires confirmation" in e for e in labels.validate_label_record(l3))
    l3["confirmation"] = {"independent_source": "civil_protection_report",
                          "reference": "report-2026-12-31", "confirmed_at": "2026-12-31T14:00:00Z",
                          "is_independent": True}
    assert labels.validate_label_record(l3) == []
    same = dict(l3, confirmation={"independent_source": "dwd_mesocyclone_xml",
                                  "reference": "x", "confirmed_at": "2026-12-31T14:00:00Z",
                                  "is_independent": True})
    assert any("must differ" in e for e in labels.validate_label_record(same))
    not_ind = dict(l3, confirmation={"independent_source": "other",
                                     "reference": "x", "confirmed_at": "2026-12-31T14:00:00Z",
                                     "is_independent": False})
    assert any("is_independent" in e for e in labels.validate_label_record(not_ind))


def test_label_schema_defines_l0_not_truth():
    ls = labels.load_label_schema()
    assert ls["reliability_levels"]["L0"]["is_confirmed_meteorological_truth"] is False
    assert set(ls["reliability_levels"].keys()) == {"L0", "L1", "L2", "L3"}
    assert "L0" in ls["reliability_levels"]["L0"]["definition"] or \
        "NON e' verita'" in ls["reliability_levels"]["L0"]["definition"]
    assert labels.load_doppler_params_example()["status"].startswith("UNCALIBRATED")


def _write_odim(path, quantity="DBZH", el=5.5, nrays=4, nbins=6,
                gain=0.5, offset=0.0, nodata=65535.0, undetect=0.0, ni=31.94):
    raw = np.array([
        [10, 20, 30, 65535, 0, 40],
        [12, 22, 32, 42, 65535, 0],
        [14, 24, 34, 44, 54, 64],
        [16, 26, 0, 36, 46, 65535],
    ], dtype=np.uint16)
    assert raw.shape == (nrays, nbins)
    with h5py.File(path, "w") as f:
        f.attrs["Conventions"] = "ODIM_H5/V2_2"
        f.create_group("what").attrs.update({
            "source": "WMO:10950,NOD:demem", "date": "20261231", "time": "135520",
            "object": "SCAN", "version": "H5rad 2.2"})
        f.create_group("where").attrs.update({"lat": 48.042145, "lon": 10.219222,
                                              "height": 724.4})
        g = f.create_group("dataset1")
        g.create_group("what").attrs.update({
            "startdate": "20261231", "starttime": "135851",
            "enddate": "20261231", "endtime": "135908", "product": "SCAN"})
        g.create_group("where").attrs.update({
            "nrays": nrays, "nbins": nbins, "a1gate": 0, "elangle": el,
            "rstart": 0.0, "rscale": 250.0})
        g.create_group("how").attrs.update({
            "startazA": [0.5, 90.5, 180.5, 270.5], "stopazA": [89.5, 179.5, 269.5, 359.5],
            "NI": ni, "wavelength": 5.323313450014728, "highprf": 1200.0,
            "lowprf": 800.0, "scan_index": 1, "task": "SCAN 1 of 10"})
        d = g.create_group("data1")
        d.create_group("what").attrs.update({
            "quantity": quantity, "gain": gain, "offset": offset,
            "nodata": nodata, "undetect": undetect})
        d.create_dataset("data", data=raw)


def test_odim_load_scan_extended_metadata(tmp_path):
    p = tmp_path / "synthetic_dbzh.h5"
    _write_odim(p)
    sc = odim.load_scan(str(p))
    assert sc["q"] == "DBZH"
    assert sc["site"] == "mem" and sc["node"] == "demem" and sc["wmo"] == "10950"
    assert sc["ni"] == pytest.approx(31.94)
    assert sc["ni_source"] == "dataset1/how/NI"
    assert sc["wavelength_cm"] == pytest.approx(5.323313450014728)
    assert sc["highprf"] == pytest.approx(1200.0)
    assert sc["t_start_utc"] == "2026-12-31T13:58:51Z"
    assert sc["t_end_utc"] == "2026-12-31T13:59:08Z"
    assert sc["t_volume_utc"] == "2026-12-31T13:55:20Z"
    assert sc["el"] == pytest.approx(5.5)
    assert sc["a1gate"] == 0
    assert sc["az_center"][0] == pytest.approx(45.0)
    assert sc["az"][0] == pytest.approx(0.5)
    meta = odim.scan_metadata(sc)
    assert meta["n_valid"] == int(sc["valid"].sum())
    assert meta["valid_fraction"] == round(float(sc["valid"].mean()), 6)
    assert meta["quantity"] == "DBZH" and meta["nyquist"] == pytest.approx(31.94)
    assert meta["radar_site"] == "mem"
    assert "data" not in meta


def test_archive_manifest_from_real_odim_structure(tmp_path):
    p = tmp_path / "ras07_dbzh.h5"
    _write_odim(p)
    entry = archive.observation_manifest_from_file(str(p), source="dwd")
    assert entry["schema_version"] == archive.ARCHIVE_SCHEMA_VERSION
    assert entry["observation_id"] == "dwd:mem:20261231T135851Z:DBZH:el5.50"
    assert entry["timestamp_utc"] == "2026-12-31T13:58:51Z"
    assert entry["source"] == "dwd" and entry["quantity"] == "DBZH"
    assert entry["radar"]["radar_id"] == "mem"
    assert entry["radar"]["wmo"] == "10950" and entry["radar"]["node"] == "demem"
    assert entry["radar"]["lat"] == pytest.approx(48.042145)
    assert entry["radar"]["lon"] == pytest.approx(10.219222)
    assert entry["radar"]["height_m"] == pytest.approx(724.4)
    raw = p.read_bytes()
    q = entry["quality"]
    assert q["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    assert q["raw_bytes"] == len(raw)
    assert q["gain"] == pytest.approx(0.5) and q["offset"] == pytest.approx(0.0)
    assert q["nodata"] == 65535.0 and q["undetect"] == 0.0
    assert q["nyquist"] == pytest.approx(31.94)
    assert q["nyquist_source"] == "dataset1/how/NI"
    valid = np.array([[10, 20, 30, 65535, 0, 40], [12, 22, 32, 42, 65535, 0],
                      [14, 24, 34, 44, 54, 64], [16, 26, 0, 36, 46, 65535]])
    exp_valid = (valid != 65535) & (valid != 0)
    assert q["n_valid"] == int(exp_valid.sum())
    assert q["n_total"] == 24
    assert q["valid_fraction"] == round(float(exp_valid.mean()), 6)
    assert q["value_min"] == pytest.approx(5.0)
    assert q["value_max"] == pytest.approx(32.0)
    g = entry["geometry"]
    assert g["product"] == "SCAN" and g["elevation_deg"] == pytest.approx(5.5)
    assert g["nrays"] == 4 and g["nbins"] == 6
    assert g["rstart_m"] == 0.0 and g["rscale_m"] == 250.0
    assert g["max_range_km"] == pytest.approx(1.5)
    vm = entry["validity_mask"]
    packed = np.packbits(exp_valid.reshape(-1).astype(np.uint8))
    assert vm["packbits_sha256"] == hashlib.sha256(packed.tobytes()).hexdigest()
    assert vm["n_valid"] == int(exp_valid.sum())
    assert vm["valid_fraction"] == round(float(exp_valid.mean()), 6)
    assert vm["storage_ref"].startswith("radar_archive/processed/dwd/mem/2026/12/31/")
    files = entry["files"]
    assert files["raw_ref"].startswith("radar_archive/raw/dwd/mem/2026/12/31/")
    assert files["raw_ref"].endswith(p.name)
    assert files["processed_ref"].endswith(".npz")
    assert files["raw_sha256"] == q["raw_sha256"]
    lic = entry["license"]
    assert "CC BY 4.0" in lic["name"] and "DWD" in lic["attribution"]
    assert lic["source_url"].startswith("https://opendata.dwd.de/")
    assert archive.validate_observation_manifest(entry) == []


def test_archive_manifest_validation_and_layout(tmp_path):
    p = tmp_path / "x.h5"
    _write_odim(p)
    entry = archive.observation_manifest_from_file(str(p))
    bad = dict(entry)
    bad.pop("quality")
    assert any("quality" in e for e in archive.validate_observation_manifest(bad))
    bad2 = json.loads(json.dumps(entry))
    bad2["validity_mask"]["valid_fraction"] = 0.999
    assert any("inconsistent" in e for e in archive.validate_observation_manifest(bad2))
    doc = archive.archive_layout_doc()
    assert doc["stored_parts"] == ["original_data", "processed_data", "features",
                                   "labels", "manifest"]
    assert doc["git_ignore"] == "data/structure_ml/radar_archive/"
    with pytest.raises(ValueError):
        archive.archive_relpath("unknown", source="dwd")
    # .gitignore excludes the archive root (no large radar volumes in Git)
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/structure_ml/radar_archive/" in gi
    # separate mask storage is a small npz with the same boolean mask
    mask_path = tmp_path / "mask.npz"
    archive.save_validity_mask(mask_path, np.array([[True, False], [False, True]]))
    loaded = np.load(mask_path)["valid"]
    assert loaded.tolist() == [[True, False], [False, True]]
