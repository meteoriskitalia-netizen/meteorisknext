# -*- coding: utf-8 -*-
"""B2A tests: DWD mesocyclones XML parser and recorder error handling (P1)."""
import json
from pathlib import Path

import pytest

from engines.structure_ml import recorder

FIX = Path(__file__).resolve().parent / "fixtures" / "structure_b2a"


def _event_xml(eid="5", time="2026-12-31T12:00:00", lat="48.1", lon="11.2",
               sites=(("mem", "1.5,2.5"),), extra="", omit=()):
    parts = []
    if "time" not in omit:
        parts.append("<time time-coordinate=\"UTC\">%s</time>" % time)
    loc = ""
    if "lat" not in omit:
        loc += "<latitude>%s</latitude>" % lat
    if "lon" not in omit:
        loc += "<longitude>%s</longitude>" % lon
    parts.append("<location><area><ellipse><moving-point>%s"
                 "<polar_motion><speed units=\"km/h\">0.0</speed></polar_motion>"
                 "</moving-point></ellipse></area></location>" % loc)
    params = ["<mesocyclone_shear_mean units=\"m/s/km\">4.2</mesocyclone_shear_mean>",
              "<mesocyclone_shear_max units=\"m/s/km\">6.1</mesocyclone_shear_max>",
              "<max_dbz units=\"DBZ\">48.5</max_dbz>",
              "<meso_intensity>2</meso_intensity>"]
    if "elevations" not in omit:
        els = "".join("<elevation site=\"%s\" units=\"&#176;\">%s</elevation>" % (s, e)
                      for s, e in sites)
        params.append("<elevations>%s</elevations>" % els)
    parts.append("<nowcast-parameters>%s%s</nowcast-parameters>" % ("".join(params), extra))
    return "<event ID=\"%s\">%s</event>" % (eid, "".join(parts))


def _xml(*events, xmlns=None, prefix=None):
    body = "".join(events)
    if prefix:
        # simple prefixed variant: wrap the plain markup by replacing tags
        import re
        body = re.sub(r"<(/?)([a-zA-Z_][\w-]*)",
                      lambda m: "<%s%s:%s" % (m.group(1), prefix, m.group(2)), body)
        body = re.sub(r"([a-zA-Z_][\w-]*)=\"",
                      lambda m: "%s:%s=\"" % (prefix, m.group(1)), body)
        return ('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<%s:nowcast-data xmlns:%s="urn:dwd:meso:v1">%s</%s:nowcast-data>'
                % (prefix, prefix, body, prefix))
    ns = (' xmlns="%s"' % xmlns) if xmlns else ""
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<nowcast-data%s><radar-stations>ASB,BOO,ROS,MEM</radar-stations>%s'
            '</nowcast-data>' % (ns, body))


# ---------------------------------------------------------------------------
# Real DWD XML fixtures
# ---------------------------------------------------------------------------
def test_real_dwd_xml_multisite_elevations():
    p = FIX / "meso_20261231_1005_real.xml"
    doc = recorder.parse_meso_document(p.read_bytes(), p.name)
    assert doc["errors"] == []
    assert doc["n_events"] == 1 and doc["has_events"] and not doc["empty"]
    ev = doc["events"][0]
    assert ev["id"] == "7"
    assert ev["time"] == "2026-12-31T10:05:00"
    assert ev["lat"] == pytest.approx(47.678168)
    assert ev["lon"] == pytest.approx(8.509090)
    # the bug P1: site must come from the <elevation site="..."> attribute
    assert ev["site"] == "tur"
    assert ev["sites"] == ["tur", "mem"]
    assert ev["elevations"] == {"tur": [1.5], "mem": [1.5]}
    assert ev["elev"] == "1.5"
    assert ev["intensity"] == 2.0
    assert ev["max_dbz"] == pytest.approx(49.43)
    assert ev["shear_mean"] == pytest.approx(5.357113)
    assert ev["rotmax"] == pytest.approx(13.424870)
    assert ev["missing_optional_fields"] == []
    # legacy API returns the same event list
    evs = recorder.parse_meso_xml(p.read_bytes(), p.name)
    assert len(evs) == 1 and evs[0]["site"] == "tur"


def test_real_dwd_xml_comma_elevations_and_second_site():
    p = FIX / "meso_20261231_1245_real.xml"
    doc = recorder.parse_meso_document(p.read_bytes(), p.name)
    assert doc["errors"] == []
    assert doc["n_events"] == 1
    ev = doc["events"][0]
    assert ev["id"] == "6" and ev["site"] == "isn"
    assert ev["sites"] == ["isn"]
    assert ev["elevations"] == {"isn": [1.5, 4.5]}
    assert ev["intensity"] == 2.0
    assert ev["rotmax"] == pytest.approx(14.076601)

    p2 = FIX / "meso_20261230_0900_real.xml"
    ev2 = recorder.parse_meso_document(p2.read_bytes(), p2.name)["events"][0]
    assert ev2["sites"] == ["asb", "boo"]
    assert ev2["elevations"] == {"asb": [0.5], "boo": [1.5]}
    assert ev2["site"] == "asb"


def test_real_dwd_empty_xml_is_valid_empty_not_error():
    p = FIX / "meso_empty_real.xml"
    doc = recorder.parse_meso_document(p.read_bytes(), p.name)
    assert doc["errors"] == []
    assert doc["events"] == [] and doc["empty"] and not doc["has_events"]
    assert doc["root"] == "nowcast-data"


def test_real_fixtures_event_count():
    xmls = sorted(FIX.glob("*_real.xml"))
    docs = [recorder.parse_meso_document(p.read_bytes(), p.name) for p in xmls]
    non_empty = [d for d in docs if d["has_events"]]
    empty = [d for d in docs if not d["has_events"]]
    assert len(xmls) == 5
    assert len(non_empty) == 4 and len(empty) == 1
    assert sum(d["n_events"] for d in docs) == 5
    assert sum(len(d["errors"]) for d in docs) == 0


def test_real_multi_event_xml_same_time_site_two_events_distinct_keys():
    p = FIX / "meso_20261231_1400_multi_real.xml"
    doc = recorder.parse_meso_document(p.read_bytes(), p.name)
    assert doc["errors"] == []
    assert doc["n_events"] == 2
    evs = doc["events"]
    assert [e["id"] for e in evs] == ["2", "4"]
    assert all(e["time"] == "2026-12-31T14:00:00" for e in evs)
    assert all(e["site"] == "eis" for e in evs)
    assert evs[0]["lat"] != evs[1]["lat"] and evs[0]["lon"] != evs[1]["lon"]
    assert evs[0]["elevations"] == {"eis": [0.5, 1.5, 2.5, 4.5, 12.0, 17.0]}
    assert evs[1]["elevations"] == {"eis": [2.5, 3.5, 12.0]}
    assert evs[0]["intensity"] == 3.0 and evs[1]["intensity"] == 2.0
    # same time+site but different location -> distinct observation keys
    k0 = recorder.event_key_for(evs[0])
    k1 = recorder.event_key_for(evs[1])
    assert k0 != k1
    # and independent-event resolver keeps them apart (about 28 km > 20 km gate)
    from engines.structure_ml import events
    rep = events.resolve_independent_events(
        events.observations_from_xml_dir(str(FIX)), link_km=20.0, link_min=30.0)
    assert rep["n_observations"] == 5
    assert rep["n_independent_events"] == 5


# ---------------------------------------------------------------------------
# Namespace, multiple events, empty, malformed, missing fields
# ---------------------------------------------------------------------------
def test_xml_with_default_namespace():
    body = _xml(_event_xml(eid="11", sites=(("mem", "0.5,2.5"),)),
                xmlns="urn:dwd:nowcast:meso")
    doc = recorder.parse_meso_document(body, "ns_default.xml")
    assert doc["errors"] == []
    assert doc["n_events"] == 1
    ev = doc["events"][0]
    assert ev["id"] == "11" and ev["site"] == "mem"
    assert ev["elevations"] == {"mem": [0.5, 2.5]}


def test_xml_with_prefixed_namespace():
    body = _xml(_event_xml(eid="12", sites=(("eis", "1.5"),), lat="48.5", lon="11.9"),
                prefix="d")
    doc = recorder.parse_meso_document(body, "ns_prefix.xml")
    assert doc["errors"] == []
    assert doc["n_events"] == 1
    ev = doc["events"][0]
    assert ev["id"] == "12" and ev["site"] == "eis"
    assert ev["lat"] == pytest.approx(48.5) and ev["lon"] == pytest.approx(11.9)
    assert ev["elevations"] == {"eis": [1.5]}


def test_xml_with_multiple_events():
    body = _xml(
        _event_xml(eid="1", time="2026-12-31T12:00:00", lat="48.0", lon="11.0",
                   sites=(("mem", "0.5"),)),
        _event_xml(eid="2", time="2026-12-31T12:05:00", lat="49.0", lon="12.0",
                   sites=(("eis", "1.5"),)),
    )
    doc = recorder.parse_meso_document(body, "two.xml")
    assert doc["errors"] == []
    assert doc["n_events"] == 2
    assert [e["id"] for e in doc["events"]] == ["1", "2"]
    assert [e["site"] for e in doc["events"]] == ["mem", "eis"]
    assert recorder.parse_meso_xml(body, "two.xml", errors=[]) and \
        len(recorder.parse_meso_xml(body, "two.xml")) == 2


def test_xml_empty_document_and_empty_bytes():
    body = _xml()
    doc = recorder.parse_meso_document(body, "empty.xml")
    assert doc["errors"] == [] and doc["empty"] and doc["n_events"] == 0
    for raw in (b"", b"   \n\t "):
        d2 = recorder.parse_meso_document(raw, "blank.xml")
        assert d2["n_events"] == 0
        assert [e["code"] for e in d2["errors"]] == ["empty_file"]
        errs = []
        assert recorder.parse_meso_xml(raw, "blank.xml", errors=errs) == []
        assert errs and errs[0]["code"] == "empty_file"


def test_xml_malformed_is_reported_not_raised():
    raw = b'<nowcast-data><event ID="1"><time>2026-12-31T12:00:00</time><loc'
    doc = recorder.parse_meso_document(raw, "broken.xml")
    assert doc["n_events"] == 0 and doc["events"] == []
    assert any(e["code"] == "malformed_xml" for e in doc["errors"])
    errs = []
    assert recorder.parse_meso_xml(raw, "broken.xml", errors=errs) == []
    assert any(e["code"] == "malformed_xml" for e in errs)
    with pytest.raises(recorder.MesoXMLError):
        recorder.parse_meso_xml(raw, "broken.xml", raise_on_error=True)


def test_xml_missing_mandatory_fields_skips_event_with_error():
    body = _xml(_event_xml(eid="1", omit=("lat",)),
                _event_xml(eid="2", omit=("lon",)),
                _event_xml(eid="3", time="not-a-date"),
                _event_xml(eid="4", lat="999.0"),
                _event_xml(eid="5", lat="48.0", lon="11.0", sites=(("mem", "1.5"),)))
    doc = recorder.parse_meso_document(body, "missing.xml")
    assert doc["n_events"] == 1 and doc["events"][0]["id"] == "5"
    codes = [e["code"] for e in doc["errors"]]
    assert codes.count("event_skipped_missing_fields") == 4
    assert "bad_time" in codes and "out_of_range" in codes


def test_xml_missing_optional_fields_kept_and_flagged():
    body = _xml(_event_xml(eid="8", omit=("elevations",), extra="",
                           sites=()))
    doc = recorder.parse_meso_document(body, "noelev.xml")
    assert doc["n_events"] == 1
    ev = doc["events"][0]
    assert ev["site"] is None and ev["sites"] == [] and ev["elevations"] == {}
    assert any(e["code"] == "missing_elevations" for e in doc["errors"])
    assert "momentum_mean" in ev["missing_optional_fields"]
    assert "speed" not in ev["missing_optional_fields"]
    # bad number: event kept, field None, error recorded (duplicate max_dbz tags
    # in the synthetic XML: first non-empty text wins; make a clean single one)
    bad = _xml(_event_xml(eid="9", omit=("elevations",),
                          sites=()).replace("<max_dbz units=\"DBZ\">48.5</max_dbz>",
                                            "<max_dbz units=\"DBZ\">oops</max_dbz>"))
    docb = recorder.parse_meso_document(bad, "badnum.xml")
    assert docb["n_events"] == 1
    assert docb["events"][0]["max_dbz"] is None
    assert any(e["code"] == "bad_number" and e["field"] == "max_dbz"
               for e in docb["errors"])
    # a bad optional elevation value is reported but numeric ones survive
    bad_el = _xml(_event_xml(eid="10", sites=(("mem", "1.5,abc,2.5"),)))
    docel = recorder.parse_meso_document(bad_el, "badel.xml")
    assert docel["events"][0]["elevations"] == {"mem": [1.5, 2.5]}
    assert any(e["code"] == "bad_elevation_value" for e in docel["errors"])


# ---------------------------------------------------------------------------
# Recorder state / retry / raw XML conservation (no network)
# ---------------------------------------------------------------------------
def _write_state(root, last):
    p = root / "data" / "structure_ml" / "recorder_state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"last_meso_file": last, "processed_events": [],
                             "updated_at": "2026-12-31T00:00:00Z"}), encoding="utf-8")


def _read_state(root):
    return json.loads((root / "data" / "structure_ml" / "recorder_state.json")
                      .read_text(encoding="utf-8"))


def _fake_net(monkeypatch, listing, bodies, fail_fetch=()):
    def fake_list_links(url, pattern):
        return list(listing)

    def fake_http_get(url, timeout=30, retries=2):
        fname = url.rsplit("/", 1)[-1]
        if fname in fail_fetch:
            raise RuntimeError("simulated fetch failure for %s" % fname)
        if fname not in bodies:
            raise RuntimeError("no body for %s" % fname)
        return bodies[fname]
    monkeypatch.setattr(recorder, "list_links", fake_list_links)
    monkeypatch.setattr(recorder, "http_get", fake_http_get)


def test_recorder_preserves_xml_records_errors_and_blocks_state(tmp_path, monkeypatch):
    root = tmp_path
    ev_a = _xml(_event_xml(eid="1", time="2026-12-31T12:10:00", lat="48.1",
                           lon="11.1", sites=(("mem", "1.5"),)))
    ev_b = _xml(_event_xml(eid="2", time="2026-12-31T12:20:00", lat="48.2",
                           lon="11.2", sites=(("mem", "1.5"),)))
    empty = _xml()
    broken = b"<nowcast-data><event ID='3'><time>2026-12-31T12:15:00"
    listing = ["meso_20261231_1200.xml", "meso_20261231_1205.xml",
               "meso_20261231_1210.xml", "meso_20261231_1215.xml",
               "meso_20261231_1220.xml"]
    bodies = {"meso_20261231_1205.xml": empty,
              "meso_20261231_1210.xml": ev_a,
              "meso_20261231_1215.xml": broken,
              "meso_20261231_1220.xml": ev_b}
    _write_state(root, "meso_20261231_1200.xml")
    _fake_net(monkeypatch, listing, bodies)
    calls = []
    key_a = recorder.event_key_for({"time": "2026-12-31T12:10:00", "site": "mem",
                                    "lat": 48.1, "lon": 11.1})
    key_b = recorder.event_key_for({"time": "2026-12-31T12:20:00", "site": "mem",
                                    "lat": 48.2, "lon": 11.2})

    def fake_process(root_, ev, max_files_per_prod=12, timeout=30):
        calls.append(recorder.event_key_for(ev))
        return 2, "ok:2_cells"
    monkeypatch.setattr(recorder, "process_event", fake_process)

    rc = recorder.run_recorder(root, max_events=1, max_attempts=2)
    assert rc == 0
    # only the first event processed (max_events=1)
    assert calls == [key_a]
    st = _read_state(root)
    # malformed file 1215 blocks state advance at 1210
    assert st["last_meso_file"] == "meso_20261231_1210.xml"
    assert key_a in st["processed_events"]
    assert st["last_run"]["events_found"] == 2
    assert st["last_run"]["events_new"] == 2
    assert st["last_run"]["events_processed"] == 1
    assert st["last_run"]["xml_empty"] == 1
    assert st["last_run"]["xml_with_events"] == 2
    assert st["last_run"]["errors"] >= 1
    # raw XML preserved for the event file and for the malformed payload
    raw_a = root / "data" / "structure_ml" / "meso_xml" / "2026" / "12" / "meso_20261231_1210.xml"
    raw_bad = root / "data" / "structure_ml" / "meso_xml" / "2026" / "12" / "meso_20261231_1215.xml"
    assert raw_a.read_bytes() == ev_a.encode("utf-8")
    assert raw_bad.read_bytes() == broken
    # empty XML is not stored
    assert not (root / "data" / "structure_ml" / "meso_xml" / "2026" / "12"
                / "meso_20261231_1205.xml").exists()
    # error log has the malformed_xml entry
    log = [json.loads(l) for l in (root / "data" / "structure_ml" / "recorder_errors.jsonl")
           .read_text(encoding="utf-8").splitlines() if l.strip()]
    assert any(e.get("code") == "malformed_xml" for e in log)

    # second run: 1215 is retried (attempt 2 -> given up), 1220 event B processed
    def fake_process2(root_, ev, max_files_per_prod=12, timeout=30):
        calls.append(recorder.event_key_for(ev))
        return 1, "ok:1_cells"
    monkeypatch.setattr(recorder, "process_event", fake_process2)
    rc2 = recorder.run_recorder(root, max_events=5, max_attempts=2)
    assert rc2 == 0
    assert calls == [key_a, key_b]
    st2 = _read_state(root)
    assert st2["last_meso_file"] == "meso_20261231_1220.xml"
    assert "meso_20261231_1215.xml" in st2["failed_files"]
    assert key_b in st2["processed_events"]


def test_recorder_fetch_failure_does_not_advance_or_mark(tmp_path, monkeypatch):
    root = tmp_path
    ev = _xml(_event_xml(eid="1", time="2026-12-31T12:10:00", sites=(("mem", "1.5"),)))
    listing = ["meso_20261231_1200.xml", "meso_20261231_1210.xml"]
    _write_state(root, "meso_20261231_1200.xml")
    _fake_net(monkeypatch, listing, {"meso_20261231_1210.xml": ev},
              fail_fetch=("meso_20261231_1210.xml",))
    called = []
    monkeypatch.setattr(recorder, "process_event",
                        lambda *a, **k: called.append(1) or (1, "ok"))
    assert recorder.run_recorder(root, max_events=2, max_attempts=3) == 0
    assert called == []
    st = _read_state(root)
    assert st["last_meso_file"] == "meso_20261231_1200.xml"
    assert st["processed_events"] == []
    assert st["last_run"]["fetch_failed"] == 1
    log = (root / "data" / "structure_ml" / "recorder_errors.jsonl").read_text(
        encoding="utf-8")
    assert "fetch_failed" in log


def test_recorder_process_exception_is_retried_then_processed(tmp_path, monkeypatch):
    root = tmp_path
    ev = _xml(_event_xml(eid="1", time="2026-12-31T12:10:00", sites=(("mem", "1.5"),)))
    listing = ["meso_20261231_1200.xml", "meso_20261231_1210.xml"]
    _write_state(root, "meso_20261231_1200.xml")
    _fake_net(monkeypatch, listing, {"meso_20261231_1210.xml": ev})
    mode = {"fail": True}

    def fake_process(root_, ev_, max_files_per_prod=12, timeout=30):
        if mode["fail"]:
            raise RuntimeError("boom-transient")
        return 1, "ok:1_cells"
    monkeypatch.setattr(recorder, "process_event", fake_process)
    key_e = recorder.event_key_for({"time": "2026-12-31T12:10:00", "site": "mem",
                                    "lat": 48.1, "lon": 11.2})
    assert recorder.run_recorder(root, max_events=2, max_attempts=3) == 0
    st = _read_state(root)
    assert st["last_meso_file"] == "meso_20261231_1200.xml"  # blocked by failure
    assert st["processed_events"] == []
    assert st["event_attempts"].get(key_e) == 1
    mode["fail"] = False
    assert recorder.run_recorder(root, max_events=2, max_attempts=3) == 0
    st2 = _read_state(root)
    assert st2["last_meso_file"] == "meso_20261231_1210.xml"
    assert key_e in st2["processed_events"]
    assert st2["event_attempts"] == {}


def test_recorder_no_new_files_is_noop(tmp_path, monkeypatch):
    root = tmp_path
    _write_state(root, "meso_20261231_1200.xml")
    _fake_net(monkeypatch, ["meso_20261231_1155.xml", "meso_20261231_1200.xml"], {})
    assert recorder.run_recorder(root, max_events=2) == 0
    st = _read_state(root)
    assert st["last_meso_file"] == "meso_20261231_1200.xml"
    assert st["processed_events"] == []


def test_recorder_baseline_init_when_state_missing(tmp_path, monkeypatch):
    root = tmp_path
    _fake_net(monkeypatch, ["meso_20261231_1200.xml", "meso_20261231_1205.xml"], {})
    assert recorder.run_recorder(root, max_events=2) == 0
    st = _read_state(root)
    assert st["last_meso_file"] == "meso_20261231_1205.xml"
    assert st["last_run"]["mode"] == "baseline_init"
