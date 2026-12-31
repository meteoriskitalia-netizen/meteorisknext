# -*- coding: utf-8 -*-
"""Fase 2A/2B — test unita' radar_archive: timestamp, QC, maschera, dedup, gap, freschezza."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import radar_archive as RA


def make_tiff(mmh):
    im = Image.fromarray(np.asarray(mmh, dtype=np.float32), mode="F")
    buf = io.BytesIO()
    im.save(buf, format="TIFF")
    return buf.getvalue()


def test_slot_ids_and_key_parsing():
    slot = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    assert slot % RA.SLOT_MS == 0
    assert RA.floor_slot_ms(slot + 123456) == slot
    assert RA.iso_ms(slot) == "2026-12-31T13:45:00Z"
    assert RA.frame_id(slot) == "sri_20261231T134500Z"
    assert RA.frame_relpath(slot) == "frames/2026-12-31/sri_20261231T134500Z.npz"
    assert RA.parse_key_slot_ms("SRI/31-12-2026-13-45.tif") == slot
    assert RA.parse_key_slot_ms("SRI/01-01-2026-00-00.tif") == RA.parse_iso_ms("2026-01-01T00:00:00Z")
    assert RA.parse_key_slot_ms("SRI/bad.tif") is None
    assert RA.parse_key_slot_ms(None) is None


def test_decode_tiff_valid_mask_and_qc():
    a = np.full((RA.ROWS, RA.COLS), -9999.0, np.float32)
    a[:700, :] = 2.0          # ~50% copertura valida con pioggia
    a[0:10, 0:10] = 0.0       # pixel validi asciutti
    q, valid = RA.decode_tiff(make_tiff(a))
    assert q.shape == (RA.ROWS, RA.COLS) and q.dtype == np.uint8
    assert valid.dtype == bool
    assert 0.49 < valid.mean() < 0.51
    assert int(q[~valid].max(initial=0)) == 0
    assert int(q[valid][:20 * RA.COLS].max()) > 0
    slot = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    qc = RA.qc_frame(q, valid, slot, key_slot_ms=slot)
    assert qc["ok"] is True and qc["errors"] == []
    assert qc["metrics"]["valid_fraction"] > 0.49
    assert qc["metrics"]["content_sha256"] == RA.content_sha256(q, valid)


def test_qc_rejects_wrong_timestamp_coverage_and_invalid_rain():
    slot = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    a = np.full((RA.ROWS, RA.COLS), -9999.0, np.float32)
    a[:700, :] = 1.0
    q, valid = RA.decode_tiff(make_tiff(a))
    # key con timestamp diverso -> slot mismatch
    qc = RA.qc_frame(q, valid, slot, key_slot_ms=slot + RA.SLOT_MS)
    assert qc["ok"] is False and any(e.startswith("slot_mismatch") for e in qc["errors"])
    # copertura troppo bassa
    low = np.zeros_like(valid)
    low[:100, :100] = True
    qc2 = RA.qc_frame(np.where(low, q, 0), low, slot, key_slot_ms=slot)
    assert qc2["ok"] is False and any(e.startswith("valid_coverage_low") for e in qc2["errors"])
    # tutti invalidi
    none = np.zeros_like(valid)
    qc3 = RA.qc_frame(np.zeros_like(q), none, slot, key_slot_ms=slot)
    assert qc3["ok"] is False and "all_pixels_invalid" in qc3["errors"]
    # pioggia su pixel invalido (non deve mai succedere)
    q_bad = q.copy()
    q_bad[~valid] = 5
    qc4 = RA.qc_frame(q_bad, valid, slot, key_slot_ms=slot)
    assert qc4["ok"] is False and "invalid_pixels_with_rain_value" in qc4["errors"]
    # slot non allineato a 5 min
    qc5 = RA.qc_frame(q, valid, slot + 60000, key_slot_ms=slot + 60000)
    assert any(e.startswith("slot_not_aligned") for e in qc5["errors"])


def test_qc_duplicate_content_warning():
    slot = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    a = np.full((RA.ROWS, RA.COLS), -9999.0, np.float32)
    a[:700, :] = 3.0
    q, valid = RA.decode_tiff(make_tiff(a))
    qc1 = RA.qc_frame(q, valid, slot, key_slot_ms=slot)
    csha = qc1["metrics"]["content_sha256"]
    qc2 = RA.qc_frame(q, valid, slot + RA.SLOT_MS, key_slot_ms=slot + RA.SLOT_MS,
                      prev_content_sha=csha, prev_frame_id="sri_20261231T134500Z")
    assert qc2["ok"] is True
    assert qc2["warnings"] == ["duplicate_content_of:sri_20261231T134500Z"]


def test_frame_encoding_roundtrip_and_immutability(tmp_path):
    slot = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    a = np.full((RA.ROWS, RA.COLS), -9999.0, np.float32)
    a[:800, :] = 4.0
    q, valid = RA.decode_tiff(make_tiff(a))
    p = tmp_path / RA.frame_relpath(slot)
    r1 = RA.save_frame_file(p, q, valid, slot)
    assert r1["written"] is True and p.exists()
    r2 = RA.save_frame_file(p, q, valid, slot)
    assert r2["written"] is False and r2["sha256"] == r1["sha256"]
    fr = RA.load_frame_file(p)
    assert fr["slot_ms"] == slot and fr["source"] == RA.SOURCE
    assert np.array_equal(fr["q"], q) and np.array_equal(fr["valid"], valid)
    # contenuto diverso sullo stesso path: mai sovrascrivere
    q2 = q.copy()
    q2[valid] = np.clip(q2[valid].astype(int) + 1, 0, 255).astype(np.uint8)
    with pytest.raises(RA.ArchiveError):
        RA.save_frame_file(p, q2, valid, slot)
    assert RA.load_frame_file(p)["q"].tobytes() == q.tobytes()


def test_freshness_states():
    now = RA.parse_iso_ms("2026-12-31T14:00:00Z")
    m = 60 * 1000
    assert RA.classify_freshness(now, None) == "MISSING"
    assert RA.classify_freshness(now, None, "error") == "ERROR"
    assert RA.classify_freshness(now, now - 5 * m) == "LIVE"
    assert RA.classify_freshness(now, now - 15 * m) == "LIVE"
    assert RA.classify_freshness(now, now - 16 * m) == "RECENT"
    assert RA.classify_freshness(now, now - 30 * m) == "RECENT"
    assert RA.classify_freshness(now, now - 31 * m) == "DELAYED"
    assert RA.classify_freshness(now, now - 60 * m) == "DELAYED"
    assert RA.classify_freshness(now, now - 61 * m) == "STALE"
    # errore recente ma frame valido fresco -> resta LIVE
    assert RA.classify_freshness(now, now - 5 * m, "error") == "LIVE"
    # errore recente e ultimo valido vecchio (>30 min) -> ERROR
    assert RA.classify_freshness(now, now - 40 * m, "error") == "ERROR"
    assert RA.classify_freshness(now, now - 40 * m, "qc_failed") == "ERROR"
    for st in RA.FRESHNESS_STATES:
        assert st in RA.FRESHNESS_STATES


def test_gaps_between_ok_slots():
    base = RA.parse_iso_ms("2026-12-31T10:00:00Z")
    slots = {}
    for off, st in [(0, "ok"), (5, "ok"), (20, "ok"), (35, "ok")]:
        ms = base + off * 60000
        slots[RA.iso_ms(ms)] = {"slot_ms": ms, "status": st}
    # slot failed fuori dai confini non conta come gap tra ok
    ms_fail = base + 40 * 60000
    slots[RA.iso_ms(ms_fail)] = {"slot_ms": ms_fail, "status": "missing"}
    g = RA.compute_gaps(slots)
    assert g["n_ok"] == 4 and g["n_expected_slots_between"] == 8
    assert g["n_missing_slots_between"] == 4
    assert g["missing_fraction_between"] == 0.5
    assert g["longest_gap_s"] == 600
    assert [x["missing_slots"] for x in g["gaps"]] == [2, 2]
    assert g["gaps"][0]["from_utc"] == "2026-12-31T10:10:00Z"
    assert g["gaps"][0]["to_utc"] == "2026-12-31T10:15:00Z"
    assert g["gaps"][0]["duration_min"] == 10.0


def test_day_manifest_and_index_rebuild(tmp_path):
    base = RA.parse_iso_ms("2026-12-31T13:30:00Z")
    day = "2026-12-31"
    doc = {"schema": RA.SCHEMA_DAY, "source": RA.SOURCE, "day": day, "slots": {}}
    for i, st in enumerate(["ok", "ok", "missing", "error", "ok"]):
        ms = base + i * RA.SLOT_MS
        e = {"slot_ms": ms, "slot_utc": RA.iso_ms(ms), "status": st,
             "last_attempt_at": RA.iso_ms(ms + 600000), "attempts": 1, "error": "x" if st != "ok" else None}
        if st == "ok":
            e.update({"frame_id": RA.frame_id(ms), "bytes": 12345, "qc": {"ok": True, "metrics": {}}})
        doc["slots"][RA.iso_ms(ms)] = e
    RA.save_day_manifest(tmp_path, day, doc)
    m = RA.load_day_manifest(tmp_path, day)
    assert m["summary"]["n_ok"] == 3
    assert m["summary"]["n_missing"] == 1 and m["summary"]["n_error"] == 1
    assert m["summary"]["n_missing_slots_between_ok"] == 2  # slot 13:40 missing + 13:45 error tra 13:35 e 13:50
    assert m["summary"]["longest_gap_s"] == 600
    now = base + 5 * RA.SLOT_MS + 8 * 60 * 1000  # 8 min dopo l'ultimo ok
    idx = RA.rebuild_index(tmp_path, now, storage={"frames_branch": "radar-archive"})
    assert idx["schema"] == RA.SCHEMA_INDEX
    assert idx["counts"]["ok"] == 3 and idx["counts"]["missing"] == 1 and idx["counts"]["error"] == 1
    assert idx["freshness"]["state"] == "LIVE"
    assert idx["last_valid_slot_utc"] == "2026-12-31T13:50:00Z"
    assert idx["storage"]["frames_branch"] == "radar-archive"
    idx2 = RA.load_index(tmp_path)
    assert idx2["counts"]["bytes_ok"] == 3 * 12345
    # file JSON valido e scritto atomicamente
    assert json.loads((tmp_path / RA.DEFAULT_INDEX_REL).read_text(encoding="utf-8"))["schema"] == RA.SCHEMA_INDEX
