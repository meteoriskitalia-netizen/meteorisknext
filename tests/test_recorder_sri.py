# -*- coding: utf-8 -*-
"""Fase 2A/2B — test del recorder SRI: acquisizione, dedup, gap, errori, ripresa, push."""
import io
from pathlib import Path

import numpy as np
from PIL import Image

from src import radar_archive as RA
from src import recorder_sri as REC


def make_tiff(rain_val=2.0, valid_frac=0.55, all_invalid=False):
    a = np.full((RA.ROWS, RA.COLS), -9999.0, np.float32)
    if not all_invalid:
        rows = int(RA.ROWS * valid_frac)
        a[:rows, :] = rain_val
    im = Image.fromarray(a, mode="F")
    buf = io.BytesIO()
    im.save(buf, format="TIFF")
    return buf.getvalue()


TIFF_OK = make_tiff(2.0, 0.55)
TIFF_OK2 = make_tiff(5.0, 0.55)
TIFF_BAD = make_tiff(0.0, 0.0, all_invalid=True)


class FakeApi:
    def __init__(self, latest_ms, responses=None, find_error=None):
        self.latest_ms = latest_ms
        self.responses = responses or {}
        self.calls = []
        self.find_error = find_error

    def find_latest_slot_ms(self):
        if self.find_error:
            raise RuntimeError(self.find_error)
        return self.latest_ms

    def fetch_slot(self, slot_ms):
        self.calls.append(int(slot_ms))
        r = self.responses.get(int(slot_ms))
        if callable(r):
            r = r(int(slot_ms))
        if r is None:
            return {"status": "missing", "http_status": 500, "error": "HeadObject Forbidden",
                    "key": None, "key_slot_ms": None, "tiff": None}
        return dict(r)


def ok_resp(slot_ms, key=None, tiff=TIFF_OK):
    key = key or ("SRI/31-12-2026-13-45.tif" if RA.iso_ms(slot_ms) == "2026-12-31T13:45:00Z" else None)
    if key is None:
        import datetime as dt
        d = dt.datetime.fromtimestamp(slot_ms / 1000.0, dt.timezone.utc)
        key = "SRI/%s.tif" % d.strftime("%d-%m-%Y-%H-%M")
    return {"status": "ok", "http_status": 200, "error": None, "key": key,
            "key_slot_ms": RA.parse_key_slot_ms(key), "tiff": tiff}


def test_record_ok_idempotent_and_manifest(tmp_path):
    base = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    api = FakeApi(base, {base: ok_resp(base, tiff=TIFF_OK)})
    pushes = []

    def push(stage):
        files = sorted((stage / "frames").rglob("*.npz"))
        pushes.append([str(f.relative_to(stage)).replace("\\", "/") for f in files])
        return {"pushed": True, "commit": "deadbeef", "n_added": len(files)}

    root = tmp_path / "root"
    stage = tmp_path / "stage"
    now = base + 8 * 60 * 1000
    s1 = REC.record_once(root, stage, api=api, push_fn=push, now_ms=now,
                         scan_slots=1, max_new=5)
    assert s1["counts"]["attempted"] == 1 and s1["counts"]["ok_new"] == 1
    assert s1["counts"]["stored"] == 1 and s1["counts"]["staged"] == 1
    assert api.calls == [base]
    assert pushes == [["frames/2026-12-31/sri_20261231T134500Z.npz"]]
    m = RA.load_day_manifest(root, "2026-12-31")
    e = m["slots"]["2026-12-31T13:45:00Z"]
    assert e["status"] == "ok" and e["storage"] == "branch" and e["pushed_commit"] == "deadbeef"
    assert e["qc"]["ok"] is True and e["qc"]["warnings"] == []
    assert e["frame_id"] == "sri_20261231T134500Z"
    assert e["latency_s"] == 480.0
    assert e["bytes"] > 0 and len(e["sha256"]) == 64
    idx = RA.load_index(root)
    assert idx["freshness"]["state"] == "LIVE"
    assert idx["counts"]["ok"] == 1
    assert idx["storage"]["last_push"]["commit"] == "deadbeef"
    # secondo run: slot gia' ok -> nessuna nuova richiesta ne' push, nessuna sovrascrittura
    s2 = REC.record_once(root, stage, api=api, push_fn=push, now_ms=now + 60000,
                         scan_slots=1, max_new=5)
    assert s2["counts"]["attempted"] == 0 and len(api.calls) == 1 and len(pushes) == 1
    assert RA.load_day_manifest(root, "2026-12-31")["slots"]["2026-12-31T13:45:00Z"]["attempts"] == 1


def test_missing_mismatch_retry_and_window(tmp_path):
    base = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    s_miss, s_mis, s_ok = base, base + RA.SLOT_MS, base + 2 * RA.SLOT_MS
    resp = {
        s_miss: None,  # 500 non pubblicato
        s_mis: {"status": "slot_mismatch", "http_status": 200, "error": "wrong key",
                "key": "SRI/31-12-2026-13-40.tif", "key_slot_ms": s_mis - RA.SLOT_MS, "tiff": None},
        s_ok: ok_resp(s_ok, tiff=TIFF_OK),
    }

    api = FakeApi(s_ok, {s_miss: None, s_mis: resp[s_mis], s_ok: resp[s_ok]})
    pushes = []
    root = tmp_path / "root"
    stage = tmp_path / "stage"
    now = s_ok + 10 * 60 * 1000
    s1 = REC.record_once(root, stage, api=api, push_fn=lambda st: (pushes.append(1) or {"pushed": True, "commit": "c1"}),
                         now_ms=now, scan_slots=3, max_new=10)
    assert s1["counts"]["missing"] == 1 and s1["counts"]["slot_mismatch"] == 1 and s1["counts"]["ok_new"] == 1
    m = RA.load_day_manifest(root, "2026-12-31")
    e_mis = m["slots"]["2026-12-31T13:50:00Z"]
    assert e_mis["status"] == "slot_mismatch" and "frame_id" not in e_mis
    # nessun frame salvato per lo slot mismatch
    assert not (stage / "frames" / "2026-12-31" / "sri_20261231T135000Z.npz").exists()
    assert (stage / "frames" / "2026-12-31" / "sri_20261231T135500Z.npz").exists()
    # secondo run entro la finestra di retry: lo slot missing viene riprovato e diventa ok
    api2 = FakeApi(s_ok, {s_miss: ok_resp(s_miss, tiff=TIFF_OK2), s_mis: resp[s_mis], s_ok: resp[s_ok]})
    s2 = REC.record_once(root, stage, api=api2, push_fn=lambda st: {"pushed": True, "commit": "c2"},
                         now_ms=now + 60000, scan_slots=3, max_new=10)
    e_miss = RA.load_day_manifest(root, "2026-12-31")["slots"]["2026-12-31T13:45:00Z"]
    assert e_miss["status"] == "ok" and e_miss["attempts"] == 2
    # lo slot mismatch e' stato riprovato ma resta mismatch (attempts=2)
    assert RA.load_day_manifest(root, "2026-12-31")["slots"]["2026-12-31T13:50:00Z"]["attempts"] == 2
    assert s2["counts"]["ok_new"] == 1
    # terzo run con now oltre la finestra di retry (1h): lo slot mismatch NON viene piu' ritentato
    api3 = FakeApi(s_ok, {s_miss: ok_resp(s_miss, tiff=TIFF_OK2), s_mis: resp[s_mis], s_ok: resp[s_ok]})
    REC.record_once(root, stage, api=api3, push_fn=lambda st: {"pushed": True, "commit": "c3"},
                    now_ms=s_ok + 2 * 3600 * 1000, scan_slots=3, max_new=10, retry_window_s=3600)
    assert s_mis not in api3.calls


def test_qc_failed_not_stored(tmp_path):
    base = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    api = FakeApi(base, {base: ok_resp(base, tiff=TIFF_BAD)})
    calls = []
    root = tmp_path / "root"
    s1 = REC.record_once(root, tmp_path / "stage", api=api,
                         push_fn=lambda st: (calls.append(1) or {"pushed": True, "commit": "x"}),
                         now_ms=base + 8 * 60 * 1000, scan_slots=1)
    assert s1["counts"]["qc_failed"] == 1 and s1["counts"]["ok_new"] == 0
    assert calls == []
    e = RA.load_day_manifest(root, "2026-12-31")["slots"]["2026-12-31T13:45:00Z"]
    assert e["status"] == "qc_failed" and "all_pixels_invalid" in e["error"]
    assert "frame_id" not in e
    assert not list((tmp_path / "stage" / "frames").rglob("*.npz"))


def test_push_failure_is_retryable(tmp_path):
    base = RA.parse_iso_ms("2026-12-31T13:45:00Z")
    api = FakeApi(base, {base: ok_resp(base, tiff=TIFF_OK)})
    root = tmp_path / "root"
    stage = tmp_path / "stage"

    def boom(st):
        raise RuntimeError("remote down")

    s1 = REC.record_once(root, stage, api=api, push_fn=boom, now_ms=base + 8 * 60 * 1000, scan_slots=1)
    assert s1["counts"]["ok_new"] == 0 and s1["counts"]["error"] == 1
    e = RA.load_day_manifest(root, "2026-12-31")["slots"]["2026-12-31T13:45:00Z"]
    assert e["status"] == "error" and e["error"].startswith("branch_push_failed")
    assert "frame_id" not in e
    assert RA.load_index(root)["freshness"]["state"] == "ERROR"
    # run successivo molto dopo la finestra di retry: essendo branch_push_failed viene ritentato
    s2 = REC.record_once(root, stage, api=api, push_fn=lambda st: {"pushed": True, "commit": "ok1"},
                         now_ms=base + 5 * 3600 * 1000, scan_slots=1, retry_window_s=60)
    assert s2["counts"]["ok_new"] == 1
    assert RA.load_day_manifest(root, "2026-12-31")["slots"]["2026-12-31T13:45:00Z"]["storage"] == "branch"


def test_backfill_gap_recovery_and_gap_detection(tmp_path):
    # archivio esistente contiguo 13:30..13:40, ultimo tentativo 13:40, latest=13:55
    t0 = RA.parse_iso_ms("2026-12-31T13:30:00Z")
    root = tmp_path / "root"
    stage = tmp_path / "stage"
    existing_slots = [t0, t0 + RA.SLOT_MS, t0 + 2 * RA.SLOT_MS]
    responses = {}
    for sm in existing_slots:
        responses[sm] = ok_resp(sm, tiff=TIFF_OK)
    api = FakeApi(existing_slots[-1], responses)
    now = existing_slots[-1] + 10 * 60 * 1000
    REC.record_once(root, stage, api=api, push_fn=lambda st: {"pushed": True, "commit": "c1"},
                    now_ms=now, scan_slots=1, max_new=4)
    assert api.calls == [existing_slots[-1]]
    # ora la fonte ha 13:45, 13:50, 13:55; finestra recente=1 slot (13:55) + recupero buchi
    latest = t0 + 5 * RA.SLOT_MS
    for sm in [t0 + 3 * RA.SLOT_MS, t0 + 4 * RA.SLOT_MS, latest]:
        responses[sm] = ok_resp(sm, tiff=TIFF_OK2)
    api2 = FakeApi(latest, responses)
    pushes = []
    s2 = REC.record_once(root, stage, api=api2,
                         push_fn=lambda st: (pushes.append(sorted(p.name for p in (st / "frames").rglob("*.npz"))) or
                                             {"pushed": True, "commit": "c2"}),
                         now_ms=latest + 8 * 60 * 1000, scan_slots=1, max_new=10, max_backfill_slots=50)
    assert sorted(api2.calls) == [t0 + 3 * RA.SLOT_MS, t0 + 4 * RA.SLOT_MS, latest]
    assert s2["counts"]["ok_new"] == 3 and len(pushes) == 1
    m = RA.load_day_manifest(root, "2026-12-31")
    assert m["summary"]["n_ok"] == 4
    assert m["summary"]["n_missing_slots_between_ok"] == 0
    assert m["summary"]["gaps_between_ok"] == []


def test_source_error_recorded_and_no_crash(tmp_path):
    root = tmp_path / "root"
    api = FakeApi(0, find_error="API down")
    s = REC.record_once(root, tmp_path / "stage", api=api, now_ms=RA.parse_iso_ms("2026-12-31T14:00:00Z"))
    assert s["source_error"] and s["counts"]["attempted"] == 0
    idx = RA.load_index(root)
    assert idx["freshness"]["state"] == "MISSING"
    assert idx["last_source_error"]["error"].startswith("find_latest_failed")


def test_explicit_backfill_range(tmp_path):
    start = RA.parse_iso_ms("2026-12-31T12:00:00Z")
    end = start + 2 * RA.SLOT_MS
    resp = {sm: ok_resp(sm, tiff=TIFF_OK) for sm in (start, start + RA.SLOT_MS, end)}
    api = FakeApi(end, resp)
    pushes = []
    s = REC.record_once(tmp_path / "root", tmp_path / "stage", api=api,
                        push_fn=lambda st: (pushes.append(1) or {"pushed": True, "commit": "c"}),
                        now_ms=end + 20 * 60 * 1000, start_slot_ms=start, end_slot_ms=end, max_new=10)
    assert sorted(api.calls) == sorted(resp) and s["counts"]["ok_new"] == 3 and len(pushes) == 1
