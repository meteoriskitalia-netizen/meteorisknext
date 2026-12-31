# -*- coding: utf-8 -*-
"""Fase 2A/2B — archivio radar DPC SRI 1 km: frame, QC, manifest, freschezza.

Fonte: DPC Radar API pubblica (https://radar-api.protezionecivile.it)
  GET  /findLastProductByType?type=SRI   -> ultimo slot disponibile (period PT5M)
  POST /downloadProduct {"productType":"SRI","productDate":<ms>}
       -> url S3 pre-firmata + key "SRI/DD-MM-YYYY-HH-MM.tif"
Lo slot e' a 5 minuti esatti (300 s) in UTC; lo slot richiesto deve coincidere
con lo slot restituito nella key, altrimenti il frame NON viene accettato
(nessuna sostituzione silenziosa).

Frame compresso (immutabile): npz con
  q            uint8  (1400, 1200)  mm/h quantizzati come sri_fetch/dpc (0..255)
  valid_packed uint8  packbits(valid.ravel())  1 = pixel radar valido
  slot_ms      int64 scalare (timestamp UTC originale dello slot)
  source       stringa 'dpc_sri_1km'
I pixel non validi hanno q=0 ma restano distinti tramite `valid` (mai
missing->zero). Il frame non viene mai sovrascritto: se il file esiste con
contenuto diverso si solleva ArchiveError.

Manifest giornaliero: data/radar_archive/manifests/YYYY-MM-DD.json
Indice: data/radar_archive/index.json
"""
import datetime as dt
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
API_BASE = "https://radar-api.protezionecivile.it"
UA = {"User-Agent": "MeteoRisk-Learn/meteorisknext (non-commercial research)"}
ROWS, COLS = 1400, 1200
SLOT_S = 300
SLOT_MS = SLOT_S * 1000
SOURCE = "dpc_sri_1km"
RAIN_CLIP = 100.0

SCHEMA_DAY = "meteorisk-radar-day-v1"
SCHEMA_INDEX = "meteorisk-radar-index-v1"
SCHEMA_FRAME = "meteorisk-radar-frame-v1"

# QC: soglie ingegneristiche dichiarate (non validate come standard)
MIN_VALID_FRACTION = 0.20   # copertura minima del mosaico (cache reale: 0.37-0.56)
MAX_VALID_FRACTION = 1.0

# Freschezza: soglie ingegneristiche dichiarate (secondi)
FRESHNESS_THRESHOLDS_S = {
    "live_max_s": 15 * 60,      # <= 15 min  -> LIVE
    "recent_max_s": 30 * 60,    # <= 30 min  -> RECENT
    "delayed_max_s": 60 * 60,   # <= 60 min  -> DELAYED
    # > 60 min con frame valido -> STALE
}
FRESHNESS_STATES = ("LIVE", "RECENT", "DELAYED", "STALE", "MISSING", "ERROR")

DEFAULT_INDEX_REL = Path("data") / "radar_archive" / "index.json"
DEFAULT_MANIFEST_DIR_REL = Path("data") / "radar_archive" / "manifests"


class ArchiveError(RuntimeError):
    pass


class SlotNotPublished(ArchiveError):
    """Lo slot richiesto non e' (ancora) pubblicato dalla fonte (HTTP 500/404)."""


# ---------------------------------------------------------------------------#
# Tempo / ID
# ---------------------------------------------------------------------------#
def floor_slot_ms(ms):
    ms = int(ms)
    return (ms // SLOT_MS) * SLOT_MS


def iso_ms(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_ms(iso):
    s = str(iso).strip()
    if s.endswith("Z"):
        s = s[:-1]
    d = dt.datetime.fromisoformat(s.replace(" ", "T"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp() * 1000)


def utc_day(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%d")


def frame_id(slot_ms):
    return "sri_" + dt.datetime.fromtimestamp(int(slot_ms) / 1000.0, dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def frame_relpath(slot_ms):
    d = utc_day(slot_ms)
    return "frames/%s/%s.npz" % (d, frame_id(slot_ms))


def parse_key_slot_ms(key):
    """'SRI/31-12-2026-13-45.tif' -> slot UTC in ms (None se non riconosciuta)."""
    m = re.match(r"^SRI/(\d{2})-(\d{2})-(\d{4})-(\d{2})-(\d{2})\.tif$", str(key or "").strip())
    if not m:
        return None
    dd, mm, yyyy, hh, mi = [int(x) for x in m.groups()]
    try:
        d = dt.datetime(yyyy, mm, dd, hh, mi, tzinfo=dt.timezone.utc)
    except ValueError:
        return None
    return int(d.timestamp() * 1000)


# ---------------------------------------------------------------------------#
# Decodifica TIFF / quantizzazione / QC
# ---------------------------------------------------------------------------#
def _quantize_mmh(a):
    """mm/h float -> uint8 q = round(255*log1p(clip(r,0,100))/log1p(100))."""
    r = np.clip(np.asarray(a, np.float32), 0.0, RAIN_CLIP)
    q = np.round(255.0 * np.log1p(r) / np.log1p(RAIN_CLIP))
    return np.clip(q, 0, 255).astype(np.uint8)


def decode_tiff(body):
    """TIFF SRI (float32 mm/h, sentinelle < -9000) -> (q uint8, valid bool)."""
    try:
        im = Image.open(io.BytesIO(body))
        im.load()
        a = np.asarray(im, dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        raise ArchiveError("tiff_decode_failed: %r" % (exc,))
    if a.ndim != 2 or a.shape != (ROWS, COLS):
        raise ArchiveError("unexpected_shape: %r" % (a.shape,))
    valid = np.isfinite(a) & (a > -9000.0)
    q = _quantize_mmh(np.where(valid, np.maximum(a, 0.0), 0.0))
    q = np.where(valid, q, 0).astype(np.uint8)
    return q, valid


def content_sha256(q, valid):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(q, dtype=np.uint8).tobytes())
    h.update(np.packbits(np.asarray(valid, dtype=bool).ravel()).tobytes())
    return h.hexdigest()


def qc_frame(q, valid, slot_ms, key_slot_ms=None, prev_content_sha=None, prev_frame_id=None):
    """QC contenuto/timestamp/copertura. Ritorna dict(ok, errors, warnings, metrics)."""
    errors = []
    warnings = []
    q = np.asarray(q)
    valid = np.asarray(valid, dtype=bool)
    if q.shape != (ROWS, COLS) or valid.shape != (ROWS, COLS):
        errors.append("shape_mismatch: q=%r valid=%r" % (tuple(q.shape), tuple(valid.shape)))
        return {"ok": False, "errors": errors, "warnings": warnings,
                "metrics": {"valid_fraction": None}}
    if key_slot_ms is not None and int(key_slot_ms) != int(slot_ms):
        errors.append("slot_mismatch: requested=%s key=%s" % (iso_ms(slot_ms), iso_ms(key_slot_ms)))
    if int(slot_ms) % SLOT_MS != 0:
        errors.append("slot_not_aligned_5min: %s" % iso_ms(slot_ms))
    n_px = q.size
    n_valid = int(valid.sum())
    valid_fraction = float(n_valid) / float(n_px)
    if n_valid == 0:
        errors.append("all_pixels_invalid")
    elif valid_fraction < MIN_VALID_FRACTION:
        errors.append("valid_coverage_low: %.4f < %.2f" % (valid_fraction, MIN_VALID_FRACTION))
    if valid_fraction > MAX_VALID_FRACTION:
        errors.append("valid_coverage_high: %.4f" % valid_fraction)
    invalid_nonzero = bool(np.any(q[~valid] != 0)) if n_valid < n_px else False
    if invalid_nonzero:
        errors.append("invalid_pixels_with_rain_value")
    qv = q[valid] if n_valid else np.zeros((0,), np.uint8)
    n_wet = int((qv > 0).sum()) if n_valid else 0
    wet_fraction = float(n_wet) / float(n_valid) if n_valid else 0.0
    q_max = int(qv.max()) if n_valid else 0
    q_mean = float(qv.mean()) if n_valid else 0.0
    csha = content_sha256(q, valid)
    if prev_content_sha is not None and prev_content_sha == csha:
        warnings.append("duplicate_content_of:%s" % (prev_frame_id or "?"))
    metrics = {
        "valid_fraction": round(valid_fraction, 6),
        "n_valid_px": n_valid,
        "n_wet_px": n_wet,
        "wet_fraction_valid": round(wet_fraction, 6),
        "q_max": q_max,
        "q_mean_valid": round(q_mean, 4),
        "content_sha256": csha,
    }
    return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings, "metrics": metrics}


# ---------------------------------------------------------------------------#
# Frame compresso: salvataggio immutabile / lettura
# ---------------------------------------------------------------------------#
def encode_frame_bytes(q, valid, slot_ms, source=SOURCE):
    """Serializza il frame in npz compresso (deterministico nei contenuti)."""
    q = np.ascontiguousarray(q, dtype=np.uint8)
    vp = np.packbits(np.asarray(valid, dtype=bool).ravel())
    buf = io.BytesIO()
    np.savez_compressed(buf, q=q, valid_packed=vp, slot_ms=np.int64(slot_ms),
                        source=np.array(str(source)))
    return buf.getvalue()


def decode_frame_bytes(data):
    z = np.load(io.BytesIO(data), allow_pickle=False)
    q = np.asarray(z["q"], dtype=np.uint8)
    vp = np.asarray(z["valid_packed"], dtype=np.uint8)
    valid = np.unpackbits(vp)[:ROWS * COLS].astype(bool).reshape(ROWS, COLS)
    slot_ms = int(z["slot_ms"]) if "slot_ms" in z.files else None
    source = str(z["source"]) if "source" in z.files else SOURCE
    return {"q": q, "valid": valid, "slot_ms": slot_ms, "source": source}


def load_frame_file(path):
    return decode_frame_bytes(Path(path).read_bytes())


def save_frame_file(path, q, valid, slot_ms, source=SOURCE):
    """Scrive il frame solo se non esiste; se esiste identico non riscrive, se diverso errore."""
    path = Path(path)
    data = encode_frame_bytes(q, valid, slot_ms, source=source)
    if path.exists():
        existing = path.read_bytes()
        if existing == data:
            return {"written": False, "exists": True, "bytes": len(existing),
                    "sha256": hashlib.sha256(existing).hexdigest()}
        ex = decode_frame_bytes(existing)
        if ex["slot_ms"] == int(slot_ms) and content_sha256(ex["q"], ex["valid"]) == content_sha256(q, valid):
            return {"written": False, "exists": True, "bytes": len(existing),
                    "sha256": hashlib.sha256(existing).hexdigest()}
        raise ArchiveError("immutable_frame_conflict: %s esiste con contenuto diverso" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return {"written": True, "exists": False, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


# ---------------------------------------------------------------------------#
# Freschezza e gap
# ---------------------------------------------------------------------------#
def classify_freshness(now_ms, last_valid_slot_ms, last_attempt_status=None,
                       thresholds=None):
    """Stato freschezza dichiarato.

    MISSING: nessun frame valido mai registrato (e nessun errore recente).
    ERROR: ultimo tentativo fallito (error/slot_mismatch/qc_failed) e nessun
           frame valido entro `recent_max_s` (30 min).
    LIVE/RECENT/DELAYED/STALE: eta' del frame valido piu' recente:
           <=15 min, <=30 min, <=60 min, >60 min.
    """
    th = dict(FRESHNESS_THRESHOLDS_S)
    if thresholds:
        th.update(thresholds)
    failed = last_attempt_status in ("error", "slot_mismatch", "qc_failed")
    if last_valid_slot_ms is None:
        return "ERROR" if failed else "MISSING"
    age_s = (int(now_ms) - int(last_valid_slot_ms)) / 1000.0
    if failed and age_s > th["recent_max_s"]:
        return "ERROR"
    if age_s <= th["live_max_s"]:
        return "LIVE"
    if age_s <= th["recent_max_s"]:
        return "RECENT"
    if age_s <= th["delayed_max_s"]:
        return "DELAYED"
    return "STALE"


def compute_gaps(slots_dict):
    """Gap fra slot `ok` consecutivi dentro il giorno (slot a 5 min).

    Ritorna dict: first_ok_ms, last_ok_ms, n_expected_between, n_missing_between,
    missing_fraction, gaps=[{from_utc,to_utc,missing_slots,duration_s}], ...
    """
    ok = sorted(int(v["slot_ms"]) for v in slots_dict.values() if v.get("status") == "ok")
    out = {"first_ok_ms": None, "last_ok_ms": None, "n_ok": len(ok),
           "n_missing_slots_between": 0, "n_expected_slots_between": 0,
           "missing_fraction_between": None, "longest_gap_s": 0, "gaps": []}
    if not ok:
        return out
    out["first_ok_ms"] = ok[0]
    out["last_ok_ms"] = ok[-1]
    expected = (ok[-1] - ok[0]) // SLOT_MS + 1
    out["n_expected_slots_between"] = int(expected)
    missing = 0
    gaps = []
    for a, b in zip(ok[:-1], ok[1:]):
        diff_slots = (b - a) // SLOT_MS
        if diff_slots > 1:
            n_miss = int(diff_slots - 1)
            missing += n_miss
            gaps.append({
                "from_utc": iso_ms(a + SLOT_MS),
                "to_utc": iso_ms(b - SLOT_MS),
                "missing_slots": n_miss,
                "duration_s": int(n_miss * SLOT_S),
                "duration_min": round(n_miss * SLOT_S / 60.0, 2),
            })
            out["longest_gap_s"] = max(out["longest_gap_s"], int(n_miss * SLOT_S))
    out["n_missing_slots_between"] = int(missing)
    out["missing_fraction_between"] = round(float(missing) / float(expected), 6) if expected > 0 else None
    out["gaps"] = gaps
    return out


# ---------------------------------------------------------------------------#
# Manifest e indice
# ---------------------------------------------------------------------------#
def _atomic_write_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def manifest_path(root, day):
    return Path(root) / DEFAULT_MANIFEST_DIR_REL / ("%s.json" % day)


def load_day_manifest(root, day):
    p = manifest_path(root, day)
    if not p.exists():
        return {"schema": SCHEMA_DAY, "source": SOURCE, "day": day, "updated_at": None, "slots": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def save_day_manifest(root, day, doc):
    doc["updated_at"] = doc.get("updated_at") or iso_ms(int(time.time() * 1000))
    slots = doc.get("slots") or {}
    ok_slots = {k: v for k, v in slots.items() if v.get("status") == "ok"}
    gs = compute_gaps(ok_slots)
    doc["summary"] = {
        "n_slots_recorded": len(slots),
        "n_ok": sum(1 for v in slots.values() if v.get("status") == "ok"),
        "n_missing": sum(1 for v in slots.values() if v.get("status") == "missing"),
        "n_error": sum(1 for v in slots.values() if v.get("status") == "error"),
        "n_qc_failed": sum(1 for v in slots.values() if v.get("status") == "qc_failed"),
        "n_slot_mismatch": sum(1 for v in slots.values() if v.get("status") == "slot_mismatch"),
        "first_ok_utc": iso_ms(gs["first_ok_ms"]) if gs["first_ok_ms"] is not None else None,
        "last_ok_utc": iso_ms(gs["last_ok_ms"]) if gs["last_ok_ms"] is not None else None,
        "gaps_between_ok": gs["gaps"],
        "n_missing_slots_between_ok": gs["n_missing_slots_between"],
        "missing_fraction_between_ok": gs["missing_fraction_between"],
        "longest_gap_s": gs["longest_gap_s"],
    }
    _atomic_write_json(manifest_path(root, day), doc)
    return doc


def iter_day_manifests(root):
    d = Path(root) / DEFAULT_MANIFEST_DIR_REL
    if not d.exists():
        return []
    return sorted(d.glob("*.json"))


def load_all_manifests(root):
    out = {}
    for p in iter_day_manifests(root):
        doc = json.loads(p.read_text(encoding="utf-8"))
        out[doc["day"]] = doc
    return out


def rebuild_index(root, now_ms, storage=None, frames_storage=None):
    """Ricalcola data/radar_archive/index.json dai manifest giornalieri."""
    manifests = load_all_manifests(root)
    days = {}
    statuses = {"ok": 0, "missing": 0, "error": 0, "qc_failed": 0, "slot_mismatch": 0}
    last_valid = None
    last_valid_fid = None
    last_attempt = None
    bytes_ok = 0
    gaps_total_missing = 0
    gaps_total = []
    longest = 0
    for day in sorted(manifests):
        doc = manifests[day]
        slots = doc.get("slots") or {}
        dstat = {"ok": 0, "missing": 0, "error": 0, "qc_failed": 0, "slot_mismatch": 0}
        for k, v in slots.items():
            st = v.get("status")
            if st in dstat:
                dstat[st] += 1
                statuses[st] += 1
            if st == "ok":
                bytes_ok += int(v.get("bytes") or 0)
                sm = int(v["slot_ms"])
                if last_valid is None or sm > last_valid:
                    last_valid = sm
                    last_valid_fid = v.get("frame_id")
            att = v.get("last_attempt_at")
            if att:
                ams = parse_iso_ms(att)
                if (last_attempt is None or ams > last_attempt["ms"]
                        or (ams == last_attempt["ms"] and int(v["slot_ms"]) > last_attempt["slot_ms"])):
                    last_attempt = {"ms": ams, "slot_ms": int(v["slot_ms"]), "status": st,
                                    "at": att, "error": v.get("error")}
        summ = doc.get("summary") or {}
        dstat["first_ok_utc"] = summ.get("first_ok_utc")
        dstat["last_ok_utc"] = summ.get("last_ok_utc")
        dstat["n_missing_slots_between_ok"] = int(summ.get("n_missing_slots_between_ok") or 0)
        dstat["longest_gap_s"] = int(summ.get("longest_gap_s") or 0)
        gaps_total_missing += dstat["n_missing_slots_between_ok"]
        longest = max(longest, dstat["longest_gap_s"])
        for g in (summ.get("gaps_between_ok") or []):
            gaps_total.append(dict(g, day=day))
        days[day] = dstat
    last_attempt_status = last_attempt["status"] if last_attempt else None
    freshness = classify_freshness(now_ms, last_valid, last_attempt_status)
    idx = {
        "schema": SCHEMA_INDEX,
        "source": SOURCE,
        "attribution": "DPC Radar API pubblica (radar-api.protezionecivile.it); opera derivata CC BY-SA 4.0 (vedi MeteoRisk-Light-v2 LICENCE.md)",
        "slot_seconds": SLOT_S,
        "grid": [ROWS, COLS],
        "frame_format": "npz compresso: q uint8 (1400x1200) + valid_packed packbits + slot_ms + source",
        "updated_at": iso_ms(now_ms),
        "counts": dict(statuses, days=len(days), bytes_ok=bytes_ok,
                       n_missing_slots_between_ok=int(gaps_total_missing),
                       longest_gap_s=int(longest), n_gaps=int(len(gaps_total))),
        "last_valid_slot_utc": iso_ms(last_valid) if last_valid is not None else None,
        "last_valid_frame_id": last_valid_fid,
        "last_attempt": ({"slot_utc": iso_ms(last_attempt["slot_ms"]), "status": last_attempt["status"],
                          "at": last_attempt["at"], "error": last_attempt["error"]}
                         if last_attempt else None),
        "freshness": {"state": freshness, "as_of_utc": iso_ms(now_ms),
                      "age_s": (round((int(now_ms) - last_valid) / 1000.0, 1) if last_valid is not None else None),
                      "thresholds_s": dict(FRESHNESS_THRESHOLDS_S)},
        "days": days,
        "gaps": gaps_total[:200],
        "storage": dict(storage or {}),
    }
    if frames_storage is not None:
        idx["storage"]["frames"] = frames_storage
    _atomic_write_json(Path(root) / DEFAULT_INDEX_REL, idx)
    return idx


def load_index(root):
    p = Path(root) / DEFAULT_INDEX_REL
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------#
# Client DPC SRI
# ---------------------------------------------------------------------------#
class DpcSriClient:
    """Client HTTP minimale (stdlib) per DPC SRI. Testabile per monkeypatch."""

    def __init__(self, api_base=API_BASE, timeout=30, download_timeout=90, retries=2, ua=None):
        self.api_base = api_base.rstrip("/")
        self.timeout = int(timeout)
        self.download_timeout = int(download_timeout)
        self.retries = int(retries)
        self.ua = dict(ua or UA)

    def _get(self, url, timeout):
        req = urllib.request.Request(url, headers=self.ua)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    def find_latest_slot_ms(self):
        raw = self._get(self.api_base + "/findLastProductByType?type=SRI", self.timeout)
        doc = json.loads(raw.decode("utf-8"))
        items = doc.get("lastProducts") or []
        if not items or "time" not in items[0]:
            raise ArchiveError("findLastProductByType SRI: risposta senza lastProducts/time")
        return floor_slot_ms(int(items[0]["time"]))

    def fetch_slot(self, slot_ms, sleep_fn=time.sleep):
        """Tenta lo slot esatto. Ritorna dict:
        {status: 'ok'|'missing'|'error'|'slot_mismatch', key, key_slot_ms, tiff (bytes), http_status, error}
        """
        slot_ms = int(slot_ms)
        body = json.dumps({"productType": "SRI", "productDate": slot_ms}).encode("utf-8")
        last_err = None
        for attempt in range(1 + self.retries):
            req = urllib.request.Request(self.api_base + "/downloadProduct", data=body, method="POST",
                                         headers={**self.ua, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    doc = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                try:
                    msg = exc.read().decode("utf-8", "replace")[:200]
                except Exception:  # noqa: BLE001
                    msg = ""
                if code in (404, 500, 503) and ("HeadObject" in msg or "Forbidden" in msg or code == 404):
                    return {"status": "missing", "http_status": code, "error": msg or "not_published",
                            "key": None, "key_slot_ms": None, "tiff": None}
                last_err = "http_%d: %s" % (code, msg)
                if attempt < self.retries:
                    sleep_fn(1.0 + attempt)
                    continue
                return {"status": "error", "http_status": code, "error": last_err,
                        "key": None, "key_slot_ms": None, "tiff": None}
            except Exception as exc:  # noqa: BLE001
                last_err = repr(exc)[:200]
                if attempt < self.retries:
                    sleep_fn(1.0 + attempt)
                    continue
                return {"status": "error", "http_status": None, "error": last_err,
                        "key": None, "key_slot_ms": None, "tiff": None}
        else:
            return {"status": "error", "http_status": None, "error": last_err or "unknown",
                    "key": None, "key_slot_ms": None, "tiff": None}
        url, key = doc.get("url"), doc.get("key")
        if not url or not key:
            return {"status": "error", "http_status": 200, "error": "downloadProduct missing url/key",
                    "key": key, "key_slot_ms": None, "tiff": None}
        key_slot = parse_key_slot_ms(key)
        if key_slot is None:
            return {"status": "error", "http_status": 200, "error": "unparsable_key:%s" % key,
                    "key": key, "key_slot_ms": None, "tiff": None}
        if key_slot != slot_ms:
            return {"status": "slot_mismatch", "http_status": 200,
                    "error": "requested %s but key %s (%s)" % (iso_ms(slot_ms), key, iso_ms(key_slot)),
                    "key": key, "key_slot_ms": key_slot, "tiff": None}
        last_err = None
        for attempt in range(1 + self.retries):
            try:
                tiff = self._get(url, self.download_timeout)
                return {"status": "ok", "http_status": 200, "error": None,
                        "key": key, "key_slot_ms": key_slot, "tiff": tiff}
            except Exception as exc:  # noqa: BLE001
                last_err = repr(exc)[:200]
                if attempt < self.retries:
                    sleep_fn(1.5 * (attempt + 1))
        return {"status": "error", "http_status": None, "error": "download_failed: %s" % last_err,
                "key": key, "key_slot_ms": key_slot, "tiff": None}
