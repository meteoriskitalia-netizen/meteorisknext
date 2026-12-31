# -*- coding: utf-8 -*-
"""Radar archive schema + manifest writer for Motore B (B2A).

Design goals (docs/MOTORE_B_RADAR_ARCHIVE.md):
  * separate ORIGINAL data (raw ODIM), PROCESSED arrays, FEATURES, LABELS and
    MANIFEST (this module builds the manifest entries);
  * every observation carries: UTC timestamp, source, radar, observation id,
    quality metadata, geometry, validity mask reference/summary;
  * NO large radar volume is written under the Git working tree: the archive
    root is expected on an orphan data branch / object storage, and
    `.gitignore` excludes data/structure_ml/radar_archive/ in this repo.

The manifest entry is a small JSON object validated against
schemas/archive_manifest_v1.json.
"""
import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from engines.structure_ml import labels as labels_mod
from engines.structure_ml import odim

ARCHIVE_SCHEMA_VERSION = "motore_b_archive_manifest_v1"
ARCHIVE_LAYOUT = {
    "root": "radar_archive",
    "raw": "radar_archive/raw/{source}/{radar}/{yyyy}/{mm}/{dd}",
    "processed": "radar_archive/processed/{source}/{radar}/{yyyy}/{mm}/{dd}",
    "features": "radar_archive/features/{source}/{radar}/{yyyy}/{mm}",
    "labels": "radar_archive/labels",
    "manifest": "radar_archive/manifest/{yyyy}/{mm}",
}
STORED_PARTS = ("original_data", "processed_data", "features", "labels", "manifest")
GIT_IGNORED_ARCHIVE_PREFIX = "data/structure_ml/radar_archive/"

DEFAULT_LICENSES = {
    "dwd": {
        "name": "CC BY 4.0 (DWD spatial data services; free open access)",
        "attribution": "Deutscher Wetterdienst (DWD) Open Data - radar",
        "source_url": "https://opendata.dwd.de/weather/radar/",
        "terms_verified_at_utc": "2026-12-31T14:30:00Z",
    },
    "ord": {
        "name": "CC BY 4.0 (EUMETNET OPERA ORD); Etalab 2.0 for FR sites",
        "attribution": "EUMETNET OPERA Open Radar Data (ORD)",
        "source_url": "https://api.meteogate.eu/",
        "terms_verified_at_utc": None,
    },
}


class ArchiveError(ValueError):
    pass


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_z(value):
    if not isinstance(value, str) or not value.endswith("Z") or "T" not in value:
        raise ValueError("not ISO8601 UTC with Z: %r" % (value,))
    return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")


def archive_relpath(kind, source=None, radar=None, timestamp_utc=None, filename=None):
    """Relative path inside the archive layout (never inside Git-tracked code)."""
    if kind not in ARCHIVE_LAYOUT or kind == "root":
        raise ValueError("unknown archive kind: %r" % (kind,))
    tpl = ARCHIVE_LAYOUT[kind]
    t = _parse_iso_z(timestamp_utc) if timestamp_utc else None
    vals = {
        "source": source or "unknown",
        "radar": radar or "unknown",
        "yyyy": t.strftime("%Y") if t else "0000",
        "mm": t.strftime("%m") if t else "00",
        "dd": t.strftime("%d") if t else "00",
    }
    rel = tpl.format(**vals)
    if filename:
        rel = rel + "/" + Path(filename).name
    return rel


def validity_mask_summary(valid):
    """Summary + stable hash of a boolean validity mask (no full mask inline)."""
    m = np.asarray(valid, dtype=bool)
    n_total = int(m.size)
    n_valid = int(m.sum())
    packed = np.packbits(m.reshape(-1).astype(np.uint8))
    return {
        "definition": "True where raw != nodata and raw != undetect",
        "shape": [int(m.shape[0]), int(m.shape[1])] if m.ndim == 2 else [int(m.shape[0])],
        "n_valid": n_valid,
        "n_total": n_total,
        "valid_fraction": round(n_valid / n_total, 6) if n_total else 0.0,
        "packbits_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
    }


def save_validity_mask(path, valid):
    """Store a validity mask separately in processed/ (npz compressed)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, valid=np.asarray(valid, dtype=bool))
    return str(p)


def observation_id(source, radar_id, timestamp_utc, quantity, elevation_deg):
    t = _parse_iso_z(timestamp_utc).strftime("%Y%m%dT%H%M%SZ")
    return "%s:%s:%s:%s:el%.2f" % (source, radar_id, t, quantity, float(elevation_deg))


def _raw_file_stats(path):
    data = Path(path).read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def observation_manifest_from_file(path, source="dwd", source_detail=None,
                                   radar_id=None, raw_ref=None, raw_url=None,
                                   retrieved_at_utc=None, license_name=None,
                                   attribution=None, source_url=None,
                                   created_at=None):
    """Build one observation manifest entry from a local ODIM SCAN file."""
    p = Path(path)
    try:
        scan = odim.load_scan(str(p))
    except Exception as exc:
        raise ArchiveError("cannot decode ODIM file %s: %r" % (p.name, exc)) from exc
    ts = scan.get("t_start_utc")
    if not ts:
        raise ArchiveError("ODIM file %s lacks startdate/starttime" % p.name)
    if not scan.get("q"):
        raise ArchiveError("ODIM file %s lacks quantity" % p.name)
    radar_id = radar_id or scan.get("site") or "unknown"
    source = str(source).lower()
    raw_bytes, raw_sha = _raw_file_stats(p)
    obs_id = observation_id(source, radar_id, ts, scan["q"], scan["el"])
    base_license = dict(DEFAULT_LICENSES.get(source) or {
        "name": "UNKNOWN - verify before publishing", "attribution": "UNKNOWN",
        "source_url": None, "terms_verified_at_utc": None})
    lic = {
        "name": license_name or base_license["name"],
        "attribution": attribution or base_license["attribution"],
        "source_url": source_url or base_license["source_url"],
        "retrieved_at_utc": retrieved_at_utc or now_iso(),
        "terms_verified_at_utc": base_license["terms_verified_at_utc"],
    }
    rel_raw = raw_ref or archive_relpath("raw", source, radar_id, ts, p.name)
    rel_processed = archive_relpath("processed", source, radar_id, ts,
                                    obs_id.replace(":", "_") + ".npz")
    valid = scan["valid"]
    vsum = validity_mask_summary(valid)
    val = scan["val"]
    n_total = int(valid.size)
    n_valid = int(valid.sum())
    if n_valid:
        vmin = round(float(val[valid].min()), 3)
        vmax = round(float(val[valid].max()), 3)
    else:
        vmin = vmax = None
    quality = {
        "gain": scan.get("gain"),
        "offset": scan.get("offset"),
        "nodata": scan.get("nodata"),
        "undetect": scan.get("undetect"),
        "nyquist": scan.get("ni"),
        "nyquist_source": scan.get("ni_source"),
        "wavelength_cm": scan.get("wavelength_cm"),
        "prf_hz": scan.get("highprf"),
        "n_valid": n_valid,
        "n_total": n_total,
        "valid_fraction": round(n_valid / n_total, 6) if n_total else 0.0,
        "value_min": vmin,
        "value_max": vmax,
        "raw_sha256": raw_sha,
        "raw_bytes": raw_bytes,
    }
    geometry = {
        "product": scan.get("product") or "SCAN",
        "elevation_deg": round(float(scan.get("el", 0.0)), 4),
        "nrays": int(scan.get("nr", 0)),
        "nbins": int(scan.get("nb", 0)),
        "rstart_m": float(scan.get("r0", 0.0)),
        "rscale_m": float(scan.get("rs", 0.0)),
        "a1gate": int(scan.get("a1gate", 0)),
        "azimuth_reference": "startazA (legacy) / center(startazA,stopazA) available in processed arrays",
        "max_range_km": round((float(scan.get("r0", 0.0)) + int(scan.get("nb", 0))
                               * float(scan.get("rs", 0.0))) / 1000.0, 4),
    }
    entry = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "observation_id": obs_id,
        "timestamp_utc": ts,
        "timestamp_end_utc": scan.get("t_end_utc"),
        "source": source,
        "source_detail": source_detail or ("DWD Open Data sweep_vol" if source == "dwd" else source),
        "radar": {
            "radar_id": radar_id,
            "wmo": scan.get("wmo"),
            "node": scan.get("node"),
            "lat": round(float(scan.get("lat", 0.0)), 6),
            "lon": round(float(scan.get("lon", 0.0)), 6),
            "height_m": round(float(scan.get("h", 0.0)), 2),
        },
        "quantity": scan["q"],
        "quality": quality,
        "geometry": geometry,
        "validity_mask": {
            "definition": vsum["definition"],
            "shape": vsum["shape"],
            "n_valid": vsum["n_valid"],
            "n_total": vsum["n_total"],
            "valid_fraction": vsum["valid_fraction"],
            "packbits_sha256": vsum["packbits_sha256"],
            "storage_ref": rel_processed,
        },
        "files": {
            "raw_ref": rel_raw,
            "raw_url": raw_url,
            "processed_ref": rel_processed,
            "raw_sha256": raw_sha,
            "raw_bytes": raw_bytes,
        },
        "license": lic,
        "created_at": created_at or now_iso(),
    }
    return entry


def validate_observation_manifest(entry, schema=None):
    """Validate one observation manifest entry against archive_manifest_v1."""
    schema = schema or labels_mod.load_json(labels_mod.ARCHIVE_MANIFEST_PATH)
    errors = []
    if not isinstance(entry, dict):
        return ["manifest entry must be an object"]
    for f in schema["required_fields"]:
        if f not in entry:
            errors.append("missing required field: %s" % f)
    if errors:
        return errors
    if entry.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
        errors.append("schema_version must be %s" % ARCHIVE_SCHEMA_VERSION)
    for f in ("timestamp_utc", "timestamp_end_utc"):
        if entry.get(f) is not None:
            try:
                _parse_iso_z(entry[f])
            except ValueError as exc:
                errors.append("%s: %s" % (f, exc))
    if not isinstance(entry.get("radar"), dict):
        errors.append("radar must be an object")
    else:
        for k in ("radar_id", "lat", "lon", "height_m"):
            if k not in entry["radar"]:
                errors.append("radar.%s missing" % k)
    for section in ("quality", "geometry", "validity_mask", "files", "license"):
        if not isinstance(entry.get(section), dict):
            errors.append("%s must be an object" % section)
    if not str(entry.get("observation_id", "")).startswith(
            "%s:" % str(entry.get("source", "")).lower()):
        errors.append("observation_id must start with '<source>:'")
    vm = entry.get("validity_mask")
    if isinstance(vm, dict):
        if "packbits_sha256" not in vm or "storage_ref" not in vm:
            errors.append("validity_mask needs packbits_sha256 and storage_ref")
        try:
            nv = int(vm.get("n_valid", 0))
            nt = int(vm.get("n_total", 0)) if "n_total" in vm else None
            frac = float(vm.get("valid_fraction", 0.0))
            if frac < 0.0 or frac > 1.0:
                errors.append("validity_mask.valid_fraction out of [0,1]")
            if nt is not None and nt > 0 and abs(nv / nt - frac) > 1e-4:
                errors.append("validity_mask.valid_fraction inconsistent with n_valid/n_total")
        except (TypeError, ValueError):
            errors.append("validity_mask counts invalid")
    lic = entry.get("license")
    if isinstance(lic, dict):
        for k in ("name", "attribution", "source_url", "retrieved_at_utc"):
            if k not in lic:
                errors.append("license.%s missing" % k)
    files = entry.get("files")
    if isinstance(files, dict):
        for k in ("raw_ref", "processed_ref", "raw_sha256", "raw_bytes"):
            if k not in files:
                errors.append("files.%s missing" % k)
    return errors


def write_manifest_entry(path, entry):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    return str(p)


def archive_layout_doc():
    return {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "stored_parts": list(STORED_PARTS),
        "layout": dict(ARCHIVE_LAYOUT),
        "git_ignore": GIT_IGNORED_ARCHIVE_PREFIX,
        "note": "raw and processed arrays are never committed to Git; manifests/labels/features are small JSON(L).",
    }
