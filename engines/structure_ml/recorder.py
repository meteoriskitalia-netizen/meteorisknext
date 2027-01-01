# -*- coding: utf-8 -*-
"""DWD recorder for structure_ml (DWD 48 h window, 5 min XML; B2A fix).

What it does on each run:
  1. reads DWD `mesocyclones/` listing (last ~48 h) and fetches only the XML
     files newer than recorder_state.json `last_meso_file`;
  2. parses every XML with a namespace-safe, error-reporting parser
     (`parse_meso_document` / `parse_meso_xml`): real DWD XML has
     `<elevation site="mem" units="deg">1.5,4.5</elevation>` and can contain
     several `<event>` elements, XML namespaces, missing optional fields,
     valid empty documents (no event) or malformed/truncated payloads;
  3. preserves the original XML bytes of non-empty files (and any malformed
     payload) under data/structure_ml/meso_xml/YYYY/MM/ and records parse or
     fetch errors in data/structure_ml/recorder_errors.jsonl (nothing is
     swallowed silently);
  4. for each new event (max --max-events per run) downloads the matching
     DWD `sweep_vol_z` (DBZH) + `sweep_vol_v` (VRADH) volume slices, extracts
     >=35 dBZ 2D cells with the verified ODIM prototype logic, appends them
     to data/structure_ml/events/YYYY-MM.jsonl and writes a small per-event
     manifest with radar/quality metadata (no raw HDF5 volume in git);
  5. advances `last_meso_file` only across files that were fetched, parsed
     and whose events are resolved (processed or permanently failed). A
     transient failure is retried on the next run (up to --max-attempts),
     never marked as processed and never advances the state past it.

LABEL SEMANTICS (B2A, unchanged rule, now explicit in every row)
  `label=1` means "cell whose border is nearest to the DWD mesocyclone XML
  point, within 5 km" (1 positive per event). It is an L0 automatic pattern
  derived from a DWD operational detection, NOT a confirmed supercell and NOT
  a measured rotation. Each row carries label_source / label_level /
  label_timestamp_utc / event_id / dwd_event_id so the provenance is explicit.
  `parse_meso_xml` no longer crashes: it returns the events actually parsed,
  with per-document errors in the returned metadata.

DWD Open Data (radar): free/open access, attribution required, CC BY 4.0 on
spatial data services (see docs/MOTORE_B_RADAR_ARCHIVE.md). ORD 24 h is the next source
to add (not implemented in B2A).
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
DWD = "https://opendata.dwd.de/weather/radar"
UA = {"User-Agent": "MeteoRisk-Learn/meteorisknext (non-commercial research; DWD open data)"}
MESO_URL = DWD + "/mesocyclones/"
LABEL_LEVEL = "L0"
LABEL_SOURCE = "dwd_mesocyclone_xml_point_rule_5km"
LABEL_SEMANTICS = ("proximity_to_dwd_mesocyclone_point_within_5km_"
                   "not_rotation_measured")
RECORDER_SCHEMA = "structure_ml_recorder_state_v2"
MESO_XML_RE = re.compile(r"^meso_(\d{8})_(\d{4})\.xml$")
MANDATORY_FIELDS = ("time", "lat", "lon")
OPTIONAL_NUMERIC_FIELDS = (
    ("shear_mean", "mesocyclone_shear_mean"),
    ("shear_max", "mesocyclone_shear_max"),
    ("momentum_mean", "mesocyclone_momentum_mean"),
    ("momentum_max", "mesocyclone_momentum_max"),
    ("diameter_km", "mesocyclone_diameter"),
    ("diameter_equivalent_km", "mesocyclone_diameter_equivalent"),
    ("top_km", "mesocyclone_top"),
    ("base_km", "mesocyclone_base"),
    ("echotop_km", "mesocyclone_echotop"),
    ("vil", "mesocyclone_vil"),
    ("shear_vectors", "mesocyclone_shear_vectors"),
    ("shear_features", "mesocyclone_shear_features"),
    ("mean_dbz", "mean_dbz"),
    ("max_dbz", "max_dbz"),
    ("velocity_max", "mesocyclone_velocity_max"),
    ("rotmax", "mesocyclone_velocity_rotational_max"),
    ("rotmean", "mesocyclone_velocity_rotational_mean"),
    ("rotmax_ground", "mesocyclone_velocity_rotational_max_closest_to_ground"),
    ("intensity", "meso_intensity"),
)


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def http_get(url, timeout=30, retries=2):
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last = exc
    raise RuntimeError("GET failed %s: %r" % (url, last))


def list_links(url, pattern):
    html = http_get(url).decode("utf-8", "replace")
    return sorted(set(re.findall(pattern, html)))


# ---------------------------------------------------------------------------
# DWD mesocyclones XML parser (namespace-safe, error-reporting)
# ---------------------------------------------------------------------------
class MesoXMLError(ValueError):
    """Raised only when strict parsing is requested (raise_on_error=True)."""


def _local(tag):
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _children(elem, name):
    return [c for c in list(elem) if _local(c.tag) == name]


def _find_path(elem, names):
    cur = [elem]
    for nm in names:
        nxt = []
        for c in cur:
            nxt.extend(_children(c, nm))
        cur = nxt
        if not cur:
            return []
    return cur


def _first_text(elem, names):
    for node in _find_path(elem, names):
        if node.text is not None and node.text.strip() != "":
            return node.text.strip()
    return None


def _iter_local(elem, name):
    return [n for n in elem.iter() if _local(n.tag) == name]


def _attr_local(elem, name):
    for k, v in elem.attrib.items():
        if _local(k).lower() == name.lower():
            return v
    return None


def _to_float(text, field, errors, event_ref):
    if text is None:
        return None
    s = str(text).strip()
    if s == "":
        return None
    try:
        val = float(s)
    except (TypeError, ValueError):
        errors.append({"code": "bad_number", "field": field, "value": s,
                       "event_ref": event_ref})
        return None
    if val != val or val in (float("inf"), float("-inf")):
        errors.append({"code": "bad_number", "field": field, "value": s,
                       "event_ref": event_ref})
        return None
    return val


def _parse_elevations(ev, errors, event_ref):
    """Return (elevations_map, sites, first_elev_text, first_site)."""
    elev_map = {}
    sites = []
    first_text = None
    for el in _iter_local(ev, "elevation"):
        site = (_attr_local(el, "site") or "").strip().lower()
        txt = (el.text or "").strip()
        if first_text is None and txt:
            first_text = txt
        if not site:
            errors.append({"code": "missing_elevation_site", "event_ref": event_ref,
                           "value": txt})
            continue
        vals = []
        for tok in txt.replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                vals.append(float(tok))
            except ValueError:
                errors.append({"code": "bad_elevation_value", "site": site,
                               "value": tok, "event_ref": event_ref})
        if site not in elev_map:
            elev_map[site] = []
            sites.append(site)
        elev_map[site].extend(vals)
    return elev_map, sites, first_text


def _parse_event(ev, idx, fname):
    errors = []
    ev_ref = {"file": fname, "index": idx, "dwd_id": _attr_local(ev, "ID")}
    ref_short = "%s#%d" % (fname, idx)

    tm = _first_text(ev, ["time"])
    lat_txt = _first_text(ev, ["location", "area", "ellipse", "moving-point", "latitude"])
    if lat_txt is None:
        lat_txt = _first_text(ev, ["moving-point", "latitude"])
    lon_txt = _first_text(ev, ["location", "area", "ellipse", "moving-point", "longitude"])
    if lon_txt is None:
        lon_txt = _first_text(ev, ["moving-point", "longitude"])

    missing = [name for name, val in (("time", tm), ("lat", lat_txt), ("lon", lon_txt))
               if val is None]
    if tm is not None:
        try:
            dt.datetime.strptime(tm, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            errors.append({"code": "bad_time", "value": tm, "event_ref": ref_short})
            missing.append("time")
            tm = None
    lat = _to_float(lat_txt, "lat", errors, ref_short)
    lon = _to_float(lon_txt, "lon", errors, ref_short)
    if lat is not None and not (-90.0 <= lat <= 90.0):
        errors.append({"code": "out_of_range", "field": "lat", "value": lat,
                       "event_ref": ref_short})
        lat = None
        missing.append("lat")
    if lon is not None and not (-180.0 <= lon <= 180.0):
        errors.append({"code": "out_of_range", "field": "lon", "value": lon,
                       "event_ref": ref_short})
        lon = None
        missing.append("lon")
    if missing:
        errors.append({"code": "event_skipped_missing_fields",
                       "missing": sorted(set(missing)), "event_ref": ref_short})
        return None, errors

    elev_map, sites, first_elev_text = _parse_elevations(ev, errors, ref_short)
    if not sites:
        errors.append({"code": "missing_elevations", "event_ref": ref_short})

    missing_optional = []
    out = {
        "file": fname,
        "id": _attr_local(ev, "ID"),
        "time": tm,
        "lat": lat,
        "lon": lon,
        "site": sites[0] if sites else None,
        "sites": sites,
        "elevations": elev_map,
        "elev": first_elev_text,
    }
    for key, xml_name in OPTIONAL_NUMERIC_FIELDS:
        raw = _first_text(ev, [xml_name])
        if raw is None:
            # fall back to a document-order search for the local name
            nodes = _iter_local(ev, xml_name)
            raw = nodes[0].text.strip() if nodes and nodes[0].text else None
        if raw is None and key == "speed":
            raw = None
        val = _to_float(raw, key, errors, ref_short)
        out[key] = val
        if raw is None:
            missing_optional.append(key)
    speed_txt = _first_text(ev, ["polar_motion", "speed"])
    if speed_txt is None:
        nodes = _iter_local(ev, "speed")
        speed_txt = nodes[0].text.strip() if nodes and nodes[0].text else None
    out["speed"] = _to_float(speed_txt, "speed", errors, ref_short)
    if speed_txt is None:
        missing_optional.append("speed")
    major = _first_text(ev, ["major_axis"])
    if major is None:
        nodes = _iter_local(ev, "major_axis")
        major = nodes[0].text.strip() if nodes and nodes[0].text else None
    minor = _first_text(ev, ["minor_axis"])
    if minor is None:
        nodes = _iter_local(ev, "minor_axis")
        minor = nodes[0].text.strip() if nodes and nodes[0].text else None
    out["major_axis_km"] = _to_float(major, "major_axis_km", errors, ref_short)
    out["minor_axis_km"] = _to_float(minor, "minor_axis_km", errors, ref_short)
    out["missing_optional_fields"] = sorted(missing_optional)
    return out, errors


def parse_meso_document(xml_bytes, fname=""):
    """Parse one DWD mesocyclones XML payload without ever raising.

    Returns a dict:
      {file, bytes, sha256, events: [...], errors: [...], n_events,
       empty: bool, has_events: bool, root: str|None}
    `empty` is True for a valid XML document with no <event> (DWD publishes
    an empty `nowcast-data` with only <radar-stations> every 5 min). Malformed
    or empty-byte payloads produce an `errors` entry (`malformed_xml` or
    `empty_file`) and zero events; the caller decides how to log/retry them.
    """
    body = xml_bytes if isinstance(xml_bytes, (bytes, bytearray)) else (
        str(xml_bytes).encode("utf-8") if xml_bytes is not None else b"")
    body = bytes(body)
    doc = {
        "file": fname,
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "events": [],
        "errors": [],
        "n_events": 0,
        "empty": True,
        "has_events": False,
        "root": None,
    }
    if len(body.strip()) == 0:
        doc["errors"].append({"code": "empty_file", "file": fname})
        return doc
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        doc["errors"].append({"code": "malformed_xml", "file": fname,
                              "detail": str(exc)})
        return doc
    doc["root"] = _local(root.tag)
    if doc["root"] != "nowcast-data":
        doc["errors"].append({"code": "unexpected_root", "file": fname,
                              "detail": doc["root"]})
    event_nodes = [n for n in root.iter() if _local(n.tag) == "event"]
    for idx, ev in enumerate(event_nodes):
        parsed, errs = _parse_event(ev, idx, fname)
        doc["errors"].extend(errs)
        if parsed is not None:
            doc["events"].append(parsed)
    doc["n_events"] = len(doc["events"])
    doc["has_events"] = doc["n_events"] > 0
    doc["empty"] = doc["n_events"] == 0
    return doc


def parse_meso_xml(xml_bytes, fname="", errors=None, raise_on_error=False):
    """Return the list of parsed events for one DWD XML payload.

    Backwards-compatible signature `(xml_bytes, fname)`. `errors` (list, opt.)
    receives every parse/validation error dict. With `raise_on_error=True` a
    malformed/empty-byte document raises `MesoXMLError` after errors are
    recorded; default is lenient (returns [] and records the error).
    """
    doc = parse_meso_document(xml_bytes, fname)
    if errors is not None:
        errors.extend(doc["errors"])
    if raise_on_error and any(e.get("code") in ("malformed_xml", "empty_file")
                              for e in doc["errors"]):
        raise MesoXMLError("; ".join("%s: %s" % (e.get("code"), e.get("detail", e.get("file")))
                                     for e in doc["errors"]))
    return doc["events"]


# ---------------------------------------------------------------------------
# Volume plan + event processing
# ---------------------------------------------------------------------------
def make_volume_plan(site, event_dt):
    """Return {prod: [(filename, dt)]} selected for the event window."""
    start = event_dt - dt.timedelta(minutes=8)
    end = event_dt + dt.timedelta(seconds=45)
    out = {}
    for prod, var in (("sweep_vol_z", "dbzh"), ("sweep_vol_v", "vradh")):
        base = "%s/sites/%s/%s/hdf5/filter_simple/" % (DWD, prod, site)
        names = list_links(base, r'href="([^"]*sweeph5onem_%s_[^"]*)"' % var)
        sel = []
        for name in names:
            m = re.search(r"_(\d{2})-(\d{16})-" + re.escape(site) + r"-", name)
            if not m:
                continue
            ts16 = m.group(2)
            try:
                t = dt.datetime.strptime(ts16[:14], "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
            except ValueError:
                continue
            if start <= t <= end:
                sel.append((t, name))
        sel.sort()
        groups = []
        for item in sel:
            if not groups or (item[0] - groups[-1][-1][0]).total_seconds() > 90:
                groups.append([item])
            else:
                groups[-1].append(item)
        out[prod] = {"base": base, "items": groups[-1] if groups else []}
    return out


def event_key_for(ev):
    """Canonical per-observation key: `dwd-<site>-<YYYYMMDDTHHMMSSZ>-<loc6>`.

    DWD XML `ID` is NOT persistent (measured 2026-12-31: the same ID is reused
    for different events and consecutive detections of the same cell change
    ID). The key is therefore built from time + site + rounded location, not
    from the DWD ID. The location suffix is required because one real XML
    (meso_20261231_1400.xml) contains TWO events with the same time and site
    ~28 km apart (IDs 2 and 4, both eis at 14:00). The key identifies the
    DETECTION (observation); contiguous detections are then grouped into
    persistent independent events by engines/structure_ml/events.py.
    """
    tm = ev.get("time") or "unknown"
    compact = tm.replace("-", "").replace(":", "")
    if not compact.endswith("Z"):
        compact += "Z"
    site = ev.get("site") or "unknown"
    loc = "%.4f|%.4f" % (float(ev.get("lat", 0.0)), float(ev.get("lon", 0.0)))
    loc_h = hashlib.sha1(loc.encode("ascii")).hexdigest()[:6]
    return "dwd-%s-%s-%s" % (site, compact, loc_h)


def _xml_raw_subdir(fname):
    m = MESO_XML_RE.match(Path(fname).name)
    if m:
        return "%s/%s" % (m.group(1)[:4], m.group(1)[4:6])
    return "unknown"


def save_raw_xml(root, fname, body):
    """Persist original XML bytes (only non-empty payloads). Returns relpath+sha."""
    if isinstance(body, str):
        body = body.encode("utf-8")
    else:
        body = bytes(body)
    safe = Path(fname).name
    rel = Path("data") / "structure_ml" / "meso_xml" / _xml_raw_subdir(safe) / safe
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.read_bytes() != body:
        p.write_bytes(body)
    return {"path": str(rel).replace("\\", "/"), "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest()}


def _append_error_log(root, entries):
    if not entries:
        return
    p = Path(root) / "data" / "structure_ml" / "recorder_errors.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        for e in entries:
            fh.write(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n")


def _archive_stage_dir():
    stage = (os.environ.get("STRUCTURE_ARCHIVE_STAGE") or "").strip()
    return Path(stage) if stage else None


def process_event(root, ev, max_files_per_prod=12, timeout=30):
    """Download event volume slices (DBZH + VRADH), extract cells, expect
    Doppler weak L0 labels, append rows/labels/features and event manifest.

    Raw HDF5 volumes are NEVER written on main: when STRUCTURE_ARCHIVE_STAGE is
    set they are copied into `volumes/YYYY/MM/DD/<event_key>/` (out-of-git stage
    pushed to the orphan branch by engines.structure_ml.archive_branch) together
    with archive.py observation manifests. The repo keeps compact JSON only.
    Returns (inserted_count, status); status grammar is unchanged.
    """
    from engines.structure_ml import odim, archive, doppler_metrics, weak_labels

    site = ev.get("site")
    if not site:
        return 0, "missing_site"
    event_dt = dt.datetime.strptime(ev["time"], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)
    plan = make_volume_plan(site, event_dt)
    z_items = plan["sweep_vol_z"]["items"][:max_files_per_prod]
    v_items = plan["sweep_vol_v"]["items"][:max_files_per_prod]
    if not z_items:
        return 0, "no_sweep_vol_z_in_window"
    jobs = [(plan["sweep_vol_z"]["base"] + name, name, "dbzh") for _, name in z_items]
    jobs += [(plan["sweep_vol_v"]["base"] + name, name, "vradh") for _, name in v_items]
    z_names = {name for _, name in z_items}
    key = event_key_for(ev)
    safe_key = re.sub(r"[^A-Za-z0-9_.-]", "_", key)
    event_day = event_dt.strftime("%Y-%m-%d")
    stage = _archive_stage_dir()
    cfg = weak_labels._load_label_config()
    cells_cfg = cfg.get("cells", {})
    manifest = {
        "schema": "structure_ml_event_manifest_v1",
        "event_key": key,
        "dwd_event_id": ev.get("id"),
        "event_time_utc": ev["time"],
        "source": "DWD Open Data (CC BY 4.0)",
        "site": site,
        "sites": ev.get("sites") or [site],
        "event_point": {"lat": ev["lat"], "lon": ev["lon"]},
        "label": {"level": LABEL_LEVEL, "source": LABEL_SOURCE,
                  "semantics": LABEL_SEMANTICS},
        "files": [],
        "scan_summary": {"dbzh": {}, "vradh": {}},
        "status": None,
    }
    total_bytes = 0
    doppler_doc = None
    doppler_summary = {"status": "not_attempted"}
    archive_info = {"stage": str(stage) if stage else None, "archived_files": 0,
                    "reason": None if stage else "archive_stage_not_configured"}
    with tempfile.TemporaryDirectory(prefix="structure_ml_") as td:
        td = Path(td)

        def dl(job):
            url, name, kind = job
            data = http_get(url, timeout=timeout, retries=1)
            (td / name).write_bytes(data)
            return {"name": name, "kind": kind, "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest()}

        file_meta = []
        with cf.ThreadPoolExecutor(max_workers=10) as ex:
            for meta in ex.map(dl, jobs):
                file_meta.append(meta)
                total_bytes += meta["bytes"]
        manifest["files"] = sorted(file_meta, key=lambda m: (m["kind"], m["name"]))
        zscans, vscans = [], []
        for p in sorted(td.iterdir()):
            try:
                sc = odim.load_scan(str(p))
            except Exception as exc:
                manifest.setdefault("decode_errors", []).append(
                    {"file": p.name, "error": repr(exc)})
                continue
            (zscans if p.name in z_names else vscans).append(sc)
        zscans.sort(key=lambda s: (odim.sec(s["t"]), s["el"]))
        vscans.sort(key=lambda s: (odim.sec(s["t"]), s["el"]))
        manifest["scan_summary"] = {
            "dbzh": _summarize_scans([odim.scan_metadata(s) for s in zscans]),
            "vradh": _summarize_scans([odim.scan_metadata(s) for s in vscans]),
        }
        manifest["observations_manifest_note"] = (
            "per-observation archive manifests (quality/geometry/validity mask) are "
            "produced by engines.structure_ml.archive in the out-of-git radar archive; "
            "this compact summary is what the Git repo keeps")
        if not zscans:
            manifest["status"] = "no_decodable_z_scans"
            _write_event_manifest(root, key, manifest)
            return 0, "no_decodable_z_scans"
        cells = odim.volume_cells(
            zscans, ev["lat"], ev["lon"],
            thr=float(cells_cfg.get("min_dbz", 35.0)),
            min_area=float(cells_cfg.get("min_area_km2", 3.0)),
            step_km=float(cells_cfg.get("step_km", 0.5)))
        # --- archive raw volumes + observation manifests to the out-of-git stage
        if stage is not None:
            try:
                vdir = stage / "volumes" / event_dt.strftime("%Y/%m/%d") / safe_key
                vdir.mkdir(parents=True, exist_ok=True)
                obs_manifests = []
                for p in sorted(td.iterdir()):
                    (vdir / p.name).write_bytes(p.read_bytes())
                    archive_info["archived_files"] += 1
                    try:
                        entry = archive.observation_manifest_from_file(
                            str(p), source="dwd",
                            source_detail="DWD Open Data sweep_vol_z/sweep_vol_v")
                        entry["event_key"] = key
                        obs_manifests.append(entry)
                    except Exception as exc:
                        obs_manifests.append({"file": p.name, "error": repr(exc)})
                mdir = stage / "manifests" / event_dt.strftime("%Y/%m/%d")
                mdir.mkdir(parents=True, exist_ok=True)
                mpath = mdir / (safe_key + ".json")
                mpath.write_text(json.dumps({
                    "schema": "structure_ml_event_archive_manifests_v1",
                    "event_key": key, "event_time_utc": ev["time"], "site": site,
                    "source": "Deutscher Wetterdienst (DWD) Open Data, CC BY 4.0",
                    "observations": obs_manifests}, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
                archive_info["manifest_path"] = str(
                    mpath.relative_to(stage)).replace("\\", "/")
                archive_info["volumes_path"] = str(
                    vdir.relative_to(stage)).replace("\\", "/")
            except Exception as exc:
                archive_info["reason"] = "archive_stage_error:%r" % (exc,)
        # --- Doppler per-cell metrics on the lowest elevations (real VRADH)
        try:
            doppler_doc = doppler_metrics.extract_cell_doppler_metrics(
                zscans, vscans, ev["lat"], ev["lon"], cells=cells,
                label_config=cfg)
            doppler_summary = {
                "status": "ok",
                "n_cells": len(doppler_doc["cells"]),
                "n_scans_processed": len(doppler_doc["scans"]),
                "n_scans_available": len(vscans),
                "parameters": doppler_doc["parameters"],
                "scans": [{k: s.get(k) for k in (
                    "elevation_deg", "valid_time_utc", "dealias_status",
                    "dealias_regions", "dealias_folded_gates",
                    "dealias_unresolved_gates", "valid_fraction_scan",
                    "thresholds")} for s in doppler_doc["scans"]],
            }
        except Exception as exc:
            doppler_doc = None
            doppler_summary = {"status": "error", "error": repr(exc)}

    manifest.update({
        "doppler": doppler_summary,
        "archive": archive_info,
    })
    manifest["cells"] = {
        "n": len(cells),
        "n_positive": int(sum(int(c.get("label", 0)) for c in cells)),
        "rule": {"min_dbz": float(cells_cfg.get("min_dbz", 35.0)),
                 "min_area_km2": float(cells_cfg.get("min_area_km2", 3.0)),
                 "label_radius_km": 5.0,
                 "positive_semantics": LABEL_SEMANTICS},
    }
    manifest["status"] = ("ok:%d_cells" % len(cells)) if cells else "no_cells_ge35dbz"
    manifest["total_bytes_downloaded"] = total_bytes
    if not cells:
        _write_event_manifest(root, key, manifest)
        return 0, "no_cells_ge35dbz"

    cluster_ctx, _cluster_rep = weak_labels.build_cluster_context(root, ev)
    cinfo = cluster_ctx.get(key) or {
        "event_id": key, "n_observations": 1,
        "first_seen_utc": ev["time"] + "Z" if not ev["time"].endswith("Z") else ev["time"],
        "last_seen_utc": ev["time"] + "Z" if not ev["time"].endswith("Z") else ev["time"],
        "sites": ev.get("sites") or [site],
    }
    ts = now_iso()
    rows = []
    for c in cells:
        r = dict(c)
        r.update({
            "event": key,
            "event_id": key,
            "independent_event_id": cinfo.get("event_id"),
            "dwd_event_id": ev.get("id"),
            "site": site,
            "event_time": ev["time"],
            "origin": "recorded_dwd_event",
            "source": "DWD Open Data sweep_vol_z/sweep_vol_v + mesocyclones XML",
            "label_source": LABEL_SOURCE,
            "label_level": LABEL_LEVEL,
            "label_semantics": LABEL_SEMANTICS,
            "label_timestamp_utc": ts,
            "radar_site": site,
        })
        rows.append(r)
    day = event_dt.strftime("%Y-%m")
    out_dir = Path(root) / "data" / "structure_ml" / "events"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / (day + ".jsonl"), "a", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    # --- weak L0 labels (ontology_v1, label_schema_v1) + Doppler feature rows
    labels_summary = {"status": "not_attempted"}
    try:
        event_meta = {
            "event_key": key, "event_time_utc": ev["time"], "site": site,
            "event_lat": ev["lat"], "event_lon": ev["lon"],
        }
        scan_info = (doppler_doc["scans"][0] if doppler_doc and doppler_doc.get("scans")
                     else {})
        lab = weak_labels.build_weak_labels_for_event(
            rows, doppler_doc, event_meta, cinfo, cfg=cfg, scan_info=scan_info)
        lab_dir = Path(root) / "data" / "structure_ml" / "labels"
        n_added = weak_labels.append_jsonl_dedup(
            lab_dir / (day + ".jsonl"), lab["records"], id_field="label_id")
        labels_summary = {
            "status": "ok",
            "schema": lab["schema"],
            "method": lab["method"],
            "label_config_version": lab["label_config_version"],
            "n_records": len(lab["records"]),
            "n_added": n_added,
            "class_counts": lab["class_counts"],
            "file": str((lab_dir / (day + ".jsonl")).relative_to(Path(root))).replace("\\", "/"),
            "schema_validation": lab["schema_validation"],
        }
        if doppler_doc is not None:
            feat_dir = Path(root) / "data" / "structure_ml" / "features"
            weak_labels.append_doppler_features(
                feat_dir / ("doppler_cells_" + day + ".jsonl"), key, doppler_doc)
            weak_labels.append_scan_calibration(
                Path(root) / "data" / "structure_ml" / "calibration" / ("scans_" + day + ".jsonl"),
                key, doppler_doc, site=site)
    except Exception as exc:
        labels_summary = {"status": "error", "error": repr(exc)}
    manifest["weak_labels"] = labels_summary
    manifest["independent_event"] = {
        "event_id": cinfo.get("event_id"), "n_observations": cinfo.get("n_observations"),
        "first_seen_utc": cinfo.get("first_seen_utc"),
        "last_seen_utc": cinfo.get("last_seen_utc"), "sites": cinfo.get("sites"),
    }
    _write_event_manifest(root, key, manifest)
    return len(rows), "ok:%d_cells_%d_bytes" % (len(rows), total_bytes)


def _summarize_scans(metas):
    """Compact JSON-safe summary of decoded scans (keeps manifest small)."""
    if not metas:
        return {"n_scans": 0}
    def _vals(k):
        return [m[k] for m in metas if m.get(k) is not None]
    def _range(k):
        v = _vals(k)
        return [min(v), max(v)] if v else None
    vf = _vals("valid_fraction")
    ts0 = sorted(t for t in _vals("timestamp_start_utc"))
    ts1 = sorted(t for t in _vals("timestamp_end_utc"))
    return {
        "n_scans": len(metas),
        "quantities": sorted(set(_vals("quantity"))),
        "elevations_deg": sorted(set(round(x, 4) for x in _vals("elevation_deg"))),
        "nrays": sorted(set(_vals("nrays"))),
        "nbins": sorted(set(_vals("nbins"))),
        "rstart_m": sorted(set(_vals("rstart_m"))),
        "rscale_m": sorted(set(_vals("rscale_m"))),
        "gain": sorted(set(_vals("gain"))),
        "offset": sorted(set(_vals("offset"))),
        "nodata": sorted(set(_vals("nodata"))),
        "undetect": sorted(set(_vals("undetect"))),
        "nyquist": sorted(set(_vals("nyquist"))),
        "nyquist_source": sorted(set(_vals("nyquist_source"))),
        "valid_fraction_min_max": [min(vf), max(vf)] if vf else None,
        "n_valid_total": int(sum(_vals("n_valid"))),
        "value_min": min(_vals("value_min")) if _vals("value_min") else None,
        "value_max": max(_vals("value_max")) if _vals("value_max") else None,
        "timestamp_start_utc": ts0[0] if ts0 else None,
        "timestamp_end_utc": ts1[-1] if ts1 else None,
        "products": sorted(set(_vals("product"))),
    }


def _write_event_manifest(root, key, manifest):
    d = Path(root) / "data" / "structure_ml" / "events" / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key)
    (d / (safe + ".json")).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Recorder main loop (state + error handling)
# ---------------------------------------------------------------------------
def _load_state(state_path):
    state = {
        "schema": RECORDER_SCHEMA,
        "last_meso_file": None,
        "processed_events": [],
        "failed_events": [],
        "event_attempts": {},
        "file_attempts": {},
        "failed_files": [],
        "updated_at": None,
        "last_run": None,
    }
    if state_path.exists():
        try:
            doc = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                state.update(doc)
        except Exception:
            pass
    return state


def _save_state(state_path, state):
    state["schema"] = RECORDER_SCHEMA
    state["updated_at"] = now_iso()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def _fetch_one(args):
    fname, url = args
    try:
        return fname, http_get(url, retries=1), None
    except Exception as exc:
        return fname, None, repr(exc)


def main(argv=None):
    ap = argparse.ArgumentParser(description="DWD mesocyclones + volume recorder for structure_ml")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--max-events", type=int, default=2, help="max new events processed per run")
    ap.add_argument("--max-files-per-prod", type=int, default=12)
    ap.add_argument("--max-attempts", type=int, default=3,
                    help="retry a transient fetch/parse/process failure up to N runs")
    ap.add_argument("--archive-stage", default=None,
                    help="out-of-git stage dir for raw volumes + archive manifests "
                         "(pushed to orphan branch; never on main)")
    ap.add_argument("--soft-fail", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    if args.archive_stage:
        os.environ["STRUCTURE_ARCHIVE_STAGE"] = str(Path(args.archive_stage).resolve())
    return run_recorder(root, max_events=args.max_events,
                        max_files_per_prod=args.max_files_per_prod,
                        max_attempts=args.max_attempts, soft_fail=args.soft_fail)


def run_recorder(root, max_events=2, max_files_per_prod=12, max_attempts=3, soft_fail=False,
                 files=None):
    root = Path(root)
    started = now_iso()
    errors_to_log = []
    state_path = root / "data" / "structure_ml" / "recorder_state.json"
    try:
        if files is None:
            files = list_links(MESO_URL, r'href="(meso_\d{8}_\d{4}\.xml)"')
        else:
            files = sorted(set(files))
    except Exception as exc:
        print("ERROR DWD mesocyclones listing:", repr(exc), flush=True)
        _append_error_log(root, [{"ts": now_iso(), "code": "listing_failed",
                                   "detail": repr(exc)}])
        return 0 if soft_fail else 2
    if not files:
        print("no meso XML files found; nothing to do", flush=True)
        return 0

    state = _load_state(state_path)
    latest = files[-1]
    if not state.get("last_meso_file"):
        state["last_meso_file"] = latest
        state["last_run"] = {"started_at": started, "finished_at": now_iso(),
                             "mode": "baseline_init", "listing_files": len(files)}
        _save_state(state_path, state)
        print("initialized baseline last_meso_file=%s (seed covers current 48h)" % latest,
              flush=True)
        return 0

    last = state["last_meso_file"]
    new_files = [f for f in files if f > last]
    print("meso listing=%d new_files=%d last=%s" % (len(files), len(new_files), last),
          flush=True)
    if not new_files:
        return 0

    processed = set(state.get("processed_events") or [])
    failed_events = set(state.get("failed_events") or [])
    event_attempts = dict(state.get("event_attempts") or {})
    file_attempts = dict(state.get("file_attempts") or {})
    failed_files = set(state.get("failed_files") or [])

    fetch_results = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for fname, body, err in ex.map(_fetch_one, [(f, MESO_URL + f) for f in new_files]):
            fetch_results[fname] = (body, err)

    stats = {"listing_files": len(files), "new_files": len(new_files),
             "fetched_ok": 0, "fetch_failed": 0, "xml_empty": 0, "xml_with_events": 0,
             "xml_parse_errors": 0, "raw_xml_saved": 0, "events_found": 0,
             "events_new": 0, "events_processed": 0, "events_no_cells": 0,
             "events_retryable_failed": 0, "events_permanently_failed": 0,
             "errors": 0}
    events_found = []          # list of (fname_index, ev)
    unresolved_in_file = {}    # fname -> list of event keys not resolved
    blocking_files = []        # files whose fetch/parse failed (retryable or permanent)

    for fname in new_files:
        body, err = fetch_results[fname]
        if body is None:
            stats["fetch_failed"] += 1
            file_attempts[fname] = int(file_attempts.get(fname, 0)) + 1
            errors_to_log.append({"ts": now_iso(), "code": "fetch_failed", "file": fname,
                                  "attempt": file_attempts[fname], "detail": err})
            if file_attempts[fname] >= max_attempts:
                failed_files.add(fname)
                errors_to_log.append({"ts": now_iso(), "code": "file_given_up",
                                      "file": fname, "attempts": file_attempts[fname]})
            else:
                blocking_files.append(fname)
            stats["errors"] += 1
            continue
        stats["fetched_ok"] += 1
        doc = parse_meso_document(body, fname)
        xml_errors = doc["errors"]
        if doc["has_events"] or xml_errors:
            saved = save_raw_xml(root, fname, body)
            stats["raw_xml_saved"] += 1
        if xml_errors:
            hard = [e for e in xml_errors
                    if e.get("code") in ("malformed_xml", "empty_file", "unexpected_root")]
            for e in xml_errors:
                e2 = dict(e)
                e2["ts"] = now_iso()
                errors_to_log.append(e2)
                stats["errors"] += 1
            stats["xml_parse_errors"] += len(xml_errors)
            if hard:
                file_attempts[fname] = int(file_attempts.get(fname, 0)) + 1
                if file_attempts[fname] >= max_attempts:
                    failed_files.add(fname)
                    errors_to_log.append({"ts": now_iso(), "code": "file_given_up",
                                          "file": fname, "attempts": file_attempts[fname]})
                else:
                    blocking_files.append(fname)
                continue
        if doc["has_events"]:
            stats["xml_with_events"] += 1
        else:
            stats["xml_empty"] += 1
        for ev in doc["events"]:
            key = event_key_for(ev)
            events_found.append((fname, key, ev))
            if key not in processed and key not in failed_events:
                if "%s|%s" % (ev["time"], ev["site"]) in processed:
                    # legacy state key from B1 recorder (time|site)
                    processed.add(key)
                    continue
                unresolved_in_file.setdefault(fname, []).append(key)
    stats["events_found"] = len(events_found)

    new_events = []
    seen_keys = set()
    for fname, key, ev in events_found:
        if key in processed or key in failed_events or key in seen_keys:
            continue
        seen_keys.add(key)
        new_events.append((key, ev))
    stats["events_new"] = len(new_events)
    print("events_found=%d new_events=%d" % (len(events_found), len(new_events)), flush=True)

    processed_now = 0
    for key, ev in new_events:
        if processed_now >= max_events:
            break
        try:
            n, status = process_event(root, ev, max_files_per_prod=max_files_per_prod)
        except Exception as exc:
            n, status = 0, "exception:%r" % (exc,)
        print("event", key, "->", status, flush=True)
        resolved = False
        if n > 0 or status == "no_cells_ge35dbz" or status == "missing_site":
            processed.add(key)
            event_attempts.pop(key, None)
            resolved = True
            if n > 0:
                stats["events_processed"] += 1
            else:
                stats["events_no_cells"] += 1
        elif status == "no_sweep_vol_z_in_window" or status == "no_decodable_z_scans" \
                or status.startswith("exception:"):
            attempts = int(event_attempts.get(key, 0)) + 1
            event_attempts[key] = attempts
            resolved = False
            errors_to_log.append({"ts": now_iso(), "code": "event_process_failed",
                                  "event": key, "status": status, "attempt": attempts})
            stats["errors"] += 1
            if attempts >= max_attempts:
                failed_events.add(key)
                resolved = True
                stats["events_permanently_failed"] += 1
                errors_to_log.append({"ts": now_iso(), "code": "event_given_up",
                                      "event": key, "attempts": attempts})
            else:
                stats["events_retryable_failed"] += 1
        else:
            # unknown non-success status: treat as transient, bounded retries
            attempts = int(event_attempts.get(key, 0)) + 1
            event_attempts[key] = attempts
            errors_to_log.append({"ts": now_iso(), "code": "event_process_unknown_status",
                                  "event": key, "status": status, "attempt": attempts})
            stats["errors"] += 1
            if attempts >= max_attempts:
                failed_events.add(key)
                resolved = True
                stats["events_permanently_failed"] += 1
            else:
                stats["events_retryable_failed"] += 1
        if resolved:
            processed_now += 1

    # Advance last_meso_file only up to the earliest blocking file.
    resolved_keys = processed | failed_events
    blockers = set(blocking_files)
    for fname, keys in unresolved_in_file.items():
        if any(k not in resolved_keys for k in keys):
            blockers.add(fname)
    if blockers:
        earliest = min(blockers)
        before = [f for f in new_files if f < earliest]
        if before:
            state["last_meso_file"] = before[-1]
        # else: keep previous last_meso_file (earliest new file is still blocking)
    else:
        state["last_meso_file"] = new_files[-1]

    # prune bounded state
    state["processed_events"] = sorted(processed)[-1000:]
    state["failed_events"] = sorted(failed_events)[-200:]
    state["event_attempts"] = {k: v for k, v in event_attempts.items()
                               if k not in processed and k not in failed_events}
    state["file_attempts"] = {k: v for k, v in file_attempts.items()
                              if k not in failed_files and k >= state["last_meso_file"]}
    state["failed_files"] = sorted(failed_files)[-200:]
    stats["finished_at"] = now_iso()
    stats["started_at"] = started
    stats["state_last_meso_file"] = state["last_meso_file"]
    state["last_run"] = stats
    _save_state(state_path, state)
    _append_error_log(root, errors_to_log)
    try:
        from engines.structure_ml import weak_labels as _wl
        rep, _ctx = _wl.write_independent_events_report(root)
        stats["independent_events"] = rep.get("n_independent_events")
        state["last_run"] = stats
        _save_state(state_path, state)
    except Exception as exc:  # never break recording on report failure
        print("WARN independent_events report failed:", repr(exc), flush=True)
    print("DONE processed=%d new=%d state_last=%s errors=%d" % (
        stats["events_processed"], stats["events_new"], state["last_meso_file"],
        stats["errors"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
