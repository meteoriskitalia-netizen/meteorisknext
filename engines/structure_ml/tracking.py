# -*- coding: utf-8 -*-
"""Base cell tracking for Motore B (revival).

Cells are the connected components extracted per event volume
(`odim.volume_cells`). This module links cells across consecutive recorded
observations into persistent tracks using an explicit spatial/temporal gate
(greedy nearest, same radar site, strictly increasing time). It does NOT
invent labels: it adds persistent identity used for temporal features and for
deriving persistence-related weak labels.

Parameters are operational design values (configurable); they are declared
in the output document and are NOT meteorological thresholds.
"""
import argparse
import datetime as dt
import json
import math
from pathlib import Path

DEFAULT_TRACK_PARAMS = {
    "max_dt_min": 15.0,
    "max_dist_km": 15.0,
    "status": "provisional_operational_design_value_to_validate_on_real_tracks",
}
SCHEMA = "motore_b_cell_tracks_v1"


def _parse_ts(value):
    s = str(value).strip()
    if s.endswith("Z"):
        s = s[:-1]
    return dt.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=dt.timezone.utc)


def _gc_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    x = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(x)))


def load_cell_rows(root):
    out = []
    ev_dir = Path(root) / "data" / "structure_ml" / "events"
    if not ev_dir.exists():
        return out
    for p in sorted(ev_dir.glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            ci = 0
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if "event" not in r or "lat" not in r or "lon" not in r:
                    continue
                r = dict(r)
                r["_row_index_in_file"] = ci
                out.append(r)
                ci += 1
    return out


def build_tracks(rows, params=None):
    p = dict(DEFAULT_TRACK_PARAMS)
    if params:
        p.update(params)
    max_dt = float(p["max_dt_min"])
    max_dist = float(p["max_dist_km"])
    ordered = []
    for i, r in enumerate(rows):
        try:
            t = _parse_ts(r.get("event_time") or r.get("event_time_utc"))
            lat = float(r["lat"])
            lon = float(r["lon"])
        except Exception:
            continue
        ordered.append((t, str(r.get("site") or r.get("radar_site") or "na"), lat,
                        lon, i, r))
    ordered.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    tracks = []
    by_site = {}
    cell_index = {}
    for t, site, lat, lon, idx, r in ordered:
        best = None
        best_d = None
        for tr in by_site.get(site, []):
            last = tr["_last"]
            dt_min = (t - last[0]).total_seconds() / 60.0
            if dt_min <= 0 or dt_min > max_dt:
                continue
            d = _gc_km(lat, lon, last[1], last[2])
            if d <= max_dist and (best_d is None or d < best_d):
                best, best_d = tr, d
        if best is None:
            tid = "trk-%s-%04d" % (site, len([x for x in tracks if x["site"] == site]) + 1)
            tr = {"track_id": tid, "site": site, "detections": [],
                  "_last": (t, lat, lon)}
            tracks.append(tr)
            by_site.setdefault(site, []).append(tr)
        else:
            tr = best
            tr["_last"] = (t, lat, lon)
        ev = str(r.get("event"))
        det = {
            "event": ev,
            "event_time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "lat": round(lat, 4), "lon": round(lon, 4),
            "max_dbz": r.get("max_dbz"), "area_km2": r.get("area_km2"),
            "independent_event_id": r.get("independent_event_id"),
            "link_distance_km": None if best_d is None else round(float(best_d), 3),
            "row_index": int(idx),
        }
        tr["detections"].append(det)
        if ev not in cell_index:
            cell_index[ev] = {}
        cell_index[ev][str(idx)] = tr["track_id"]

    out_tracks = []
    for tr in tracks:
        ds = tr["detections"]
        t0 = _parse_ts(ds[0]["event_time_utc"])
        t1 = _parse_ts(ds[-1]["event_time_utc"])
        out_tracks.append({
            "track_id": tr["track_id"],
            "site": tr["site"],
            "n_detections": len(ds),
            "first_seen_utc": ds[0]["event_time_utc"],
            "last_seen_utc": ds[-1]["event_time_utc"],
            "duration_min": round((t1 - t0).total_seconds() / 60.0, 2),
            "n_observations_events": len(set(d["event"] for d in ds)),
            "n_independent_events": len(set(d["independent_event_id"] for d in ds if d.get("independent_event_id"))),
            "max_dbz_max": max([d["max_dbz"] for d in ds if d.get("max_dbz") is not None] or [None]),
            "detections": ds,
            "cell_key": "%s#%d" % (ds[0]["event"], ds[0]["row_index"]),
            "_key_by_event": None,
        })
    return {
        "schema": SCHEMA,
        "parameters": p,
        "n_cells": len(ordered),
        "n_tracks": len(out_tracks),
        "n_tracks_multi_detection": int(sum(1 for t in out_tracks if t["n_detections"] > 1)),
        "tracks": out_tracks,
        "cell_index": cell_index,
    }


def write_tracks(root, rows=None, params=None):
    root = Path(root)
    if rows is None:
        rows = load_cell_rows(root)
    doc = build_tracks(rows, params=params)
    # lookup used by downstream code: (event, lat, lon rounded) -> track_id and n
    lookup = {}
    for tr in doc["tracks"]:
        for d in tr["detections"]:
            key = "%s|%.4f|%.4f" % (d["event"], float(d["lat"]), float(d["lon"]))
            lookup[key] = {"track_id": tr["track_id"],
                           "track_n_detections": tr["n_detections"],
                           "track_duration_min": tr["duration_min"]}
    doc["cell_lookup"] = lookup
    out_dir = root / "data" / "structure_ml" / "tracks"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "tracks_latest.json"
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return doc, p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Motore B base cell tracking")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--max-dt-min", type=float, default=DEFAULT_TRACK_PARAMS["max_dt_min"])
    ap.add_argument("--max-dist-km", type=float, default=DEFAULT_TRACK_PARAMS["max_dist_km"])
    args = ap.parse_args(argv)
    doc, p = write_tracks(args.root, params={"max_dt_min": args.max_dt_min,
                                            "max_dist_km": args.max_dist_km})
    print("tracks: %d cells -> %d tracks (%d multi-detection) -> %s" % (
        doc["n_cells"], doc["n_tracks"], doc["n_tracks_multi_detection"], p))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
