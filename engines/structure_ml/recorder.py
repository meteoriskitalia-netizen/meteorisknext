# -*- coding: utf-8 -*-
"""Lightweight DWD recorder for structure_ml (DWD 48 h window, 5 min).

What it does on each run:
  1. reads DWD `mesocyclones/` listing (last ~48 h) and fetches only the new
     XML files since recorder_state.json `last_meso_file`;
  2. parses non-empty mesocyclone events (time, lat/lon, site, shear/rotation);
  3. for each new event (max --max-events per run) downloads the matching
     DWD `sweep_vol_z` + `sweep_vol_v` volume slices, extracts >=35 dBZ 2D
     cells with the verified ODIM prototype logic and appends them (with the
     operational DWD event label) to data/structure_ml/events/YYYY-MM.jsonl;
  4. advances the state file so nothing is processed twice.

First run (no state): initialises the baseline to the latest listing file
(the 108-cell compact seed already covers the current 48 h demo window).
ORD 24 h (MeteoGate/S3) is the next source to add; DWD is fully supported.
NOAA/OPERA/DWD attribution: DWD Open Data (radar), free/open access terms.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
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


def parse_meso_xml(xml_bytes, fname):
    root = ET.fromstring(xml_bytes)
    events = []
    for ev in root.findall(".//event"):
        tm = ev.findtext("time")
        lat = ev.findtext(".//moving-point/latitude")
        lon = ev.findtext(".//moving-point/longitude")
        site = ev.findtext(".//elevations/elevation")
        if not tm or lat is None or lon is None or not site:
            continue
        site = site.attrib.get("site", "").strip().lower()
        events.append({
            "file": fname, "id": ev.attrib.get("ID"),
            "time": tm.strip(), "lat": float(lat), "lon": float(lon),
            "site": site,
            "shear_mean": ev.findtext(".//mesocyclone_shear_mean"),
            "shear_max": ev.findtext(".//mesocyclone_shear_max"),
            "speed": ev.findtext(".//polar_motion/speed"),
            "max_dbz": ev.findtext(".//max_dbz"),
            "intensity": ev.findtext(".//meso_intensity"),
            "elev": ev.findtext(".//elevations/elevation"),
            "rotmax": ev.findtext(".//mesocyclone_velocity_rotational_max"),
        })
    return events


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


def process_event(root, ev, max_files_per_prod=12, timeout=30):
    """Download the event volume slices, extract cells, append rows. Returns inserted count."""
    from engines.structure_ml import odim  # local import: needs h5py/scipy only here

    site = ev["site"]
    event_dt = dt.datetime.strptime(ev["time"], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)
    plan = make_volume_plan(site, event_dt)
    z_items = plan["sweep_vol_z"]["items"][:max_files_per_prod]
    v_items = plan["sweep_vol_v"]["items"][:max_files_per_prod]
    if not z_items:
        return 0, "no_sweep_vol_z_in_window"
    jobs = [(plan["sweep_vol_z"]["base"] + name, fname) for _, name in z_items]
    jobs += [(plan["sweep_vol_v"]["base"] + name, fname) for _, name in v_items]
    z_names = {name for _, name in z_items}
    with tempfile.TemporaryDirectory(prefix="structure_ml_") as td:
        td = Path(td)
        def dl(job):
            url, name = job
            data = http_get(url, timeout=timeout, retries=1)
            (td / name).write_bytes(data)
            return len(data)
        total_bytes = 0
        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            for n in ex.map(dl, jobs):
                total_bytes += n
        zscans, vscans = [], []
        for p in sorted(td.iterdir()):
            try:
                sc = odim.load_scan(str(p))
            except Exception:
                continue
            (zscans if p.name in z_names else vscans).append(sc)
        if not zscans:
            return 0, "no_decodable_z_scans"
        zscans.sort(key=lambda s: (odim.sec(s["t"]), s["el"]))
        vscans.sort(key=lambda s: (odim.sec(s["t"]), s["el"]))
        cells = odim.volume_cells(zscans, ev["lat"], ev["lon"])
    if not cells:
        return 0, "no_cells_ge35dbz"
    event_key = "%s_%s_%s" % (ev.get("id") or "0", ev["time"].replace("-", "").replace(":", ""), site)
    rows = []
    for c in cells:
        r = dict(c)
        r.update({"event": event_key, "site": site, "event_time": ev["time"], "origin": "recorded_dwd_event",
                  "source": "DWD Open Data sweep_vol_z/sweep_vol_v + mesocyclones XML"})
        rows.append(r)
    day = event_dt.strftime("%Y-%m")
    out_dir = Path(root) / "data" / "structure_ml" / "events"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / (day + ".jsonl"), "a", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(rows), "ok:%d_cells_%d_bytes" % (len(rows), total_bytes)


def main(argv=None):
    ap = argparse.ArgumentParser(description="DWD mesocyclones + volume recorder for structure_ml")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--max-events", type=int, default=2, help="max new events processed per run")
    ap.add_argument("--max-files-per-prod", type=int, default=12)
    ap.add_argument("--soft-fail", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    state_path = root / "data" / "structure_ml" / "recorder_state.json"
    try:
        files = list_links(MESO_URL, r'href="(meso_\d{8}_\d{4}\.xml)"')
    except Exception as exc:
        print("ERROR DWD mesocyclones listing:", repr(exc), flush=True)
        return 0 if args.soft_fail else 2
    if not files:
        print("no meso XML files found; nothing to do", flush=True)
        return 0

    state = {"last_meso_file": None, "processed_events": [], "updated_at": None}
    if state_path.exists():
        try:
            state.update(json.loads(state_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    latest = files[-1]
    if not state.get("last_meso_file"):
        # baseline: seed already covers the current 48h DWD demo window
        state["last_meso_file"] = latest
        state["updated_at"] = now_iso()
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
        print("initialized baseline last_meso_file=%s (seed covers current 48h)" % latest, flush=True)
        return 0

    new_files = [f for f in files if f > state["last_meso_file"]]
    print("meso listing=%d new_files=%d last=%s" % (len(files), len(new_files), state["last_meso_file"]), flush=True)
    if not new_files:
        return 0
    processed = set(state.get("processed_events") or [])
    events_found = []
    def fetch_xml(fname):
        try:
            return fname, http_get(MESO_URL + fname, retries=1)
        except Exception:
            return fname, None
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for fname, body in ex.map(fetch_xml, new_files):
            if body is None:
                continue
            try:
                for ev in parse_meso_xml(body, fname):
                    events_found.append(ev)
            except Exception:
                continue

    new_events = []
    for ev in events_found:
        key = "%s|%s" % (ev["time"], ev["site"])
        if key in processed:
            continue
        new_events.append((key, ev))
    print("events_found=%d new_events=%d" % (len(events_found), len(new_events)), flush=True)

    done = 0
    for key, ev in new_events:
        if done >= args.max_events:
            break
        try:
            n, status = process_event(root, ev, max_files_per_prod=args.max_files_per_prod)
            print("event", key, "->", status, flush=True)
            if n > 0:
                processed.add(key)
                done += 1
            else:
                processed.add(key)  # event inspected, no cells/labels; do not retry forever
        except Exception as exc:
            print("event", key, "ERROR", repr(exc), flush=True)
            processed.add(key)

    # If we stopped due to max_events while more unprocessed events remain, advance
    # last_meso_file only up to the file containing the last processed event.
    remaining_unprocessed = any(("%s|%s" % (e["time"], e["site"])) not in processed for e in events_found)
    if remaining_unprocessed:
        files_with_unprocessed = set(e["file"] for e in events_found
                                     if ("%s|%s" % (e["time"], e["site"])) not in processed)
        earliest = min(files_with_unprocessed)
        before = [f for f in new_files if f < earliest]
        if before:
            state["last_meso_file"] = before[-1]
    else:
        state["last_meso_file"] = new_files[-1]
    state["processed_events"] = sorted(processed)[-500:]
    state["updated_at"] = now_iso()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    print("DONE processed_new=%d state_last=%s" % (done, state["last_meso_file"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
