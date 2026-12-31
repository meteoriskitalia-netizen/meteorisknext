# -*- coding: utf-8 -*-
"""Persistent independent events for Motore B (B2A).

Requirement: one event must not be split artificially at every new
observation; use DWD identifiers, temporal/spatial continuity, tracking and
merge/separation relations; produce a report of the truly independent events.

Measured fact on real DWD `mesocyclones` XML (2026-12-31):
  * the XML attribute `ID` is NOT a persistent event identifier: the same ID
    is reused for different events, and two consecutive detections of the same
    storm can have different IDs (e.g. mem 13:35 ID=9 at 48.210/10.295 and
    mem 13:40 ID=8 at 48.214/10.354, 4.6 km apart in 5 min);
  * therefore DWD ID is used only as an audit hint/attribute, never as
    identity.
Identity is a deterministic persistent id anchored to the earliest
observation of a space-time connected component:
    indep-<YYYYMMDDTHHMMSSZ>-<site>-<sha1(earliest signature)[:8]>
A new observation within the linking gate (dt <= link_min, distance <=
link_km) joins the existing event (same id). If one observation links two
already existing events, they are merged into the earlier one and a
`merge_relations` record is emitted. Linking parameters are explicit and
versioned: they are operational design values, not a scientific truth; they
must be calibrated on real tracks (the B1 proposal was 20 km / 30 min).
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

DEFAULT_B2A_EVENT_RULE = {
    "link_km": 20.0,
    "link_min": 30.0,
    "status": "provisional_operational_design_value_to_validate_on_real_tracks",
}
EARTH_R_KM = 6371.0


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(value):
    if isinstance(value, dt.datetime):
        return value.astimezone(dt.timezone.utc) if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
    s = str(value).strip()
    if s.endswith("Z"):
        s = s[:-1]
    return dt.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)


def fmt_ts(t):
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def gc_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    x = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(x)))


def observation_key(obs):
    if obs.get("key"):
        return str(obs["key"])
    return "%s|%s|%s|%.4f|%.4f" % (
        obs.get("file") or obs.get("source_file") or obs.get("dwd_event_id") or "obs",
        obs.get("time_utc") or obs.get("time"), obs.get("site") or "",
        float(obs.get("lat", 0.0)), float(obs.get("lon", 0.0)))


def _clean_obs(obs):
    t = parse_ts(obs.get("time_utc") or obs.get("time"))
    lat = float(obs.get("lat"))
    lon = float(obs.get("lon"))
    site = (obs.get("site") or "").strip().lower() or None
    o = {
        "key": observation_key(obs),
        "source": obs.get("source") or "dwd_meso_xml",
        "file": obs.get("file") or obs.get("source_file"),
        "dwd_event_id": None if obs.get("dwd_event_id") is None else str(obs.get("dwd_event_id")),
        "time_utc": fmt_ts(t),
        "lat": lat,
        "lon": lon,
        "site": site,
        "sites": list(obs.get("sites") or ([site] if site else [])),
        "intensity": obs.get("intensity"),
        "_dt": t,
    }
    return o


def _anchor_event_id(obs):
    sig = "%s|%s|%.4f|%.4f|%s" % (obs.get("source"), obs["time_utc"],
                                   obs["lat"], obs["lon"], obs.get("site") or "")
    h = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:8]
    compact = obs["time_utc"].replace("-", "").replace(":", "")
    return "indep-%s-%s-%s" % (compact, obs.get("site") or "na", h)


class EventResolver:
    """Incremental space-time resolver with persistent event ids."""

    def __init__(self, *, link_km, link_min):
        if float(link_km) <= 0 or float(link_min) <= 0:
            raise ValueError("link_km and link_min must be > 0")
        self.link_km = float(link_km)
        self.link_min = float(link_min)
        self.clusters = []          # list of cluster dicts
        self._by_key = {}           # observation key -> event_id
        self.merge_relations = []

    def _links(self, obs, cluster):
        for member in cluster["members"]:
            dt_min = abs((obs["_dt"] - member["_dt"]).total_seconds()) / 60.0
            if dt_min > self.link_min:
                continue
            d = gc_km(obs["lat"], obs["lon"], member["lat"], member["lon"])
            if d <= self.link_km:
                return {"dt_min": round(dt_min, 3), "dist_km": round(d, 3),
                        "linked_to": member["key"]}
        return None

    def add(self, raw_obs):
        obs = _clean_obs(raw_obs)
        if obs["key"] in self._by_key:
            return self._by_key[obs["key"]]
        candidates = []
        for cl in self.clusters:
            link = self._links(obs, cl)
            if link is not None:
                candidates.append((cl, link))
        if not candidates:
            eid = _anchor_event_id(obs)
            cl = self._new_cluster(eid, obs)
            self.clusters.append(cl)
            self._by_key[obs["key"]] = eid
            return eid
        # keep the earliest cluster (stable id); merge any other linked cluster into it
        candidates.sort(key=lambda item: item[0]["first_dt"])
        target, first_link = candidates[0]
        others = [c for c, _ in candidates[1:] if c is not target]
        for other in others:
            self.merge_relations.append({
                "type": "merge",
                "merged_event_ids": [other["event_id"]],
                "into": target["event_id"],
                "via_observation": obs["key"],
                "observation_time_utc": obs["time_utc"],
            })
            target["members"].extend(other["members"])
            target["sites"].update(other["sites"])
            target["dwd_ids"].update(other["dwd_ids"])
            if other["last_dt"] > target["last_dt"]:
                target["last_dt"] = other["last_dt"]
            for m in other["members"]:
                self._by_key[m["key"]] = target["event_id"]
            self.clusters = [c for c in self.clusters if c is not other]
        obs["link"] = first_link
        target["members"].append(obs)
        target["sites"].update(s for s in [obs["site"]] if s)
        if obs["dwd_event_id"] is not None:
            target["dwd_ids"].add(obs["dwd_event_id"])
        if obs["_dt"] < target["first_dt"]:
            target["first_dt"] = obs["_dt"]
        if obs["_dt"] > target["last_dt"]:
            target["last_dt"] = obs["_dt"]
        self._by_key[obs["key"]] = target["event_id"]
        return target["event_id"]

    def _new_cluster(self, eid, obs):
        return {
            "event_id": eid,
            "first_dt": obs["_dt"],
            "last_dt": obs["_dt"],
            "members": [obs],
            "sites": set([obs["site"]]) if obs["site"] else set(),
            "dwd_ids": set() if obs["dwd_event_id"] is None else {obs["dwd_event_id"]},
        }

    def report(self):
        events = []
        for cl in sorted(self.clusters, key=lambda c: (c["first_dt"], c["event_id"])):
            members = sorted(cl["members"], key=lambda m: (m["_dt"], m["key"]))
            ids = [m["dwd_event_id"] for m in members if m["dwd_event_id"] is not None]
            id_changes = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
            events.append({
                "event_id": cl["event_id"],
                "first_seen_utc": fmt_ts(min(m["_dt"] for m in members)),
                "last_seen_utc": fmt_ts(max(m["_dt"] for m in members)),
                "n_observations": len(members),
                "sites": sorted(cl["sites"]),
                "dwd_event_ids": sorted(cl["dwd_ids"]),
                "dwd_id_changes_within_event": id_changes,
                "lat_min": round(min(m["lat"] for m in members), 5),
                "lat_max": round(max(m["lat"] for m in members), 5),
                "lon_min": round(min(m["lon"] for m in members), 5),
                "lon_max": round(max(m["lon"] for m in members), 5),
                "intensities": sorted(set(m["intensity"] for m in members
                                          if m["intensity"] is not None)),
                "members": [{
                    "key": m["key"], "time_utc": m["time_utc"], "site": m["site"],
                    "lat": round(m["lat"], 5), "lon": round(m["lon"], 5),
                    "dwd_event_id": m["dwd_event_id"], "file": m["file"],
                    "intensity": m["intensity"],
                } for m in members],
            })
        return events

    def full_report(self, observations=None, params=None):
        events = self.report()
        # DWD id reuse across independent events (audit of the hint only)
        id_to_events = {}
        for ev in events:
            for did in ev["dwd_event_ids"]:
                id_to_events.setdefault(did, []).append(ev["event_id"])
        reused = {k: v for k, v in id_to_events.items() if len(v) > 1}
        all_keys = [m["key"] for ev in events for m in ev["members"]]
        return {
            "schema": "structure_ml_independent_events_v1",
            "generated_at_utc": now_iso(),
            "parameters": params or {"link_km": self.link_km, "link_min": self.link_min},
            "n_observations": len(all_keys),
            "n_independent_events": len(events),
            "events": events,
            "merge_relations": list(self.merge_relations),
            "dwd_id_audit": {
                "note": ("DWD XML ID is not persistent (reused across events, can change "
                         "within the same tracked event): used as attribute only."),
                "ids_reused_across_independent_events": reused,
            },
        }


def resolve_independent_events(observations, *, link_km, link_min, params=None):
    r = EventResolver(link_km=link_km, link_min=link_min)
    for obs in sorted(observations, key=lambda o: (parse_ts(o.get("time_utc") or o.get("time")),
                                                   observation_key(o))):
        r.add(obs)
    rep = r.full_report(params=params)
    rep["parameters"] = {
        "link_km": float(link_km), "link_min": float(link_min),
        "status": (params or {}).get("status",
                                     DEFAULT_B2A_EVENT_RULE["status"]),
    }
    return rep


# ---------------------------------------------------------------------------
# Input adapters + CLI
# ---------------------------------------------------------------------------
def observations_from_xml_dir(xml_dir):
    from engines.structure_ml import recorder
    out = []
    for p in sorted(Path(xml_dir).glob("*.xml")):
        body = p.read_bytes()
        doc = recorder.parse_meso_document(body, p.name)
        for i, ev in enumerate(doc["events"]):
            out.append({
                "key": "%s#%d" % (p.name, i),
                "source": "dwd_meso_xml",
                "file": p.name,
                "dwd_event_id": ev.get("id"),
                "time_utc": ev["time"],
                "lat": ev["lat"],
                "lon": ev["lon"],
                "site": ev.get("site"),
                "sites": ev.get("sites") or [],
                "intensity": ev.get("intensity"),
                "xml_sha256": doc["sha256"],
            })
    return out


def observations_from_seed(seed_path):
    doc = json.loads(Path(seed_path).read_text(encoding="utf-8"))
    out = []
    for i, item in enumerate(doc.get("events") or []):
        ev = item.get("event") or {}
        out.append({
            "key": item.get("key") or "seed#%d" % i,
            "source": "seed_legacy_event_metadata",
            "file": ev.get("file"),
            "dwd_event_id": ev.get("id"),
            "time_utc": ev.get("time"),
            "lat": ev.get("lat"),
            "lon": ev.get("lon"),
            "site": ev.get("site"),
            "sites": ev.get("sites") or ([ev.get("site")] if ev.get("site") else []),
            "intensity": ev.get("intensity"),
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Independent events report (Motore B)")
    ap.add_argument("--xml-dir", default=None)
    ap.add_argument("--seed", default=None)
    ap.add_argument("--link-km", type=float, default=DEFAULT_B2A_EVENT_RULE["link_km"])
    ap.add_argument("--link-min", type=float, default=DEFAULT_B2A_EVENT_RULE["link_min"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    obs = []
    if args.xml_dir:
        obs.extend(observations_from_xml_dir(args.xml_dir))
    if args.seed:
        obs.extend(observations_from_seed(args.seed))
    if not obs:
        print("no observations (use --xml-dir and/or --seed)", file=sys.stderr)
        return 2
    rep = resolve_independent_events(obs, link_km=args.link_km, link_min=args.link_min)
    text = json.dumps(rep, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print("observations=%d independent_events=%d merges=%d (link_km=%s link_min=%s)" % (
        rep["n_observations"], rep["n_independent_events"],
        len(rep["merge_relations"]), rep["parameters"]["link_km"],
        rep["parameters"]["link_min"]))
    if not args.out:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
