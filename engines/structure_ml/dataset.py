# -*- coding: utf-8 -*-
"""Load structure_ml labelled cells: compact pilot seed + recorded DWD event cells."""
import json
from pathlib import Path


def _event_key_from_row(row, idx):
    ev = str(row.get("event", "event_%d" % idx))
    return ev


def load_dataset(root):
    root = Path(root)
    rows = []
    sources = []
    seed_path = root / "data" / "structure_ml" / "seed_cells_108.json"
    if seed_path.exists():
        try:
            doc = json.loads(seed_path.read_text(encoding="utf-8"))
            for i, r in enumerate(doc.get("rows") or []):
                rr = dict(r)
                rr["event"] = _event_key_from_row(rr, i)
                rr["origin"] = "seed_pilot_dwd_48h_demo"
                rows.append(rr)
            sources.append({"path": str(seed_path.relative_to(root)).replace("\\", "/"),
                            "rows": len(doc.get("rows") or []), "events": len(doc.get("events") or [])})
        except Exception as exc:
            sources.append({"path": str(seed_path), "error": repr(exc)})

    events_dir = root / "data" / "structure_ml" / "events"
    if events_dir.exists():
        for p in sorted(events_dir.glob("*.jsonl")):
            n = 0
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if "label" not in r or "event" not in r:
                        continue
                    r["origin"] = "recorded_dwd_event"
                    rows.append(r)
                    n += 1
            if n:
                sources.append({"path": str(p.relative_to(root)).replace("\\", "/"), "rows": n})

    # dedup by (event, lat, lon, label) keeping first occurrence
    seen = set()
    uniq = []
    dup = 0
    for r in rows:
        key = (str(r.get("event")), round(float(r.get("lat", 0.0)), 4),
               round(float(r.get("lon", 0.0)), 4), int(r.get("label", 0)))
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        uniq.append(r)

    events = sorted(set(str(r["event"]) for r in uniq))
    days = sorted(set(str(r.get("event_time", ""))[:10] for r in uniq if r.get("event_time")))
    return {
        "rows": uniq,
        "n": len(uniq),
        "n_positives": int(sum(int(r["label"]) for r in uniq)),
        "events": events,
        "n_events": len(events),
        "days": days,
        "sources": sources,
        "duplicates_removed": dup,
    }
