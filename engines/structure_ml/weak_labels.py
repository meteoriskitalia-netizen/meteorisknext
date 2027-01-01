# -*- coding: utf-8 -*-
"""Weak L0 labels for Motore B from real Doppler + DBZH evidence.

Builds one versioned label record per tracked DBZH cell using the B2A
`labels` schema (ontology_v1, label_schema_v1):
  * DBZH classes: convective_cell, intense_convective_cell,
    organized_convective_cell (configurable declared criteria);
  * Doppler classes: rotation_signature (L0 weak), supercell (L0 weak, ONLY
    when rotation signature + vertical consistency + temporal persistence of
    the independent event are all present - never "confirmed");
  * no evidence -> UNKNOWN / NOT_PRESENT / UNCERTAIN explicitly, never forced;
  * thresholds live in schemas/label_config_v1.json (percentile-based for
    Doppler, declared engineering criteria for DBZH).
"""
import datetime as dt
import hashlib
import itertools
import json
import math
from pathlib import Path

from engines.structure_ml import events as events_mod
from engines.structure_ml import labels as labels_mod

SCHEMA_LABELS = "motore_b_weak_labels_v1"
SCHEMA_FEATURES = "motore_b_doppler_cell_metrics_v1"
DWD_LICENSE = "DWD Open Data (Deutscher Wetterdienst), CC BY 4.0"
METHOD = "motore_b_weak_labels_v1"
SOURCE = "dwd_vradh_dbzh_pipeline"


def _now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ev(kind, detail, **extra):
    d = {"kind": kind, "detail": detail}
    d.update(extra)
    return d


def _load_label_config(cfg=None):
    if cfg is not None:
        return cfg
    return json.loads(labels_mod.SCHEMA_DIR.joinpath("label_config_v1.json").read_text(
        encoding="utf-8"))


# ---------------------------------------------------------------------------
# Event cluster context (independent event id + temporal persistence)
# ---------------------------------------------------------------------------
def build_cluster_context(root, current_ev=None):
    """Resolve independent events from all stored non-empty XML (+ optional current event).

    Returns (context, report) where context is keyed by observation key
    (recorder.event_key_for) -> {event_id, n_observations, first_seen_utc,
    last_seen_utc, sites, observation_time_utc}.
    """
    from engines.structure_ml import recorder
    xml_root = Path(root) / "data" / "structure_ml" / "meso_xml"
    obs = []
    seen_keys = set()
    if xml_root.exists():
        for p in sorted(xml_root.rglob("*.xml")):
            try:
                doc = recorder.parse_meso_document(p.read_bytes(), p.name)
            except Exception:
                continue
            for ev in doc["events"]:
                key = recorder.event_key_for(ev)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                obs.append({
                    "key": key, "source": "dwd_meso_xml", "file": p.name,
                    "dwd_event_id": ev.get("id"), "time_utc": ev["time"],
                    "lat": ev["lat"], "lon": ev["lon"], "site": ev.get("site"),
                    "sites": ev.get("sites") or [], "intensity": ev.get("intensity"),
                })
    if current_ev is not None:
        cur_key = recorder.event_key_for(current_ev)
        if cur_key not in seen_keys:
            obs.append({
                "key": cur_key, "source": "dwd_meso_xml", "file": "current",
                "dwd_event_id": current_ev.get("id"), "time_utc": current_ev["time"],
                "lat": current_ev["lat"], "lon": current_ev["lon"],
                "site": current_ev.get("site"), "sites": current_ev.get("sites") or [],
                "intensity": current_ev.get("intensity"),
            })
    if not obs:
        return {}, {"n_observations": 0, "n_independent_events": 0, "events": []}
    cfg = _load_label_config()
    link = cfg.get("event_linking", {})
    rep = events_mod.resolve_independent_events(
        obs, link_km=float(link.get("link_km", 20.0)),
        link_min=float(link.get("link_min", 30.0)),
        params={"link_km": float(link.get("link_km", 20.0)),
                "link_min": float(link.get("link_min", 30.0)),
                "status": link.get("status")})
    ctx = {}
    for ev in rep["events"]:
        for m in ev["members"]:
            ctx[m["key"]] = {
                "event_id": ev["event_id"],
                "n_observations": int(ev["n_observations"]),
                "first_seen_utc": ev["first_seen_utc"],
                "last_seen_utc": ev["last_seen_utc"],
                "sites": ev["sites"],
                "intensity": ev.get("intensities"),
                "observation_time_utc": m["time_utc"],
            }
    return ctx, rep


def write_independent_events_report(root):
    """Write data/structure_ml/independent_events.json from stored raw XML."""
    ctx, rep = build_cluster_context(root, None)
    rep = dict(rep)
    rep["generated_at_utc"] = _now_iso()
    rep["key_to_event_id"] = {k: v["event_id"] for k, v in sorted(ctx.items())}
    p = Path(root) / "data" / "structure_ml" / "independent_events.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return rep, ctx


# ---------------------------------------------------------------------------
# Linear DBZH clusters (organized / squall line weak morphology criterion)
# ---------------------------------------------------------------------------
def _gc_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    x = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(x)))


def linear_cluster_members(cells, cfg):
    """Return (set_of_indices, groups) for collinear >= line_min_cells chains.

    Declared heuristic on cell centroids: a chain of at least `line_min_cells`
    cells whose consecutive gaps along a candidate line are <= line_max_gap_km
    and whose perpendicular distance to the line is <= line_max_gap_km * sin(max_angle).
    """
    oc = cfg["dbzh"]["organized_convective_cell"]
    min_cells = int(oc.get("line_min_cells", 3))
    max_gap = float(oc.get("line_max_gap_km", 25.0))
    max_angle = math.radians(float(oc.get("line_max_angle_deg", 20.0)))
    n = len(cells)
    if n < min_cells:
        return set(), []
    lat0 = sum(float(c["lat"]) for c in cells) / n
    lon0 = sum(float(c["lon"]) for c in cells) / n
    xs = [(float(c["lon"]) - lon0) * 111.32 * math.cos(math.radians(lat0)) for c in cells]
    ys = [(float(c["lat"]) - lat0) * 111.32 for c in cells]
    members = set()
    groups = []
    for i, j in itertools.combinations(range(n), 2):
        dx, dy = xs[j] - xs[i], ys[j] - ys[i]
        dij = math.hypot(dx, dy)
        if dij < 1e-6 or dij > max_gap * 4.0:
            continue
        ux, uy = dx / dij, dy / dij
        perp_tol = max(1.0, float(max(dij, 1.0)) * math.sin(max_angle))
        cand = []
        for k in range(n):
            px, py = xs[k] - xs[i], ys[k] - ys[i]
            proj = px * ux + py * uy
            perp = abs(-px * uy + py * ux)
            if perp <= perp_tol and -1e-6 <= proj <= dij + 1e-6:
                cand.append((proj, k))
        if len(cand) < min_cells:
            continue
        cand.sort()
        # split into chains with consecutive gaps <= max_gap
        chain = [cand[0]]
        chains = []
        for proj, k in cand[1:]:
            if proj - chain[-1][0] <= max_gap:
                chain.append((proj, k))
            else:
                if len(chain) >= min_cells:
                    chains.append([kk for _, kk in chain])
                chain = [(proj, k)]
        if len(chain) >= min_cells:
            chains.append([kk for _, kk in chain])
        for ch in chains:
            if not set(ch) <= members:
                groups.append(sorted(ch))
                members.update(ch)
    # deduplicate groups by set
    uniq = []
    seen = set()
    for g in groups:
        t = tuple(g)
        if t not in seen:
            seen.add(t)
            uniq.append(list(g))
    return members, uniq


# ---------------------------------------------------------------------------
# Label construction
# ---------------------------------------------------------------------------
def _doppler_available(low, dc):
    if not low:
        return False
    return (float(low.get("valid_fraction_cell") or 0.0) >= float(dc["min_valid_fraction"])
            and int(low.get("n_valid_gates") or 0) >= int(dc["min_valid_gates"]))


def _rotation_evidence(dc, low, scan_thr, cfg):
    cp = (low or {}).get("couplet") or {}
    detail = ("VRADH dealiasato: couplet sign_change=%s robust_span_p90p10=%s m/s "
              "(soglia quantile %.3f=%s), span=%s, quality=%s, abs_shear_max=%s (m/s)/km "
              "(soglia quantile %.3f=%s), copertura=%.3f, raggio=%.1f km"
              % (cp.get("sign_change"), cp.get("robust_span_p90_p10"),
                 float(dc["dv_quantile"]), scan_thr.get("dv_adjacent_threshold"),
                 cp.get("span"), (low.get("flags") or {}).get("couplet_quality"),
                 cp.get("abs_shear_max"), float(dc["shear_quantile"]),
                 scan_thr.get("shear_abs_threshold"),
                 float(low.get("valid_fraction_cell") or 0.0),
                 float(cp.get("gate_range_km") or 0.0)))
    geo = ("geometria radar: elevazione=%.2f deg, gate_range=%.2f km, min_range=%.1f km, "
           "gate validi=%s, range_fc=%s"
           % (float(low.get("elevation_deg") or 0.0),
              float(cp.get("gate_range_km") or 0.0),
              float(scan_thr.get("min_range_km") or cfg["doppler"]["min_range_km"]),
              low.get("n_valid_gates"), low.get("valid_fraction_cell")))
    return (_ev("doppler", detail), _ev("radar_geometry", geo))


def build_cell_label_record(cell_row, cell_doppler, scan_info, event_meta, cluster_info,
                            cfg, cell_index=0):
    """Build one validated weak L0 label record for a cell."""
    dc = cfg["doppler"]
    bc = cfg["dbzh"]
    ev_id = cluster_info.get("event_id") or event_meta["event_key"]
    obs_key = event_meta["event_key"]
    ts = event_meta["event_time_utc"]
    if not ts.endswith("Z"):
        ts += "Z"
    persistence = int(cluster_info.get("n_observations") or 1)
    low = (cell_doppler or {}).get("low")
    scan_thr = {}
    if scan_info:
        scan_thr = (scan_info.get("thresholds") or {})
    labels_map = {cid: "UNKNOWN" for cid in labels_mod.class_ids()}
    class_ev = {}

    # --- DBZH: convective cell ---
    maxz = float(cell_row.get("max_dbz", 0.0))
    area = float(cell_row.get("area_km2", 0.0))
    p95 = float(cell_row.get("p95_dbz", 0.0))
    ratio = (float(cell_row.get("major_km", 0.0))
             / max(1e-6, float(cell_row.get("minor_km", 0.0))))
    cb = bc["convective_cell"]
    if maxz >= float(cb["min_max_dbz"]) and area >= float(cb["min_area_km2"]):
        labels_map["convective_cell"] = "PRESENT"
        class_ev["convective_cell"] = [
            _ev("reflectivity", "DBZH max=%.1f dBZ, p95=%.1f dBZ, area=%.1f km2 (soglie config %.1f dBZ / %.1f km2)"
                % (maxz, p95, area, cb["min_max_dbz"], cb["min_area_km2"])),
            _ev("morphology", "forma DBZH: major/minor=%.2f, compattezza=%.3f, grad95=%.2f dBZ/km"
                % (ratio, float(cell_row.get("compactness", 0.0)),
                   float(cell_row.get("grad95_dbz_km", 0.0)))),
        ]
    else:
        labels_map["convective_cell"] = "NOT_PRESENT"
        class_ev["convective_cell"] = [_ev(
            "reflectivity", "DBZH max=%.1f dBZ area=%.1f km2 sotto soglie config %.1f / %.1f"
            % (maxz, area, cb["min_max_dbz"], cb["min_area_km2"]))]

    # --- DBZH: intense convective cell ---
    ic = bc["intense_convective_cell"]
    if (maxz >= float(ic["min_max_dbz"]) and p95 >= float(ic["min_p95_dbz"])
            and area >= float(ic["min_area_km2"])):
        labels_map["intense_convective_cell"] = "PRESENT"
        class_ev["intense_convective_cell"] = [
            _ev("reflectivity", "DBZH max=%.1f dBZ, p95=%.1f dBZ sopra soglie %.1f / %.1f"
                % (maxz, p95, ic["min_max_dbz"], ic["min_p95_dbz"])),
            _ev("morphology", "area=%.1f km2, area45=%.1f km2, grad95=%.2f dBZ/km"
                % (area, float(cell_row.get("area45_km2", 0.0)),
                   float(cell_row.get("grad95_dbz_km", 0.0)))),
        ]
    else:
        labels_map["intense_convective_cell"] = "NOT_PRESENT"
        class_ev["intense_convective_cell"] = [_ev(
            "reflectivity", "DBZH max=%.1f p95=%.1f area=%.1f sotto criteri intensita' (%.1f / %.1f / %.1f)"
            % (maxz, p95, area, ic["min_max_dbz"], ic["min_p95_dbz"], ic["min_area_km2"]))]

    # --- DBZH: organized convective cell / squall line ---
    oc = bc["organized_convective_cell"]
    lin_members = event_meta.get("line_members") or set()
    in_line = cell_index in lin_members
    elongated = ratio >= float(oc["min_major_minor_ratio"]) and area >= float(oc["min_area_km2"])
    if elongated or in_line:
        labels_map["organized_convective_cell"] = "PRESENT"
        morph = ("DBZH: elongazione major/minor=%.2f (soglia %.1f), area=%.1f km2"
                 % (ratio, oc["min_major_minor_ratio"], area)) if elongated else (
                 "DBZH: cella in allineamento di >=%d celle (%s)"
                 % (int(oc["line_min_cells"]),
                    event_meta.get("line_group_text") or "linea"))
        class_ev["organized_convective_cell"] = [
            _ev("morphology", morph),
            _ev("reflectivity", "cella convettiva DBZH max=%.1f dBZ area=%.1f km2" % (maxz, area)),
        ]
        # squall line: line morphology + temporal persistence (or uncertain)
        if in_line:
            n_line = int(event_meta.get("line_n_cells") or 0)
            if persistence >= int(dc["min_persistence_observations"]):
                labels_map["squall_line"] = "PRESENT"
                class_ev["squall_line"] = [
                    _ev("morphology", "allineamento DBZH di %d celle (max gap %.1f km)"
                        % (n_line, oc["line_max_gap_km"])),
                    _ev("temporal", "evento indipendente con %d osservazioni XML (%s..%s)"
                        % (persistence, cluster_info.get("first_seen_utc"),
                           cluster_info.get("last_seen_utc"))),
                    _ev("reflectivity", "celle >=35 dBZ nella linea; max=%.1f dBZ" % maxz),
                ]
            else:
                labels_map["squall_line"] = "UNCERTAIN"
                class_ev["squall_line"] = [
                    _ev("morphology", "allineamento DBZH di %d celle in una sola osservazione" % n_line),
                    _ev("temporal", "persistenza non dimostrata (n_obs=%d)" % persistence),
                ]
    else:
        labels_map["organized_convective_cell"] = "NOT_PRESENT"
        class_ev["organized_convective_cell"] = [_ev(
            "morphology", "nessuna elongazione (ratio=%.2f) ne' allineamento >=%d celle nella finestra"
            % (ratio, int(oc["line_min_cells"])))]

    # --- Doppler classes: rotation_signature / supercell ---
    if not _doppler_available(low, dc):
        # Doppler unavailable/insufficient: UNKNOWN (never false negative)
        labels_map["rotation_signature"] = "UNKNOWN"
        labels_map["supercell"] = "UNKNOWN"
    else:
        flags = low.get("flags") or {}
        cflag = bool(flags.get("couplet"))
        sflag = bool(flags.get("shear"))
        quality = flags.get("couplet_quality")
        ambiguous = bool(isinstance(quality, str) and quality.startswith("ambiguous"))
        d_ev, g_ev = _rotation_evidence(dc, low, scan_thr, cfg)
        if cflag and sflag:
            labels_map["rotation_signature"] = "PRESENT"
            evs = [d_ev, g_ev]
            if persistence >= int(dc["min_persistence_observations"]):
                evs.append(_ev("temporal", "evento indipendente con %d osservazioni (%s..%s)"
                               % (persistence, cluster_info.get("first_seen_utc"),
                                  cluster_info.get("last_seen_utc"))))
            class_ev["rotation_signature"] = evs
        elif cflag or sflag or ambiguous:
            labels_map["rotation_signature"] = "UNCERTAIN"
            class_ev["rotation_signature"] = [d_ev, g_ev]
        else:
            labels_map["rotation_signature"] = "NOT_PRESENT"
            class_ev["rotation_signature"] = [d_ev, g_ev]

        vhits = int((cell_doppler or {}).get("vertical_couplet_hits") or 0)
        min_v = int(dc["min_vertical_consistency"])
        min_p = int(dc["min_persistence_observations"])
        if labels_map["rotation_signature"] == "PRESENT":
            if vhits >= min_v and persistence >= min_p:
                labels_map["supercell"] = "PRESENT"
                class_ev["supercell"] = [
                    _ev("doppler", "firma di rotazione Doppler persistente su %d elevazioni (%d hit couplet)"
                        % (int((cell_doppler or {}).get("n_elevations_processed") or 0), vhits)),
                    _ev("temporal", "persistenza su %d osservazioni dell'evento indipendente %s"
                        % (persistence, ev_id)),
                    _ev("radar_geometry", "elevazione minima=%.2f deg, gate_range=%.2f km, copertura=%.3f"
                        % (float(low.get("elevation_deg") or 0.0),
                           float(((low.get("couplet") or {}).get("gate_range_km")) or 0.0),
                           float(low.get("valid_fraction_cell") or 0.0))),
                ]
            else:
                labels_map["supercell"] = "UNCERTAIN"
                class_ev["supercell"] = [
                    _ev("doppler", "firma di rotazione presente ma vertical_hits=%d (min %d)" % (vhits, min_v)),
                    _ev("temporal", "persistenza n_obs=%d (min %d)" % (persistence, min_p)),
                ]
        elif labels_map["rotation_signature"] == "UNCERTAIN":
            labels_map["supercell"] = "UNCERTAIN"
            class_ev["supercell"] = [
                _ev("doppler", "evidenza Doppler parziale (couplet=%s shear=%s)" % (cflag, sflag)),
                g_ev,
            ]
        else:
            labels_map["supercell"] = "NOT_PRESENT"
            class_ev["supercell"] = [d_ev, g_ev]

    # squall_line if organized but not in line stays UNKNOWN
    if "squall_line" not in labels_map or labels_map["squall_line"] == "UNKNOWN":
        labels_map["squall_line"] = "UNKNOWN"
        class_ev.pop("squall_line", None)
    # bow_echo, hail_potential, dissipation: no verified product / tracking
    for cid in ("bow_echo", "hail_potential", "dissipation"):
        labels_map[cid] = "UNKNOWN"
        class_ev.pop(cid, None)

    global_evidence = [
        _ev("reflectivity", "DWD DBZH volume %s sito %s evento %s: max=%.1f dBZ area=%.1f km2"
            % (event_meta.get("event_time_utc"), event_meta.get("site"), obs_key,
               maxz, area)),
        _ev("radar_geometry", "radar %s, griglia DBZH 0.5 km, finestra ±1.8° lat / ±2.8° lon"
            % event_meta.get("site")),
    ]
    if low is not None:
        global_evidence.append(_ev(
            "doppler", "VRADH dealiasato (region-based) su %d elevazioni; valid_fraction_cell=%.3f"
            % (int((cell_doppler or {}).get("n_elevations_processed") or 0),
               float(low.get("valid_fraction_cell") or 0.0))))

    label_id = "lbl-" + hashlib.sha1(
        ("%s|%d|%s|%s" % (obs_key, cell_index, cfg["version"], labels_mod.ONTOLOGY["schema_id"])).encode("utf-8")
    ).hexdigest()[:16]
    rec = labels_mod.make_label_record(
        label_id=label_id,
        event_id=ev_id,
        timestamp_utc=ts,
        source=SOURCE,
        level="L0",
        method=METHOD,
        labels=labels_map,
        class_evidence=class_ev,
        evidence=global_evidence,
        created_at=_now_iso(),
        observation_id=obs_key,
        observation_key=obs_key,
        cell_index=int(cell_index),
        cell_key="%s#%d" % (obs_key, int(cell_index)),
        lat=cell_row.get("lat"), lon=cell_row.get("lon"),
        labels_config_version=cfg["version"],
        ontology_version=labels_mod.ONTOLOGY["schema_id"],
        dwd_license=DWD_LICENSE,
        notes=("L0 weak label: non verita' meteorologica confermata; "
               "rotation/supercell da Doppler reale con soglie a quantile per scansione; "
               "classi non supportate restano UNKNOWN"),
        persistence_observations=persistence,
        independent_event_first_seen_utc=cluster_info.get("first_seen_utc"),
        independent_event_last_seen_utc=cluster_info.get("last_seen_utc"),
        vertical_couplet_hits=int((cell_doppler or {}).get("vertical_couplet_hits") or 0),
        n_elevations_processed=int((cell_doppler or {}).get("n_elevations_processed") or 0),
        low_doppler=(low or None),
    )
    return rec


def build_weak_labels_for_event(rows, doppler_doc, event_meta, cluster_info, cfg=None,
                                scan_info=None):
    """Build label records for all cells of one recorded event."""
    cfg = _load_label_config(cfg)
    cells_doppler = (doppler_doc or {}).get("cells") or []
    scan_info = scan_info or {}
    cells_for_line = [{"lat": r.get("lat"), "lon": r.get("lon")} for r in rows]
    lin_members, lin_groups = linear_cluster_members(cells_for_line, cfg)
    group_text = None
    n_line = 0
    if lin_members:
        best = max(lin_groups, key=len)
        n_line = len(best)
        group_text = "celle %s" % best
    meta = dict(event_meta)
    meta["line_members"] = lin_members
    meta["line_group_text"] = group_text
    meta["line_n_cells"] = n_line
    records = []
    summaries = {}
    for i, row in enumerate(rows):
        cdp = cells_doppler[i] if i < len(cells_doppler) else None
        # scan_info may be per-event aggregate thresholds dict or per-cell dict
        si = scan_info.get(i) if isinstance(scan_info, dict) and i in scan_info else scan_info
        rec = build_cell_label_record(row, cdp, si, meta, cluster_info, cfg, cell_index=i)
        errs = labels_mod.validate_label_record(rec)
        if errs:
            raise ValueError("invalid weak label %s: %s" % (rec.get("label_id"), errs[:5]))
        records.append(rec)
        for cid, st in rec["labels"].items():
            summaries.setdefault(cid, {"PRESENT": 0, "UNCERTAIN": 0, "NOT_PRESENT": 0, "UNKNOWN": 0})
            summaries[cid][st] += 1
    return {"schema": SCHEMA_LABELS, "records": records, "class_counts": summaries,
            "schema_validation": "passed", "method": METHOD,
            "label_config_version": cfg["version"]}


# ---------------------------------------------------------------------------
# Persistence to repo (compact JSONL, dedup by id)
# ---------------------------------------------------------------------------
def append_jsonl_dedup(path, records, id_field=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if id_field and obj.get(id_field) is not None:
                    existing.add(str(obj[id_field]))
    added = 0
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            if id_field and str(rec.get(id_field)) in existing:
                continue
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            if id_field:
                existing.add(str(rec.get(id_field)))
            added += 1
    return added


def append_doppler_features(path, event_key, doppler_doc):
    """Append compact per-cell Doppler metrics for later experiments."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, c in enumerate((doppler_doc or {}).get("cells") or []):
        r = {
            "schema": SCHEMA_FEATURES,
            "event": event_key,
            "cell_index": i,
            "lat": c.get("centroid_lat"), "lon": c.get("centroid_lon"),
            "grid_label": c.get("grid_label"),
            "n_pixels": c.get("n_pixels"), "area_km2": c.get("area_km2"),
            "low": c.get("low"),
            "elevations": c.get("elevations"),
            "vertical_couplet_hits": c.get("vertical_couplet_hits"),
            "vertical_shear_hits": c.get("vertical_shear_hits"),
            "n_elevations_processed": c.get("n_elevations_processed"),
            "parameters": (doppler_doc or {}).get("parameters"),
            "cell_metrics_id": "dop-" + hashlib.sha1(
                ("%s|%d|%s" % (event_key, i, _now_iso())).encode("utf-8")).hexdigest()[:12],
        }
        recs.append(r)
    return append_jsonl_dedup(path, recs, id_field=None)


def append_scan_calibration(path, event_key, doppler_doc, site=None):
    """Append per-scan observed quantiles for calibration reporting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        for s in (doppler_doc or {}).get("scans") or []:
            rec = {
                "schema": "motore_b_doppler_scan_calibration_v1",
                "event": event_key, "site": site,
                "elevation_deg": s.get("elevation_deg"),
                "valid_time_utc": s.get("valid_time_utc"),
                "nyquist": s.get("nyquist"),
                "dealias_status": s.get("dealias_status"),
                "scan_valid_fraction": s.get("valid_fraction_scan"),
                "background": s.get("background"),
                "thresholds": s.get("thresholds"),
            }
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            added += 1
    return added


def summarize_calibration(root, out_path=None):
    """Aggregate per-scan calibration JSONL -> doppler_calibration_v1.json."""
    root = Path(root)
    cal_dir = root / "data" / "structure_ml" / "calibration"
    out_path = Path(out_path) if out_path else cal_dir / "doppler_calibration_v1.json"
    rows = []
    for p in sorted(cal_dir.glob("scans_*.jsonl")):
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
    qkeys = []
    for r in rows:
        for k in (r.get("background") or {}).get("shear_abs_quantiles", {}):
            if k not in qkeys:
                qkeys.append(k)
    qkeys.sort(key=float)
    summary = {
        "schema": "motore_b_doppler_calibration_v1",
        "generated_at_utc": _now_iso(),
        "n_scans": len(rows),
        "n_unique_scans": len(set((r.get("site"), r.get("valid_time_utc"),
                                   r.get("elevation_deg")) for r in rows)),
        "n_events": len(set(r.get("event") for r in rows)),
        "sites": sorted(set(r.get("site") for r in rows if r.get("site"))),
        "elevations_deg": sorted(set(r.get("elevation_deg") for r in rows
                                     if r.get("elevation_deg") is not None)),
        "dealias_status_counts": {},
        "quantiles_requested": [float(k) for k in qkeys],
        "per_quantile": {},
        "per_elevation": {},
        "notes": [
            "Le soglie di label sono QUANTILI per scansione (non valori fissi): questo file riporta la distribuzione dei quantili osservati sui VRADH reali DWD.",
            "I valori sono misure descrittive; la scelta del quantile e' una decisione scientifica configurabile in label_config_v1.json.",
        ],
    }
    for r in rows:
        st = r.get("dealias_status") or "unknown"
        summary["dealias_status_counts"][st] = summary["dealias_status_counts"].get(st, 0) + 1
    for metric in ("shear_abs_quantiles", "dv_adjacent_quantiles"):
        summary["per_quantile"][metric] = {}
        for k in qkeys:
            vals = []
            for r in rows:
                v = (r.get("background") or {}).get(metric, {}).get(k)
                if v is not None:
                    vals.append(float(v))
            if not vals:
                summary["per_quantile"][metric][k] = None
                continue
            vals.sort()
            summary["per_quantile"][metric][k] = {
                "n_scans": len(vals),
                "median": round(vals[int(0.5 * (len(vals) - 1))], 4),
                "p10": round(vals[int(0.1 * (len(vals) - 1))], 4),
                "p90": round(vals[int(0.9 * (len(vals) - 1))], 4),
                "min": round(vals[0], 4),
                "max": round(vals[-1], 4),
            }
    for el in summary["elevations_deg"]:
        sub = [r for r in rows if r.get("elevation_deg") == el]
        entry = {"n_scans": len(sub)}
        for metric in ("shear_abs_quantiles", "dv_adjacent_quantiles"):
            entry[metric] = {}
            for k in qkeys:
                vals = [float((r.get("background") or {}).get(metric, {}).get(k))
                        for r in sub if (r.get("background") or {}).get(metric, {}).get(k) is not None]
                entry[metric][k] = round(sorted(vals)[len(vals) // 2], 4) if vals else None
        summary["per_elevation"][str(el)] = entry
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    return summary
