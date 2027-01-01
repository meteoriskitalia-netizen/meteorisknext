# -*- coding: utf-8 -*-
"""Motore B revival: build a new dataset from recorded cells + weak L0 labels
and run the exploratory experiment (logistic / MLP vs max_dbz / p95_dbz
baselines) with leave-one-independent-event-out CV and event bootstrap.

Rules:
  * new dataset/metrics/checkpoint files are versioned and NEVER overwrite
    the legacy seed / F3B artifacts;
  * target = weak L0 `rotation_signature` PRESENT (Doppler-based) vs NOT_PRESENT;
    UNCERTAIN/UNKNOWN rows are excluded from the primary binary experiment and
    reported explicitly (complete-case style, no missing-to-zero);
  * if independent events < 5 or positives < 10 the verdict is explicitly
    "NON CONCLUSIVO - CAMPIONI INSUFFICIENTI" (existing F3B thresholds);
  * experimental only: active=false, promoted=false, no promotion.
"""
import argparse
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

from engines.structure_ml import experiments as EXP
from engines.structure_ml import features as F

SCHEMA_DATASET = "meteor_b_revival_dataset_v1"
SCHEMA_METRICS = "meteor_b_revival_experiments_v1"
STATUS = "EXPERIMENTAL"
TARGET_CLASS = "rotation_signature"
DOPPLER_FEATURE_NAMES = [
    "dop_low_coverage", "dop_low_vspan", "dop_low_rot_vel_est",
    "dop_low_abs_shear_max", "dop_low_abs_shear_p95",
    "dop_couplet_span", "dop_couplet_abs_shear_max",
    "dop_couplet_sign_change", "dop_vertical_couplet_hits",
    "dop_n_elevations", "dop_low_shear_threshold", "dop_low_dv_threshold",
]


def _now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_jsonl(path):
    out = []
    if not Path(path).exists():
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def load_recorded_bundle(root):
    """Load cell rows, weak labels, Doppler features and tracks from repo data."""
    root = Path(root)
    rows_by_event = {}
    ev_dir = root / "data" / "structure_ml" / "events"
    if ev_dir.exists():
        for p in sorted(ev_dir.glob("*.jsonl")):
            for r in _load_jsonl(p):
                if "event" in r and "label" in r:
                    rows_by_event.setdefault(str(r["event"]), []).append(r)
    labels = {}
    lab_dir = root / "data" / "structure_ml" / "labels"
    if lab_dir.exists():
        for p in sorted(lab_dir.glob("*.jsonl")):
            for rec in _load_jsonl(p):
                key = (str(rec.get("observation_key") or rec.get("observation_id")),
                       int(rec.get("cell_index", -1)))
                labels[key] = rec
    doppler = {}
    feat_dir = root / "data" / "structure_ml" / "features"
    if feat_dir.exists():
        for p in sorted(feat_dir.glob("doppler_cells_*.jsonl")):
            for rec in _load_jsonl(p):
                key = (str(rec.get("event")), int(rec.get("cell_index", -1)))
                doppler[key] = rec
    tracks_doc = {}
    tr_path = root / "data" / "structure_ml" / "tracks" / "tracks_latest.json"
    if tr_path.exists():
        try:
            tracks_doc = json.loads(tr_path.read_text(encoding="utf-8"))
        except Exception:
            tracks_doc = {}
    track_lookup = tracks_doc.get("cell_lookup") or {}
    return rows_by_event, labels, doppler, track_lookup


def _doppler_vector(dop):
    """Extract the defined Doppler feature vector (NaN when missing)."""
    if not dop:
        return [math.nan] * len(DOPPLER_FEATURE_NAMES)
    low = dop.get("low") or {}
    cp = low.get("couplet") or {}
    thr = (dop.get("parameters") or {})
    th_s = None
    th_dv = None
    low_cp = low.get("flags")  # flags present; thresholds are stored per scan, not per cell
    def num(x):
        try:
            if x is None:
                return math.nan
            xf = float(x)
            return xf if math.isfinite(xf) else math.nan
        except Exception:
            return math.nan
    sign = cp.get("sign_change")
    return [
        num(low.get("valid_fraction_cell")),
        num(low.get("span")),
        num(low.get("rot_vel_est")),
        num(low.get("abs_shear_max")),
        num(low.get("abs_shear_p95")),
        num(cp.get("span")),
        num(cp.get("abs_shear_max")),
        math.nan if sign is None else (1.0 if sign else 0.0),
        num(dop.get("vertical_couplet_hits")),
        num(dop.get("n_elevations_processed")),
        num(th_s),
        num(th_dv),
    ]


def _doppler_vector_v2(dop, scan_thresholds_by_event):
    """Doppler features incl. per-scan adaptive thresholds (from cell params or scan)."""
    base = _doppler_vector(dop)
    if dop:
        th = scan_thresholds_by_event.get(str(dop.get("event"))) or {}
        base[10] = (math.nan if th.get("shear_abs_threshold") is None
                    else float(th["shear_abs_threshold"]))
        base[11] = (math.nan if th.get("dv_adjacent_threshold") is None
                    else float(th["dv_adjacent_threshold"]))
    return base


def build_dataset(root, version=None):
    """Join recorded cells + weak labels + Doppler metrics into a new dataset doc."""
    root = Path(root)
    rows_by_event, labels, doppler, track_lookup = load_recorded_bundle(root)
    # per-event lowest-scan thresholds from stored manifests (for Doppler features)
    scan_thr = {}
    man_dir = root / "data" / "structure_ml" / "events" / "manifests"
    if man_dir.exists():
        for p in sorted(man_dir.glob("*.json")):
            try:
                man = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            d = man.get("doppler") or {}
            if d.get("status") == "ok" and d.get("scans"):
                scan_thr[str(man.get("event_key"))] = (d["scans"][0] or {}).get("thresholds") or {}
    doc = {
        "schema": SCHEMA_DATASET,
        "version": version or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "created_at_utc": _now_iso(),
        "engine": "structure_ml",
        "status": STATUS,
        "active": False,
        "promoted": False,
        "source": ("DWD Open Data mesocyclones XML + sweep_vol_z/v (CC BY 4.0); "
                   "etichette weak L0 da pipeline Doppler+DBZH"),
        "target": {"class": TARGET_CLASS, "positive_state": "PRESENT",
                   "negative_state": "NOT_PRESENT",
                   "excluded_states": ["UNCERTAIN", "UNKNOWN"]},
        "feature_names_dbzh": list(F.FEATURE_NAMES),
        "feature_names_doppler": list(DOPPLER_FEATURE_NAMES),
        "rows": [],
        "class_coverage": {},
        "sources": {},
    }
    class_cov = {}
    n_events_obs = 0
    for event, rows in sorted(rows_by_event.items()):
        n_events_obs += 1
        for i, r in enumerate(rows):
            lab = labels.get((event, i))
            dop = doppler.get((event, i))
            state = "UNKNOWN"
            labels_map = {}
            if lab:
                labels_map = lab.get("labels") or {}
                state = labels_map.get(TARGET_CLASS, "UNKNOWN")
            if lab:
                for cid in EXP.NINE_CLASSES:
                    st = labels_map.get(cid, "UNKNOWN")
                    class_cov.setdefault(cid, {"PRESENT": 0, "NOT_PRESENT": 0,
                                               "UNCERTAIN": 0, "UNKNOWN": 0})
                    class_cov[cid][st] = class_cov[cid].get(st, 0) + 1
            key = "%s|%.4f|%.4f" % (event, float(r["lat"]), float(r["lon"]))
            tr = track_lookup.get(key) or {}
            row = {
                "event": event,
                "independent_event_id": (r.get("independent_event_id")
                                         or (lab or {}).get("event_id") or event),
                "event_time": r.get("event_time"),
                "site": r.get("site") or r.get("radar_site"),
                "lat": r.get("lat"), "lon": r.get("lon"),
                "cell_index": i,
                "label_rotation_state": state,
                "target": (1 if state == "PRESENT" else (0 if state == "NOT_PRESENT" else None)),
                "labels": labels_map,
                "has_weak_label": bool(lab),
                "has_doppler": bool(dop),
                "track_id": tr.get("track_id"),
                "track_n_detections": tr.get("track_n_detections"),
                "dbzh": {k: r.get(k) for k in (
                    "area_km2", "max_dbz", "mean_dbz", "p95_dbz", "area45_km2",
                    "frac45", "n_core45", "grad95_dbz_km", "texture_dbz",
                    "compactness", "eccentricity", "major_km", "minor_km",
                    "range_km", "dmin_km", "centdist_km")},
                "doppler_features": (_doppler_vector_v2(dop, scan_thr)
                                     if dop else [math.nan] * len(DOPPLER_FEATURE_NAMES)),
            }
            # feature_vector needs the flat fields
            flat = dict(row["dbzh"])
            row["feature_vector_dbzh"] = F.feature_vector(flat)
            doc["rows"].append(row)
    doc["class_coverage"] = class_cov
    doc["sources"] = {
        "n_events_observations": n_events_obs,
        "n_cells": len(doc["rows"]),
        "n_labels": sum(1 for r in doc["rows"] if r["has_weak_label"]),
        "n_legacy_without_weak_label": sum(1 for r in doc["rows"] if not r["has_weak_label"]),
        "n_doppler": sum(1 for r in doc["rows"] if r["has_doppler"]),
        "n_tracks": len(set(r["track_id"] for r in doc["rows"] if r.get("track_id"))),
    }
    return doc


def _eligible_rows(doc, want_doppler=False):
    rows = []
    for r in doc["rows"]:
        if r.get("target") is None:
            continue
        if want_doppler:
            dv = r.get("doppler_features") or []
            if not dv or any(v is None or (isinstance(v, float) and not math.isfinite(v))
                             for v in dv):
                continue
        rows.append(r)
    return rows


def run_experiments(doc, n_boot=EXP.BOOTSTRAP_N):
    """Run DBZH-only and DBZH+Doppler experiments on the new dataset."""
    out = {
        "schema": SCHEMA_METRICS,
        "generated_at_utc": _now_iso(),
        "engine": "structure_ml",
        "status": STATUS,
        "active": False,
        "promoted": False,
        "dataset_version": doc["version"],
        "target": doc["target"],
        "class_coverage": doc["class_coverage"],
        "datasets": {},
    }
    for name, want_dop in (("dbzh_only", False), ("dbzh_plus_doppler", True)):
        rows = _eligible_rows(doc, want_doppler=want_dop)
        X = np.asarray([r["feature_vector_dbzh"] for r in rows], np.float64)
        if want_dop:
            D = np.asarray([r["doppler_features"] for r in rows], np.float64)
            X = np.hstack([X, D])
        y = np.asarray([int(r["target"]) for r in rows], np.int64)
        groups = np.asarray([str(r["independent_event_id"]) for r in rows])
        ind_events = sorted(set(groups.tolist()))
        entry = {
            "n_cells": int(len(rows)),
            "n_positive": int(y.sum()) if len(y) else 0,
            "n_negative": int((y == 0).sum()) if len(y) else 0,
            "n_event_observations": len(set(r["event"] for r in rows)),
            "n_independent_events": len(ind_events),
            "independent_event_ids": ind_events,
            "excluded_uncertain_or_unknown": (
                sum(1 for r in doc["rows"] if r.get("has_weak_label"))
                - len(_eligible_rows(doc, False))),
            "excluded_unlabeled_legacy_rows": sum(
                1 for r in doc["rows"] if not r.get("has_weak_label")),
            "excluded_missing_doppler": (len(_eligible_rows(doc, False)) - len(rows)) if want_dop else 0,
            "verdict": EXP.verdict_block(
                len(rows), int(y.sum()) if len(y) else 0,
                len(set(r["event"] for r in rows)), len(ind_events)),
        }
        if len(ind_events) >= 2 and entry["n_positive"] >= 1 and entry["n_negative"] >= 1:
            try:
                oof, folds = EXP.loeo_oof(X, y, groups)
                ev = EXP.evaluate_models(X, y, groups, oof, baselines=True,
                                         n_boot=n_boot)
                ev["folds"] = folds
                entry["evaluation"] = ev
                entry["models"] = ev["models"]
                entry["baselines"] = ev["baselines"]
                entry["paired_vs_baseline_max_dbz"] = ev["paired_vs_baseline_max_dbz"]
            except Exception as exc:
                entry["evaluation_error"] = repr(exc)
        else:
            entry["evaluation_error"] = "insufficient_class_or_event_variation_for_loeo"
        out["datasets"][name] = entry
    # overall verdict: both experiments must be conclusive; otherwise insufficient
    v1 = out["datasets"]["dbzh_only"]["verdict"]
    v2 = out["datasets"]["dbzh_plus_doppler"]["verdict"]
    both_samples_ok = bool(v1["conclusive"] and v2["conclusive"])
    findings = []
    dbzh_beats = None
    for name in ("dbzh_only", "dbzh_plus_doppler"):
        ent = out["datasets"][name]
        if "models" not in ent:
            continue
        best_base_auc = max(float((b or {}).get("roc_auc") or 0.0)
                            for b in (ent.get("baselines") or {}).values())
        best_base_pr = max(float((b or {}).get("pr_auc") or 0.0)
                           for b in (ent.get("baselines") or {}).values())
        best_model_auc = max(float((ent["models"].get(mn) or {}).get("roc_auc") or 0.0)
                             for mn in ("logistic", "mlp"))
        best_model_pr = max(float((ent["models"].get(mn) or {}).get("pr_auc") or 0.0)
                            for mn in ("logistic", "mlp"))
        beats = bool(best_model_auc > best_base_auc and best_model_pr > best_base_pr)
        ent["models_vs_best_baseline"] = {
            "best_model_roc_auc": round(best_model_auc, 5),
            "best_model_pr_auc": round(best_model_pr, 5),
            "best_baseline_roc_auc": round(best_base_auc, 5),
            "best_baseline_pr_auc": round(best_base_pr, 5),
            "models_beat_best_baseline_both_auc_pr": beats,
        }
        if name == "dbzh_only":
            dbzh_beats = beats
            findings.append(
                "DBZH-only: modelli %s le baseline (AUC %.3f/PR %.3f vs baseline %.3f/%.3f)"
                % ("battono" if beats else "NON battono", best_model_auc, best_model_pr,
                   best_base_auc, best_base_pr))
        else:
            findings.append(
                "DBZH+Doppler: AUC %.3f / PR %.3f ma le feature Doppler SONO le stesse "
                "grandezze che definiscono l'etichetta weak -> accuratezza costitutivamente "
                "tautologica, NON evidenza predittiva indipendente"
                % (best_model_auc, best_model_pr))
    out["verdict"] = {
        "conclusive": both_samples_ok,
        "sample_size_gate_passed": both_samples_ok,
        "verdict": (None if both_samples_ok else EXP.VERDICT_INSUFFICIENT),
        "finding": "; ".join(findings) if findings else None,
        "dbzh_only_models_beat_baseline": dbzh_beats,
        "doppler_target_leakage": True,
        "reasons": sorted(set((v1.get("reasons") or []) + (v2.get("reasons") or []))),
        "thresholds": v1.get("thresholds"),
        "counts": v1.get("counts"),
        "note": ("Nessuna promozione. Il gate campioni e' quello F3B pre-dichiarato "
                 "(>=5 eventi indipendenti, >=10 positivi); il confronto con le baseline "
                 "e il fatto che le feature Doppler definiscono l'etichetta sono riportati "
                 "esplicitamente (leggi i campi finding/dbzh_only_models_beat_baseline)."),
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Motore B revival experiments (EXPERIMENTAL)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--version", default=None)
    ap.add_argument("--n-bootstrap", type=int, default=EXP.BOOTSTRAP_N)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    version = args.version or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    doc = build_dataset(root, version=version)
    met = run_experiments(doc, n_boot=args.n_bootstrap)
    doc_path = root / "data" / "structure_ml" / "datasets" / ("structure_ml_revival_%s.json" % version)
    met_path = root / "metrics" / "structure_ml" / ("experiments_revival_%s.json" % version)
    if not args.no_write:
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        met_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        met["dataset_path"] = str(doc_path.relative_to(root)).replace("\\", "/")
        met["metrics_path"] = str(met_path.relative_to(root)).replace("\\", "/")
        met_path.write_text(json.dumps(met, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("revival dataset: %d cells, %d events obs, target positives=%d" % (
        doc["sources"]["n_cells"], doc["sources"]["n_events_observations"],
        met["datasets"]["dbzh_only"]["n_positive"]))
    print("verdict:", met["verdict"]["verdict"] or "sample_size_gate_passed",
          met["verdict"]["reasons"])
    if met["verdict"].get("finding"):
        print("finding:", met["verdict"]["finding"])
    if not args.no_write:
        print("written:", doc_path, met_path)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
