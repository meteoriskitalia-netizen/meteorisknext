# -*- coding: utf-8 -*-
"""Motore B - Fase 3B: esperimenti ML sui dati esistenti (EXPERIMENTAL).

Regole applicate (direttiva Fase 3B):
  * i dati REALI registrati (data/structure_ml/events/*.jsonl) e il SEED
    legacy (seed_cells_108.json) sono valutati SEPARATAMENTE e non vengono
    mai mescolati per dichiarare prestazioni;
  * split per evento (leave-one-event-out) e per evento INDIPENDENTE (regola
    B2A 20 km / 30 min di engines.structure_ml.events): il seed ha 6 eventi ma
    5 indipendenti (eventi 2 e 3 fusi); i 2 eventi reali registrati sono 2
    rilevazioni dello stesso evento indipendente (1);
  * modelli: logistic regression L2 (lambda=5) e MLP 1 hidden (8 tanh,
    seed 20261230) come nel trainer esistente; baseline: singola feature
    max_dbz (obbligatoria) + p95_dbz, area_km2, area45_km2. dmin_km e
    centdist_km NON sono usate come feature (dipendono dall'etichetta);
  * metriche: ROC-AUC, PR-AUC, Brier, ECE 5 bin + reliability table, matrice
    di confusione a soglia 0.5, precision/recall/F1, CI bootstrap per evento;
  * con pochi eventi/positivi il verdetto e' esplicito:
    "NON CONCLUSIVO — CAMPIONI INSUFFICIENTI";
  * nessuna promozione: stato EXPERIMENTAL, active=false; i file legacy
    (models/structure_ml/student_latest.json, teacher_latest.json,
    metrics/structure_ml/latest.json, ...) NON vengono toccati.

Uso:
  python -m engines.structure_ml.experiments --root .
  (richiede la cache Doppler opzionale data/structure_ml/doppler_features_f3b.json
   per la parte Doppler; senza cache la sezione Doppler e' dichiarata non eseguita)
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.structure_ml import comparison  # noqa: E402
from engines.structure_ml import dataset as ds  # noqa: E402
from engines.structure_ml import doppler_features as DOPF  # noqa: E402
from engines.structure_ml import events as EV  # noqa: E402
from engines.structure_ml import features as F  # noqa: E402
from engines.structure_ml.model import MLPClassifier, fit_logistic, sigmoid  # noqa: E402

SCHEMA = "meteorisk-structure-ml-f3b-experiments-v1"
SCHEMA_CHECKPOINT = "meteorisk-structure-ml-f3b-checkpoint-v1"
STATUS = "EXPERIMENTAL"
VERDICT_INSUFFICIENT = "NON CONCLUSIVO — CAMPIONI INSUFFICIENTI"

SEED_MODEL = 20261230
LAMBDA = 5.0
HIDDEN = 8
MLP_EPOCHS = 80
MLP_LR = 0.03
THRESHOLD = 0.5
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 20261231
MIN_INDEPENDENT_EVENTS = 5
MIN_POSITIVES = 10
EVENT_RULE = {"link_km": 20.0, "link_min": 30.0,
              "source": "engines.structure_ml.events DEFAULT_B2A_EVENT_RULE"}

BASELINE_FEATURES = {
    "baseline_max_dbz": "maxZ",
    "baseline_p95_dbz": "p95Z",
    "baseline_area_km2": "log_area",
    "baseline_area45_km2": "log1p_a45",
}
MODEL_NAMES = ("logistic", "mlp")
NINE_CLASSES = (
    "convective_cell", "intense_convective_cell", "organized_convective_cell",
    "supercell", "rotation_signature", "squall_line", "bow_echo",
    "hail_potential", "dissipation",
)


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _round(x, n=5):
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(xf):
        return None
    return round(xf, n)


# ---------------------------------------------------------------------------
# Dataset split (seed vs real, never mixed) + independent event mapping
# ---------------------------------------------------------------------------
def load_split(root):
    """Load the labelled cells and split them by origin (seed vs recorded)."""
    route = ds.load_dataset(root)
    rows = route["rows"]
    seed_rows = [r for r in rows if r.get("origin") == "seed_pilot_dwd_48h_demo"]
    real_rows = [r for r in rows if r.get("origin") == "recorded_dwd_event"]
    other = [r for r in rows if r.get("origin") not in
             ("seed_pilot_dwd_48h_demo", "recorded_dwd_event")]
    return {
        "all": rows, "seed_rows": seed_rows, "real_rows": real_rows,
        "other_rows": other, "sources": route["sources"],
        "duplicates_removed": route["duplicates_removed"],
    }


def seed_independent_event_map(root, seed_rows):
    seed_path = Path(root) / "data" / "structure_ml" / "seed_cells_108.json"
    obs = EV.observations_from_seed(seed_path)
    rep = EV.resolve_independent_events(obs, link_km=EVENT_RULE["link_km"],
                                        link_min=EVENT_RULE["link_min"])
    key_to_ind = {}
    for ev in rep["events"]:
        for m in ev["members"]:
            key_to_ind[str(m["key"])] = ev["event_id"]
    # fallback for any seed event key not present in metadata (should not happen)
    for r in seed_rows:
        k = str(r["event"])
        key_to_ind.setdefault(k, k)
    return key_to_ind, rep


def real_event_metadata(root):
    """Event observation metadata from data/structure_ml/events/manifests/*.json."""
    out = {}
    mdir = Path(root) / "data" / "structure_ml" / "events" / "manifests"
    if not mdir.exists():
        return out
    for p in sorted(mdir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        key = d.get("event_key") or p.stem
        out[str(key)] = {
            "key": str(key),
            "source": "dwd_meso_xml",
            "time_utc": d.get("event_time_utc"),
            "lat": (d.get("event_point") or {}).get("lat"),
            "lon": (d.get("event_point") or {}).get("lon"),
            "site": d.get("site"),
            "sites": d.get("sites") or [],
            "dwd_event_id": d.get("dwd_event_id"),
            "label": d.get("label"),
            "cells": d.get("cells"),
            "status": d.get("status"),
            "scan_summary": d.get("scan_summary"),
            "total_bytes_downloaded": d.get("total_bytes_downloaded"),
        }
    return out


def real_independent_event_map(root, real_rows):
    meta = real_event_metadata(root)
    obs = []
    for key, m in meta.items():
        if m.get("time_utc") and m.get("lat") is not None:
            obs.append({"key": key, "source": "dwd_meso_xml", "time_utc": m["time_utc"],
                        "lat": m["lat"], "lon": m["lon"], "site": m.get("site"),
                        "sites": m.get("sites") or [], "dwd_event_id": m.get("dwd_event_id")})
    known = set(meta.keys())
    for r in real_rows:
        k = str(r["event"])
        if k not in known and k not in {o["key"] for o in obs}:
            obs.append({"key": k, "source": "recorded_row", "time_utc": r.get("event_time"),
                        "lat": r.get("lat"), "lon": r.get("lon"), "site": r.get("site")})
    if not obs:
        return {str(r["event"]): str(r["event"]) for r in real_rows}, None
    rep = EV.resolve_independent_events(obs, link_km=EVENT_RULE["link_km"],
                                        link_min=EVENT_RULE["link_min"])
    key_to_ind = {}
    for ev in rep["events"]:
        for m in ev["members"]:
            key_to_ind[str(m["key"])] = ev["event_id"]
    for r in real_rows:
        key_to_ind.setdefault(str(r["event"]), str(r["event"]))
    return key_to_ind, rep


# ---------------------------------------------------------------------------
# Metrics (OOF only; no random row split)
# ---------------------------------------------------------------------------
def confusion_at(y, p, threshold=THRESHOLD):
    y = np.asarray(y, np.int64)
    p = np.asarray(p, np.float64)
    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    acc = (tp + tn) / len(y) if len(y) else None
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": _round(prec), "recall": _round(rec),
        "f1": _round(f1), "specificity": _round(spec),
        "accuracy": _round(acc),
        "note": "soglia 0.5 fissa a priori; con pochi positivi la matrice e' descrittiva",
    }


def continuous_metrics(y, scores, with_probability_metrics=True):
    y = np.asarray(y, np.int64)
    s = np.asarray(scores, np.float64)
    out = {
        "n": int(len(y)), "n_positives": int((y == 1).sum()),
        "n_negatives": int((y == 0).sum()),
        "roc_auc": _round(F.roc_auc(y, s), 5),
        "pr_auc": _round(F.average_precision(y, s), 5),
    }
    if with_probability_metrics:
        out["brier"] = _round(F.brier_score(y, s), 6)
        out["ece_5bin"] = _round(F.ece_score(y, s, 5), 5)
        out["reliability_5bin"] = F.reliability_table(y, s, 5)
        out["confusion_at_0.5"] = confusion_at(y, s, THRESHOLD)
    else:
        out["brier"] = None
        out["ece_5bin"] = None
        out["note"] = "baseline a singola feature grezza: solo metriche di ranking"
    return out


def _event_bootstrap_replicates(groups, n_boot, seed):
    groups = np.asarray(groups)
    evs = sorted(set(groups.tolist()))
    rng = np.random.default_rng(int(seed))
    reps = []
    for _ in range(int(n_boot)):
        picked = rng.integers(0, len(evs), size=len(evs))
        idx = np.concatenate([np.where(groups == evs[int(j)])[0] for j in picked])
        reps.append((tuple(sorted(picked.tolist())), idx))
    return evs, reps


def bootstrap_event_ci(y, scores, groups, *, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    """Event-level percentile bootstrap CI for ROC-AUC and PR-AUC (pooled OOF)."""
    y = np.asarray(y, np.int64)
    s = np.asarray(scores, np.float64)
    evs, reps = _event_bootstrap_replicates(groups, n_boot, seed)
    aucs, aps = [], []
    seen_ms = set()
    for ms, idx in reps:
        seen_ms.add(ms)
        yb = y[idx]
        if (yb == 1).sum() == 0 or (yb == 0).sum() == 0:
            continue
        a = F.roc_auc(yb, s[idx])
        p = F.average_precision(yb, s[idx])
        if a is not None:
            aucs.append(float(a))
        if p is not None:
            aps.append(float(p))

    def _ci(vals):
        if not vals:
            return {"ci_low": None, "ci_high": None, "mean": None, "n_valid_replicates": 0}
        arr = np.asarray(vals, np.float64)
        return {"ci_low": _round(np.percentile(arr, 2.5), 5),
                "ci_high": _round(np.percentile(arr, 97.5), 5),
                "mean": _round(arr.mean(), 5),
                "n_valid_replicates": int(arr.size)}

    return {
        "unit": "independent_event",
        "n_events": len(evs),
        "n_bootstrap": int(n_boot),
        "seed": int(seed),
        "n_unique_event_multisets": len(seen_ms),
        "note": ("con pochi eventi il bootstrap per evento ha pochi insiemi distinti: "
                 "gli intervalli sono instabili e non vanno letti come precisione stimata"),
        "roc_auc": _ci(aucs),
        "pr_auc": _ci(aps),
    }


def paired_bootstrap_delta(y, score_a, score_b, groups, *, metric="roc_auc",
                           n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    y = np.asarray(y, np.int64)
    a = np.asarray(score_a, np.float64)
    b = np.asarray(score_b, np.float64)
    fn = F.roc_auc if metric == "roc_auc" else F.average_precision
    _evs, reps = _event_bootstrap_replicates(groups, n_boot, seed)
    deltas = []
    for _ms, idx in reps:
        yb = y[idx]
        if (yb == 1).sum() == 0 or (yb == 0).sum() == 0:
            continue
        va, vb = fn(yb, a[idx]), fn(yb, b[idx])
        if va is None or vb is None:
            continue
        deltas.append(float(va) - float(vb))
    if not deltas:
        return {"metric": metric, "mean_delta": None, "ci_low": None, "ci_high": None,
                "n_valid_replicates": 0}
    arr = np.asarray(deltas, np.float64)
    return {"metric": metric, "mean_delta": _round(arr.mean(), 5),
            "ci_low": _round(np.percentile(arr, 2.5), 5),
            "ci_high": _round(np.percentile(arr, 97.5), 5),
            "n_valid_replicates": int(arr.size),
            "note": "delta = score_a - score_b, bootstrap per evento (paired)"}


# ---------------------------------------------------------------------------
# LOEO evaluation
# ---------------------------------------------------------------------------
def loeo_oof(X, y, groups, models=MODEL_NAMES, *, lam=LAMBDA, hidden=HIDDEN,
             epochs=MLP_EPOCHS, lr=MLP_LR, seed=SEED_MODEL):
    """Leave-one-event-out OOF predictions; standardisation refit per fold."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.int64)
    groups = np.asarray([str(g) for g in groups])
    evs = sorted(set(groups.tolist()))
    if len(evs) < 2:
        raise ValueError("loeo needs at least 2 groups, got %d" % len(evs))
    oof = {m: np.full(len(y), np.nan, dtype=np.float64) for m in models}
    fold_rows = []
    for ev in evs:
        te = groups == ev
        tr = ~te
        mu, sd = F.standardize_fit(X[tr])
        sd = np.where(sd < 1e-9, 1.0, sd)
        Ztr = (X[tr] - mu) / sd
        Zte = (X[te] - mu) / sd
        row = {"group": ev, "n_test": int(te.sum()),
               "positives_test": int(y[te].sum()),
               "n_train": int(tr.sum()), "positives_train": int(y[tr].sum())}
        if "logistic" in models:
            w = fit_logistic(Ztr, y[tr].astype(float), lam=lam)
            oof["logistic"][te] = sigmoid(w[0] + Zte @ w[1:])
            row["logistic_max_score_test"] = _round(float(oof["logistic"][te].max()), 5)
        if "mlp" in models:
            mlp = MLPClassifier(X.shape[1], hidden=hidden, seed=seed)
            mlp.fit(Ztr, y[tr], epochs=epochs, lr=lr, seed=seed)
            oof["mlp"][te] = mlp.predict_proba(Zte)
            row["mlp_max_score_test"] = _round(float(oof["mlp"][te].max()), 5)
        fold_rows.append(row)
    return oof, fold_rows


def evaluate_models(X, y, groups, model_oof, baselines=True, *,
                    n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    """Metrics + event bootstrap CI for every OOF model and baseline."""
    groups = np.asarray([str(g) for g in groups])
    res = {
        "evaluation": "leave_one_event_out",
        "groups": sorted(set(groups.tolist())),
        "n_groups": len(set(groups.tolist())),
        "n_cells": int(len(y)),
        "n_positives": int(np.asarray(y).sum()),
        "models": {},
        "baselines": {},
        "paired_vs_baseline_max_dbz": {},
    }
    for m, probs in model_oof.items():
        met = continuous_metrics(y, probs, with_probability_metrics=True)
        met["bootstrap_event_ci"] = bootstrap_event_ci(y, probs, groups,
                                                       n_boot=n_boot, seed=seed)
        res["models"][m] = met
    base_scores = {}
    if baselines:
        for bname, fname in BASELINE_FEATURES.items():
            j = F.FEATURE_NAMES.index(fname)
            s = X[:, j]
            base_scores[bname] = s
            met = continuous_metrics(y, s, with_probability_metrics=False)
            met["source_feature"] = fname
            met["bootstrap_event_ci"] = bootstrap_event_ci(y, s, groups,
                                                           n_boot=n_boot, seed=seed)
            res["baselines"][bname] = met
        maxz = base_scores["baseline_max_dbz"]
        for m, probs in model_oof.items():
            res["paired_vs_baseline_max_dbz"][m] = {
                "roc_auc": paired_bootstrap_delta(y, probs, maxz, groups, metric="roc_auc",
                                                  n_boot=n_boot, seed=seed),
                "pr_auc": paired_bootstrap_delta(y, probs, maxz, groups, metric="pr_auc",
                                                 n_boot=n_boot, seed=seed),
            }
    return res


def verdict_block(n_cells, n_positives, n_obs_events, n_ind_events, extra_reasons=None):
    reasons = []
    if n_ind_events < MIN_INDEPENDENT_EVENTS:
        reasons.append("independent_events_%d_lt_%d" % (n_ind_events, MIN_INDEPENDENT_EVENTS))
    if n_positives < MIN_POSITIVES:
        reasons.append("positives_%d_lt_%d" % (n_positives, MIN_POSITIVES))
    if extra_reasons:
        reasons.extend(extra_reasons)
    conclusive = len(reasons) == 0
    return {
        "conclusive": conclusive,
        "verdict": None if conclusive else VERDICT_INSUFFICIENT,
        "reasons": reasons,
        "thresholds": {"min_independent_events": MIN_INDEPENDENT_EVENTS,
                       "min_positives": MIN_POSITIVES},
        "counts": {"n_cells": int(n_cells), "n_positives": int(n_positives),
                   "n_event_observations": int(n_obs_events),
                   "n_independent_events": int(n_ind_events)},
    }


# ---------------------------------------------------------------------------
# Final checkpoints (experimental, separate from legacy models)
# ---------------------------------------------------------------------------
def fit_final(X, y, *, lam=LAMBDA, hidden=HIDDEN, epochs=MLP_EPOCHS,
              lr=MLP_LR, seed=SEED_MODEL):
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.int64)
    mu, sd = F.standardize_fit(X)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (X - mu) / sd
    w = fit_logistic(Z, y.astype(float), lam=lam)
    mlp = MLPClassifier(X.shape[1], hidden=hidden, seed=seed)
    mlp.fit(Z, y, epochs=epochs, lr=lr, seed=seed)
    return {
        "feature_mean": [round(float(v), 8) for v in mu],
        "feature_std": [round(float(v), 8) for v in sd],
        "logistic": {"lambda": float(lam),
                     "coef": [round(float(v), 8) for v in w],
                     "intercept_index": 0},
        "mlp": dict(mlp.to_dict(), hidden=int(hidden), seed=int(seed),
                    epochs=int(epochs), lr=float(lr)),
    }


def predict_with_checkpoint(ckpt, X):
    """Recover predictions from a saved experiment checkpoint (reloadable)."""
    X = np.asarray(X, np.float64)
    mu = np.asarray(ckpt["feature_mean"], np.float64)
    sd = np.asarray(ckpt["feature_std"], np.float64)
    Z = (X - mu) / np.where(sd < 1e-9, 1.0, sd)
    w = np.asarray(ckpt["logistic"]["coef"], np.float64)
    p_log = sigmoid(w[0] + Z @ w[1:])
    mlp = MLPClassifier.from_dict(ckpt["mlp"])
    p_mlp = mlp.predict_proba(Z)
    return p_log, p_mlp


def save_checkpoint(path, *, version, created_at, dataset_name, origin, rows,
                    X, y, groups, feature_names, ckpt, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": SCHEMA_CHECKPOINT,
        "engine": "structure_ml",
        "model_version": version,
        "created_at": created_at,
        "state": STATUS,
        "active": False,
        "promoted": False,
        "dataset": dataset_name,
        "origin": origin,
        "n_cells": int(len(y)),
        "n_positives": int(np.asarray(y).sum()),
        "groups": sorted(set(str(g) for g in groups)),
        "features": list(feature_names),
        "checkpoint": ckpt,
        "note": ("checkpoint sperimentale Fase 3B: non promosso, non attivo; "
                 "ripristinabile con predict_with_checkpoint; i modelli legacy "
                 "in models/structure_ml/ non sono stati modificati"),
    }
    if extra:
        doc.update(extra)
    body = json.dumps(doc, ensure_ascii=False, indent=1) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(body)
    return {"file": str(path.name), "bytes": len(body.encode("utf-8")),
            "sha256": sha256_bytes(body.encode("utf-8"))}


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def run_dataset_experiment(rows, groups, *, dataset_name, with_baselines=True,
                           n_boot=BOOTSTRAP_N):
    X, y = F.matrix(rows)
    oof, folds = loeo_oof(X, y, groups)
    ev = evaluate_models(X, y, groups, oof, baselines=with_baselines,
                         n_boot=n_boot)
    ev["folds"] = folds
    ev["dataset"] = dataset_name
    return X, y, oof, ev


def _doppler_cache_load(path, real_rows, root=None):
    """Load Doppler feature cache and align to real_rows by (event, lat, lon)."""
    p = Path(path)
    if not p.exists():
        return None, {"status": "not_available", "reason": "doppler_feature_cache_missing",
                      "path": (str(p.relative_to(root)).replace("\\", "/") if root else p.name)}
    doc = json.loads(p.read_text(encoding="utf-8"))
    cells = doc.get("cells") or []
    idx = {}
    for c in cells:
        key = (str(c.get("event")), round(float(c.get("lat")), 4),
               round(float(c.get("lon")), 4))
        idx[key] = c
    aligned = []
    missing = []
    for r in real_rows:
        key = (str(r.get("event")), round(float(r.get("lat")), 4),
               round(float(r.get("lon")), 4))
        c = idx.get(key)
        if c is None:
            missing.append({"event": key[0], "lat": key[1], "lon": key[2]})
        aligned.append(c)
    src_summary = {}
    for k, ev in (doc.get("source_events") or {}).items():
        scans = ev.get("scans") or []
        low = min(scans, key=lambda s: s.get("elevation_deg", 99)) if scans else {}
        src_summary[k] = {
            "site": ev.get("site"), "event_time_utc": ev.get("event_time_utc"),
            "n_cells": ev.get("n_cells"), "n_recorded_rows": ev.get("n_recorded_rows"),
            "n_scans_dbzh": ev.get("n_scans_dbzh"),
            "n_scans_vradh": ev.get("n_scans_vradh"),
            "all_hashes_match_manifest": ev.get("all_hashes_match_manifest"),
            "lowest_elevation_measurements": {
                "elevation_deg": low.get("elevation_deg"),
                "valid_time_utc": low.get("valid_time_utc"),
                "nyquist": low.get("nyquist"),
                "dealias_status": low.get("dealias_status"),
                "dealias_regions": low.get("dealias_regions"),
                "dealias_folded_gates": low.get("dealias_folded_gates"),
                "dealias_unresolved_gates": low.get("dealias_unresolved_gates"),
                "valid_fraction_scan": low.get("valid_fraction_scan"),
                "shear_p50": low.get("shear_p50"),
                "shear_p99": low.get("shear_p99"),
            },
            "dealias_status_all_scans": sorted(set(str(s.get("dealias_status")) for s in scans)),
        }
    meta = {
        "status": "available" if not missing else "partial",
        "path": (str(p.relative_to(root)).replace("\\", "/") if root else p.name),
        "schema": doc.get("schema"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "feature_names": doc.get("feature_names") or DOPF.FEATURE_NAMES,
        "n_cache_cells": len(cells),
        "n_aligned_rows": sum(1 for a in aligned if a is not None),
        "n_missing_rows": len(missing),
        "missing_rows": missing[:20],
        "source_events_summary": src_summary,
        "parameters": doc.get("parameters"),
        "license": doc.get("license"),
        "attribution": doc.get("attribution"),
        "note_cache": doc.get("note"),
    }
    return (aligned, meta)


def run_doppler_experiment(real_rows, groups, indep_groups, cache_path, *,
                           n_boot=BOOTSTRAP_N, root=None):
    """Returns (doc, pack); pack is None when the experiment is not evaluable."""
    aligned, meta = _doppler_cache_load(cache_path, real_rows, root=root)
    if aligned is None:
        return dict(meta, status="not_executed"), None
    keep_mask = np.asarray([a is not None for a in aligned], dtype=bool)
    sub_rows = [r for r, k in zip(real_rows, keep_mask) if k]
    sub_groups = np.asarray(groups)[keep_mask]
    X_base, y = F.matrix(sub_rows)
    X_dop = np.full((len(sub_rows), len(DOPF.FEATURE_NAMES)), np.nan, dtype=np.float64)
    for i, a in enumerate(aligned):
        if a is not None:
            for j, name in enumerate(DOPF.FEATURE_NAMES):
                v = (a.get("features") or {}).get(name)
                if v is not None:
                    X_dop[i, j] = float(v)
    complete = np.all(np.isfinite(X_dop), axis=1)
    n_complete = int(complete.sum())
    n_excluded = int(len(sub_rows) - n_complete)
    out = {
        "status": "executed" if n_complete >= 4 else "insufficient_complete_rows",
        "source": meta,
        "feature_names": list(DOPF.FEATURE_NAMES),
        "n_rows_aligned": int(len(sub_rows)),
        "n_rows_complete_case": n_complete,
        "n_rows_excluded_missing_doppler": n_excluded,
        "missing_policy": ("complete-case: le celle con feature Doppler mancanti "
                           "restano mancanti e sono escluse dai modelli Doppler "
                           "(nessuna imputazione, nessuno zero inventato)"),
    }
    if n_complete < 4 or len(set(sub_groups[complete].tolist())) < 2:
        out["reason"] = "insufficient_complete_rows_or_groups"
        return out, None
    rows_c = [r for r, c in zip(sub_rows, complete) if c]
    groups_c = sub_groups[complete]
    Xc = X_base[complete]
    Xd = np.hstack([Xc, X_dop[complete]])
    yc = y[complete]
    oof_base, folds_base = loeo_oof(Xc, yc, groups_c)
    oof_dop, folds_dop = loeo_oof(Xd, yc, groups_c)
    model_oof = {
        "logistic_dbzh_only": oof_base["logistic"],
        "mlp_dbzh_only": oof_base["mlp"],
        "logistic_dbzh_doppler": oof_dop["logistic"],
        "mlp_dbzh_doppler": oof_dop["mlp"],
    }
    ev = evaluate_models(Xc, yc, groups_c, model_oof, baselines=True, n_boot=n_boot)
    ev["folds"] = {"dbzh_only": folds_base, "dbzh_doppler": folds_dop}
    deltas = {}
    for m_base, m_dop in (("logistic_dbzh_only", "logistic_dbzh_doppler"),
                          ("mlp_dbzh_only", "mlp_dbzh_doppler")):
        deltas["%s__minus__%s" % (m_dop, m_base)] = {
            "roc_auc": paired_bootstrap_delta(yc, model_oof[m_dop], model_oof[m_base],
                                              groups_c, metric="roc_auc", n_boot=n_boot),
            "pr_auc": paired_bootstrap_delta(yc, model_oof[m_dop], model_oof[m_base],
                                             groups_c, metric="pr_auc", n_boot=n_boot),
        }
    out["evaluation"] = ev
    out["delta_doppler_vs_without"] = deltas
    indep_groups = np.asarray(indep_groups)
    indep_c = indep_groups[keep_mask][complete]
    n_ind_dop = len(set(str(g) for g in indep_c))
    out["n_event_observations"] = len(set(str(g) for g in groups_c))
    out["n_independent_events"] = n_ind_dop
    out["groups"] = sorted(set(str(g) for g in groups_c))
    out["complete_case_rows"] = [{"event": r.get("event"), "label": int(r.get("label", 0)),
                                  "max_dbz": r.get("max_dbz")} for r in rows_c]
    extra = ["complete_case_n_%d" % n_complete]
    if n_ind_dop < out["n_event_observations"]:
        extra.append("%d_observations_are_%d_independent_event" % (
            out["n_event_observations"], n_ind_dop))
    out["verdict"] = verdict_block(len(yc), int(yc.sum()), out["n_event_observations"],
                                   n_ind_dop, extra_reasons=extra)
    pack = {
        "model_oof": model_oof, "rows_c": rows_c, "Xc": Xc, "Xd": Xd,
        "yc": yc, "groups_c": groups_c,
    }
    return out, pack


def build_doppler_teacher_comparison(pack, n_boot=BOOTSTRAP_N):
    """Run the B2A Teacher/Student comparison rule on the real Doppler experiment."""
    if not pack:
        return {"executed": False, "reason": "doppler_experiment_not_executed",
                "distillation_authorized": False,
                "reasons": ["doppler_experiment_not_executed"]}
    model_oof = pack["model_oof"]
    Xc, yc, groups_c = pack["Xc"], pack["yc"], pack["groups_c"]
    samples = [{"sample_id": "real-%02d" % i,
                "event_id": str(g), "label": int(l)}
               for i, (g, l) in enumerate(zip(groups_c, yc))]
    scores = {
        "doppler_baseline": Xc[:, F.FEATURE_NAMES.index("maxZ")].tolist(),
        "logistic_regression": model_oof["logistic_dbzh_only"].tolist(),
        "mlp": model_oof["mlp_dbzh_only"].tolist(),
        "teacher": model_oof["logistic_dbzh_doppler"].tolist(),
    }
    rep = comparison.compare_models(
        samples, scores,
        student_inputs={"required": ["dbzh", "temporal"], "optional": ["doppler"]},
        n_bootstrap=int(n_boot), seed=BOOTSTRAP_SEED,
        min_independent_events=MIN_INDEPENDENT_EVENTS,
        min_positives=MIN_POSITIVES)
    rep["note_f3b"] = (
        "teacher = punteggio OOF del modello logistico DBZH+Doppler (proxy sperimentale "
        "delle feature Doppler; nessun checkpoint Teacher addestrato); student non "
        "addestrato in Fase 3B (student_inputs = specifica pianificata). La regola B2A "
        "richiede >=5 eventi indipendenti e >=10 positivi: non raggiunti -> distillazione "
        "NON autorizzata.")
    return rep


def build_class_coverage(seed_rows, real_rows):
    classes = {}
    for cid in NINE_CLASSES:
        classes[cid] = {"labeled_examples": 0, "status": "not_populated",
                        "note": "nessuna etichetta di classe nel dataset; solo proxy binaria L0"}
    return {
        "ontology_classes": list(NINE_CLASSES),
        "populated_classes": 0,
        "unpopulated_classes": len(NINE_CLASSES),
        "classes": classes,
        "available_supervision": {
            "seed": {"binary_proxy_label": "1 = cella con bordo piu' vicino al punto "
                     "evento DWD entro 5 km (1 positiva per evento)",
                     "label_level": "L0 (legacy seed, provenienza per riga assente)",
                     "rows": len(seed_rows), "positives": int(sum(int(r["label"]) for r in seed_rows))},
            "real": {"binary_proxy_label": "proximity_to_dwd_mesocyclone_point_within_5km_not_rotation_measured",
                     "label_level": "L0", "label_source": "dwd_mesocyclone_xml_point_rule_5km",
                     "rows": len(real_rows), "positives": int(sum(int(r["label"]) for r in real_rows))},
        },
        "note": ("le 9 classi dell'ontologia restano NON popolate: nessuna prestazione "
                 "per classe e' calcolabile; il modello binario non e' una classificazione "
                 "meteorologica delle 9 classi; le etichette restano L0 e non vengono "
                 "trasformate in L2/L3"),
    }


def run_all(root, *, n_boot=BOOTSTRAP_N, doppler_cache=None, write=True,
            version=None, checkpoints=True):
    root = Path(root).resolve()
    t0 = time.time()
    created = now_iso()
    split = load_split(root)
    seed_rows = split["seed_rows"]
    real_rows = split["real_rows"]

    # ----- seed -----
    seed_map, seed_rep = seed_independent_event_map(root, seed_rows)
    seed_obs_groups = np.asarray([str(r["event"]) for r in seed_rows])
    seed_ind_groups = np.asarray([seed_map.get(str(r["event"]), str(r["event"]))
                                  for r in seed_rows])
    Xs, ys, oof_s, ev_seed_ind = run_dataset_experiment(
        seed_rows, seed_ind_groups, dataset_name="seed_independent_events", n_boot=n_boot)
    _Xs2, _ys2, _oof_s2, ev_seed_legacy = run_dataset_experiment(
        seed_rows, seed_obs_groups, dataset_name="seed_legacy_6event_non_independent",
        n_boot=n_boot)
    seed_doc = {
        "origin": "seed_pilot_dwd_48h_demo",
        "source_file": "data/structure_ml/seed_cells_108.json",
        "label_level": "L0",
        "label_note": ("seed legacy: campi senza label_source/livello per riga; regola "
                       "binaria 1 positiva per evento (cella piu' vicina al punto evento "
                       "DWD entro 5 km), non rotazione misurata"),
        "n_cells": len(seed_rows),
        "n_positives": int(ys.sum()),
        "n_negatives": int(len(ys) - ys.sum()),
        "n_event_observations": len(set(seed_obs_groups.tolist())),
        "n_independent_events": len(set(seed_ind_groups.tolist())),
        "event_observations": sorted(set(seed_obs_groups.tolist())),
        "event_to_independent": seed_map,
        "independent_events_report": {
            "n_observations": seed_rep["n_observations"],
            "n_independent_events": seed_rep["n_independent_events"],
            "merge_relations": seed_rep["merge_relations"],
            "parameters": seed_rep["parameters"],
        },
        "known_defect": ("eventi 2 e 3 del seed (ros 12:55 e 13:00, 5 min) sono lo "
                         "stesso evento indipendente secondo la regola B2A; il LOEO a "
                         "6 eventi NON e' indipendente (riportato solo come confronto legacy)"),
        "evaluation_primary_independent_events": ev_seed_ind,
        "evaluation_legacy_6event_non_independent": ev_seed_legacy,
        "verdict": verdict_block(len(seed_rows), int(ys.sum()),
                                 len(set(seed_obs_groups.tolist())),
                                 len(set(seed_ind_groups.tolist()))),
    }

    # ----- real -----
    real_map, real_rep = real_independent_event_map(root, real_rows)
    real_groups = np.asarray([str(r["event"]) for r in real_rows])
    real_ind_groups = np.asarray([real_map.get(str(r["event"]), str(r["event"]))
                                  for r in real_rows])
    Xr, yr, oof_r, ev_real = run_dataset_experiment(
        real_rows, real_groups, dataset_name="real_2_observations_non_independent",
        n_boot=n_boot)
    n_ind_real = len(set(real_ind_groups.tolist()))
    ev_real_ind = {
        "evaluation": "leave_one_independent_event_out",
        "n_independent_events": n_ind_real,
        "evaluable": n_ind_real >= 2,
        "reason": None if n_ind_real >= 2 else (
            "un solo evento indipendente secondo la regola B2A 20 km / 30 min: "
            "i 2 eventi registrati sono 2 rilevazioni (isn 12:45, eis 12:50) dello "
            "stesso sistema; LOEO per evento indipendente impossibile"),
        "groups": sorted(set(real_ind_groups.tolist())),
    }
    real_meta = real_event_metadata(root)
    events_detail = []
    for ev in sorted(set(real_groups.tolist())):
        m = real_meta.get(ev, {})
        rr = [r for r in real_rows if str(r["event"]) == ev]
        events_detail.append({
            "event": ev, "site": m.get("site") or (rr[0].get("site") if rr else None),
            "event_time_utc": m.get("time_utc") or (rr[0].get("event_time") if rr else None),
            "n_cells": len(rr), "n_positives": int(sum(int(r["label"]) for r in rr)),
            "independent_event": real_map.get(ev),
            "label_level": "L0",
            "label_source": "dwd_mesocyclone_xml_point_rule_5km",
            "dwd_event_id": m.get("dwd_event_id"),
            "manifest_status": m.get("status"),
            "total_bytes_downloaded": m.get("total_bytes_downloaded"),
            "vradh_present_in_manifest_summary": bool((m.get("scan_summary") or {}).get("vradh")),
        })
    real_doc = {
        "origin": "recorded_dwd_event",
        "source_files": [s["path"] for s in split["sources"] if "events" in s["path"]],
        "label_level": "L0",
        "label_semantics": "proximity_to_dwd_mesocyclone_point_within_5km_not_rotation_measured",
        "label_source": "dwd_mesocyclone_xml_point_rule_5km",
        "n_cells": len(real_rows),
        "n_positives": int(yr.sum()),
        "n_negatives": int(len(yr) - yr.sum()),
        "n_event_observations": len(set(real_groups.tolist())),
        "n_independent_events": n_ind_real,
        "event_to_independent": real_map,
        "events": events_detail,
        "independent_events_report": {
            "n_observations": real_rep["n_observations"] if real_rep else None,
            "n_independent_events": real_rep["n_independent_events"] if real_rep else None,
            "merge_relations": real_rep["merge_relations"] if real_rep else [],
            "parameters": real_rep["parameters"] if real_rep else None,
        },
        "evaluation_loeo_2_observations_non_independent": ev_real,
        "evaluation_independent_event_loeo": ev_real_ind,
        "verdict": verdict_block(len(real_rows), int(yr.sum()),
                                 len(set(real_groups.tolist())), n_ind_real,
                                 extra_reasons=["2_observations_are_1_independent_event_and_not_independent"]),
    }

    # ----- Doppler experiment -----
    if doppler_cache is None:
        doppler_cache = root / "data" / "structure_ml" / "doppler_features_f3b.json"
    dop_doc, dop_pack = run_doppler_experiment(real_rows, real_groups, real_ind_groups,
                                               doppler_cache, n_boot=n_boot, root=root)
    tc = build_doppler_teacher_comparison(dop_pack, n_boot=n_boot)
    dop_doc["teacher_student_comparison"] = tc
    dop_doc["distillation_authorized"] = bool(tc.get("distillation_authorized")) if isinstance(tc, dict) else False
    if not dop_doc.get("distillation_authorized"):
        dop_doc["distillation_decision"] = (
            "DISTILLAZIONE NON ESEGUITA: il Teacher Doppler non dimostra un vantaggio "
            "misurabile rispetto alle baseline (regola B2A: >=5 eventi indipendenti e "
            ">=10 positivi, paired bootstrap CI>0); con 2 rilevazioni/1 evento indipendente "
            "e 2 positivi il risultato e' " + VERDICT_INSUFFICIENT)

    autosup = {
        "status": "not_appropriate_not_executed",
        "reason": ("nessun pretraining auto-supervisionato eseguito: 127 celle totali "
                   "(108 seed + 19 reali), 6+1 eventi indipendenti, nessun archivio di "
                   "patch/sequenze DBZH-RAW in git, 1 sola data di registrazione reale; "
                   "qualsiasi rappresentazione appresa sarebbe una demo di pipeline, "
                   "non evidenza"),
        "readiness_criteria": [
            "archivio patch/sequenze DBZH multi-evento (almeno decine di eventi indipendenti)",
            "storage fuori main (branch dati/artifact) con retention approvata",
            "validazione su evento indipendente + geografica",
        ],
    }

    doc = {
        "schema": SCHEMA,
        "engine": "structure_ml",
        "generated_at_utc": created,
        "status": STATUS,
        "active": False,
        "promoted": False,
        "evaluation_policy": {
            "split_unit": "evento / evento indipendente (nessuno split casuale per riga)",
            "seed_and_real_never_mixed": True,
            "threshold": THRESHOLD,
            "bootstrap": {"unit": "evento", "n_boot": int(n_boot), "seed": BOOTSTRAP_SEED},
            "excluded_features": ["dmin_km", "centdist_km"],
            "excluded_features_reason": "dipendono dalla distanza al punto evento (etichetta)",
            "hyperparameters": {"logistic_lambda": LAMBDA, "mlp_hidden": HIDDEN,
                                "mlp_epochs": MLP_EPOCHS, "mlp_lr": MLP_LR, "seed": SEED_MODEL},
            "event_rule": EVENT_RULE,
            "min_independent_events": MIN_INDEPENDENT_EVENTS,
            "min_positives": MIN_POSITIVES,
        },
        "class_coverage": build_class_coverage(seed_rows, real_rows),
        "datasets": {"seed": seed_doc, "real": real_doc},
        "doppler_experiment": dop_doc,
        "autosupervised": autosup,
        "limits": [
            "seed: 108 celle / 6 eventi (5 indipendenti) / 6 positivi, 2 giorni, 3 radar DWD (nord Germania), inverno; e' una demo di pipeline",
            "reale: 19 celle / 2 rilevazioni (1 evento indipendente) / 2 positivi, 1 giorno, 2 radar DWD; NON CONCLUSIONE",
            "etichette L0 proxy (prossimita' al punto evento DWD entro 5 km), non rotazione misurata; 9 classi non popolate",
            "feature solo 2D DBZH (12 scalari); nessuna sequenza/tracking/patch",
            "le feature Doppler esistono solo per le 19 celle reali (cache Fase 3B) e con parametri dealias/shear PLACEHOLDER non calibrati",
            "bootstrap per evento con 2-5 eventi: pochi insiemi distinti, CI instabili",
        ],
        "problems_and_open_questions": [
            "eventi 2 e 3 del seed non indipendenti (fusi)",
            "gate B1 (>=2 fold con >=10 positivi) strutturalmente irraggiungibile con 1 positiva/evento",
            "Teacher Doppler non addestrato; distillazione non autorizzata",
            "auto-supervisione non appropriata con i dati attuali",
            "soglie Doppler (fold_fraction/jump_factor/shear window) da calibrare",
        ],
        "rollback": [
            "Fase 3B aggiunge solo file nuovi (engines/structure_ml/experiments.py, doppler_features.py, docs/STRUCTURE_EXPERIMENTS.md, tests/test_structure_f3b*.py, metrics/structure_ml/experiments_f3b.json, models/structure_ml/experiments/, data/structure_ml/doppler_features_f3b.json)",
            "i file legacy (modelli, metriche, prediction, dataset) non sono sovrascritti: rollback = rimuovere i nuovi file o ripristinare il commit precedente",
        ],
        "elapsed_s": _round(time.time() - t0, 2),
    }

    out_path = root / "metrics" / "structure_ml" / "experiments_f3b.json"
    if write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    if checkpoints:
        ver = version or ("structure_ml_exp_f3b_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        exp_dir = root / "models" / "structure_ml" / "experiments" / ver
        exp_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        # seed checkpoint
        ck = fit_final(Xs, ys)
        files["seed_dbzh"] = save_checkpoint(
            exp_dir / "seed_dbzh.json", version=ver, created_at=created,
            dataset_name="seed", origin="seed_pilot_dwd_48h_demo", rows=seed_rows,
            X=Xs, y=ys, groups=seed_ind_groups, feature_names=F.FEATURE_NAMES, ckpt=ck,
            extra={"note_extra": "features DBZH 12; LOEO su 5 eventi indipendenti"})
        # real checkpoint (DBZH only)
        ck_r = fit_final(Xr, yr)
        files["real_dbzh"] = save_checkpoint(
            exp_dir / "real_dbzh.json", version=ver, created_at=created,
            dataset_name="real", origin="recorded_dwd_event", rows=real_rows,
            X=Xr, y=yr, groups=real_groups, feature_names=F.FEATURE_NAMES, ckpt=ck_r,
            extra={"note_extra": "features DBZH 12; 2 rilevazioni (1 evento indipendente)"})
        # real checkpoint with Doppler features (complete-case only)
        if dop_pack:
            rows_c = dop_pack["rows_c"]
            Xd, yc, groups_c = dop_pack["Xd"], dop_pack["yc"], dop_pack["groups_c"]
            feature_tot = list(F.FEATURE_NAMES) + list(DOPF.FEATURE_NAMES)
            ck_d = fit_final(Xd, yc)
            files["real_dbzh_doppler"] = save_checkpoint(
                exp_dir / "real_dbzh_doppler.json", version=ver, created_at=created,
                dataset_name="real", origin="recorded_dwd_event", rows=rows_c,
                X=Xd, y=yc, groups=groups_c, feature_names=feature_tot, ckpt=ck_d,
                extra={"note_extra": "12 feature DBZH + 12 feature Doppler (complete-case); parametri Doppler PLACEHOLDER"})
        manifest = {
            "schema": "meteorisk-structure-ml-f3b-checkpoint-manifest-v1",
            "model_version": ver,
            "created_at": created,
            "state": STATUS,
            "active": False,
            "promoted": False,
            "files": files,
            "legacy_files_touched": [],
            "metrics_file": "metrics/structure_ml/experiments_f3b.json",
            "note": "checkpoint sperimentali Fase 3B, separati dai modelli legacy non modificati",
        }
        with open(exp_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
        doc["checkpoints"] = {
            "model_version": ver,
            "dir": "models/structure_ml/experiments/" + ver,
            "files": files,
            "manifest": "models/structure_ml/experiments/" + ver + "/manifest.json",
        }
        if write:
            with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Motore B - Fase 3B esperimenti ML (EXPERIMENTAL)")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--out", default=None,
                    help="default: <root>/metrics/structure_ml/experiments_f3b.json")
    ap.add_argument("--doppler-cache", default=None,
                    help="default: <root>/data/structure_ml/doppler_features_f3b.json")
    ap.add_argument("--n-bootstrap", type=int, default=BOOTSTRAP_N)
    ap.add_argument("--version", default=None)
    ap.add_argument("--no-checkpoints", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="calcola e stampa il riepilogo senza scrivere file")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    doc = run_all(root, n_boot=args.n_bootstrap, doppler_cache=args.doppler_cache,
                  write=not args.dry_run, version=args.version,
                  checkpoints=(not args.no_checkpoints and not args.dry_run))
    s = doc["datasets"]["seed"]
    r = doc["datasets"]["real"]
    d = doc["doppler_experiment"]
    print("F3B experiments: seed cells=%d pos=%d indep_events=%d verdict=%r" % (
        s["n_cells"], s["n_positives"], s["n_independent_events"], s["verdict"]["verdict"]))
    print("F3B experiments: real cells=%d pos=%d obs_events=%d indep_events=%d verdict=%r" % (
        r["n_cells"], r["n_positives"], r["n_event_observations"],
        r["n_independent_events"], r["verdict"]["verdict"]))
    print("F3B experiments: doppler status=%s distillation_authorized=%s" % (
        d.get("status"), d.get("distillation_authorized")))
    if not args.dry_run:
        print("written: %s" % (root / "metrics" / "structure_ml" / "experiments_f3b.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
