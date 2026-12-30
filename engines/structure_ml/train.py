# -*- coding: utf-8 -*-
"""Engine B trainer: Student 2D (reflectivity -> Doppler-derived rotation hint).

Data: compact seed of 108 DWD mesocyclone cells (6 positive events, 48 h)
plus any new DWD event cells recorded in data/structure_ml/events/*.jsonl.
Evaluation: leave-one-event-out (LOEO), no random frame split; mandatory
baseline = raw max_dbz. Teacher Doppler checkpoint is kept cold until raw
Doppler patch samples (data/structure_ml/teacher_samples.npz) are recorded.

Warm start: if a previous student checkpoint exists, final logistic/MLP
weights are initialised from it; otherwise deterministic random init.
The model is never activated automatically (`active` false); gate decides
whether it could leave shadow, and activation in v2 remains a manual step.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.structure_ml import dataset as ds  # noqa: E402
from engines.structure_ml import features as F  # noqa: E402
from engines.structure_ml.model import MLPClassifier, fit_logistic, sigmoid  # noqa: E402
from src.verify_gate import evaluate_structure_gate  # noqa: E402

SEED = 20261230
LAM = 5.0
HIDDEN = 8
MLP_EPOCHS = 80
PILOT_REFERENCE = {
    "source": "work_learn_pilot/REPORT.md + work_euro_tracker (proto_learn_demo.py)",
    "n": 108, "positives": 6, "events": 6,
    "loeo_auc_logistic": 0.773,
    "single_feature_auc": {"max_dbz": 0.828, "p95_dbz": 0.819, "area": 0.811, "area45": 0.756},
    "note": "6 positivi = demo di pipeline, NON evidenza statistica",
}


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        if compact:
            json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def score_metrics(y, prob):
    return {
        "roc_auc": round(F.roc_auc(y, prob), 5) if F.roc_auc(y, prob) is not None else None,
        "pr_auc": round(F.average_precision(y, prob), 5) if F.average_precision(y, prob) is not None else None,
        "brier": round(F.brier_score(y, prob), 6) if prob is not None else None,
        "ece_5bin": round(F.ece_score(y, prob, 5), 5) if prob is not None else None,
        "reliability_5bin": F.reliability_table(y, prob, 5) if prob is not None else None,
    }


def build_structure_predictions(rows, y, oof_log, oof_mlp, baseline_score, model_version,
                                created_at, dataset_info, gate):
    """Per-cell leave-one-event-out predictions (real OOF outputs, no leakage)."""
    cells = []
    events = {}
    for i, r in enumerate(rows):
        ev = str(r.get("event"))
        et = str(r.get("event_time") or "")
        day = et[:10] if len(et) >= 10 else ""
        lab = int(y[i])
        p_log = float(oof_log[i])
        p_mlp = float(oof_mlp[i])
        mz = float(r.get("max_dbz", baseline_score[i]))
        cell = {
            "id": "cell-%03d" % i,
            "idx": i,
            "event": ev,
            "site": r.get("site"),
            "event_time": et or None,
            "day": day or None,
            "lat": round(float(r.get("lat")), 5) if r.get("lat") is not None else None,
            "lon": round(float(r.get("lon")), 5) if r.get("lon") is not None else None,
            "label": lab,
            "prob_logistic": round(p_log, 6),
            "prob_mlp": round(p_mlp, 6),
            "max_dbz": round(mz, 2),
            "p95_dbz": round(float(r.get("p95_dbz")), 2) if r.get("p95_dbz") is not None else None,
            "mean_dbz": round(float(r.get("mean_dbz")), 2) if r.get("mean_dbz") is not None else None,
            "area_km2": round(float(r.get("area_km2")), 2) if r.get("area_km2") is not None else None,
            "area45_km2": round(float(r.get("area45_km2")), 2) if r.get("area45_km2") is not None else None,
            "frac45": round(float(r.get("frac45")), 4) if r.get("frac45") is not None else None,
            "grad95_dbz_km": round(float(r.get("grad95_dbz_km")), 2) if r.get("grad95_dbz_km") is not None else None,
            "texture_dbz": round(float(r.get("texture_dbz")), 2) if r.get("texture_dbz") is not None else None,
            "compactness": round(float(r.get("compactness")), 4) if r.get("compactness") is not None else None,
            "eccentricity": round(float(r.get("eccentricity")), 4) if r.get("eccentricity") is not None else None,
            "range_km": round(float(r.get("range_km")), 2) if r.get("range_km") is not None else None,
            "dmin_km": round(float(r.get("dmin_km")), 2) if r.get("dmin_km") is not None else None,
            "centdist_km": round(float(r.get("centdist_km")), 2) if r.get("centdist_km") is not None else None,
        }
        cells.append(cell)
        e = events.setdefault(ev, {
            "event": ev, "site": r.get("site"), "day": day, "event_time": et or None,
            "n": 0, "positives": 0, "max_dbz_max": None,
            "logistic_max_prob": None, "mlp_max_prob": None,
        })
        e["n"] += 1
        e["positives"] += lab
        e["max_dbz_max"] = mz if e["max_dbz_max"] is None else max(e["max_dbz_max"], mz)
        e["logistic_max_prob"] = p_log if e["logistic_max_prob"] is None else max(e["logistic_max_prob"], p_log)
        e["mlp_max_prob"] = p_mlp if e["mlp_max_prob"] is None else max(e["mlp_max_prob"], p_mlp)
    for e in events.values():
        e["max_dbz_max"] = round(e["max_dbz_max"], 2) if e["max_dbz_max"] is not None else None
        e["logistic_max_prob"] = round(e["logistic_max_prob"], 5) if e["logistic_max_prob"] is not None else None
        e["mlp_max_prob"] = round(e["mlp_max_prob"], 5) if e["mlp_max_prob"] is not None else None
    return {
        "schema": "meteorisk-structure-ml-predictions-v1",
        "engine": "structure_ml",
        "evaluation": "leave_one_event_out",
        "model_version": model_version,
        "created_at": created_at,
        "n": len(cells),
        "positives": int(sum(c["label"] for c in cells)),
        "n_events": len(events),
        "days": sorted(set(c["day"] for c in cells if c.get("day"))),
        "events": sorted(events.values(), key=lambda e: (e.get("event_time") or "", e["event"])),
        "cells": cells,
        "gate": gate,
        "note": ("Probabilita out-of-fold leave-one-event-out (nessun leakage): logistic e MLP "
                 "sono ristimati su ogni fold senza l'evento di test. 6 eventi/6 positivi = demo di pipeline."),
    }


def train_teacher(root, previous_teacher):
    """Teacher Doppler: cold random init, updated only if teacher_samples.npz exists."""
    path = Path(root) / "data" / "structure_ml" / "teacher_samples.npz"
    base = {
        "schema": "meteorisk-structure-ml-teacher-v1",
        "engine": "structure_ml",
        "model_role": "teacher_doppler",
        "active": False,
        "label": "teacher Doppler (VRADH/DBZH) - non attivo",
        "init_seed": SEED,
        "note": "Cold start: pesi iniziali deterministici casuali; il training parte quando il recorder fornisce patch Doppler (teacher_samples.npz).",
    }
    if not path.exists():
        base.update({
            "state": "cold_waiting_for_doppler_patches",
            "trained": False,
            "weights": None,
            "expected_input": "patch Doppler/DBZH 32x32 (flatten) o vettore feature Doppler",
            "data_file": "data/structure_ml/teacher_samples.npz",
        })
        return base
    z = np.load(path, allow_pickle=False)
    X = np.asarray(z["X"], np.float64)
    y = np.asarray(z["y"], np.int64)
    prev_weights = None
    if previous_teacher and previous_teacher.get("weights"):
        try:
            prev = MLPClassifier.from_dict(previous_teacher["weights"])
            if prev.n_features == X.shape[1]:
                prev_weights = {"W1": prev.W1, "b1": prev.b1, "W2": prev.W2, "b2": prev.b2}
        except Exception:
            prev_weights = None
    # temporal split if groups/times available: last 20% rows for validation
    n = len(X)
    cut = max(1, int(round(n * 0.8))) if n > 4 else n
    Xtr, ytr, Xva, yva = X[:cut], y[:cut], X[cut:], y[cut:]
    mu, sd = F.standardize_fit(Xtr)
    mlp = MLPClassifier(X.shape[1], hidden=16, seed=SEED, weights=prev_weights)
    hist = mlp.fit((Xtr - mu) / sd, ytr, epochs=60, lr=0.02)
    prob_va = mlp.predict_proba((Xva - mu) / sd) if len(Xva) else np.zeros(0)
    base.update({
        "state": "learned_shadow",
        "trained": True,
        "warm_start": prev_weights is not None,
        "n_samples": int(n),
        "n_positives": int(y.sum()),
        "feature_mean": [round(float(v), 7) for v in mu],
        "feature_std": [round(float(v), 7) for v in sd],
        "weights": mlp.to_dict(),
        "val": {
            "n": int(len(yva)),
            "roc_auc": round(F.roc_auc(yva, prob_va), 5) if len(yva) and F.roc_auc(yva, prob_va) is not None else None,
        },
        "loss_tail": hist[-5:],
    })
    return base


def main(argv=None):
    ap = argparse.ArgumentParser(description="Engine B structure_ml trainer")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--epochs", type=int, default=MLP_EPOCHS)
    args = ap.parse_args(argv)

    t0 = time.time()
    root = Path(args.root).resolve()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    created = now_iso()
    model_version = "structure_ml-" + stamp
    model_dir = root / "models" / "structure_ml"
    metrics_dir = root / "metrics" / "structure_ml"

    data = ds.load_dataset(root)
    rows = data["rows"]
    dataset_info = {
        "n_cells": data["n"], "n_positives": data["n_positives"],
        "n_events": data["n_events"], "events": data["events"],
        "days": data["days"], "sources": data["sources"],
        "duplicates_removed": data["duplicates_removed"],
    }
    if data["n"] == 0 or data["n_positives"] == 0:
        reasons = ["no_labelled_cells_or_no_positives"]
        model_meta = {
            "schema": "meteorisk-structure-ml-student-v1", "engine": "structure_ml",
            "model_version": model_version, "state": "recording_only", "active": False,
            "created_at": created, "reasons": reasons, "dataset": dataset_info,
            "note": "non addestrabile: il recorder deve accumulare celle etichettate (DWD/ORD).",
        }
        metrics = {
            "schema": "meteorisk-structure-ml-metrics-v1", "engine": "structure_ml",
            "model_version": model_version, "state": "recording_only", "active": False,
            "created_at": created, "reasons": reasons, "dataset": dataset_info,
            "gate": {"passed": False, "status": "not_evaluable", "reasons": reasons},
        }
        write_json(model_dir / "student_latest.json", model_meta)
        write_json(model_dir / "history" / (stamp + ".json"), model_meta, compact=True)
        write_json(metrics_dir / "latest.json", metrics)
        write_json(metrics_dir / "history" / (stamp + ".json"), metrics)
        write_json(root / "predictions" / "structure_ml" / "latest.json", {
            "schema": "meteorisk-structure-ml-predictions-v1", "engine": "structure_ml",
            "model_version": model_version, "created_at": created, "status": "not_trainable",
            "reasons": reasons, "n": 0, "positives": 0, "events": [], "cells": [],
        })
        print("NOT TRAINABLE:", reasons)
        return 0

    X, y = F.matrix(rows)
    groups = np.asarray([str(r["event"]) for r in rows])
    events = sorted(set(groups.tolist()))

    # previous checkpoints (warm start)
    prev_student, prev_teacher = None, None
    sp = model_dir / "student_latest.json"
    if sp.exists():
        try:
            prev_student = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            prev_student = None
    tp = model_dir / "teacher_latest.json"
    if tp.exists():
        try:
            prev_teacher = json.loads(tp.read_text(encoding="utf-8"))
        except Exception:
            prev_teacher = None

    oof_log = np.zeros(len(y), np.float64)
    oof_mlp = np.zeros(len(y), np.float64)
    fold_rows = []
    # LOEO with per-fold standardisation (no leakage)
    for ev in events:
        te = groups == ev
        tr = ~te
        mu, sd = F.standardize_fit(X[tr])
        Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        w = fit_logistic(Ztr, y[tr], lam=args.lam)
        oof_log[te] = sigmoid(w[0] + Zte @ w[1:])
        mlp = MLPClassifier(X.shape[1], hidden=args.hidden, seed=SEED)
        mlp.fit(Ztr, y[tr], epochs=args.epochs, lr=0.03, seed=SEED)
        oof_mlp[te] = mlp.predict_proba(Zte)
        fold_rows.append({
            "event": ev, "n": int(te.sum()), "positives": int(y[te].sum()),
            "max_dbz_event": round(float(X[te, 1].max()), 2),
            "logistic_max_score_event": round(float(oof_log[te].max()), 5),
            "mlp_max_score_event": round(float(oof_mlp[te].max()), 5),
        })

    baseline_score = X[:, F.FEATURE_NAMES.index("maxZ")]
    eval_log = score_metrics(y, oof_log)
    eval_mlp = score_metrics(y, oof_mlp)
    eval_base = {
        "roc_auc": round(F.roc_auc(y, baseline_score), 5),
        "pr_auc": round(F.average_precision(y, baseline_score), 5),
        "note": "baseline obbligatorio: singola feature max_dbz",
    }
    best_name = "logistic" if (eval_log["roc_auc"] or 0) >= (eval_mlp["roc_auc"] or 0) else "mlp"
    best_auc = max(eval_log["roc_auc"] or 0, eval_mlp["roc_auc"] or 0)

    metrics = {
        "schema": "meteorisk-structure-ml-metrics-v1",
        "engine": "structure_ml",
        "model_version": model_version,
        "created_at": created,
        "active": False,
        "dataset": dataset_info,
        "validation": {
            "scheme": "leave_one_event_out",
            "n_folds": len(events),
            "folds_with_ge10_positives": int(sum(1 for f in fold_rows if f["positives"] >= 10)),
            "folds": fold_rows,
            "pooled": {
                "n": int(len(y)), "positives": int(y.sum()),
                "logistic": eval_log,
                "mlp": eval_mlp,
                "baseline_max_dbz": eval_base,
                "best_candidate": best_name,
                "best_candidate_roc_auc": round(float(best_auc), 5),
                "delta_vs_max_dbz": round(float(best_auc - (eval_base["roc_auc"] or 0)), 5),
            },
        },
        "pilot_reference": PILOT_REFERENCE,
        "gate": None,
        "warm_start": bool(prev_student),
        "previous_model_version": (prev_student or {}).get("model_version") if prev_student else None,
        "teacher_state": prev_teacher.get("state") if prev_teacher else "cold_waiting_for_doppler_patches",
        "elapsed_s": round(time.time() - t0, 2),
    }
    gate = evaluate_structure_gate(metrics)
    metrics["gate"] = gate
    metrics["state"] = "learned_candidate" if gate.get("passed") else "learned_shadow"
    metrics["note"] = (
        "Modello appreso in shadow: con 6 eventi/6 positivi la valutazione e' una demo di pipeline, "
        "non evidenza statistica. Attivazione solo manuale dopo gate."
    )

    # real OOF per-cell predictions for the interactive viewer (never fail training)
    try:
        pred_doc = build_structure_predictions(
            rows, y, oof_log, oof_mlp, baseline_score, model_version, created, dataset_info, gate)
        pred_path = root / "predictions" / "structure_ml" / "latest.json"
        write_json(pred_path, pred_doc, compact=False)
        print("predictions export: %s (%d celle, %d eventi)" % (
            pred_path, pred_doc["n"], pred_doc["n_events"]), flush=True)
    except Exception as exc:
        print("WARN structure predictions export failed:", repr(exc), flush=True)

    # final student trained on all cells (warm start if previous checkpoint exists)
    mu_all, sd_all = F.standardize_fit(X)
    Z = (X - mu_all) / sd_all
    w_init = None
    mlp_init = None
    if prev_student:
        try:
            w_init = np.asarray(prev_student["logistic"]["coef"], np.float64)
            if len(w_init) != X.shape[1] + 1:
                w_init = None
        except Exception:
            w_init = None
        try:
            pm = MLPClassifier.from_dict(prev_student["mlp"])
            if pm.n_features == X.shape[1] and pm.hidden == args.hidden:
                mlp_init = {"W1": pm.W1, "b1": pm.b1, "W2": pm.W2, "b2": pm.b2}
        except Exception:
            mlp_init = None
    w_log = fit_logistic(Z, y, lam=args.lam, w_init=w_init)
    mlp_final = MLPClassifier(X.shape[1], hidden=args.hidden, seed=SEED, weights=mlp_init)
    hist = mlp_final.fit(Z, y, epochs=args.epochs, lr=0.03, seed=SEED)

    teacher = train_teacher(root, prev_teacher)

    student_meta = {
        "schema": "meteorisk-structure-ml-student-v1",
        "engine": "structure_ml",
        "model_role": "student_structure_2d",
        "model_version": model_version,
        "state": metrics["state"],
        "active": False,
        "created_at": created,
        "warm_start": bool(prev_student),
        "previous_model_version": (prev_student or {}).get("model_version") if prev_student else None,
        "features": F.FEATURE_NAMES,
        "feature_mean": [round(float(v), 8) for v in mu_all],
        "feature_std": [round(float(v), 8) for v in sd_all],
        "logistic": {
            "lambda": args.lam,
            "coef": [round(float(v), 8) for v in w_log],
            "intercept_index": 0,
        },
        "mlp": dict(mlp_final.to_dict(), hidden=args.hidden, seed=SEED),
        "dataset": dataset_info,
        "loeo": metrics["validation"]["pooled"],
        "gate": gate,
        "label": "indizio appreso da Doppler europeo - NON rotazione misurata",
        "note": "Pesi appresi (logistic + MLP) su celle 2D etichettate da eventi Doppler DWD; solo shadow, non attivo in v2.",
    }

    write_json(model_dir / "student_latest.json", student_meta)
    write_json(model_dir / "history" / (stamp + ".json"), student_meta, compact=True)
    write_json(model_dir / "teacher_latest.json", teacher)
    manifest = {
        "schema": "meteorisk-structure-ml-manifest-v1",
        "updated_at": created,
        "model_version": model_version,
        "student": {"file": "models/structure_ml/student_latest.json", "state": metrics["state"],
                    "active": False, "sha256": sha256_file(model_dir / "student_latest.json")},
        "teacher": {"file": "models/structure_ml/teacher_latest.json", "state": teacher.get("state"),
                    "active": False, "sha256": sha256_file(model_dir / "teacher_latest.json")},
        "dataset": dataset_info,
        "gate": gate,
    }
    write_json(model_dir / "manifest.json", manifest)
    write_json(metrics_dir / "latest.json", metrics)
    write_json(metrics_dir / "history" / (stamp + ".json"), metrics)
    print("DONE %s state=%s best=%s auc=%.4f baseline_max_dbz=%.4f gate=%s elapsed=%.1fs" % (
        model_version, metrics["state"], best_name, best_auc, eval_base["roc_auc"] or 0,
        gate.get("passed"), time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
