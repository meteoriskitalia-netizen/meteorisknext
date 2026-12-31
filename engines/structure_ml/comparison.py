# -*- coding: utf-8 -*-
"""Teacher/Student comparison infrastructure for Motore B (B2A, NO training).

Compares, on the SAME labelled evaluation set and with paired event-level
bootstrap (resampling independent events, never rows):
    doppler_baseline, logistic_regression, mlp, teacher, student

Rules encoded here (infrastructure, not a scientific verdict):
  * the Teacher must demonstrate a MEASURABLE advantage before distillation:
    primary metric (default PR-AUC) > best baseline AND paired bootstrap CI
    lower bound > 0 on independent events, with minimum event/positive counts
    and ROC-AUC not worse than the best baseline. Only then
    `distillation_authorized = true`;
  * the Student must work with DBZH + temporal information and must NOT
    require Doppler (student_inputs.required must contain dbzh and temporal,
    not doppler). Doppler can be an optional input.
No model is trained here and no checkpoint is written.
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np

from engines.structure_ml import features as F

MODELS = ("doppler_baseline", "logistic_regression", "mlp", "teacher", "student")
DEFAULT_BASELINES = ("doppler_baseline", "logistic_regression", "mlp")
SCHEMA = "structure_ml_teacher_student_comparison_v1"
PROTOCOL_DEFAULTS = {
    "primary_metric": "pr_auc",
    "secondary_metric": "roc_auc",
    "n_bootstrap": 1000,
    "alpha": 0.05,
    "seed": 20261231,
    "min_independent_events": 5,
    "min_positives": 10,
}


def _now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _round(x, n=6):
    if x is None:
        return None
    return round(float(x), n)


def _scores_matrix(samples, scores, model):
    if model not in scores:
        return None
    vals = list(scores[model])
    if len(vals) != len(samples):
        raise ValueError("scores[%s] length %d != n samples %d"
                         % (model, len(vals), len(samples)))
    arr = np.asarray(vals, dtype="float64")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores[%s] contains non-finite values" % model)
    return arr


def _metric_values(y, score):
    out = {
        "roc_auc": F.roc_auc(y, score),
        "pr_auc": F.average_precision(y, score),
        "n": int(len(y)),
        "n_positives": int((y == 1).sum()),
    }
    if len(y) and float(score.min()) >= 0.0 and float(score.max()) <= 1.0:
        out["brier"] = F.brier_score(y, score)
        out["ece_5bin"] = F.ece_score(y, score, bins=5)
    else:
        out["brier"] = None
        out["ece_5bin"] = None
        out["probability_note"] = "scores outside [0,1]: Brier/ECE not applicable"
    return out


def _metric_by_name(vals, name):
    return vals.get(name)


def _event_groups(event_ids):
    groups = {}
    for i, e in enumerate(event_ids):
        groups.setdefault(str(e), []).append(i)
    return groups


def _bootstrap_indices(event_ids, n_bootstrap, rng):
    events = sorted(_event_groups(event_ids).keys())
    groups = _event_groups(event_ids)
    reps = []
    for _ in range(int(n_bootstrap)):
        picked = rng.choice(len(events), size=len(events), replace=True)
        idx = []
        for p in picked:
            idx.extend(groups[events[int(p)]])
        reps.append(np.asarray(idx, dtype=int))
    return reps


def _paired_bootstrap_delta(y, score_a, score_b, reps, metric_name):
    fn = F.average_precision if metric_name == "pr_auc" else F.roc_auc
    deltas = []
    for idx in reps:
        yb = y[idx]
        if (yb == 1).sum() == 0 or (yb == 0).sum() == 0:
            continue
        a = fn(yb, score_a[idx])
        b = fn(yb, score_b[idx])
        if a is None or b is None:
            continue
        deltas.append(float(a) - float(b))
    if not deltas:
        return {"n_valid_replicates": 0, "mean_delta": None, "ci_low": None,
                "ci_high": None}
    arr = np.asarray(deltas, dtype="float64")
    return {
        "n_valid_replicates": int(arr.size),
        "mean_delta": _round(arr.mean()),
        "ci_low": _round(np.percentile(arr, 2.5)),
        "ci_high": _round(np.percentile(arr, 97.5)),
    }


def compare_models(samples, scores, *, student_inputs=None, baselines=DEFAULT_BASELINES,
                   primary_metric="pr_auc", secondary_metric="roc_auc",
                   n_bootstrap=1000, alpha=0.05, seed=20261231,
                   min_independent_events=5, min_positives=10):
    """Evaluate model scores on identical labelled samples with paired event bootstrap.

    samples: list of {"event_id": str, "label": 0|1} (optionally sample_id).
    scores: dict model -> list of scores aligned with samples. Models in MODELS
            may be omitted: they are reported as not evaluated.
    student_inputs: {"required": [...], "optional": [...]} describing the
            Student inputs; used for the no-mandatory-Doppler check.
    """
    if not samples:
        raise ValueError("samples is empty")
    if primary_metric not in ("pr_auc", "roc_auc"):
        raise ValueError("primary_metric must be pr_auc or roc_auc")
    if secondary_metric not in ("pr_auc", "roc_auc"):
        raise ValueError("secondary_metric must be pr_auc or roc_auc")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be in (0,1)")
    y = np.asarray([int(s["label"]) for s in samples], dtype=int)
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be 0/1")
    event_ids = [str(s["event_id"]) for s in samples]
    if any(not e or e == "None" for e in event_ids):
        raise ValueError("every sample needs a non-empty event_id")
    n_events = len(set(event_ids))
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    model_scores = {}
    metrics = {}
    for m in MODELS:
        arr = _scores_matrix(samples, scores, m)
        if arr is None:
            metrics[m] = {"evaluated": False, "reason": "model_scores_missing"}
            continue
        model_scores[m] = arr
        mv = _metric_values(y, arr)
        mv["evaluated"] = True
        metrics[m] = mv
    for m in scores:
        if m not in MODELS:
            metrics[m] = {"evaluated": False, "reason": "unknown_model_ignored"}

    rng = np.random.default_rng(int(seed))
    reps = _bootstrap_indices(event_ids, n_bootstrap, rng)
    comparisons = {}
    present_baselines = [b for b in baselines if b in model_scores]
    for m in list(MODELS):
        if m not in model_scores:
            continue
        rows = {}
        for b in present_baselines:
            if b == m:
                continue
            row = {
                "metric": primary_metric,
                "delta": _round((metrics[m].get(primary_metric) or 0.0)
                                - (metrics[b].get(primary_metric) or 0.0))
                if (metrics[m].get(primary_metric) is not None
                    and metrics[b].get(primary_metric) is not None) else None,
            }
            row.update(_paired_bootstrap_delta(y, model_scores[m], model_scores[b],
                                               reps, primary_metric))
            row["ci_alpha"] = float(alpha)
            rows[b] = row
        comparisons[m] = rows

    # ---------------- Teacher advantage gate (infrastructure check) --------
    reasons = []
    thresholds_ok = (n_events >= int(min_independent_events)
                     and n_pos >= int(min_positives))
    if not thresholds_ok:
        reasons.append("insufficient_independent_events_or_positives")
    teacher = metrics.get("teacher", {})
    t_eval = bool(teacher.get("evaluated"))
    if not t_eval:
        reasons.append("teacher_missing")
    best_base_name = None
    best_base_val = None
    for b in present_baselines:
        v = metrics[b].get(primary_metric)
        if v is not None and (best_base_val is None or v > best_base_val):
            best_base_name, best_base_val = b, v
    if best_base_name is None:
        reasons.append("no_evaluated_baseline")
    teacher_vs_best = None
    demonstrated = False
    if t_eval and best_base_name is not None:
        t_val = teacher.get(primary_metric)
        if t_val is None or best_base_val is None:
            reasons.append("primary_metric_undefined")
        else:
            drow = _paired_bootstrap_delta(y, model_scores["teacher"],
                                           model_scores[best_base_name], reps,
                                           primary_metric)
            teacher_vs_best = {
                "baseline": best_base_name,
                "metric": primary_metric,
                "teacher_metric": _round(t_val),
                "baseline_metric": _round(best_base_val),
                "delta": _round(t_val - best_base_val),
                "ci_low": drow["ci_low"], "ci_high": drow["ci_high"],
                "n_valid_replicates": drow["n_valid_replicates"],
                "ci_alpha": float(alpha),
                "teacher_advantage_point_estimate": bool(t_val > best_base_val),
                "teacher_advantage_ci_positive": bool(
                    drow["ci_low"] is not None and drow["ci_low"] > 0.0),
            }
            if not (t_val > best_base_val):
                reasons.append("teacher_not_above_best_baseline")
            if drow["ci_low"] is None or drow["ci_low"] <= 0.0:
                reasons.append("paired_bootstrap_ci_not_positive")
            sec_t = teacher.get(secondary_metric)
            sec_b = metrics[best_base_name].get(secondary_metric)
            if sec_t is not None and sec_b is not None and sec_t < sec_b:
                reasons.append("secondary_metric_worse_than_best_baseline")
            demonstrated = len(reasons) == 0
    distillation_authorized = bool(demonstrated)

    # ---------------- Student input requirements (no mandatory Doppler) ----
    si = student_inputs or {}
    req = list(si.get("required") or [])
    opt = list(si.get("optional") or [])
    student_reasons = []
    if "dbzh" not in req:
        student_reasons.append("student_must_require_dbzh")
    if "temporal" not in req:
        student_reasons.append("student_must_require_temporal_information")
    if "doppler" in req:
        student_reasons.append("student_must_not_require_doppler")
    student_inputs_ok = len(student_reasons) == 0
    if "student" in model_scores:
        student_evaluated = True
    else:
        student_evaluated = False

    return {
        "schema": SCHEMA,
        "generated_at_utc": _now_iso(),
        "training_performed": False,
        "protocol": {
            "samples": len(samples),
            "n_independent_events": n_events,
            "n_positives": n_pos,
            "n_negatives": n_neg,
            "bootstrap_unit": "independent_event_id (paired, resampled with replacement)",
            "n_bootstrap": int(n_bootstrap),
            "alpha": float(alpha),
            "seed": int(seed),
            "primary_metric": primary_metric,
            "secondary_metric": secondary_metric,
            "min_independent_events": int(min_independent_events),
            "min_positives": int(min_positives),
            "baselines": list(baselines),
        },
        "models": metrics,
        "comparisons_vs_baselines": comparisons,
        "teacher_advantage": {
            "demonstrated": bool(demonstrated),
            "distillation_authorized": bool(distillation_authorized),
            "vs_best_baseline": teacher_vs_best,
            "reasons": reasons,
            "rule": ("teacher primary metric > best baseline AND paired event-bootstrap "
                     "CI lower bound > 0 AND secondary metric not worse AND minimum "
                     "events/positives reached"),
        },
        "student": {
            "evaluated": bool(student_evaluated),
            "inputs": {"required": req, "optional": opt},
            "requires_doppler": "doppler" in req,
            "works_with_dbzh_and_time_without_doppler": bool(student_inputs_ok),
            "reasons": student_reasons,
        },
        "notes": [
            "Infrastructure only: no model was trained and no checkpoint was written.",
            "Teacher advantage is a comparison rule on the supplied scores, not a "
            "scientific validation of the Teacher.",
            "L0/L1 labels are not confirmed meteorological truth; see schemas/label_schema_v1.json.",
        ],
    }


def write_comparison(path, report):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return str(p)
