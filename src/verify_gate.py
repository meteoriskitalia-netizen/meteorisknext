# -*- coding: utf-8 -*-
"""Pre-registered gates for the two learning engines (no automatic activation).

Engine A nowcast_ml (validation on held-out seed days):
  1. at least 100 validation samples;
  2. relative MSE skill vs persistence >= +2% (mse_model < mse_persistence);
  3. paired day-bootstrap CI90 of (MSE_persistence - MSE_model) strictly > 0.

Engine B structure_ml (LOEO validation):
  1. at least 2 folds with >= 10 positives each;
  2. best candidate ROC-AUC > baseline max_dbz ROC-AUC;
  3. best candidate PR-AUC > baseline max_dbz PR-AUC;
  4. calibration ECE (5 bins) <= 0.10.
Passing a gate only allows a candidate to leave `shadow` after review; it never
activates anything in MeteoRisk-Light-v2.

Phase 1 extension (audit P7) WITHOUT changing any pre-registered threshold:
  - the legacy nowcast gate also reports MAE / CSI / POD / FAR / FSS values as
    `diagnostics` (None = n.d., never 0); they do NOT alter `passed`;
  - the multi-lead model (metrics/nowcast_ml_multilead/latest.json) is reported
    in a separate `multilead` section as DIAGNOSTIC ONLY (`gate_evaluated:
    false`, `passed: null`): pre-registered gate thresholds for multi-lead are
    a scientific decision and are not invented here.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]


def _diagnostics_from_validation(v):
    """MAE / CSI / POD / FAR / FSS diagnostics from a validation dict; None = n.d."""
    out = {"mae_model_q": None, "mae_persistence_q": None, "mae_skill_vs_persistence": None,
           "csi": None, "fss": None}
    if not isinstance(v, dict):
        return out
    mm, mp = v.get("mae_model_q"), v.get("mae_persistence_q")
    out["mae_model_q"] = mm
    out["mae_persistence_q"] = mp
    if isinstance(mm, (int, float)) and isinstance(mp, (int, float)) and mp > 0:
        out["mae_skill_vs_persistence"] = round(1.0 - float(mm) / float(mp), 6)
    thr = v.get("thresholds")
    if isinstance(thr, dict) and thr:
        csi = {}
        for t, d in thr.items():
            if not isinstance(d, dict):
                continue
            csi[str(t)] = {
                "model": {k: (d.get("model") or {}).get(k) for k in ("csi", "pod", "far")} if isinstance(d.get("model"), dict) else None,
                "persistence": {k: (d.get("persistence") or {}).get(k) for k in ("csi", "pod", "far")} if isinstance(d.get("persistence"), dict) else None,
            }
        out["csi"] = csi
    fss = v.get("fss")
    if isinstance(fss, dict) and fss:
        out["fss"] = fss
    return out


def evaluate_nowcast_gate(metrics):
    v = (metrics or {}).get("validation") or {}
    n = int(v.get("n") or 0)
    reasons = []
    checks = {}
    if n == 0:
        return {"passed": False, "status": "not_evaluable", "reasons": ["no_validation_samples"],
                "checks": {}, "diagnostics": _diagnostics_from_validation(v),
                "spec": "nowcast_ml: n>=100, skill>=2%, CI90(delta)>0"}
    skill = v.get("skill_vs_persistence")
    boot = v.get("delta_mse_q_bootstrap") or {}
    ci90 = boot.get("ci90") or [None, None]
    checks["n_val_ge_100"] = bool(n >= 100)
    checks["skill_ge_0"] = bool(skill is not None and skill > 0)
    checks["relative_skill_ge_2pct"] = bool(skill is not None and skill >= 0.02)
    checks["delta_ci90_low_gt_0"] = bool(ci90[0] is not None and ci90[0] > 0)
    for k, ok in checks.items():
        if not ok:
            reasons.append(k)
    passed = all(checks.values())
    return {
        "passed": passed,
        "status": "passed" if passed else "not_passed",
        "checks": checks,
        "reasons": reasons,
        "diagnostics": _diagnostics_from_validation(v),
        "spec": "nowcast_ml: n>=100, skill>=2%, delta_ci90_low>0 (MSE q-units, paired bootstrap by day)",
        "note": "Gate superato = candidato revisionabile; nessuna attivazione automatica. MAE/CSI/FSS sono diagnostica e non modificano le soglie pre-registrate.",
    }


def evaluate_nowcast_multilead_diagnostic(multilead_metrics, current_model_version=None):
    """Report multi-lead metrics (per lead) + MAE/CSI/FSS as DIAGNOSTIC ONLY.

    No pre-registered threshold exists for the multi-lead model: this function
    never declares a gate passed (`passed` is None, `gate_evaluated` is False).
    Missing values are None (n.d.), never 0.
    """
    base = {"gate_evaluated": False, "diagnostic_only": True, "passed": None,
            "status": "diagnostic_only",
            "note": "Nessuna soglia pre-registrata per il multi-lead: solo diagnostica (nessuna decisione di gate)."}
    m = multilead_metrics or {}
    val = m.get("validation_seed_heldout") or {}
    leads = val.get("leads") or []
    if not leads:
        base.update({"reasons": ["no_multilead_metrics"], "leads": [], "aggregate": None,
                     "model_version": m.get("model_version"), "model_version_current": current_model_version})
        return base
    out_leads = []
    for l in leads:
        if not isinstance(l, dict):
            continue
        out_leads.append({
            "lead_min": l.get("lead_min"),
            "n": l.get("n"),
            "n_days": l.get("n_days"),
            "mse_model_q": l.get("mse_model_q"),
            "mse_persistence_q": l.get("mse_persistence_q"),
            "skill_vs_persistence": l.get("skill_vs_persistence"),
            "mae_model_q": l.get("mae_model_q"),
            "mae_persistence_q": l.get("mae_persistence_q"),
            "mae_skill_vs_persistence": l.get("mae_skill_vs_persistence"),
            "bias_model_q": l.get("bias_model_q"),
            "n_pixels_valid": l.get("n_pixels_valid"),
            "thresholds": l.get("thresholds"),
            "fss": l.get("fss"),
            "delta_mse_q_bootstrap": l.get("delta_mse_q_bootstrap"),
            "delta_mse_q_bootstrap_event": l.get("delta_mse_q_bootstrap_event"),
        })
    mm = [l["mse_model_q"] for l in out_leads if l.get("mse_model_q") is not None]
    pp = [l["mse_persistence_q"] for l in out_leads if l.get("mse_persistence_q") is not None]
    skills = [l["skill_vs_persistence"] for l in out_leads if l.get("skill_vs_persistence") is not None]
    agg = None
    if mm and pp and len(mm) == len(pp) and sum(pp) > 0:
        agg = {
            "mse_model_q_mean_leads": round(sum(mm) / len(mm), 4),
            "mse_persistence_q_mean_leads": round(sum(pp) / len(pp), 4),
            "skill_mean_leads": round(1.0 - (sum(mm) / len(mm)) / (sum(pp) / len(pp)), 6),
            "leads_with_positive_skill": int(sum(1 for s in skills if s > 0)),
            "n_leads": len(out_leads),
        }
    mae_vals = [l for l in out_leads if l.get("mae_model_q") is not None and l.get("mae_persistence_q") is not None]
    base.update({
        "model_version": m.get("model_version"),
        "model_version_current": current_model_version,
        "stale_vs_current_model": bool(current_model_version and str(m.get("model_version")) != str(current_model_version)),
        "n": val.get("n"),
        "n_days": val.get("n_days"),
        "aggregate": agg,
        "leads": out_leads,
        "diagnostics": {
            "mae_available": bool(mae_vals),
            "csi_available": any(l.get("thresholds") for l in out_leads),
            "fss_available": any(l.get("fss") for l in out_leads),
        },
        "reasons": [],
    })
    return base


def evaluate_structure_gate(metrics):
    val = (metrics or {}).get("validation") or {}
    pooled = val.get("pooled") or {}
    if not pooled:
        return {"passed": False, "status": "not_evaluable", "reasons": ["no_validation"],
                "checks": {}, "calibration_ok": False,
                "spec": "structure_ml: >=2 folds with >=10 positives, AUC>max_dbz, PR-AUC>max_dbz, ECE<=0.10"}
    log_m = pooled.get("logistic") or {}
    mlp_m = pooled.get("mlp") or {}
    base = pooled.get("baseline_max_dbz") or {}
    best_name = pooled.get("best_candidate") or "logistic"
    best = log_m if best_name == "logistic" else mlp_m
    checks = {
        "folds_with_ge10_positives_ge_2": bool(int(val.get("folds_with_ge10_positives") or 0) >= 2),
        "candidate_roc_auc_gt_max_dbz": bool((best.get("roc_auc") or 0) > (base.get("roc_auc") or 0)),
        "candidate_pr_auc_gt_max_dbz": bool((best.get("pr_auc") or 0) > (base.get("pr_auc") or 0)),
        "calibration_ece_le_0.10": bool(best.get("ece_5bin") is not None and best.get("ece_5bin") <= 0.10),
    }
    reasons = [k for k, ok in checks.items() if not ok]
    passed = all(checks.values())
    return {
        "passed": passed,
        "status": "passed" if passed else "not_passed",
        "checks": checks,
        "reasons": reasons,
        "calibration_ok": checks["calibration_ece_le_0.10"],
        "spec": "structure_ml: >=2 folds with >=10 positives; best candidate AUC and PR-AUC > max_dbz; ECE<=0.10",
        "note": "Con 6 eventi/6 positivi la valutazione e' demo di pipeline, non evidenza statistica.",
    }


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate pre-registered gates for both engines")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    out_path = Path(args.out) if args.out else root / "metrics" / "gate.json"
    m_now = _load(root / "metrics" / "nowcast_ml" / "latest.json")
    m_str = _load(root / "metrics" / "structure_ml" / "latest.json")
    m_ml = _load(root / "metrics" / "nowcast_ml_multilead" / "latest.json")
    ml_model = _load(root / "models" / "nowcast_ml" / "multilead.json")
    g_now = evaluate_nowcast_gate(m_now)
    g_ml = evaluate_nowcast_multilead_diagnostic(m_ml, current_model_version=ml_model.get("model_version"))
    g_str = evaluate_structure_gate(m_str)
    doc = {
        "schema": "meteorisk-gate-v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nowcast_ml": g_now,
        "nowcast_ml_multilead": g_ml,
        "structure_ml": g_str,
        "any_gate_passed": bool(g_now.get("passed") or g_str.get("passed")),
        "activated": False,
        "note": "Nessuna attivazione automatica in MeteoRisk-Light-v2: anche con gate superato serve un passo esplicito e reversibile. Multi-lead riportato solo come diagnostica (nessuna soglia pre-registrata).",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "nowcast_ml": {"passed": g_now.get("passed"), "status": g_now.get("status"), "reasons": g_now.get("reasons"),
                       "diagnostics": g_now.get("diagnostics")},
        "nowcast_ml_multilead": {"status": g_ml.get("status"), "model_version": g_ml.get("model_version"),
                                 "aggregate": g_ml.get("aggregate")},
        "structure_ml": {"passed": g_str.get("passed"), "status": g_str.get("status"), "reasons": g_str.get("reasons")},
        "activated": False,
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
