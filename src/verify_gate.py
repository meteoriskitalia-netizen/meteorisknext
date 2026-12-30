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
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]


def evaluate_nowcast_gate(metrics):
    v = (metrics or {}).get("validation") or {}
    n = int(v.get("n") or 0)
    reasons = []
    checks = {}
    if n == 0:
        return {"passed": False, "status": "not_evaluable", "reasons": ["no_validation_samples"],
                "checks": {}, "spec": "nowcast_ml: n>=100, skill>=2%, CI90(delta)>0"}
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
        "spec": "nowcast_ml: n>=100, skill>=2%, delta_ci90_low>0 (MSE q-units, paired bootstrap by day)",
        "note": "Gate superato = candidato revisionabile; nessuna attivazione automatica.",
    }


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
    g_now = evaluate_nowcast_gate(m_now)
    g_str = evaluate_structure_gate(m_str)
    doc = {
        "schema": "meteorisk-gate-v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nowcast_ml": g_now,
        "structure_ml": g_str,
        "any_gate_passed": bool(g_now.get("passed") or g_str.get("passed")),
        "activated": False,
        "note": "Nessuna attivazione automatica in MeteoRisk-Light-v2: anche con gate superato serve un passo esplicito e reversibile.",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "nowcast_ml": {"passed": g_now.get("passed"), "status": g_now.get("status"), "reasons": g_now.get("reasons")},
        "structure_ml": {"passed": g_str.get("passed"), "status": g_str.get("status"), "reasons": g_str.get("reasons")},
        "activated": False,
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
