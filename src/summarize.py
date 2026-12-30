# -*- coding: utf-8 -*-
"""Repository status summary: data archives, learned checkpoints, metrics and gates."""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _count_jsonl(path):
    if not path.exists():
        return 0
    n = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def build_summary(root):
    root = Path(root)
    rv_files = sorted((root / "data" / "rainviewer").glob("*.jsonl"))
    rv_rows = sum(_count_jsonl(p) for p in rv_files)
    rv_times = []
    for p in rv_files:
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        rv_times.append(int(json.loads(line)["frame_time"]))
                    except Exception:
                        pass
    now_model = _load(root / "models" / "nowcast_ml" / "latest.json") or {}
    now_metrics = _load(root / "metrics" / "nowcast_ml" / "latest.json") or {}
    str_model = _load(root / "models" / "structure_ml" / "student_latest.json") or {}
    str_metrics = _load(root / "metrics" / "structure_ml" / "latest.json") or {}
    gate = _load(root / "metrics" / "gate.json") or {}

    def _short_nowcast(m):
        v = m.get("validation") or {}
        return {k: v.get(k) for k in ("n", "n_days", "mse_model_q", "mse_persistence_q", "skill_vs_persistence")}

    def _short_structure(m):
        p = ((m.get("validation") or {}).get("pooled") or {})
        return {
            "n": p.get("n"), "positives": p.get("positives"),
            "logistic_roc_auc": (p.get("logistic") or {}).get("roc_auc"),
            "mlp_roc_auc": (p.get("mlp") or {}).get("roc_auc"),
            "baseline_max_dbz_roc_auc": (p.get("baseline_max_dbz") or {}).get("roc_auc"),
            "best_candidate": p.get("best_candidate"),
            "folds_with_ge10_positives": (m.get("validation") or {}).get("folds_with_ge10_positives"),
        }

    return {
        "schema": "meteorisk-next-summary-v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rainviewer": {
            "files": len(rv_files), "frames": rv_rows,
            "first_frame": rv_times and dt.datetime.fromtimestamp(min(rv_times), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_frame": rv_times and dt.datetime.fromtimestamp(max(rv_times), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "nowcast_ml": {
            "model_version": now_model.get("model_version") or now_metrics.get("model_version"),
            "status": now_metrics.get("status") or now_model.get("status"),
            "active": False,
            "warm_start": now_metrics.get("warm_start"),
            "validation": _short_nowcast(now_metrics),
            "gate_passed": (now_metrics.get("gate") or {}).get("passed", False),
            "gate": now_metrics.get("gate"),
        },
        "structure_ml": {
            "model_version": str_model.get("model_version") or str_metrics.get("model_version"),
            "state": str_model.get("state") or str_metrics.get("state"),
            "active": False,
            "warm_start": str_metrics.get("warm_start"),
            "loeo": _short_structure(str_metrics),
            "gate_passed": (str_metrics.get("gate") or {}).get("passed", False),
            "gate": str_metrics.get("gate"),
            "teacher_state": str_metrics.get("teacher_state"),
        },
        "any_gate_passed": bool(gate.get("any_gate_passed")) if gate else bool(
            (now_metrics.get("gate") or {}).get("passed") or (str_metrics.get("gate") or {}).get("passed")
        ),
        "activated": False,
        "note": "Nessun modello e' attivo in MeteoRisk-Light-v2; i gate sono pre-registrati e l'attivazione e' manuale.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Summarize meteorisknext state")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    out = Path(args.out) if args.out else root / "metrics" / "latest.json"
    doc = build_summary(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "rainviewer": doc["rainviewer"],
        "nowcast_ml": {"status": doc["nowcast_ml"]["status"], "validation": doc["nowcast_ml"]["validation"],
                       "gate_passed": doc["nowcast_ml"]["gate_passed"]},
        "structure_ml": {"state": doc["structure_ml"]["state"], "loeo": doc["structure_ml"]["loeo"],
                         "gate_passed": doc["structure_ml"]["gate_passed"], "teacher_state": doc["structure_ml"]["teacher_state"]},
        "activated": False,
    }, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
