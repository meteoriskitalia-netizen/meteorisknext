# -*- coding: utf-8 -*-
"""Engine B inference on 2D cells (JSON rows with area_km2, max_dbz, ...)."""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.structure_ml import features as F  # noqa: E402
from engines.structure_ml.model import MLPClassifier, sigmoid  # noqa: E402


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Engine B structure_ml inference")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--cells", required=True, help="JSON file: list of cell rows or {'rows': [...]}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    model_path = root / "models" / "structure_ml" / "student_latest.json"
    if not model_path.exists():
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "schema": "meteorisk-structure-ml-prediction-v1", "state": "recording_only",
            "active": False, "created_at": now_iso(), "reason": "student_checkpoint_missing",
        }, indent=1) + "\n", encoding="utf-8")
        return 0
    model = json.loads(model_path.read_text(encoding="utf-8"))
    doc = json.loads(Path(args.cells).read_text(encoding="utf-8"))
    rows = doc.get("rows", doc) if isinstance(doc, dict) else doc
    X = np.asarray([F.feature_vector(r) for r in rows], np.float64)
    mu = np.asarray(model["feature_mean"], np.float64)
    sd = np.asarray(model["feature_std"], np.float64)
    Z = (X - mu) / sd
    w = np.asarray(model["logistic"]["coef"], np.float64)
    p_log = sigmoid(w[0] + Z @ w[1:])
    mlp = MLPClassifier.from_dict(model["mlp"])
    p_mlp = mlp.predict_proba(Z)
    calibrated = model["state"] == "learned_candidate" and model["gate"].get("calibration_ok", False)
    out_rows = []
    for r, pl, pm in zip(rows, p_log, p_mlp):
        p_avg = float(0.5 * (pl + pm))
        band = "none" if p_avg < 0.5 else ("weak" if p_avg < 0.8 else "strong")
        out_rows.append({
            "lat": r.get("lat"), "lon": r.get("lon"), "event": r.get("event"),
            "p_rot_logistic": round(float(pl), 5),
            "p_rot_mlp": round(float(pm), 5),
            "band": band,
            "p_rot": round(p_avg, 5) if calibrated else None,
            "note": "probabilita pubblicabile solo dopo calibrazione sul gate; altrimenti solo banda",
        })
    out = {
        "schema": "meteorisk-structure-ml-prediction-v1",
        "engine": "structure_ml",
        "model_version": model["model_version"],
        "state": model["state"],
        "active": False,
        "created_at": now_iso(),
        "source": model.get("label", "indizio appreso da Doppler europeo - NON rotazione misurata"),
        "valid_italy": False,
        "note": "Output sperimentale in shadow; nessuna attivazione in MeteoRisk-Light-v2.",
        "rows": out_rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.out, "rows", len(out_rows), "state", model["state"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
