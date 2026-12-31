# -*- coding: utf-8 -*-
"""Fase 2D — LIVE_SHADOW: archivio previsioni real-time e verifica a posteriori.

Regole:
  - una previsione viene registrata con issue_ms, lead_min, tile, pred_q (16x16);
  - resta `pending` finche' il frame target (issue + lead) non e' osservato e
    valido nell'archivio radar;
  - il target mancante NON diventa zero (nessuna metrica inventata);
  - i record verificati NON vengono usati automaticamente per aggiornare il
    modello attivo (nessun codice di training legge questa cartella).

Store (default data/datasets/LIVE_SHADOW):
  predictions.jsonl  una riga per previsione registrata
  verified.jsonl     una riga per previsione verificata con target osservato
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCHEMA_PRED = "meteorisk-live-shadow-prediction-v1"
SCHEMA_VER = "meteorisk-live-shadow-verified-v1"
PATCH = 16
LEADS = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)


class ShadowError(ValueError):
    pass


def _append_jsonl(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")


def _load_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def prediction_key(rec):
    return (int(rec["issue_ms"]), int(rec["lead_min"]), int(rec["tile_id"]),
            str(rec.get("model_version")))


def record_prediction(store_dir, rec):
    """Valida e accoda una previsione. Ritorna il record salvato (o quello esistente se duplicato)."""
    store_dir = Path(store_dir)
    for k in ("issue_ms", "lead_min", "tile_id", "r0", "c0", "pred_q", "model_version"):
        if k not in rec:
            raise ShadowError("campo mancante: %s" % k)
    if int(rec["lead_min"]) not in LEADS:
        raise ShadowError("lead non valido: %r" % (rec["lead_min"],))
    arr = np.asarray(rec["pred_q"])
    if arr.shape != (PATCH, PATCH) or arr.dtype.kind not in "iu" or arr.min() < 0 or arr.max() > 255:
        raise ShadowError("pred_q deve essere 16x16 interi 0..255")
    if "persist_q" in rec and rec["persist_q"] is not None:
        p = np.asarray(rec["persist_q"])
        if p.shape != (PATCH, PATCH) or p.min() < 0 or p.max() > 255:
            raise ShadowError("persist_q deve essere 16x16 interi 0..255")
    out = {
        "schema": SCHEMA_PRED,
        "issue_ms": int(rec["issue_ms"]),
        "lead_min": int(rec["lead_min"]),
        "tile_id": int(rec["tile_id"]),
        "r0": int(rec["r0"]),
        "c0": int(rec["c0"]),
        "model_version": str(rec["model_version"]),
        "pred_q": np.asarray(arr, dtype=int).tolist(),
    }
    if rec.get("persist_q") is not None:
        out["persist_q"] = np.asarray(rec["persist_q"], dtype=int).tolist()
    key = prediction_key(out)
    for ex in _load_jsonl(store_dir / "predictions.jsonl"):
        if prediction_key(ex) == key:
            return ex
    _append_jsonl(store_dir / "predictions.jsonl", out)
    return out


def verify_pending(store_dir, frame_lookup, patch=PATCH):
    """Abbina le previsioni pending ai target osservati disponibili via frame_lookup(target_ms).

    frame_lookup(ms) -> {"q": uint8 grid, "valid": bool grid} oppure None se il
    frame target non e' osservato (resta pending). Ritorna un summary.
    """
    store_dir = Path(store_dir)
    preds = _load_jsonl(store_dir / "predictions.jsonl")
    verified = _load_jsonl(store_dir / "verified.jsonl")
    done = {prediction_key(v) for v in verified}
    summary = {"predictions_total": len(preds), "already_verified": len(done),
               "verified_new": 0, "pending_missing_target": 0,
               "pending_no_valid_pixels": 0}
    for rec in preds:
        key = prediction_key(rec)
        if key in done:
            continue
        target_ms = int(rec["issue_ms"]) + int(rec["lead_min"]) * 60 * 1000
        fr = frame_lookup(target_ms)
        if fr is None:
            summary["pending_missing_target"] += 1
            continue
        q = np.asarray(fr["q"])
        valid = np.asarray(fr["valid"], dtype=bool)
        r0, c0 = int(rec["r0"]), int(rec["c0"])
        sl = (slice(r0, r0 + patch), slice(c0, c0 + patch))
        obs_q = q[sl]
        obs_valid = valid[sl]
        n_valid = int(obs_valid.sum())
        if n_valid == 0:
            summary["pending_no_valid_pixels"] += 1
            continue
        pred = np.asarray(rec["pred_q"], dtype=np.float64)
        obs = obs_q.astype(np.float64)
        m = obs_valid
        mse = float(np.mean((pred[m] - obs[m]) ** 2))
        mae = float(np.mean(np.abs(pred[m] - obs[m])))
        vrec = {
            "schema": SCHEMA_VER,
            "issue_ms": int(rec["issue_ms"]),
            "lead_min": int(rec["lead_min"]),
            "target_ms": int(target_ms),
            "tile_id": int(rec["tile_id"]),
            "model_version": rec["model_version"],
            "n_valid_px": n_valid,
            "mse_q2": round(mse, 4),
            "mae_q": round(mae, 4),
        }
        if rec.get("persist_q") is not None:
            pers = np.asarray(rec["persist_q"], dtype=np.float64)
            pmse = float(np.mean((pers[m] - obs[m]) ** 2))
            pmae = float(np.mean(np.abs(pers[m] - obs[m])))
            vrec["persistence_mse_q2"] = round(pmse, 4)
            vrec["persistence_mae_q"] = round(pmae, 4)
            vrec["delta_mse_q2"] = round(pmse - mse, 4)
        _append_jsonl(store_dir / "verified.jsonl", vrec)
        done.add(key)
        summary["verified_new"] += 1
    summary["verified_total"] = len(done)
    summary["pending_total"] = summary["pending_missing_target"] + summary["pending_no_valid_pixels"]
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="LIVE_SHADOW store/verifica (nessun training)")
    ap.add_argument("--store-dir", default="data/datasets/LIVE_SHADOW")
    ap.add_argument("--status", action="store_true", help="stampa solo i conteggi dello store")
    args = ap.parse_args(argv)
    store = Path(args.store_dir)
    preds = _load_jsonl(store / "predictions.jsonl")
    vers = _load_jsonl(store / "verified.jsonl")
    print(json.dumps({"store": str(store), "predictions_total": len(preds),
                      "verified_total": len(vers), "pending_total": len(preds) - len(vers)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
