# -*- coding: utf-8 -*-
"""Fase 2D/3A — LIVE_SHADOW: archivio previsioni real-time e verifica a posteriori.

Regole:
  - una previsione viene registrata con issue_ms, lead_min, tile, pred_q (16x16)
    oppure la forma compatta pred_q_zlib_b64 (stesso contenuto, uint8 16x16
    compresso zlib+base64), model_version, input_frame_ms, target_ms,
    recorded_at_ms;
  - resta `pending` finche' il frame target (issue + lead) non e' osservato e
    valido nell'archivio radar;
  - il target mancante NON diventa zero (nessuna metrica inventata);
  - i record verificati NON vengono usati automaticamente per aggiornare il
    modello attivo (nessun codice di training legge questa cartella).
  - il record verificato riporta il target osservato (solo pixel validi):
    n_valid_px, valid_frac, mse/mae vs persistenza, delta e i punteggi
    POD/FAR/CSI a 0.5/2/5 mm/h (None se il denominatore e' 0).

Store (default data/datasets/LIVE_SHADOW):
  predictions.jsonl  una riga per previsione registrata
  verified.jsonl     una riga per previsione verificata con target osservato

Compatibilita': i record in forma storica (`pred_q` lista 16x16) restano
leggibili e verificabili; i nuovi record possono usare la forma compatta.
"""
import argparse
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np

SCHEMA_PRED = "meteorisk-live-shadow-prediction-v1"
SCHEMA_VER = "meteorisk-live-shadow-verified-v1"
SCHEMA_PRED_COMPACT = "meteorisk-live-shadow-prediction-v2-compact"
PATCH = 16
LEADS = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
THRESHOLDS_MMH = (0.5, 2.0, 5.0)
Q_PER_MMH = 255.0 / float(np.log1p(100.0))


class ShadowError(ValueError):
    pass


def _q_from_mmh(r_mmh):
    return 255.0 * float(np.log1p(max(0.0, float(r_mmh)))) / float(np.log1p(100.0))


def encode_q_grid(arr):
    a = np.asarray(arr)
    if a.shape != (PATCH, PATCH) or a.dtype.kind not in "iu" or int(a.min()) < 0 or int(a.max()) > 255:
        raise ShadowError("griglia q deve essere 16x16 interi 0..255")
    u8 = np.ascontiguousarray(a, dtype=np.uint8)
    return base64.b64encode(zlib.compress(u8.tobytes(), 9)).decode("ascii")


def decode_q_grid(text):
    try:
        raw = zlib.decompress(base64.b64decode(str(text).encode("ascii")))
        arr = np.frombuffer(raw, np.uint8).reshape((PATCH, PATCH)).copy()
    except Exception as exc:  # noqa: BLE001
        raise ShadowError("pred_q_zlib_b64 non decodificabile: %r" % (exc,))
    return arr


def _decode_record_array(rec, plain_key, compact_key):
    if rec.get(plain_key) is not None:
        arr = np.asarray(rec[plain_key])
        if arr.shape != (PATCH, PATCH) or arr.dtype.kind not in "iu" or int(arr.min()) < 0 or int(arr.max()) > 255:
            raise ShadowError("%s deve essere 16x16 interi 0..255" % plain_key)
        return arr.astype(np.int64)
    if rec.get(compact_key) is not None:
        return decode_q_grid(rec[compact_key]).astype(np.int64)
    raise ShadowError("campo mancante: %s" % plain_key)


def _append_jsonl(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")


def _append_jsonl_many(path, recs):
    if not recs:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        for rec in recs:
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


def _build_prediction_record(rec, compact=False):
    for k in ("issue_ms", "lead_min", "tile_id", "r0", "c0", "model_version"):
        if k not in rec:
            raise ShadowError("campo mancante: %s" % k)
    if int(rec["lead_min"]) not in LEADS:
        raise ShadowError("lead non valido: %r" % (rec["lead_min"],))
    pred = _decode_record_array(rec, "pred_q", "pred_q_zlib_b64")
    out = {
        "schema": SCHEMA_PRED_COMPACT if compact else SCHEMA_PRED,
        "issue_ms": int(rec["issue_ms"]),
        "issue_iso": str(rec.get("issue_iso") or ""),
        "lead_min": int(rec["lead_min"]),
        "target_ms": int(rec.get("target_ms") or (int(rec["issue_ms"]) + int(rec["lead_min"]) * 60 * 1000)),
        "tile_id": int(rec["tile_id"]),
        "r0": int(rec["r0"]),
        "c0": int(rec["c0"]),
        "model_version": str(rec["model_version"]),
    }
    if compact:
        out["pred_q_zlib_b64"] = encode_q_grid(pred)
    else:
        out["pred_q"] = pred.astype(int).tolist()
    if rec.get("persist_q") is not None or rec.get("persist_q_zlib_b64") is not None:
        pers = _decode_record_array(rec, "persist_q", "persist_q_zlib_b64")
        if compact:
            out["persist_q_zlib_b64"] = encode_q_grid(pers)
        else:
            out["persist_q"] = pers.astype(int).tolist()
    for k in ("input_frame_ms", "recorded_at_ms", "source", "tile_selection", "target_after_record"):
        if rec.get(k) is not None:
            out[k] = rec[k]
    if not out.get("issue_iso"):
        out.pop("issue_iso", None)
    return out


def record_prediction(store_dir, rec, compact=False):
    """Valida e accoda una previsione. Ritorna il record salvato (o quello esistente se duplicato)."""
    store_dir = Path(store_dir)
    out = _build_prediction_record(rec, compact=compact)
    key = prediction_key(out)
    for ex in _load_jsonl(store_dir / "predictions.jsonl"):
        if prediction_key(ex) == key:
            return ex
    _append_jsonl(store_dir / "predictions.jsonl", out)
    return out


def record_predictions_batch(store_dir, recs, compact=True):
    """Versione efficiente per lotti: legge le chiavi esistenti una volta sola.

    Ritorna {"added": n, "duplicates": n, "records_total": n}.
    """
    store_dir = Path(store_dir)
    existing = {prediction_key(r) for r in _load_jsonl(store_dir / "predictions.jsonl")}
    to_add, dup = [], 0
    for rec in recs:
        out = _build_prediction_record(rec, compact=compact)
        key = prediction_key(out)
        if key in existing:
            dup += 1
            continue
        existing.add(key)
        to_add.append(out)
    _append_jsonl_many(store_dir / "predictions.jsonl", to_add)
    return {"added": len(to_add), "duplicates": int(dup), "records_total": len(existing)}


def _threshold_scores(pred, obs, valid, t_mmh):
    qt = _q_from_mmh(t_mmh)
    pb = pred >= qt
    ob = obs >= qt
    h = int(np.sum(pb & ob & valid))
    m = int(np.sum((~pb) & ob & valid))
    fa = int(np.sum(pb & (~ob) & valid))
    den_csi = h + m + fa
    return {
        "hits": h, "misses": m, "false_alarms": fa,
        "obs_pos": int(h + m), "pred_pos": int(h + fa),
        "pod": round(h / (h + m), 4) if (h + m) > 0 else None,
        "far": round(fa / (h + fa), 4) if (h + fa) > 0 else None,
        "csi": round(h / den_csi, 4) if den_csi > 0 else None,
    }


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
    new_recs = []
    for rec in preds:
        key = prediction_key(rec)
        if key in done:
            continue
        target_ms = int(rec.get("target_ms") or (int(rec["issue_ms"]) + int(rec["lead_min"]) * 60 * 1000))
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
        pred = _decode_record_array(rec, "pred_q", "pred_q_zlib_b64").astype(np.float64)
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
            "valid_frac": round(n_valid / float(patch * patch), 4),
            "mse_q2": round(mse, 4),
            "mae_q": round(mae, 4),
        }
        if rec.get("issue_iso"):
            vrec["issue_iso"] = rec["issue_iso"]
        if rec.get("input_frame_ms") is not None:
            vrec["input_frame_ms"] = rec["input_frame_ms"]
        if rec.get("recorded_at_ms") is not None:
            vrec["recorded_at_ms"] = int(rec["recorded_at_ms"])
        # target quality/mask esplicita (pixel invalidi esclusi, mai zero)
        vrec["target_quality"] = {
            "valid_px": n_valid, "total_px": int(patch * patch),
            "valid_frac": round(n_valid / float(patch * patch), 4),
            "mask": "radar_valid_mask (dpcsri1km)",
        }
        if rec.get("persist_q") is not None or rec.get("persist_q_zlib_b64") is not None:
            pers = _decode_record_array(rec, "persist_q", "persist_q_zlib_b64").astype(np.float64)
            pmse = float(np.mean((pers[m] - obs[m]) ** 2))
            pmae = float(np.mean(np.abs(pers[m] - obs[m])))
            vrec["persistence_mse_q2"] = round(pmse, 4)
            vrec["persistence_mae_q"] = round(pmae, 4)
            vrec["delta_mse_q2"] = round(pmse - mse, 4)
            thr = {}
            for t in THRESHOLDS_MMH:
                thr[str(t)] = {"model": _threshold_scores(pred, obs, m, t),
                               "persistence": _threshold_scores(pers, obs, m, t)}
            vrec["thresholds_mmh"] = thr
        new_recs.append(vrec)
        done.add(key)
        summary["verified_new"] += 1
    _append_jsonl_many(store_dir / "verified.jsonl", new_recs)
    summary["verified_total"] = len(done)
    summary["pending_total"] = summary["pending_missing_target"] + summary["pending_no_valid_pixels"]
    return summary


def store_counts(store_dir):
    store_dir = Path(store_dir)
    preds = _load_jsonl(store_dir / "predictions.jsonl")
    vers = _load_jsonl(store_dir / "verified.jsonl")
    pk = {prediction_key(r) for r in preds}
    vk = {prediction_key(r) for r in vers}
    return {
        "predictions_total": len(preds),
        "verified_total": len(vers),
        "pending_total": len(pk - vk),
        "distinct_issues": len({int(r["issue_ms"]) for r in preds}),
        "model_versions": sorted({str(r.get("model_version")) for r in preds}),
        "verified_distinct_issues": len({int(r["issue_ms"]) for r in vers}),
        "leads_recorded": sorted({int(r["lead_min"]) for r in preds}),
    }


def prune_store(store_dir, retention_days=30, now_ms=None):
    """Rimuove le righe con issue_ms piu' vecchio di retention_days (predizioni e verificate)."""
    import datetime as dt
    store_dir = Path(store_dir)
    if now_ms is None:
        now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    cutoff = int(now_ms) - int(retention_days) * 86400 * 1000
    removed = 0
    for name in ("predictions.jsonl", "verified.jsonl"):
        p = store_dir / name
        if not p.exists():
            continue
        keep = []
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if int(rec.get("issue_ms", 0)) >= cutoff:
                    keep.append(s)
                else:
                    removed += 1
            except Exception:  # noqa: BLE001
                removed += 1
        if keep:
            p.write_text("\n".join(keep) + "\n", encoding="utf-8", newline="\n")
        else:
            p.unlink()
    return removed


def main(argv=None):
    ap = argparse.ArgumentParser(description="LIVE_SHADOW store/verifica (nessun training)")
    ap.add_argument("--store-dir", default="data/datasets/LIVE_SHADOW")
    ap.add_argument("--status", action="store_true", help="stampa solo i conteggi dello store")
    args = ap.parse_args(argv)
    store = Path(args.store_dir)
    c = store_counts(store)
    print(json.dumps({"store": str(store), "predictions_total": c["predictions_total"],
                      "verified_total": c["verified_total"], "pending_total": c["pending_total"],
                      "distinct_issues": c["distinct_issues"], "model_versions": c["model_versions"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
