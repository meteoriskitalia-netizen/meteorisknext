# -*- coding: utf-8 -*-
"""Engine A continuous multi-lead trainer (+5..+60 min, 12 leads).

Warm start: models/nowcast_ml/multilead.npz if present, else the legacy +5
checkpoint (models/nowcast_ml/latest.npz) mapped into the 12-lead architecture,
else He initialisation. Replay = data/nowcast_ml/seed_multilead.npz train days
(65 days) + live archive data/nowcast_ml/live_multilead/*.jsonl (last 30 days).
Validation = the 16 held-out seed days (never trained). Never activates.

Outputs:
  models/nowcast_ml/multilead.npz + multilead.json (+ history/<stamp>.json, 30 d)
  metrics/nowcast_ml_multilead/latest.json
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.nowcast_ml import features as F, live_store, multilead as ML  # noqa: E402
from engines.nowcast_ml.model import load_weights as load_legacy  # noqa: E402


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


def prune_history(folder, keep_days=30):
    folder = Path(folder)
    if not folder.exists():
        return
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=keep_days)
    for p in folder.glob("*.json"):
        try:
            stamp = dt.datetime.strptime(p.stem.split("_")[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
        except Exception:  # noqa: BLE001
            continue
        if stamp < cutoff:
            try:
                p.unlink()
            except OSError:
                pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train multi-lead Engine A (+5..+60)")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=ML.DEFAULT_SEED)
    ap.add_argument("--pixel-alpha", type=float, default=ML.DEFAULT_PIXEL_ALPHA)
    ap.add_argument("--live", choices=("1", "0"), default="1")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    created = now_iso()
    stamp = created.replace("-", "").replace(":", "")
    version = "nowcast_ml_multi-%s" % stamp

    seed_path = root / "data" / "nowcast_ml" / "seed_multilead.npz"
    if not seed_path.exists():
        doc = {"schema": "meteorisk-nowcast-ml-multilead-status-v1", "status": "not_trainable",
               "created_at": created, "reason": "seed_multilead_missing", "active": False}
        write_json(root / "models" / "nowcast_ml" / "multilead_status.json", doc)
        print("seed missing; not_trainable")
        return 0
    z = np.load(seed_path, allow_pickle=False)
    sX, sY, sCTX = z["X"], z["Y"], z["CTX"].astype(np.float32)
    sday = np.asarray([str(x) for x in z["day"]])
    ssplit = z["split"].astype(np.uint8)
    train_mask = ssplit == 0
    val_mask = ssplit == 1
    x_tr, y_tr, c_tr = sX[train_mask], sY[train_mask], sCTX[train_mask]
    x_va, y_va, c_va = sX[val_mask], sY[val_mask], sCTX[val_mask]
    day_va = sday[val_mask]

    live_n = 0
    live_days = []
    if args.live == "1":
        live = live_store.load_records(root)
        if live is not None:
            live_n = int(len(live["X"]))
            live_days = sorted(set(live["day"].tolist()))
            x_tr = np.concatenate([x_tr, live["X"]], 0)
            y_tr = np.concatenate([y_tr, live["Y"]], 0)
            c_tr = np.concatenate([c_tr, live["CTX"]], 0)

    ckpt = root / "models" / "nowcast_ml" / "multilead.npz"
    legacy_ckpt = root / "models" / "nowcast_ml" / "latest.npz"
    meta_path = root / "models" / "nowcast_ml" / "multilead.json"
    cur_val = None
    cur_version = None
    if ckpt.exists():
        # evaluate the CURRENT checkpoint on the SAME validation samples before training
        cur_model, cur_meta = ML.load_weights(ckpt)
        if len(x_va) > 0:
            cur_val = ML.evaluate_patches(cur_model, x_va, y_va, c_va, day_va)
        try:
            cur_version = json.loads(meta_path.read_text(encoding="utf-8")).get("model_version")
        except Exception:  # noqa: BLE001
            cur_version = None
        cur_version = cur_version or cur_meta.get("model_version")
        model, prev_meta = ML.load_weights(ckpt)
        warm = "multilead:%s" % prev_meta.get("model_version")
    elif legacy_ckpt.exists():
        model = ML.init_from_legacy(legacy_ckpt, seed=args.seed)
        warm = "legacy_plus5:latest.npz"
    else:
        model = ML.MultiLeadMLP(seed=args.seed)
        warm = "init_he"

    print("train samples", len(x_tr), "(seed", int(train_mask.sum()), "+ live", live_n, ") val", len(x_va), "days", len(set(day_va.tolist())), "warm", warm, flush=True)
    losses = ML.train_epochs(model, x_tr, y_tr, c_tr, epochs=args.epochs, lr=args.lr,
                             batch_size=args.batch_size, seed=args.seed + int(len(x_tr)),
                             pixel_alpha=args.pixel_alpha, log=lambda m: print(m, flush=True))

    val = ML.evaluate_patches(model, x_va, y_va, c_va, day_va)
    train_eval = ML.evaluate_patches(model, x_tr[:min(len(x_tr), 800)], y_tr[:min(len(y_tr), 800)], c_tr[:min(len(c_tr), 800)],
                                      np.asarray(["train"] * min(len(x_tr), 800)))
    baseline = None
    if legacy_ckpt.exists():
        try:
            legacy_model, _ = load_legacy(legacy_ckpt)
            baseline = {"name": "rollout_ricorsivo_modello_+5_legacy", "val": ML.evaluate_rollout(legacy_model, x_va, y_va, day_va)}
        except Exception as exc:  # noqa: BLE001
            baseline = {"name": "rollout_ricorsivo_modello_+5_legacy", "error": repr(exc)[:200]}

    # overall scalar summary across leads (mean of per-lead MSE, q^2)
    def agg(leads):
        mm = [l["mse_model_q"] for l in leads]
        pp = [l["mse_persistence_q"] for l in leads]
        if not mm or not pp or any(v is None for v in mm) or any(v is None for v in pp) or not any(pp):
            return None
        return {"mse_model_q_mean_leads": round(float(np.mean(mm)), 4),
                "mse_persistence_q_mean_leads": round(float(np.mean(pp)), 4),
                "skill_mean_leads": round(float(1.0 - np.mean(mm) / np.mean(pp)), 6)}

    meta = {
        "schema": "meteorisk-nowcast-ml-multilead-v1",
        "engine": "nowcast_ml",
        "model_type": "numpy_mlp_multilead_patch_nowcast",
        "model_version": version,
        "status": "shadow_candidate",
        "active": False,
        "created_at": created,
        "leads_min": list(ML.LEADS),
        "lead_weights": list(ML.DEFAULT_LEAD_WEIGHTS),
        "pixel_alpha_strong": args.pixel_alpha,
        "strong_q_threshold": ML.STRONG_Q,
        "input_frames": ML.N_IN,
        "frame_spacing_min": 5,
        "patch_px": ML.PATCH,
        "patch_km": 16,
        "architecture": {
            "in": ML.IN_DIM, "hidden": list(model.hidden), "out": ML.OUT_DIM,
            "out_per_lead": ML.OUT_PER_LEAD, "n_leads": ML.N_LEADS,
            "activation": "relu/relu/linear", "residual_skip": "persistence_last_input_frame_clip_0_1",
        },
        "n_params": model.n_params,
        "features": F.manifest(),
        "warm_start": warm,
        "training": {
            "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
            "seed_samples_train": int(train_mask.sum()),
            "live_samples": live_n, "live_days": live_days,
            "samples_train_total": int(len(x_tr)),
            "losses_tail": losses[-5:],
        },
        "dataset": {
            "seed": {"path": "data/nowcast_ml/seed_multilead.npz", "sha256": sha256_file(seed_path),
                     "n": int(len(sX)), "n_train": int(train_mask.sum()), "n_val": int(val_mask.sum()),
                     "val_days": sorted(set(day_va.tolist()))},
            "live_archive": {"samples": live_n, "days": live_days, "retention_days": live_store.RETENTION_DAYS},
        },
        "validation_seed_heldout": {
            "n": val["n"], "n_days": val["n_days"],
            "leads": val["leads"],
            "aggregate": agg(val["leads"]),
            "note": "16 giorni tenuti fuori dal training (split cronologico del seed); RainViewer mask=0, NWP Open-Meteo historical-forecast (6 punti IDW, ora 11 UTC nel seed storico).",
        },
        "train_subsample": {"n": train_eval["n"], "aggregate": agg(train_eval["leads"])},
        "baseline_rollout_legacy_plus5": baseline,
        "current_checkpoint_validation": ({"model_version": cur_version, "aggregate": agg(cur_val["leads"])} if cur_val else None),
        "note": "Modello multi-lead sperimentale; NON attivo in MeteoRisk-Light-v2. Gate di attivazione futuro: battere il nowcast di produzione a +30 e +60 su piu' giorni out-of-sample (IC90).",
    }

    # --- non-regression promotion guard + immutable archive (Phase 1, audit P5) ---
    import sys as _sys  # noqa: F401
    from engines.nowcast_ml import checkpoint_guard as CG
    archive_dir = root / "models" / "nowcast_ml" / "checkpoints" / "multilead"
    candidates_dir = root / "models" / "nowcast_ml" / "candidates"
    cand_path = candidates_dir / (version + ".npz")
    ML.save_weights(cand_path, model, metadata={k: meta[k] for k in ("model_version", "created_at", "leads_min", "features") if k in meta})
    guard = CG.guard_and_promote(
        cand_path, val, ckpt, cur_val if ckpt.exists() else None, archive_dir, version,
        current_version=cur_version, candidates_dir=None, log=lambda m: print(m, flush=True))
    log_entry = {
        "generated_at": created, "family": "multilead", "version": version,
        "promoted": guard["promoted"], "decision": guard["decision"],
        "candidate_archive": guard["candidate_archive"], "current_archived": guard["current_archived"],
        "current_sha256_before": guard["current_sha256_before"],
        "current_sha256_after": guard["current_sha256_after"],
        "validation_aggregate": agg(val["leads"]),
    }
    CG.append_promotion_log(root / "models" / "nowcast_ml" / "promotions.jsonl", log_entry)
    meta["promotion"] = guard

    if not guard["promoted"]:
        meta["checkpoint"] = str(cand_path.relative_to(root)).replace("\\", "/")
        meta["checkpoint_sha256"] = CG.sha256_file(cand_path)
        meta["checkpoint_bytes"] = cand_path.stat().st_size
        meta["promoted"] = False
        write_json(root / "models" / "nowcast_ml" / "multilead_candidate.json", meta)
        write_json(root / "metrics" / "nowcast_ml_multilead" / "candidate.json", {
            "schema": "meteorisk-nowcast-ml-multilead-metrics-v1",
            "generated_at": created, "model_version": version, "active": False, "status": "candidate_rejected",
            "promoted": False, "promotion": guard["decision"],
            "leads_min": list(ML.LEADS), "validation_seed_heldout": meta["validation_seed_heldout"],
            "baseline_rollout_legacy_plus5": baseline,
        })
        print("CANDIDATE REJECTED (non-regression): current checkpoint untouched; candidate archived at", guard["candidate_archive"]["path"], flush=True)
        return 0

    ML.save_weights(ckpt, model, metadata={k: meta[k] for k in ("model_version", "created_at", "leads_min", "features") if k in meta})
    meta["checkpoint"] = "models/nowcast_ml/multilead.npz"
    meta["checkpoint_sha256"] = sha256_file(ckpt)
    meta["checkpoint_bytes"] = ckpt.stat().st_size
    meta["promoted"] = True
    write_json(meta_path, meta)
    hist = root / "models" / "nowcast_ml" / "multilead_history" / (stamp + ".json")
    write_json(hist, {"model_version": version, "created_at": created, "checkpoint_sha256": meta["checkpoint_sha256"],
                      "promoted": True, "promotion": guard["decision"], "validation": meta["validation_seed_heldout"]})
    prune_history(hist.parent, 30)
    write_json(root / "metrics" / "nowcast_ml_multilead" / "latest.json", {
        "schema": "meteorisk-nowcast-ml-multilead-metrics-v1",
        "generated_at": created, "model_version": version, "active": False, "status": "shadow_candidate",
        "promoted": True, "promotion": guard["decision"],
        "leads_min": list(ML.LEADS), "validation_seed_heldout": meta["validation_seed_heldout"],
        "baseline_rollout_legacy_plus5": baseline,
    })
    print("saved", ckpt, meta["checkpoint_bytes"], "bytes; val aggregate", meta["validation_seed_heldout"]["aggregate"], flush=True)
    for l in val["leads"]:
        print("  lead +%02d skill=%s mse=%.2f pers=%.2f" % (l["lead_min"], l["skill_vs_persistence"], l["mse_model_q"], l["mse_persistence_q"]))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
