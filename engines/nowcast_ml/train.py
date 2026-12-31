# -*- coding: utf-8 -*-
"""Engine A trainer: online / incremental self-supervised patch nowcast ML.

Warm start:
  - if models/nowcast_ml/latest.npz exists, training resumes from those weights;
  - otherwise weights are randomly initialised (He) and the compact seed
    (data/nowcast_ml/seed_patches.npz, real 1 km SRI sequences) is used;
  - if no seed and no live batch exist, the engine declares `not_trainable`.

Live data: each run (unless --no-live/--offline) fetches the latest 4 DPC VMI
frames (3 inputs + target, 5 min spacing), extracts compact 16x16 patches
around the strongest echoes, joins the RainViewer context and appends the
batch to data/nowcast_ml/live/YYYY-MM.jsonl (idempotent by target time).

Outputs:
  models/nowcast_ml/latest.npz + latest.json (+ history metadata)
  metrics/nowcast_ml/latest.json + history/<stamp>.json
The model is never activated automatically; `active` is always false.
"""
import argparse
import base64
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

from engines.nowcast_ml import checkpoint_guard as CG  # noqa: E402
from engines.nowcast_ml import dpc  # noqa: E402
from engines.nowcast_ml.model import (  # noqa: E402
    Adam, IN_DIM, N_IN, NowcastMLP, OUT_DIM, PATCH, RV_DIM, load_weights, save_weights,
)
from src.verify_gate import evaluate_nowcast_gate  # noqa: E402

SEED_RNG = 20261230
BOOT = 5000


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_seed(root):
    path = Path(root) / "data" / "nowcast_ml" / "seed_patches.npz"
    if not path.exists():
        return None, {"present": False, "path": str(path)}
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    meta = {
        "present": True,
        "path": str(path),
        "sha256": sha256_file(path),
        "n": int(d["X"].shape[0]),
        "n_train": int((d["split"] == 0).sum()),
        "n_val": int((d["split"] == 1).sum()),
        "days": int(len(set(d["day"].tolist()))) if "day" in d else None,
    }
    return d, meta


def flatten_live(batches):
    if not batches:
        return None, None, None, None
    xs, ys, rvs, days = [], [], [], []
    for b in batches:
        if b["X"].shape[0] == 0:
            continue
        xs.append(b["X"])
        ys.append(b["Y"])
        rvs.append(b["rv"])
        day = b["target_time_iso"][:10]
        days.extend([day] * b["X"].shape[0])
    if not xs:
        return None, None, None, None
    return (
        np.concatenate(xs, 0).astype(np.uint8),
        np.concatenate(ys, 0).astype(np.uint8),
        np.concatenate(rvs, 0).astype(np.float32),
        np.asarray(days),
    )


def make_x(patches_q, rv):
    n = patches_q.shape[0]
    flat = np.asarray(patches_q, np.float32).reshape(n, -1) / 255.0
    return np.concatenate([flat, np.asarray(rv, np.float32).reshape(n, RV_DIM)], axis=1)


def train_epochs(model, patches_q, y_q, rv, epochs, lr, batch_size, seed, log=None):
    if patches_q is None or len(patches_q) == 0:
        return []
    x = make_x(patches_q, rv)
    y = np.asarray(y_q, np.float32).reshape(len(y_q), -1) / 255.0
    n = len(x)
    bs = min(int(batch_size), n)
    rng = np.random.default_rng(int(seed))
    opt = Adam(model.weights, lr=lr)
    losses = []
    for ep in range(int(epochs)):
        order = rng.permutation(n)
        total, nb = 0.0, 0
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            loss, grads = model.loss_and_grads(x[idx], y[idx])
            opt.step(model.weights, grads)
            total += loss * len(idx)
            nb += len(idx)
        ep_loss = total / max(1, nb)
        losses.append(round(float(ep_loss), 6))
        if log:
            print("  epoch %d/%d loss=%.6f" % (ep + 1, epochs, ep_loss), flush=True)
    return losses


def bootstrap_delta(model_err2, persist_err2, days, seed=SEED_RNG, n_boot=BOOT):
    """Paired bootstrap by day of delta = persistence MSE - model MSE (>0 is good)."""
    model_err2 = np.asarray(model_err2, np.float64)
    persist_err2 = np.asarray(persist_err2, np.float64)
    days = np.asarray(days)
    uniq = sorted(set(days.tolist()))
    m_days, p_days = [], []
    for d in uniq:
        m = days == d
        m_days.append(float(model_err2[m].mean()))
        p_days.append(float(persist_err2[m].mean()))
    m_days = np.asarray(m_days)
    p_days = np.asarray(p_days)
    point = float(p_days.mean() - m_days.mean())
    if len(uniq) == 0:
        return {"n_days": 0, "delta_mse_q": None, "ci90": None, "ci95": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(int(n_boot), len(uniq)))
    d_boot = p_days[idx].mean(axis=1) - m_days[idx].mean(axis=1)
    return {
        "n_days": int(len(uniq)),
        "delta_mse_q": round(point * (255.0 ** 2), 4),
        "ci90": [round(float(np.quantile(d_boot, 0.05)) * (255.0 ** 2), 4),
                 round(float(np.quantile(d_boot, 0.95)) * (255.0 ** 2), 4)],
        "ci95": [round(float(np.quantile(d_boot, 0.025)) * (255.0 ** 2), 4),
                 round(float(np.quantile(d_boot, 0.975)) * (255.0 ** 2), 4)],
        "std_q": round(float(np.std(p_days - m_days, ddof=1)) * (255.0 ** 2), 4) if len(uniq) > 1 else None,
    }


def evaluate_arrays(model, patches_q, y_q, rv, days):
    if patches_q is None or len(patches_q) == 0:
        return {"n": 0}
    x = make_x(patches_q, rv)
    pred = model.predict(x)
    y = np.asarray(y_q, np.float32).reshape(len(y_q), -1) / 255.0
    persist = np.asarray(patches_q[:, -1], np.float32).reshape(len(y_q), -1) / 255.0
    m_err2 = ((pred - y) ** 2).mean(axis=1)
    p_err2 = ((persist - y) ** 2).mean(axis=1)
    mse_m = float(m_err2.mean())
    mse_p = float(p_err2.mean())
    scale = 255.0 ** 2
    boot = bootstrap_delta(m_err2, p_err2, days)
    return {
        "n": int(len(y)),
        "n_days": int(len(set(np.asarray(days).tolist()))),
        "mse_model_q": round(mse_m * scale, 4),
        "mse_persistence_q": round(mse_p * scale, 4),
        "mae_model_q": round(float(np.abs(pred - y).mean()) * 255.0, 4),
        "mae_persistence_q": round(float(np.abs(persist - y).mean()) * 255.0, 4),
        "skill_vs_persistence": round(1.0 - mse_m / mse_p, 6) if mse_p > 0 else None,
        "delta_mse_q_bootstrap": boot,
    }


def write_json(path, obj, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        if compact:
            json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def _b64_q(arr):
    """uint8 16x16 grid -> base64 (256 bytes row-major)."""
    a = np.clip(np.rint(np.asarray(arr, np.float32)), 0, 255).astype(np.uint8)
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _even_positions(n, k):
    if n <= 0 or k <= 0:
        return []
    k = min(int(k), int(n))
    if k == 1:
        return [0]
    return sorted(set(int(round(i * (n - 1) / (k - 1))) for i in range(k)))


def _day_iso(raw):
    s = str(raw or "")
    if len(s) == 8 and s.isdigit():
        return "%s-%s-%s" % (s[:4], s[4:6], s[6:8])
    return s[:10] if len(s) >= 10 else s


def _ms_iso(ms):
    try:
        return dt.datetime.fromtimestamp(int(ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, TypeError, ValueError):
        return None


def _grid_metrics(pred_q, obs_q, persist_q):
    p = np.asarray(pred_q, np.float64)
    y = np.asarray(obs_q, np.float64)
    q = np.asarray(persist_q, np.float64)
    axes = (1, 2) if p.ndim == 3 else (0, 1)
    mse_m = ((p - y) ** 2).mean(axis=axes)
    mse_p = ((q - y) ** 2).mean(axis=axes)
    return mse_m, mse_p


def build_nowcast_samples(model, seed, va_idx, batches, model_version, created_at,
                          max_per_day=4, live_max_per_day=8):
    """Real model outputs for the interactive viewer (validation seed + live batches).

    Each sample stores four 16x16 uint8 grids as base64: last input frame,
    prediction, observed +5 min target and persistence (= last input frame).
    Per-day summaries are computed on ALL validation/live samples of that day,
    while only a deterministic evenly-spaced subset (4/day seed, 8/day live) is
    stored as full grids to keep the JSON small.
    """
    samples = []
    val_days = []
    live_days = []
    if seed is not None and len(va_idx) > 0:
        sX, sY, sRV = seed["X"], seed["Y"], seed["RV"]
        days_arr = seed["day"] if "day" in seed else np.asarray(["seed"] * len(sX))
        times_arr = seed["time_ms"] if "time_ms" in seed else None
        blocks_arr = seed["blocks"] if "blocks" in seed else None
        idx_arr = np.asarray(va_idx, dtype=int)
        pred = model.predict(make_x(sX[idx_arr], sRV[idx_arr])).reshape(len(idx_arr), PATCH, PATCH)
        pred_q_all = np.clip(np.rint(pred * 255.0), 0, 255).astype(np.uint8)
        obs_q_all = sY[idx_arr].astype(np.uint8)
        persist_q_all = sX[idx_arr, -1].astype(np.uint8)
        mse_m_all, mse_p_all = _grid_metrics(pred_q_all, obs_q_all, persist_q_all)
        day_strs = [_day_iso(d) for d in days_arr[idx_arr].tolist()]
        for day in sorted(set(day_strs)):
            pos = [i for i, d in enumerate(day_strs) if d == day]
            if times_arr is not None:
                pos.sort(key=lambda i: int(times_arr[idx_arr[i]]))
            mm = float(mse_m_all[pos].mean())
            mp = float(mse_p_all[pos].mean())
            val_days.append({
                "day": day, "source": "seed_val", "n": len(pos),
                "mse_model_q": round(mm, 2), "mse_persist_q": round(mp, 2),
                "skill_vs_persistence": round(1.0 - mm / mp, 4) if mp > 0 else None,
            })
            chosen = [pos[j] for j in _even_positions(len(pos), max_per_day)]
            val_days[-1]["n_selected"] = len(chosen)
            for i in chosen:
                t_iso = _ms_iso(times_arr[idx_arr[i]]) if times_arr is not None else None
                block = None
                if blocks_arr is not None:
                    block = [int(blocks_arr[idx_arr[i], 0]), int(blocks_arr[idx_arr[i], 1])]
                m_m = float(mse_m_all[i])
                m_p = float(mse_p_all[i])
                samples.append({
                    "id": "val-%s-%d" % (day.replace("-", ""), int(idx_arr[i])),
                    "source": "seed_val", "split": "validation", "day": day,
                    "target_time_iso": t_iso, "block": block,
                    "input_q_b64": _b64_q(persist_q_all[i]),
                    "persist_q_b64": _b64_q(persist_q_all[i]),
                    "pred_q_b64": _b64_q(pred_q_all[i]),
                    "obs_q_b64": _b64_q(obs_q_all[i]),
                    "mse_model_q": round(m_m, 2),
                    "mse_persist_q": round(m_p, 2),
                    "skill_vs_persistence": round(1.0 - m_m / m_p, 4) if m_p > 0 else None,
                    "obs_mean_q": round(float(obs_q_all[i].mean()), 2),
                    "pred_mean_q": round(float(pred_q_all[i].mean()), 2),
                    "persist_mean_q": round(float(persist_q_all[i].mean()), 2),
                })

    live_all = []
    for b in batches or []:
        Xb = b.get("X")
        Yb = b.get("Y")
        if Xb is None or Yb is None or len(Xb) == 0:
            continue
        rvb = b.get("rv")
        if rvb is None or len(rvb) != len(Xb):
            rvb = np.zeros((len(Xb), RV_DIM), np.float32)
        pred = model.predict(make_x(Xb, rvb)).reshape(len(Xb), PATCH, PATCH)
        pred_q_all = np.clip(np.rint(pred * 255.0), 0, 255).astype(np.uint8)
        obs_q_all = np.asarray(Yb, np.uint8)
        persist_q_all = np.asarray(Xb[:, -1], np.uint8)
        mse_m_all, mse_p_all = _grid_metrics(pred_q_all, obs_q_all, persist_q_all)
        t_iso = b.get("target_time_iso") or _ms_iso(b.get("target_time_ms"))
        day = (t_iso or "live")[:10]
        blocks = b.get("blocks") or []
        for i in range(len(Xb)):
            m_m = float(mse_m_all[i])
            m_p = float(mse_p_all[i])
            live_all.append({
                "id": "live-%s-%d" % ((t_iso or "x").replace("-", "").replace(":", ""), i),
                "source": "live", "split": "live", "day": day,
                "target_time_iso": t_iso,
                "block": [int(blocks[i][0]), int(blocks[i][1])] if i < len(blocks) else None,
                "input_q_b64": _b64_q(persist_q_all[i]),
                "persist_q_b64": _b64_q(persist_q_all[i]),
                "pred_q_b64": _b64_q(pred_q_all[i]),
                "obs_q_b64": _b64_q(obs_q_all[i]),
                "mse_model_q": round(m_m, 2),
                "mse_persist_q": round(m_p, 2),
                "skill_vs_persistence": round(1.0 - m_m / m_p, 4) if m_p > 0 else None,
                "obs_mean_q": round(float(obs_q_all[i].mean()), 2),
                "pred_mean_q": round(float(pred_q_all[i].mean()), 2),
                "persist_mean_q": round(float(persist_q_all[i].mean()), 2),
            })
    if live_all:
        by_day = {}
        for s in live_all:
            by_day.setdefault(s["day"], []).append(s)
        for day in sorted(by_day):
            group = by_day[day]
            mm = float(np.mean([s["mse_model_q"] for s in group]))
            mp = float(np.mean([s["mse_persist_q"] for s in group]))
            live_days.append({
                "day": day, "source": "live", "n": len(group),
                "mse_model_q": round(mm, 2), "mse_persist_q": round(mp, 2),
                "skill_vs_persistence": round(1.0 - mm / mp, 4) if mp > 0 else None,
            })
            chosen = [group[j] for j in _even_positions(len(group), live_max_per_day)]
            live_days[-1]["n_selected"] = len(chosen)
            samples.extend(chosen)

    return {
        "schema": "meteorisk-nowcast-ml-samples-v1",
        "engine": "nowcast_ml",
        "model_version": model_version,
        "created_at": created_at,
        "lead_min": 5,
        "patch_px": PATCH,
        "grid_encoding": "base64 uint8 256 bytes row-major 16x16; q = round(255*log1p(clip(R_mmh,0,100))/log1p(100))",
        "note": ("Campioni reali del modello: 4 patch/giorno dai giorni seed di validazione + fino a 8/giorno "
                 "dai lotti live. La persistenza coincide con l'ultimo frame di input (skip residuale)."),
        "n_samples": len(samples),
        "val_days": val_days,
        "live_days": live_days,
        "samples": samples,
    }


def export_nowcast_samples(root, model, seed, va_idx, batches, model_version, created_at):
    doc = build_nowcast_samples(model, seed, va_idx, batches, model_version, created_at)
    path = Path(root) / "predictions" / "nowcast_ml" / "samples.json"
    write_json(path, doc, compact=True)
    return path, doc


def write_not_trainable(root, stamp, reasons, dataset_info):
    created = now_iso()
    model_meta = {
        "schema": "meteorisk-nowcast-ml-model-v1",
        "engine": "nowcast_ml",
        "model_version": "nowcast_ml-" + stamp,
        "status": "not_trainable",
        "active": False,
        "created_at": created,
        "reasons": reasons,
        "dataset": dataset_info,
        "note": "Nessun addestramento eseguito: mancano campioni seed/live. Il recorder continua ad accumulare.",
    }
    metrics = {
        "schema": "meteorisk-nowcast-ml-metrics-v1",
        "engine": "nowcast_ml",
        "model_version": "nowcast_ml-" + stamp,
        "status": "not_trainable",
        "active": False,
        "created_at": created,
        "reasons": reasons,
        "dataset": dataset_info,
        "gate": {"passed": False, "status": "not_evaluable", "reasons": reasons},
        "note": "non addestrabile: nessun gate superato",
    }
    mdir = Path(root) / "models" / "nowcast_ml"
    mdir_history = mdir / "history"
    mdir_history.mkdir(parents=True, exist_ok=True)
    write_json(mdir / "latest.json", model_meta)
    write_json(mdir_history / (stamp + ".json"), model_meta, compact=True)
    kdir = Path(root) / "metrics" / "nowcast_ml"
    (kdir / "history").mkdir(parents=True, exist_ok=True)
    write_json(kdir / "latest.json", metrics)
    write_json(kdir / "history" / (stamp + ".json"), metrics)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Engine A online nowcast ML trainer")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--no-live", action="store_true", help="do not fetch DPC live frames")
    ap.add_argument("--offline", action="store_true", help="use only stored seed/live data")
    ap.add_argument("--live-k", type=int, default=4, help="patches per live batch")
    ap.add_argument("--epochs-seed", type=int, default=12)
    ap.add_argument("--epochs-incremental", type=int, default=4)
    ap.add_argument("--replay", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args(argv)

    t0 = time.time()
    root = Path(args.root).resolve()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_version = "nowcast_ml-" + stamp
    created = now_iso()
    model_dir = root / "models" / "nowcast_ml"
    metrics_dir = root / "metrics" / "nowcast_ml"
    ckpt_path = model_dir / "latest.npz"
    ckpt_meta_path = model_dir / "latest.json"

    seed, seed_meta = load_seed(root)
    seed_n = seed_meta.get("n", 0) if seed_meta.get("present") else 0

    live_fetch = {"attempted": False, "appended": False, "error": None}
    if not args.no_live and not args.offline:
        live_fetch["attempted"] = True
        try:
            batch = dpc.fetch_live_batch(root, k=args.live_k)
            if batch["X"].shape[0] > 0:
                live_fetch["appended"] = dpc.append_live_batch(root, batch)
                live_fetch["target_time_iso"] = batch["target_time_iso"]
                live_fetch["n_patches"] = int(batch["X"].shape[0])
                live_fetch["rv_meta"] = batch["rv_meta"]
            else:
                live_fetch["error"] = "no_active_patches_in_latest_vmi"
        except Exception as exc:
            live_fetch["error"] = repr(exc)
            print("WARN live DPC fetch failed:", live_fetch["error"], flush=True)
    elif args.no_live:
        live_fetch["error"] = "disabled_by_flag"

    batches = dpc.load_live_batches(root)
    live_X, live_Y, live_RV, live_days = flatten_live(batches)
    live_n = 0 if live_X is None else int(live_X.shape[0])

    dataset_info = {
        "seed": seed_meta,
        "live_batches": len(batches),
        "live_samples": live_n,
        "live_fetch": live_fetch,
    }

    if seed_n == 0 and live_n == 0:
        reasons = ["no_seed_samples", "no_live_samples"]
        print("NOT TRAINABLE:", reasons, flush=True)
        return write_not_trainable(root, stamp, reasons, dataset_info)

    # checkpoint / warm start
    prev_model, prev_meta = None, None
    if ckpt_path.exists():
        prev_model, prev_meta = load_weights(ckpt_path)
        model = prev_model
        warm_start = True
    else:
        model = NowcastMLP(seed=SEED_RNG)
        warm_start = False

    if seed is not None:
        sX, sY, sRV, sSplit = seed["X"], seed["Y"], seed["RV"], seed["split"]
        sDays = seed["day"] if "day" in seed else np.asarray(["seed"] * len(sX))
        tr_idx = np.where(sSplit == 0)[0]
        va_idx = np.where(sSplit == 1)[0]
    else:
        sX = sY = sRV = sSplit = sDays = None
        tr_idx = va_idx = np.asarray([], dtype=int)

    # evaluation of previous checkpoint on the SAME held-out validation samples (guard, Phase 1)
    prev_val = None
    if prev_model is not None and len(va_idx) > 0:
        prev_val = evaluate_arrays(prev_model, sX[va_idx], sY[va_idx], sRV[va_idx], sDays[va_idx])

    # evaluation of previous checkpoint on fresh/current live data (before update)
    online_before = None
    if prev_model is not None and live_X is not None:
        online_before = evaluate_arrays(prev_model, live_X, live_Y, live_RV, live_days)

    rng = np.random.default_rng(SEED_RNG + len(batches))
    replay_idx = np.asarray([], dtype=int)
    if len(tr_idx) > 0 and args.replay > 0:
        k = min(int(args.replay), len(tr_idx))
        replay_idx = np.sort(rng.choice(tr_idx, size=k, replace=False))

    losses_seed, losses_inc = [], []
    print("Engine A nowcast_ml: warm_start=%s seed_train=%d seed_val=%d live=%d replay=%d" % (
        warm_start, len(tr_idx), len(va_idx), live_n, len(replay_idx)), flush=True)

    if not warm_start:
        # cold start: first learn the seed corpus, then integrate live data if present
        if len(tr_idx) > 0:
            print("Training cold start on seed train (%d samples x %d epochs)" % (len(tr_idx), args.epochs_seed), flush=True)
            losses_seed = train_epochs(
                model, sX[tr_idx], sY[tr_idx], sRV[tr_idx], args.epochs_seed,
                args.lr, args.batch, SEED_RNG, log=True,
            )
        elif live_n > 0:
            print("Cold start without seed: training on live (%d samples x %d epochs)" % (live_n, args.epochs_seed), flush=True)
            losses_inc = train_epochs(
                model, live_X, live_Y, live_RV, args.epochs_seed,
                args.lr, args.batch, SEED_RNG, log=True,
            )
        if live_n > 0 and len(tr_idx) > 0:
            comb_X = np.concatenate([live_X, sX[replay_idx]], 0)
            comb_Y = np.concatenate([live_Y, sY[replay_idx]], 0)
            comb_RV = np.concatenate([live_RV, sRV[replay_idx]], 0)
            print("Cold start + live integration (%d live + %d replay x %d epochs)" % (
                live_n, len(replay_idx), args.epochs_incremental), flush=True)
            losses_inc = train_epochs(
                model, comb_X, comb_Y, comb_RV, args.epochs_incremental,
                args.lr, args.batch, SEED_RNG + 1, log=True,
            )
        training_mode = "cold_start"
    else:
        # warm start: incremental update on new live batches + replay from seed
        if live_n > 0:
            comb_X = np.concatenate([live_X, sX[replay_idx]], 0) if len(replay_idx) else live_X
            comb_Y = np.concatenate([live_Y, sY[replay_idx]], 0) if len(replay_idx) else live_Y
            comb_RV = np.concatenate([live_RV, sRV[replay_idx]], 0) if len(replay_idx) else live_RV
            ep = args.epochs_incremental
            print("Warm-start incremental: %d live + %d replay x %d epochs" % (
                live_n, len(replay_idx), ep), flush=True)
        else:
            comb_X, comb_Y, comb_RV = sX[replay_idx], sY[replay_idx], sRV[replay_idx]
            ep = 2 if len(replay_idx) else 0
            print("Warm-start replay only: %d replay x %d epochs" % (len(replay_idx), ep), flush=True)
        if ep > 0 and len(comb_X) > 0:
            losses_inc = train_epochs(
                model, comb_X, comb_Y, comb_RV, ep, args.lr, args.batch,
                SEED_RNG + len(batches) + 7, log=True,
            )
        training_mode = "warm_start_incremental"

    val_metrics = evaluate_arrays(model, sX[va_idx], sY[va_idx], sRV[va_idx], sDays[va_idx]) if len(va_idx) else {"n": 0}
    train_metrics = evaluate_arrays(model, sX[tr_idx], sY[tr_idx], sRV[tr_idx], sDays[tr_idx]) if len(tr_idx) else {"n": 0}
    live_after = evaluate_arrays(model, live_X, live_Y, live_RV, live_days) if live_X is not None else {"n": 0}

    metrics = {
        "schema": "meteorisk-nowcast-ml-metrics-v1",
        "engine": "nowcast_ml",
        "model_version": model_version,
        "created_at": created,
        "active": False,
        "training_mode": training_mode,
        "warm_start": warm_start,
        "previous_model_version": (prev_meta or {}).get("model_version") if prev_meta else None,
        "dataset": dataset_info,
        "training": {
            "n_params": model.n_params,
            "seed_epochs": args.epochs_seed,
            "incremental_epochs": args.epochs_incremental,
            "replay_size": len(replay_idx),
            "batch": args.batch,
            "lr": args.lr,
            "seed_loss_history": losses_seed,
            "incremental_loss_history": losses_inc,
            "elapsed_s": round(time.time() - t0, 2),
        },
        "validation": val_metrics,
        "seed_train_diagnostic": train_metrics,
        "live_before_update": online_before,
        "live_after_update_diagnostic": live_after,
    }
    gate = evaluate_nowcast_gate(metrics)
    metrics["gate"] = gate
    metrics["status"] = "shadow_candidate" if gate.get("passed") else "shadow"
    metrics["note"] = (
        "Modello appreso (pesi reali) in shadow; nessuna attivazione automatica. "
        "Il gate si riferisce alla validazione su giorni seed tenuti fuori dal training."
    )

    # --- non-regression promotion guard + immutable archive (Phase 1, audit P5/P17) ---
    archive_dir = model_dir / "checkpoints" / "legacy"
    candidates_dir = model_dir / "candidates"
    cand_path = candidates_dir / (stamp + ".npz")
    save_weights(cand_path, model, metadata={"model_version": model_version, "created_at": created})
    guard = CG.guard_and_promote(
        cand_path, val_metrics, ckpt_path, prev_val if ckpt_path.exists() else None,
        archive_dir, model_version, current_version=(prev_meta or {}).get("model_version"),
        candidates_dir=None, log=lambda m: print(m, flush=True))
    CG.append_promotion_log(model_dir / "promotions.jsonl", {
        "generated_at": created, "family": "legacy_plus5", "version": model_version,
        "promoted": guard["promoted"], "decision": guard["decision"],
        "candidate_archive": guard["candidate_archive"], "current_archived": guard["current_archived"],
        "current_sha256_before": guard["current_sha256_before"],
        "current_sha256_after": guard["current_sha256_after"],
        "validation": {k: val_metrics.get(k) for k in ("n", "n_days", "mse_model_q", "mse_persistence_q",
                                                       "mae_model_q", "mae_persistence_q", "skill_vs_persistence")},
    })
    metrics["promotion"] = guard
    if not guard["promoted"]:
        cand_meta = {
            "schema": "meteorisk-nowcast-ml-model-v1", "engine": "nowcast_ml",
            "model_type": "numpy_mlp_patch_nowcast", "model_version": model_version,
            "status": "candidate_rejected", "active": False, "created_at": created,
            "promoted": False, "promotion": guard["decision"],
            "checkpoint": str(cand_path.relative_to(root)).replace("\\", "/"),
            "checkpoint_sha256": CG.sha256_file(cand_path),
            "validation": val_metrics, "gate": gate,
        }
        write_json(model_dir / "candidate.json", cand_meta)
        write_json(metrics_dir / "candidate.json", metrics)
        write_json(metrics_dir / "history" / (stamp + ".json"), metrics)
        print("CANDIDATE REJECTED (non-regression): current checkpoint untouched; candidate archived at",
              guard["candidate_archive"]["path"], flush=True)
        return 0

    # promoted: real model outputs for the interactive viewer (never fail the training run)
    try:
        pred_path, pred_doc = export_nowcast_samples(
            root, model, seed, va_idx, batches, model_version, created)
        print("samples export: %s (%d campioni, %d giorni val)" % (
            pred_path, pred_doc["n_samples"], len(pred_doc["val_days"])), flush=True)
    except Exception as exc:
        print("WARN nowcast samples export failed:", repr(exc), flush=True)

    model_meta = {
        "schema": "meteorisk-nowcast-ml-model-v1",
        "engine": "nowcast_ml",
        "model_type": "numpy_mlp_patch_nowcast",
        "model_version": model_version,
        "status": metrics["status"],
        "active": False,
        "created_at": created,
        "lead_min": dpc.LEAD_MIN,
        "input_frames": N_IN,
        "frame_spacing_min": dpc.STEP_S // 60,
        "patch_px": PATCH,
        "patch_km": PATCH,
        "input_representation": "uint8 log1p(mm/h) quantisation; DPC VMI dBZ -> mm/h via Marshall-Palmer Z=200R^1.6 (approximate)",
        "rv_features": RV_DIM,
        "architecture": {"in": IN_DIM, "hidden": list(model.hidden), "out": OUT_DIM,
                         "activation": "relu/relu/linear", "residual_skip": "persistence_last_input_frame_clip_0_1"},
        "n_params": model.n_params,
        "warm_start": warm_start,
        "training_mode": training_mode,
        "previous_model_version": (prev_meta or {}).get("model_version") if prev_meta else None,
        "dataset": dataset_info,
        "validation": val_metrics,
        "gate": gate,
        "promotion": guard,
        "promoted": True,
        "checkpoint": "models/nowcast_ml/latest.npz",
        "checkpoint_sha256": None,
        "note": "Pesi appresi con training auto-supervisionato (frame successivo); NON attivo in MeteoRisk-Light-v2.",
    }

    # candidate was already atomically promoted to ckpt_path by the guard
    model_meta["checkpoint_sha256"] = sha256_file(ckpt_path)

    write_json(model_dir / "latest.json", model_meta)
    write_json(model_dir / "history" / (stamp + ".json"), model_meta, compact=True)
    write_json(metrics_dir / "latest.json", metrics)
    write_json(metrics_dir / "history" / (stamp + ".json"), metrics)

    print("DONE model=%s status=%s gate=%s val_n=%d skill=%s live=%d elapsed=%.1fs" % (
        model_version, metrics["status"], gate.get("passed"), val_metrics.get("n", 0),
        val_metrics.get("skill_vs_persistence"), live_n, time.time() - t0), flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
