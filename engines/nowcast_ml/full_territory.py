# -*- coding: utf-8 -*-
"""Engine A FULL-TERRITORY + ALL-FRAMES trainer and evaluator (EXPERIMENTAL).

Scope (new, separate from REAL_RADAR_* / 3A):
  - coverage: FULL grid 1400x1200 px (land + sea), 6,600 tiles 16x16 km
    (data/nowcast_ml/full_grid.npz), not only the 2,610 land tiles;
  - time: ALL 5-min SRI frames of each archive day (up to 288/day) -> every
    slot is used as input and/or target; no 4-issues/day subsampling;
  - context: same 843-dim feature spec as 3A (radar 3x16x16 + activity 6 +
    RainViewer 18+mask + orography 6 + time 4 + NWP 20+20 mask=0 because no
    historical NWP/Open-Meteo archive exists for these dates; declared).
    RainViewer context is activated with the real archived records
    (data/rainviewer/*.jsonl) where available (mask=1), zeros+mask=0 otherwise.
  - streaming training: one pass over all issues (day-local T-10,T-5,T ->
    T+5..T+60) of all training days; each issue uses a deterministic uniform
    random subset of tiles from ALL 6,600 tiles (no geographic exclusion);
    across an epoch every tile is seen hundreds of times and every frame
    contributes. Never materialises the full dataset (est. >1.5 TB).
  - evaluation: all tiles of the full grid, deterministic 30-min issue
    schedule (every 6th 5-min slot) over every day of the split; per-lead
    MSE/skill vs persistence, MAE/bias, CSI/POD/FAR at 0.5/2/5 mm/h, separate
    for ALL / LAND / SEA pixels. Missing/invalid pixels are always excluded
    (valid masks), never zero-filled.

Checkpoint: EXPERIMENTAL level 1, active=false, promoted=false, immutable
under models/nowcast_ml/experimental/full_territory/<version>/.
"""
import argparse
import bisect
import datetime as dt
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.nowcast_ml import features as F, full_store as FS, multilead as ML  # noqa: E402
from engines.nowcast_ml import dpc  # noqa: E402

N_TILES = FS.N_TILES
PATCH = FS.PATCH
N_LEADS = FS.N_LEADS
LEADS = FS.LEADS_MIN
OUT_PER_LEAD = PATCH * PATCH
THRESHOLDS = (0.5, 2.0, 5.0)
Q_THR = tuple(float(ML.q_from_mmh(t)) for t in THRESHOLDS)
SCOPES = ("all", "land", "sea")
SCHEMA_FULL = "meteorisk-nowcast-ml-italia-full/1"


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    return FS.sha256_file(path)


def write_json(path, obj, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        if compact:
            json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def _rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return round(pages * 4096 / (1024.0 * 1024.0), 1)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------#
# Split / shards
# ---------------------------------------------------------------------------#
def shard_days(shards_dir):
    return sorted(p.stem for p in Path(shards_dir).glob("*.npz"))


def load_split_days(root, shards_dir):
    """Split day -> 0 train / 1 val / 2 test from the frozen REAL_RADAR manifest
    (same 53/12/16 day split, 0 shared days). Extra shard days outside the
    81-day split (e.g. 2026-12-30/31, RainViewer-covered) go to `extra`."""
    manifest = json.loads((Path(root) / "data" / "datasets" / "real_radar" / "manifest.json").read_text(encoding="utf-8"))
    day_split = manifest["split"]["day_split"]
    days = shard_days(shards_dir)
    out = {"train": [], "val": [], "test": [], "extra": []}
    name = {0: "train", 1: "val", 2: "test"}
    for d in days:
        if d in day_split:
            out[name[int(day_split[d])]].append(d)
        else:
            out["extra"].append(d)
    return out


def _rv_lookup(records, ts_s):
    """Latest observed RainViewer frame at or before ts_s (age <= 600s)."""
    if not records:
        return None
    times = records["times"]
    i = bisect.bisect_right(times, int(ts_s)) - 1
    if i < 0:
        return None
    rec = records["recs"][i]
    if int(rec["frame_time"]) < 0:
        return None
    if int(ts_s) - int(rec["frame_time"]) > 600:
        return None
    if not dpc.is_rv_observation(rec):
        return None
    return rec


def prepare_rv(root):
    """Observed RainViewer records sorted by frame_time (nowcast excluded)."""
    recs = [r for r in dpc.load_rainviewer_records(root) if dpc.is_rv_observation(r)]
    recs.sort(key=lambda r: int(r["frame_time"]))
    if not recs:
        return {"times": [], "recs": [], "vecs": []}
    return {"times": [int(r["frame_time"]) for r in recs], "recs": recs,
            "vecs": [dpc.rv_record_to_vec(r) for r in recs]}


def rv_context(rv, ts_ms):
    if not rv or not rv["times"]:
        return np.zeros(F.RV_DIM, np.float32), False
    ts_s = int(ts_ms // 1000)
    i = bisect.bisect_right(rv["times"], ts_s) - 1
    if i < 0 or ts_s - rv["times"][i] > 600:
        return np.zeros(F.RV_DIM, np.float32), False
    return rv["vecs"][i], True


def build_ctx(grid, tile_idx, ts_ms, rv_vec, rv_matched, nwp_vals=None, nwp_mask=None):
    n = len(tile_idx)
    orog = grid["orog_norm"][tile_idx]
    if nwp_vals is None:
        nwp_vals = np.zeros((n, F.NWP_DIM), np.float32)
        nwp_mask = np.zeros((n, F.NWP_DIM), np.float32)
    return F.build_context(n, int(ts_ms), orog, nwp_vals, nwp_mask, rv_vec, bool(rv_matched))


# ---------------------------------------------------------------------------#
# Training
# ---------------------------------------------------------------------------#
def load_init_model(init_path=None, seed=ML.DEFAULT_SEED, hidden=(32, 16)):
    if init_path and Path(init_path).exists():
        model, meta = ML.load_weights(init_path)
        return model, "checkpoint:%s" % Path(init_path).name, meta
    return ML.MultiLeadMLP(seed=seed, hidden=tuple(hidden)), "he_init_%dx%d" % tuple(hidden), {}


def save_epoch_snapshot(snapshot_dir, epoch, model, extra_meta=None):
    """Save a local (not committed) per-epoch snapshot used for validation selection."""
    d = Path(snapshot_dir)
    d.mkdir(parents=True, exist_ok=True)
    fn = "epoch_%02d.npz" % int(epoch)
    p = d / fn
    meta = {"epoch": int(epoch), "snapshot_role": "local_epoch_validation_selection"}
    if extra_meta:
        meta.update(extra_meta)
    ML.save_weights(p, model, metadata=meta)
    return {"file": fn, "sha256": sha256_file(p), "bytes": p.stat().st_size}


def summarize_eval_compact(res):
    """Compact validation digest from evaluate_days() output (used for epoch selection)."""
    agg = res.get("aggregate") or {}
    out = {"n_days": res.get("n_days"), "n_issues": res.get("n_issues"),
           "elapsed_s": res.get("elapsed_s"), "scopes": {}}
    for sc in SCOPES:
        a = agg.get(sc) or {}
        out["scopes"][sc] = {
            "skill_mean_leads": a.get("skill_mean_leads"),
            "mse_model_q_mean_leads": a.get("mse_model_q_mean_leads"),
            "mse_persistence_q_mean_leads": a.get("mse_persistence_q_mean_leads"),
            "mae_model_q_mean_leads": a.get("mae_model_q_mean_leads"),
            "mae_persistence_q_mean_leads": a.get("mae_persistence_q_mean_leads"),
            "csi_mean_leads": a.get("csi_mean_leads"),
        }
    out["skill_mean_leads_all"] = out["scopes"]["all"].get("skill_mean_leads")
    out["skill_mean_leads_land"] = out["scopes"]["land"].get("skill_mean_leads")
    out["skill_mean_leads_sea"] = out["scopes"]["sea"].get("skill_mean_leads")
    for sc in SCOPES:
        out["leads_skill_%s" % sc] = [
            [int(l.get("lead_min")), (l.get(sc) or {}).get("skill_vs_persistence")]
            for l in res.get("leads", [])
        ]
    return out


def pick_best_epoch(epoch_records):
    """Select the epoch with the highest pre-declared validation criterion.

    Criterion (fixed before any test evaluation): validation skill_mean_leads on
    ALL valid pixels (all 6600 tiles) = 1 - mean_leads(MSE_model_q) /
    mean_leads(MSE_persistence_q). Ties -> earliest epoch.
    """
    best = None
    best_val = None
    for rec in epoch_records:
        val = (rec.get("validation") or {}).get("skill_mean_leads_all")
        if val is None:
            continue
        val = float(val)
        if best is None or val > best_val:
            best, best_val = rec, val
    return best


def train_full(root, shards_dir, grid_path, train_days, epochs=1, batch_tiles=256, lr=1e-3,
               seed=ML.DEFAULT_SEED, init_path=None, max_issues=None, pixel_alpha=0.0,
               lead_weights=None, log=None, hidden=(32, 16), epoch_callback=None,
               snapshot_dir=None):
    log = log or (lambda *a: None)
    root = Path(root)
    grid = FS.load_full_grid(grid_path)
    rv = prepare_rv(root)
    model, warm, init_meta = load_init_model(init_path, seed=seed, hidden=hidden)
    opt = ML.Adam(model.weights, lr=lr)
    lw = np.asarray(lead_weights if lead_weights is not None else ML.DEFAULT_LEAD_WEIGHTS, np.float32)
    lw = lw[None, :, None]
    rng_shuffle = np.random.default_rng(int(seed) + 17)
    history = []
    issue_counter = 0
    t_start = time.time()
    for ep in range(int(epochs)):
        ep_t0 = time.time()
        day_order = list(train_days)
        rng_shuffle.shuffle(day_order)
        tiles_count = np.zeros(N_TILES, np.int64)
        ep_issues = 0
        ep_samples = 0
        ep_loss = 0.0
        frames_total = 0
        frames_in = 0
        frames_tgt = 0
        frames_any = 0
        days_meta = []
        stop = False
        for day in day_order:
            if stop:
                break
            shard_path = Path(shards_dir) / ("%s.npz" % day)
            if not shard_path.exists():
                log("missing shard %s" % day)
                continue
            shard = FS.DayShard(shard_path, day=day)
            issues = shard.issues()
            seen_in = np.zeros(shard.n_frames, bool)
            seen_tgt = np.zeros(shard.n_frames, bool)
            d_issues = 0
            for issue in issues:
                if max_issues is not None and issue_counter >= int(max_issues):
                    stop = True
                    break
                tile_idx = FS.select_tiles_for_issue(issue_counter, ep, N_TILES, batch_tiles, seed)
                B = len(tile_idx)
                X = np.empty((B, 3, PATCH, PATCH), np.uint8)
                VIN = np.empty((B, 3, PATCH, PATCH), bool)
                for k, fi in enumerate(issue["in_idx"]):
                    X[:, k] = shard.tiles_q(grid, fi, tile_idx)
                    VIN[:, k] = shard.tiles_valid(grid, fi, tile_idx)
                    seen_in[fi] = True
                Y = np.zeros((B, N_LEADS, PATCH, PATCH), np.uint8)
                VT = np.zeros((B, N_LEADS, PATCH, PATCH), bool)
                lead_obs = np.asarray(issue["lead_obs"], bool)
                if not lead_obs.any():
                    continue
                for l, fi in enumerate(issue["tgt_idx"]):
                    if fi >= 0:
                        Y[:, l] = shard.tiles_q(grid, fi, tile_idx)
                        VT[:, l] = shard.tiles_valid(grid, fi, tile_idx)
                        seen_tgt[fi] = True
                rv_vec, rv_matched = rv_context(rv, issue["t_ms"])
                ctx = build_ctx(grid, tile_idx, issue["t_ms"], rv_vec, rv_matched)
                x = F.make_x(X, ctx)
                y = Y.reshape(B, -1).astype(np.float32) / 255.0
                valid_in = VIN.all(axis=1)                                   # (B,16,16)
                mask = valid_in[:, None, :, :] & VT & lead_obs[None, :, None, None]
                w = np.broadcast_to(lw, (B, N_LEADS, 1)).astype(np.float32) * mask.reshape(B, N_LEADS, -1)
                w = w.reshape(B, -1)
                loss, grads = model.loss_and_grads(x, y, w)
                opt.step(model.weights, grads)
                tiles_count[tile_idx] += 1
                ep_issues += 1
                ep_samples += B
                ep_loss += float(loss)
                issue_counter += 1
                d_issues += 1
            frames_total += shard.n_frames
            frames_in += int(seen_in.sum())
            frames_tgt += int(seen_tgt.sum())
            frames_any += int((seen_in | seen_tgt).sum())
            days_meta.append({"day": day, "frames": shard.n_frames, "issues": d_issues})
            ep_el = time.time() - ep_t0
            if len(days_meta) % 5 == 0 or stop:
                log("  ep %d day %s: issues=%d cum=%d elapsed=%.1fs rss_mb=%s" % (
                    ep + 1, day, d_issues, ep_issues, ep_el, _rss_mb()))
            del shard
        ep_rec = {"epoch": ep + 1, "issues": ep_issues, "samples": ep_samples,
                  "tiles_covered": int((tiles_count > 0).sum()),
                  "tiles_per_tile_min": int(tiles_count.min()), "tiles_per_tile_max": int(tiles_count.max()),
                  "tiles_per_tile_mean": round(float(tiles_count.mean()), 2),
                  "mean_loss": round(ep_loss / max(1, ep_issues), 6),
                  "frames_total": frames_total, "frames_as_input": frames_in,
                  "frames_as_target": frames_tgt, "frames_used_any": frames_any,
                  "days": len(days_meta), "elapsed_s": round(time.time() - ep_t0, 1),
                  "rss_mb": _rss_mb()}
        history.append(ep_rec)
        log("epoch %d: issues=%d samples=%d loss=%.6f tiles_covered=%d/%d min_per_tile=%d frames_used=%d/%d time=%.1fs" % (
            ep + 1, ep_issues, ep_samples, ep_rec["mean_loss"], ep_rec["tiles_covered"], N_TILES,
            ep_rec["tiles_per_tile_min"], frames_any, frames_total, ep_rec["elapsed_s"]))
        ep_rec["cumulative_s"] = round(time.time() - t_start, 1)
        if snapshot_dir is not None:
            snap = save_epoch_snapshot(snapshot_dir, ep + 1, model)
            ep_rec["snapshot_file"] = snap["file"]
            ep_rec["snapshot_sha256"] = snap["sha256"]
            ep_rec["snapshot_bytes"] = snap["bytes"]
        if epoch_callback is not None:
            vinfo = epoch_callback(ep + 1, model, ep_rec)
            if vinfo:
                ep_rec["validation"] = vinfo
                log("epoch %d validation: skill_all=%s skill_land=%s skill_sea=%s mse=%s pers=%s issues=%s time=%.1fs" % (
                    ep + 1, vinfo.get("skill_mean_leads_all"), vinfo.get("skill_mean_leads_land"),
                    vinfo.get("skill_mean_leads_sea"),
                    (vinfo.get("scopes") or {}).get("all", {}).get("mse_model_q_mean_leads"),
                    (vinfo.get("scopes") or {}).get("all", {}).get("mse_persistence_q_mean_leads"),
                    vinfo.get("n_issues"), float(vinfo.get("eval_elapsed_s") or 0.0)))
    info = {"epochs": history, "total_issues": issue_counter,
            "total_samples": int(sum(e["samples"] for e in history)),
            "elapsed_s": round(time.time() - t_start, 1),
            "warm_start": warm, "init_metadata": {k: init_meta.get(k) for k in ("model_version", "status") if k in init_meta},
            "batch_tiles": int(batch_tiles), "lr": float(lr), "seed": int(seed),
            "pixel_alpha": float(pixel_alpha), "lead_weights": [float(x) for x in lw.ravel()],
            "tile_selection": "deterministic uniform random subset from ALL 6600 tiles per issue (no exclusion)",
            "issue_policy": "all 5-min slots T with T-10,T-5,T present and >=1 target T+5..T+60 (day-local)",
            "grid_tiles": N_TILES,
            "val_selection_metric": "val_skill_mean_leads_all" if epoch_callback is not None else None}
    if epoch_callback is not None:
        best = pick_best_epoch(history)
        info["val_selection_criterion"] = ("validation skill_mean_leads_all = 1 - mean_leads(MSE_model_q)/"
                                           "mean_leads(MSE_persistence_q) over all 6600 tiles; ties -> earliest epoch")
        info["best_validation_epoch"] = int(best["epoch"]) if best else None
    return model, info


# ---------------------------------------------------------------------------#
# Evaluation
# ---------------------------------------------------------------------------#
def _new_accum():
    return {
        "n": {s: 0 for s in SCOPES},
        "sse_m": {s: 0.0 for s in SCOPES}, "sse_p": {s: 0.0 for s in SCOPES},
        "sae_m": {s: 0.0 for s in SCOPES}, "sae_p": {s: 0.0 for s in SCOPES},
        "bias": {s: 0.0 for s in SCOPES},
        "tc": {s: {str(t): {"h": 0, "m": 0, "fa": 0, "ph": 0, "pm": 0, "pf": 0} for t in THRESHOLDS} for s in SCOPES},
    }


def _hist_to_thresholds(hist):
    """hist[cp*4+co] where cp/co in 0..3 = number of thresholds passed (0.5,2,5)."""
    h = hist.reshape(4, 4)
    out = {}
    for li, t in enumerate(THRESHOLDS):
        lvl = li + 1
        cp = np.arange(4)[:, None] >= lvl
        co = np.arange(4)[None, :] >= lvl
        hits = float(h[cp & co].sum())
        misses = float(h[(~cp) & co].sum())
        fa = float(h[cp & (~co)].sum())
        den = hits + misses + fa
        out[str(t)] = {
            "hits": int(hits), "misses": int(misses), "false_alarms": int(fa),
            "csi": round(hits / den, 4) if den > 0 else None,
            "pod": round(hits / (hits + misses), 4) if (hits + misses) > 0 else None,
            "far": round(fa / (hits + fa), 4) if (hits + fa) > 0 else None,
        }
    return out


def _dot32(a):
    """Sum of squares of a float32 1-D array with chunked float32 BLAS dot + float64 accumulation."""
    n = a.size
    if n == 0:
        return 0.0
    step = 65536
    tot = 0.0
    for i in range(0, n, step):
        c = a[i:i + step]
        tot += float(np.dot(c, c))
    return tot


def _csi_pod_far_c(rec, kh, km, kf):
    h, m, f = float(rec[kh]), float(rec[km]), float(rec[kf])
    den = h + m + f
    return {"hits": int(h), "misses": int(m), "false_alarms": int(f),
            "csi": round(h / den, 4) if den > 0 else None,
            "pod": round(h / (h + m), 4) if (h + m) > 0 else None,
            "far": round(f / (h + f), 4) if (h + f) > 0 else None}


def predict_q_blocks(model, x, pers_q, chunk=2048):
    """Chunked prediction -> (N,12,256) q units float32 (same math as MultiLeadMLP.predict*255)."""
    w = model.weights
    n = len(x)
    out = np.empty((n, N_LEADS, OUT_PER_LEAD), np.float32)
    pn = np.asarray(pers_q, np.float32) / 255.0
    W1, b1, W2, b2, W3, b3 = w["W1"], w["b1"], w["W2"], w["b2"], w["W3"], w["b3"]
    for s in range(0, n, int(chunk)):
        e = min(n, s + int(chunk))
        z1 = x[s:e] @ W1
        z1 += b1
        np.maximum(z1, 0.0, out=z1)
        z2 = z1 @ W2
        z2 += b2
        np.maximum(z2, 0.0, out=z2)
        raw = z2 @ W3
        raw += b3
        pre = raw.reshape(e - s, N_LEADS, OUT_PER_LEAD)
        pre += pn[s:e][:, None, :]
        np.clip(pre, 0.0, 1.0, out=pre)
        pre *= 255.0
        out[s:e] = pre
    return out


def _thr_counts(pv, ov, pev, landv):
    """Threshold contingency counts via float32 BLAS dots (exact integer counts < 2^24).

    Returns dict: for each threshold t: (all_6tuple, land_6tuple); sea = all - land.
    """
    n = pv.size
    land_f = landv.astype(np.float32)
    pb = np.empty(n, np.float32)
    ob = np.empty(n, np.float32)
    qb = np.empty(n, np.float32)
    ob_l = np.empty(n, np.float32)
    out = {}
    for t, qt in zip(THRESHOLDS, Q_THR):
        qtf = np.float32(qt)
        np.greater_equal(pv, qtf, out=pb)
        np.greater_equal(ov, qt, out=ob)
        np.greater_equal(pev, qtf, out=qb)
        obs_n = float(ob.sum())
        pred_n = float(pb.sum())
        hit = float(np.dot(pb, ob))
        predp_n = float(qb.sum())
        phit = float(np.dot(qb, ob))
        np.multiply(ob, land_f, out=ob_l)
        obs_n_l = float(ob_l.sum())
        pred_n_l = float(np.dot(pb, land_f))
        hit_l = float(np.dot(pb, ob_l))
        predp_n_l = float(np.dot(qb, land_f))
        phit_l = float(np.dot(qb, ob_l))
        a = (hit, obs_n - hit, pred_n - hit, phit, obs_n - phit, predp_n - phit)
        l = (hit_l, obs_n_l - hit_l, pred_n_l - hit_l, phit_l, obs_n_l - phit_l, predp_n_l - phit_l)
        out[str(t)] = (a, l)
    return out


def evaluate_days(root, shards_dir, grid_path, model, days, stride=6, offset=0, chunk_tiles=512,
                  rv=None, log=None, max_issues_per_day=None):
    """Evaluate all 6,600 tiles of the full grid on every `stride`-th issue of each day.

    stride=6 -> one issue every 30 min across the whole 24h (slot 00:10, 00:40, ...).
    All pixels invalid in input/target are excluded (valid masks). Only valid
    pixels are gathered for SSE/SAE/threshold codes (fast + never zero-filled)."""
    log = log or (lambda *a: None)
    root = Path(root)
    grid = FS.load_full_grid(grid_path)
    rv = rv if rv is not None else prepare_rv(root)
    acc = [_new_accum() for _ in range(N_LEADS)]
    day_rows = []
    n_issues_tot = 0
    t0 = time.time()
    all_tiles = np.arange(N_TILES, dtype=np.int32)
    owned = grid["w_bits"]
    land_g = grid["land_bits"]
    for day in days:
        shard_path = Path(shards_dir) / ("%s.npz" % day)
        if not shard_path.exists():
            log("skip missing shard %s" % day)
            continue
        shard = FS.DayShard(shard_path, day=day)
        all_issues = shard.issues()
        issues = all_issues[offset::int(stride)]
        if max_issues_per_day is not None:
            issues = issues[:int(max_issues_per_day)]
        day_sse_m = np.zeros((N_LEADS, 3), np.float64)
        day_sse_p = np.zeros((N_LEADS, 3), np.float64)
        day_n = np.zeros((N_LEADS, 3), np.float64)
        d_t0 = time.time()
        tq = shard.tiles_q_all()
        vp = shard.valid_tiles_packed()
        for issue in issues:
            rv_vec, rv_matched = rv_context(rv, issue["t_ms"])
            lead_obs = issue["lead_obs"]
            X = np.stack([shard.tiles_q(grid, fi, None) for fi in issue["in_idx"]], axis=1)
            vin = np.ones((N_TILES, PATCH * PATCH), bool)
            for fi in issue["in_idx"]:
                vin &= shard.tiles_valid_flat(fi, grid)
            pers = X[:, 2].reshape(N_TILES, PATCH * PATCH).astype(np.float32)
            ctx = build_ctx(grid, all_tiles, issue["t_ms"], rv_vec, rv_matched)
            x = F.make_x(X, ctx)
            pred = predict_q_blocks(model, x, pers)
            del x, X
            valid0 = owned & vin
            for l in range(N_LEADS):
                fi = issue["tgt_idx"][l]
                if fi < 0 or not lead_obs[l]:
                    continue
                o = tq[fi]
                vt = shard.tiles_valid_flat(fi, grid)
                v = valid0 & vt
                nv = int(v.sum())
                if nv == 0:
                    continue
                p = pred[:, l, :]
                pv = p[v]
                ov = o[v]
                pev = pers[v]
                landv = land_g[v]
                a = acc[l]
                dm = pv - ov.astype(np.float32)
                dp = pev - ov.astype(np.float32)
                tcs = _thr_counts(pv, ov, pev, landv)
                for sc in ("all", "land", "sea"):
                    if sc == "all":
                        xm, xp = dm, dp
                    elif sc == "land":
                        if not landv.any():
                            continue
                        xm, xp = dm[landv], dp[landv]
                    else:
                        sel = ~landv
                        if not sel.any():
                            continue
                        xm, xp = dm[sel], dp[sel]
                    ns = int(xm.size)
                    a["n"][sc] += ns
                    sm = _dot32(xm)
                    sp = _dot32(xp)
                    a["sse_m"][sc] += sm
                    a["sse_p"][sc] += sp
                    a["sae_m"][sc] += float(np.abs(xm).sum())
                    a["sae_p"][sc] += float(np.abs(xp).sum())
                    a["bias"][sc] += float(xm.sum())
                    if sc == "all":
                        sse_m_all, sse_p_all = sm, sp
                    for t in THRESHOLDS:
                        ts = str(t)
                        ca, cl = tcs[ts]
                        if sc == "all":
                            vals = ca
                        elif sc == "land":
                            vals = cl
                        else:
                            vals = tuple(ca[k] - cl[k] for k in range(6))
                        for k, val in zip(("h", "m", "fa", "ph", "pm", "pf"), vals):
                            a["tc"][sc][ts][k] += int(round(val))
                day_sse_m[l, 0] += sse_m_all
                day_sse_p[l, 0] += sse_p_all
                day_n[l, 0] += nv
                if landv.any():
                    day_sse_m[l, 1] += _dot32(dm[landv])
                    day_sse_p[l, 1] += _dot32(dp[landv])
                    day_n[l, 1] += int(landv.sum())
                if (~landv).any():
                    day_sse_m[l, 2] += _dot32(dm[~landv])
                    day_sse_p[l, 2] += _dot32(dp[~landv])
                    day_n[l, 2] += int((~landv).sum())
            n_issues_tot += 1
        day_rows.append({"day": day, "n_frames": shard.n_frames, "n_issues_selected": len(issues),
                         "elapsed_s": round(time.time() - d_t0, 1), "n": day_n, "sse_m": day_sse_m,
                         "sse_p": day_sse_p})
        log("eval %s: issues=%d frames=%d %.1fs" % (day, len(issues), shard.n_frames, time.time() - d_t0))
        del shard
    leads_out = []
    for l in range(N_LEADS):
        a = acc[l]
        scopes = {}
        for sc in SCOPES:
            n = a["n"][sc]
            mse_m = a["sse_m"][sc] / n if n else None
            mse_p = a["sse_p"][sc] / n if n else None
            mae_m = a["sae_m"][sc] / n if n else None
            mae_p = a["sae_p"][sc] / n if n else None
            scopes[sc] = {
                "n_pixels": int(n),
                "mse_model_q": round(mse_m, 4) if mse_m is not None else None,
                "mse_persistence_q": round(mse_p, 4) if mse_p is not None else None,
                "skill_vs_persistence": round(1.0 - mse_m / mse_p, 6) if (mse_m is not None and mse_p and mse_p > 0) else None,
                "mae_model_q": round(mae_m, 4) if mae_m is not None else None,
                "mae_persistence_q": round(mae_p, 4) if mae_p is not None else None,
                "mae_skill_vs_persistence": round(1.0 - mae_m / mae_p, 6) if (mae_m is not None and mae_p and mae_p > 0) else None,
                "bias_model_q": round(a["bias"][sc] / n, 4) if n else None,
                "thresholds": {
                    str(t): {"ml": _csi_pod_far_c(a["tc"][sc][str(t)], "h", "m", "fa"),
                             "persistence": _csi_pod_far_c(a["tc"][sc][str(t)], "ph", "pm", "pf")}
                    for t in THRESHOLDS
                },
            }
        m_days, p_days = [], []
        for dr in day_rows:
            n = dr["n"][l, 0]
            if n > 0:
                m_days.append(dr["sse_m"][l, 0] / n)
                p_days.append(dr["sse_p"][l, 0] / n)
        boot = None
        if len(m_days) > 0:
            m_days = np.asarray(m_days, np.float64)
            p_days = np.asarray(p_days, np.float64)
            point = float(p_days.mean() - m_days.mean())
            rng = np.random.default_rng(20261231 + l)
            idx = rng.integers(0, len(m_days), size=(5000, len(m_days)))
            d = p_days[idx].mean(axis=1) - m_days[idx].mean(axis=1)
            boot = {"n_days": int(len(m_days)), "delta_mse_q": round(point, 4),
                    "ci90": [round(float(np.quantile(d, 0.05)), 4), round(float(np.quantile(d, 0.95)), 4)],
                    "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)],
                    "unit": "q^2", "method": "paired_day_bootstrap"}
        leads_out.append({"lead_min": int(LEADS[l]), "n_issues": int(n_issues_tot),
                          "all": scopes["all"], "land": scopes["land"], "sea": scopes["sea"],
                          "delta_mse_q_bootstrap_day": boot})

    def agg(scope):
        mm = [x[scope]["mse_model_q"] for x in leads_out if x[scope]["mse_model_q"] is not None]
        pp = [x[scope]["mse_persistence_q"] for x in leads_out if x[scope]["mse_persistence_q"] is not None]
        maem = [x[scope]["mae_model_q"] for x in leads_out if x[scope]["mae_model_q"] is not None]
        maep = [x[scope]["mae_persistence_q"] for x in leads_out if x[scope]["mae_persistence_q"] is not None]
        csi = {}
        for t in THRESHOLDS:
            vals_m = [x[scope]["thresholds"][str(t)]["ml"]["csi"] for x in leads_out
                      if x[scope]["thresholds"][str(t)]["ml"]["csi"] is not None]
            vals_p = [x[scope]["thresholds"][str(t)]["persistence"]["csi"] for x in leads_out
                      if x[scope]["thresholds"][str(t)]["persistence"]["csi"] is not None]
            csi[str(t)] = {"ml_mean_leads": round(float(np.mean(vals_m)), 4) if vals_m else None,
                           "persistence_mean_leads": round(float(np.mean(vals_p)), 4) if vals_p else None,
                           "n_leads_ml_evaluable": len(vals_m)}
        return {
            "mse_model_q_mean_leads": round(float(np.mean(mm)), 4) if mm else None,
            "mse_persistence_q_mean_leads": round(float(np.mean(pp)), 4) if pp else None,
            "skill_mean_leads": round(1.0 - float(np.mean(mm)) / float(np.mean(pp)), 6) if (mm and pp and np.mean(pp) > 0) else None,
            "mae_model_q_mean_leads": round(float(np.mean(maem)), 4) if maem else None,
            "mae_persistence_q_mean_leads": round(float(np.mean(maep)), 4) if maep else None,
            "csi_mean_leads": csi,
        }

    return {
        "n_days": len(day_rows), "days": [d["day"] for d in day_rows],
        "n_issues": int(n_issues_tot), "issue_stride": int(stride), "issue_offset": int(offset),
        "n_tiles": N_TILES, "thresholds_mmh": list(THRESHOLDS),
        "leads": leads_out,
        "aggregate": {"all": agg("all"), "land": agg("land"), "sea": agg("sea")},
        "elapsed_s": round(time.time() - t0, 1),
        "day_records": [{"day": d["day"], "n_frames": d["n_frames"], "n_issues_selected": d["n_issues_selected"],
                         "elapsed_s": d["elapsed_s"], "n": d["n"].tolist(),
                         "sse_m": d["sse_m"].tolist(), "sse_p": d["sse_p"].tolist()} for d in day_rows],
    }


# ---------------------------------------------------------------------------#
# Experimental checkpoint (immutable, no promotion)
# ---------------------------------------------------------------------------#
def save_experimental_checkpoint(root, model, version, metadata):
    root = Path(root)
    base = root / "models" / "nowcast_ml" / "experimental" / "full_territory"
    vdir = base / version
    if vdir.exists():
        raise RuntimeError("immutable checkpoint exists: %s" % vdir)
    vdir.mkdir(parents=True, exist_ok=False)
    ckpt = vdir / "model.npz"
    ML.save_weights(ckpt, model, metadata={
        "model_version": version, "created_at": metadata.get("created_at"),
        "leads_min": list(LEADS), "features": F.manifest(),
        "checkpoint_role": "experimental_full_territory_all_frames",
    })
    meta = dict(metadata)
    meta.update({
        "schema": "meteorisk-nowcast-ml-full-checkpoint-v1",
        "model_version": version,
        "status": "EXPERIMENTAL",
        "level": 1,
        "active": False,
        "promoted": False,
        "production_ready": False,
        "test_used_for_selection": False,
        "checkpoint": "models/nowcast_ml/experimental/full_territory/%s/model.npz" % version,
        "checkpoint_sha256": sha256_file(ckpt),
        "checkpoint_bytes": ckpt.stat().st_size,
        "n_params": int(model.n_params),
        "hidden": list(model.hidden),
        "in_dim": int(ML.IN_DIM),
        "leads_min": list(LEADS),
        "features": F.manifest(),
    })
    write_json(vdir / "metadata.json", meta)
    idx_path = base / "index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
    else:
        idx = {"schema": "meteorisk-nowcast-ml-full-index-v1", "versions": []}
    idx["versions"].append({
        "model_version": version, "created_at": meta.get("created_at"),
        "checkpoint": meta["checkpoint"], "checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_bytes": meta["checkpoint_bytes"], "status": "EXPERIMENTAL",
        "active": False, "promoted": False,
    })
    write_json(idx_path, idx)
    return meta


# ---------------------------------------------------------------------------#
# CLI
# ---------------------------------------------------------------------------#
def cmd_train(args):
    root = Path(args.root).resolve()
    shards_dir = Path(args.shards_dir).resolve() if args.shards_dir else root / "data" / "radar_full"
    grid_path = root / args.grid
    splits = load_split_days(root, shards_dir)
    train_days = list(splits["train"])
    if args.include_extra_rv:
        train_days += list(splits["extra"])
    if args.days:
        train_days = [d for d in args.days.split(",") if d in train_days]
    if not train_days:
        raise SystemExit("no training days with shards in %s" % shards_dir)
    log = lambda *a: print(*a, flush=True)
    log("train days=%d (%d split train + %d extra_rv) epochs=%d batch_tiles=%d lr=%g init=%s" % (
        len(train_days), len(splits["train"]), len(train_days) - len(splits["train"]),
        args.epochs, args.batch_tiles, args.lr, args.init))
    select_on_val = bool(getattr(args, "select_on_val", False))
    epoch_callback = None
    snapshot_dir = None
    val_days = list(splits["val"])
    if select_on_val:
        if not val_days:
            raise SystemExit("--select-on-val requires validation days with shards in %s" % shards_dir)
        if getattr(args, "val_days", ""):
            wanted = [d for d in args.val_days.split(",") if d in val_days]
            if not wanted:
                raise SystemExit("--val-days selected no validation day")
            val_days = wanted
        if getattr(args, "snapshot_dir", ""):
            snapshot_dir = Path(args.snapshot_dir).resolve()
        else:
            snapshot_dir = Path(tempfile.mkdtemp(prefix="mnext_full_epochs_"))
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        val_stride = int(getattr(args, "val_stride", 96))
        val_offset = int(getattr(args, "val_offset", 0))
        rv_val = prepare_rv(root)
        log("validation selection: split=val days=%d stride=%d offset=%d snapshots=%s" % (
            len(val_days), val_stride, val_offset, snapshot_dir))

        def _val_cb(ep, _model, _ep_rec):
            t0 = time.time()
            res = evaluate_days(root, shards_dir, grid_path, _model, val_days, stride=val_stride,
                                offset=val_offset, rv=rv_val, log=None)
            comp = summarize_eval_compact(res)
            comp["eval_elapsed_s"] = round(time.time() - t0, 1)
            comp["stride"] = val_stride
            comp["offset"] = val_offset
            comp["n_days_expected"] = len(val_days)
            return comp

        epoch_callback = _val_cb
    model, info = train_full(
        root, shards_dir, grid_path, train_days, epochs=args.epochs, batch_tiles=args.batch_tiles,
        lr=args.lr, seed=args.seed, init_path=(root / args.init if args.init and not Path(args.init).is_absolute() else args.init),
        max_issues=args.max_issues, pixel_alpha=args.pixel_alpha, log=log,
        epoch_callback=epoch_callback, snapshot_dir=snapshot_dir)
    selection = None
    if select_on_val:
        best = pick_best_epoch(info["epochs"])
        if best is None:
            raise SystemExit("validation selection failed: no epoch has a validation score")
        best_ep = int(best["epoch"])
        snap_path = snapshot_dir / best["snapshot_file"]
        best_model, _ = ML.load_weights(snap_path)
        if tuple(best_model.hidden) != tuple(model.hidden):
            raise SystemExit("snapshot hidden mismatch")
        model.weights = best_model.weights
        model.hidden = best_model.hidden
        selection = {
            "criterion": ("max validation skill_mean_leads_all = 1 - mean_leads(MSE_model_q)/"
                          "mean_leads(MSE_persistence_q) over all 6600 tiles (all valid pixels); "
                          "pre-declared before any test evaluation"),
            "selection_split": "val",
            "test_used_for_selection": False,
            "test_never_evaluated_during_training": True,
            "val_days": val_days,
            "val_schedule": {"stride": int(getattr(args, "val_stride", 96)),
                             "offset": int(getattr(args, "val_offset", 0)),
                             "issues_per_day": None,
                             "n_issues": (best.get("validation") or {}).get("n_issues")},
            "selected_epoch": best_ep,
            "selected_validation_skill_all": (best.get("validation") or {}).get("skill_mean_leads_all"),
            "selected_validation_skill_land": (best.get("validation") or {}).get("skill_mean_leads_land"),
            "selected_validation_skill_sea": (best.get("validation") or {}).get("skill_mean_leads_sea"),
            "selected_snapshot_file": best.get("snapshot_file"),
            "selected_snapshot_sha256": best.get("snapshot_sha256"),
            "tie_break": "earliest epoch on exact tie",
            "curve": [{
                "epoch": int(e["epoch"]),
                "val_skill_mean_leads_all": (e.get("validation") or {}).get("skill_mean_leads_all"),
                "val_skill_mean_leads_land": (e.get("validation") or {}).get("skill_mean_leads_land"),
                "val_skill_mean_leads_sea": (e.get("validation") or {}).get("skill_mean_leads_sea"),
                "val_mse_model_q_mean_leads": ((e.get("validation") or {}).get("scopes") or {}).get("all", {}).get("mse_model_q_mean_leads"),
                "val_mse_persistence_q_mean_leads": ((e.get("validation") or {}).get("scopes") or {}).get("all", {}).get("mse_persistence_q_mean_leads"),
                "train_mean_loss": e.get("mean_loss"),
                "epoch_elapsed_s": e.get("elapsed_s"),
                "cumulative_s": e.get("cumulative_s"),
                "val_elapsed_s": (e.get("validation") or {}).get("eval_elapsed_s"),
                "snapshot_sha256": e.get("snapshot_sha256"),
            } for e in info["epochs"]],
            "snapshots_local_name": snapshot_dir.name,
            "snapshot_files_committed": False,
            "no_lr_schedule": True,
            "no_early_stopping": True,
        }
        info["selection"] = selection
        info["selected_epoch"] = best_ep
        log("selected epoch %d (val skill all=%s land=%s sea=%s) snapshot_sha=%s" % (
            best_ep, selection["selected_validation_skill_all"],
            selection["selected_validation_skill_land"], selection["selected_validation_skill_sea"],
            selection["selected_snapshot_sha256"]))
    created = now_iso()
    version = args.version or ("nowcast_ml_full-%s" % created.replace("-", "").replace(":", ""))
    meta = {
        "created_at": created, "version": version,
        "scope": "FULL territory (land+sea, 6600 tiles) + ALL 5-min SRI frames",
        "grid": {"path": args.grid, "sha256": sha256_file(grid_path), "n_tiles": N_TILES},
        "days_train_split": list(splits["train"]),
        "days_extra_rv": [d for d in train_days if d in splits["extra"]],
        "days_used": train_days,
        "training": info,
        "selection": selection,
        "test_used_for_selection": False,
        "dataset_manifest": "data/datasets/real_radar_full/manifest.json",
        "note": "EXPERIMENTAL level 1: not validated, not active, not promoted; no change to models/nowcast_ml/multilead.npz or 3A checkpoint.",
    }
    if args.save:
        saved = save_experimental_checkpoint(root, model, version, meta)
        log("saved immutable EXPERIMENTAL checkpoint", saved["checkpoint"], saved["checkpoint_sha256"])
        write_json(root / "metrics" / "nowcast_ml_full" / ("%s.json" % version), {
            "schema": "meteorisk-nowcast-ml-full-training-v1", "generated_at": created,
            "model_version": version, "checkpoint_sha256": saved["checkpoint_sha256"],
            "status": "EXPERIMENTAL", "training": info, "selection": selection,
            "days_used": train_days,
        })
    else:
        log("dry run (no --save):", json.dumps(info["epochs"], separators=(",", ":")))
    return 0


def cmd_eval(args):
    root = Path(args.root).resolve()
    shards_dir = Path(args.shards_dir).resolve() if args.shards_dir else root / "data" / "radar_full"
    grid_path = root / args.grid
    splits = load_split_days(root, shards_dir)
    model_path = root / args.model if not Path(args.model).is_absolute() else Path(args.model)
    model, ckpt_meta = ML.load_weights(model_path)
    version = ckpt_meta.get("model_version") or model_path.parent.name
    rv = prepare_rv(root)
    log = lambda *a: print(*a, flush=True)
    want = args.splits.split(",") if args.splits else ["val", "test", "extra"]
    periods = {}
    for sp in want:
        days = splits.get(sp, [])
        if args.days:
            days = [d for d in args.days.split(",") if d in days]
        if not days:
            continue
        log("eval split=%s days=%d stride=%d" % (sp, len(days), args.stride))
        res = evaluate_days(root, shards_dir, grid_path, model, days, stride=args.stride,
                            offset=args.offset, chunk_tiles=args.chunk_tiles, rv=rv, log=log,
                            max_issues_per_day=args.max_issues_per_day)
        periods[sp] = res
        a = res["aggregate"]["all"]
        log("  split=%s issues=%d skill_mean=%s mse=%s pers=%s time=%.1fs" % (
            sp, res["n_issues"], a["skill_mean_leads"], a["mse_model_q_mean_leads"],
            a["mse_persistence_q_mean_leads"], res["elapsed_s"]))
    grid = FS.load_full_grid(grid_path)
    out = {
        "schema": SCHEMA_FULL,
        "generated_at": now_iso(),
        "engine": "nowcast_ml_full_territory",
        "model": {
            "model_version": version, "checkpoint": str(model_path.relative_to(root)).replace("\\", "/") if str(model_path).startswith(str(root)) else str(model_path),
            "checkpoint_sha256": sha256_file(model_path),
            "status": "EXPERIMENTAL", "active": False, "promoted": False,
            "leads_min": list(LEADS), "features": F.manifest(),
        },
        "grid": {
            "path": args.grid, "sha256": sha256_file(grid_path), "n_tiles": N_TILES,
            "grid_pixels": 1400 * 1200, "land_pixels": int(grid["land_count"].sum()),
            "sea_pixels": 1400 * 1200 - int(grid["land_count"].sum()),
            "coverage": "full 1400x1200 SRI grid (land + sea)",
        },
        "evaluation_design": {
            "issue_schedule": "every %d-th 5-min issue (stride=%d) of every day of the split; all 6600 tiles" % (int(args.stride), int(args.stride)),
            "valid_masks": "pixels invalid in input/target frames or not owned by tile excluded; never zero-filled",
            "thresholds_mmh": list(THRESHOLDS),
            "persistence": "last input frame (T) repeated at all leads",
        },
        "periods": periods,
        "comparison_3A_patch": None,
        "comparison_nowcast_v2": None,
        "limits": [
            "Modello EXPERIMENTAL livello 1: nessuna promozione, nessuna attivazione in produzione.",
            "Training in streaming: ogni issue (slot 5-min) usa un sottoinsieme uniforme casuale di tile da TUTTI i 6600 tile; nessuna area esclusa a priori; l'epoca copre tutti i frame e tutti i tile centinaia di volte.",
            "Valutazione: tutti i 6600 tile ma schedule deterministico ogni 30 min (stride=6) su tutti i giorni dello split; non tutti i 288 slot/giorno sono valutati (costo).",
            "Contesto NWP: nessun archivio storico per queste date -> maschera 0 (cold start), come in REAL_RADAR.",
            "Contesto RainViewer: attivo solo dove esistono record osservati (2026-12-30/31, archivio recorder); storico assente per 2026-05-21..12-16 -> maschera 0.",
            "Mare: i pixel di mare hanno copertura radar parziale e variabile (valid mask reale); fuori copertura restano esclusi (mai zero).",
        ],
    }
    # comparison with 3A patch metrics and production v2 (reuse existing files)
    try:
        m3a = json.loads((root / "metrics" / "nowcast_ml_real" / "latest.json").read_text(encoding="utf-8"))
        out["comparison_3A_patch"] = {
            "source": "metrics/nowcast_ml_real/latest.json",
            "model_version": m3a.get("model_version"),
            "checkpoint_sha256": m3a.get("checkpoint_sha256"),
            "test_aggregate": m3a.get("test_aggregate"),
            "domain": "6 tiles/issue patch dataset (16 test days, 4 issues/day, 384 samples) vs full grid 6600 tiles (618 tiles/issue... see grid)",
            "note": "Domini diversi: 3A = 6 tile/issue scelti uniformemente su 2610 tile di terra; full = 6600 tile di terra+mare su tutti i pixel. Confronto indicativo.",
        }
    except Exception:  # noqa: BLE001
        pass
    try:
        mit = json.loads((root / "metrics" / "nowcast_ml_italia.json").read_text(encoding="utf-8"))
        pc = mit.get("production_comparison")
        if pc:
            out["comparison_nowcast_v2"] = {
                "source": "metrics/nowcast_ml_italia.json:production_comparison",
                "mean_csi_9cells": pc.get("mean_csi_9cells"),
                "caveats": pc.get("caveats"),
            }
    except Exception:  # noqa: BLE001
        pass
    outp = root / args.out
    write_json(outp, out)
    log("wrote", outp, outp.stat().st_size, "bytes")
    return 0


def run_eval_file(root, shards_dir, grid_rel, model_path, out_rel, splits="val,test,extra",
                  stride=6, offset=0, chunk_tiles=512, max_issues_per_day=None, days="", log=print):
    """Programmatic entry used by eval_italia --full-shards."""
    class _A:
        pass
    a = _A()
    a.root = str(root)
    a.shards_dir = str(shards_dir)
    a.grid = grid_rel
    a.model = str(model_path)
    a.splits = splits
    a.days = days
    a.stride = int(stride)
    a.offset = int(offset)
    a.chunk_tiles = int(chunk_tiles)
    a.max_issues_per_day = max_issues_per_day
    a.out = out_rel
    return cmd_eval(a)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Engine A full-territory all-frames trainer/evaluator (EXPERIMENTAL)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tp = sub.add_parser("train")
    tp.add_argument("--root", default=str(ROOT_DEFAULT))
    tp.add_argument("--shards-dir", default="")
    tp.add_argument("--grid", default="data/nowcast_ml/full_grid.npz")
    tp.add_argument("--epochs", type=int, default=1)
    tp.add_argument("--batch-tiles", type=int, default=256)
    tp.add_argument("--lr", type=float, default=1e-3)
    tp.add_argument("--seed", type=int, default=ML.DEFAULT_SEED)
    tp.add_argument("--pixel-alpha", type=float, default=0.0)
    tp.add_argument("--init", default="")
    tp.add_argument("--include-extra-rv", action="store_true")
    tp.add_argument("--days", default="")
    tp.add_argument("--max-issues", type=int, default=None)
    tp.add_argument("--select-on-val", action="store_true",
                    help="evaluate validation after every epoch and keep the best epoch (test never used)")
    tp.add_argument("--val-stride", type=int, default=96,
                    help="validation selection schedule: one issue every N 5-min slots (96 -> 3/day)")
    tp.add_argument("--val-offset", type=int, default=0)
    tp.add_argument("--val-days", default="", help="optional comma-separated subset of validation days")
    tp.add_argument("--snapshot-dir", default="",
                    help="local directory for per-epoch snapshots (not committed)")
    tp.add_argument("--version", default="")
    tp.add_argument("--save", action="store_true")
    tp.set_defaults(func=cmd_train)
    ep = sub.add_parser("eval")
    ep.add_argument("--root", default=str(ROOT_DEFAULT))
    ep.add_argument("--shards-dir", default="")
    ep.add_argument("--grid", default="data/nowcast_ml/full_grid.npz")
    ep.add_argument("--model", required=True)
    ep.add_argument("--splits", default="val,test,extra")
    ep.add_argument("--days", default="")
    ep.add_argument("--stride", type=int, default=6)
    ep.add_argument("--offset", type=int, default=0)
    ep.add_argument("--chunk-tiles", type=int, default=512)
    ep.add_argument("--max-issues-per-day", type=int, default=None)
    ep.add_argument("--out", default="metrics/nowcast_ml_italia_full.json")
    ep.set_defaults(func=cmd_eval)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
