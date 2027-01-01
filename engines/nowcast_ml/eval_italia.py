# -*- coding: utf-8 -*-
"""National Italy evaluation of Engine A multi-lead (+5..+60) vs persistence.

Coverage: all Italian land pixels on the DPC 1 km grid (304,935 px) through
2,610 tiles 16x16 km (stride 12 km; Voronoi ownership -> every land pixel
counted once). For each issue slot the multi-lead MLP predicts +5..+60 min
(12 leads); persistence is the last input frame held constant.

Outputs:
  metrics/nowcast_ml_italia.json   (aggregates per period, per-day table,
                                    skill maps per lead encoded uint8 base64,
                                    production comparison where provided)
  predictions/nowcast_ml/italia_case.json (one held-out day, 12 leads x
                                    pred/obs/pers tile-mean q, compact base64)
  data/nowcast_ml/italia_eval_state.npz (accumulated sums + per-day records;
                                    incremental for the daily workflow)

SLOTS
  --from-cache         81 seed-cache days, issue 10:45/10:50/10:55 UTC
  --prod-days          5 days around the v2 verification series (slots
                       08:00-13:00 from nowcast_verification.json)
  --live-lookback N    last N completed UTC days (issue 09/10/11/12 UTC),
                       frames/NWP fetched on demand, appended to live archive
"""
import argparse
import base64
import datetime as dt
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.nowcast_ml import dpc, features as F, live_store, multilead as ML, nwp, sri_fetch  # noqa: E402

LEADS = ML.LEADS
N_LEADS = ML.N_LEADS
THRESHOLDS = (0.5, 2.0, 5.0)
Q_THR = {str(t): float(255.0 * np.log1p(t) / np.log1p(dpc.RAIN_CLIP)) for t in THRESHOLDS}
PERIODS = ("val", "all81", "prod", "live")
PERIOD_LABELS = {
    "val": "Validazione 16 gg seed (fuori training)",
    "all81": "Tutte le 81 gg seed (65 in training, 16 val)",
    "prod": "Confronto produzione v2 (24-30 dic, finestra 08-13 UTC)",
    "live": "Live accumulato (giorni dopo il seed)",
}
CASE_LEADS = LEADS


class EvalError(RuntimeError):
    pass


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_ms(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def b64_bytes(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def load_grid(path):
    z = np.load(path, allow_pickle=False)
    r0 = z["tile_r0"].astype(np.int32)
    c0 = z["tile_c0"].astype(np.int32)
    w_bits = np.unpackbits(z["tile_w_packed"], axis=1).astype(bool)
    w_bits = w_bits[:, :ML.PATCH * ML.PATCH]
    meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    idx_r = r0[:, None] + np.arange(ML.PATCH, dtype=np.int32)[None, :]
    idx_c = c0[:, None] + np.arange(ML.PATCH, dtype=np.int32)[None, :]
    return {
        "r0": r0, "c0": c0, "lat": z["tile_lat"].astype(np.float32), "lon": z["tile_lon"].astype(np.float32),
        "w_bits": w_bits, "w_f32": w_bits.astype(np.float32),
        "n_tile": w_bits.sum(axis=1).astype(np.float64),
        "orog_norm": F.normalize_orog(z["tile_orog_raw"]),
        "idx_r": idx_r, "idx_c": idx_c, "meta": meta,
    }


def tile_patches(q, grid):
    """(1400,1200) uint8 -> (n_tiles, 16, 16) uint8 view/copy."""
    return q[grid["idx_r"][:, :, None], grid["idx_c"][:, None, :]]


def ensure_frames(times_ms, cache_dirs, download_dir, workers, log=None):
    missing = []
    for t in times_ms:
        if any(sri_fetch.find_cache_file(d, t) is not None for d in cache_dirs):
            continue
        if sri_fetch.find_cache_file(download_dir, t) is not None:
            continue
        missing.append(t)
    if missing:
        res = sri_fetch.fetch_many(missing, download_dir, workers=workers, log=log)
        if res["errors"]:
            raise EvalError("SRI download errors: %d (first: %s)" % (len(res["errors"]), res["errors"][0]))
    return len(missing)


def load_q(t, cache_dirs, download_dir):
    """Load frame -> dict(q uint8 grid, valid bool grid). Validity is kept, never dropped."""
    for d in list(cache_dirs) + [download_dir]:
        p = sri_fetch.find_cache_file(d, t)
        if p is not None:
            fr = sri_fetch.load_frame(p)
            return {"q": fr["q"], "valid": fr["valid"]}
    raise EvalError("frame not found %s" % iso_ms(t))


def merge_archives(a, b):
    if b is None or len(b.get("times_ms", [])) == 0:
        return a
    times = np.concatenate([a["times_ms"], b["times_ms"]])
    vals = np.concatenate([a["values"], b["values"]], axis=0)
    mask = np.concatenate([a["mask"], b["mask"]], axis=0)
    order = np.argsort(times, kind="stable")
    # dedupe identical timestamps keeping the last (newer fetch)
    _, idx = np.unique(times[order][::-1], return_index=True)
    keep = np.sort(len(times) - 1 - idx)
    return {"schema": nwp.ARCHIVE_SCHEMA, "lat": a["lat"], "lon": a["lon"],
            "times_ms": times[order][keep], "values": vals[order][keep], "mask": mask[order][keep],
            "meta": a.get("meta") or {}}


def new_state(n_tiles, n_leads):
    st = {"days": {}, "periods": {}}
    for p in PERIODS:
        st["periods"][p] = {
            "sse_ml": np.zeros((n_tiles, n_leads), np.float64),
            "sse_pers": np.zeros((n_tiles, n_leads), np.float64),
            "n": np.zeros((n_tiles,), np.float64),
        }
    return st


def load_state(path, n_tiles, n_leads):
    p = Path(path)
    if not p.exists():
        return new_state(n_tiles, n_leads), {}
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
    st = {"days": meta.get("days") or {}, "periods": {}}
    for per in PERIODS:
        prefix = "p_%s_" % per
        if prefix + "sse_ml" in z.files:
            st["periods"][per] = {"sse_ml": z[prefix + "sse_ml"].astype(np.float64),
                                  "sse_pers": z[prefix + "sse_pers"].astype(np.float64),
                                  "n": z[prefix + "n"].astype(np.float64)}
        else:
            st["periods"][per] = {"sse_ml": np.zeros((n_tiles, n_leads)),
                                  "sse_pers": np.zeros((n_tiles, n_leads)),
                                  "n": np.zeros((n_tiles,))}
    return st, meta


def save_state(path, st, meta):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"meta_json": np.array(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))}
    for per in PERIODS:
        d = st["periods"][per]
        arrays["p_%s_sse_ml" % per] = d["sse_ml"].astype(np.float64)
        arrays["p_%s_sse_pers" % per] = d["sse_pers"].astype(np.float64)
        arrays["p_%s_n" % per] = d["n"].astype(np.float64)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)


def run_issue(model, grid, arch, W_nwp, rv_records, root, ts_ms, q_by_offset, in_offs, tgt_offs,
              want_case=False, model_version=None):
    """Evaluate one issue time on the full Italy land grid.

    q_by_offset maps minute offset -> dict(q grid, valid grid). Invalid radar
    pixels (valid == False) are EXCLUDED from SSE, obs_mass and threshold
    counts for both model and persistence (never treated as zero rain). A pixel
    is evaluable for a lead only if it is land-owned AND valid in all 3 input
    frames AND valid in the target frame of that lead.
    """
    n_t = len(grid["r0"])
    P = ML.PATCH
    X = np.empty((n_t, ML.N_IN, P, P), np.uint8)
    vin_all = np.ones((n_t, P, P), dtype=bool)
    for k, o in enumerate(in_offs):
        X[:, k] = tile_patches(q_by_offset[o]["q"], grid)
        vin_all &= tile_patches(q_by_offset[o]["valid"], grid).astype(bool)
    nwp_vals, nwp_mask = nwp.features_at(arch, ts_ms, W_nwp)
    rv_vec, rv_meta = dpc.rv_context_for_time(root, int(ts_ms // 1000), _cache=rv_records)
    rv_matched = bool(rv_meta.get("matched"))
    ctx = F.build_context(n_t, ts_ms, grid["orog_norm"], nwp_vals, nwp_mask, rv_vec, rv_matched)
    x = F.make_x(X, ctx)
    pred = model.predict(x).reshape(n_t, N_LEADS, P * P)
    w_bits = grid["w_bits"]
    n_tile = grid["n_tile"]
    sse_ml = np.zeros((n_t, N_LEADS), np.float64)
    sse_pers = np.zeros((n_t, N_LEADS), np.float64)
    n_valid_lead = np.zeros((N_LEADS,), np.float64)
    thr_counts = {}
    case_pred = np.zeros((N_LEADS, n_t), np.uint8) if want_case else None
    case_obs = np.zeros((N_LEADS, n_t), np.uint8) if want_case else None
    case_pers = np.zeros((N_LEADS, n_t), np.uint8) if want_case else None
    pers = X[:, ML.N_IN - 1].reshape(n_t, P * P).astype(np.float32)
    vin_flat = vin_all.reshape(n_t, P * P)
    obs_mass = 0.0
    for li, o in enumerate(tgt_offs):
        obs = tile_patches(q_by_offset[o]["q"], grid).reshape(n_t, P * P).astype(np.float32)
        v_obs = tile_patches(q_by_offset[o]["valid"], grid).reshape(n_t, P * P).astype(bool)
        v_lead = (w_bits & vin_flat & v_obs)
        wf = v_lead.astype(np.float64)
        p = pred[:, li, :] * 255.0  # q units
        d2m = (p - obs) ** 2
        d2p = (pers - obs) ** 2
        sse_ml[:, li] = np.sum(d2m * wf, axis=1, dtype=np.float64)
        sse_pers[:, li] = np.sum(d2p * wf, axis=1, dtype=np.float64)
        n_valid_lead[li] = float(wf.sum())
        obs_mass += float(np.sum(obs * wf))
        for thr in THRESHOLDS:
            qt = Q_THR[str(thr)]
            ob = obs >= qt
            pb = p >= qt
            qb = pers >= qt
            key = "%d|%s" % (LEADS[li], thr)
            hits = int(np.sum((pb & ob) & v_lead))
            misses = int(np.sum(((~pb) & ob) & v_lead))
            fa = int(np.sum((pb & (~ob)) & v_lead))
            ph = int(np.sum((qb & ob) & v_lead))
            pm = int(np.sum(((~qb) & ob) & v_lead))
            pf = int(np.sum((qb & (~ob)) & v_lead))
            thr_counts[key] = [hits, misses, fa, ph, pm, pf]
        if want_case:
            denom = np.maximum(n_tile, 1.0)
            case_pred[li] = np.clip(np.rint(np.sum(p * grid["w_f32"], axis=1) / denom), 0, 255).astype(np.uint8)
            case_obs[li] = np.clip(np.rint(np.sum(obs * grid["w_f32"], axis=1) / denom), 0, 255).astype(np.uint8)
            case_pers[li] = np.clip(np.rint(np.sum(pers * grid["w_f32"], axis=1) / denom), 0, 255).astype(np.uint8)
    out = {"sse_ml": sse_ml, "sse_pers": sse_pers, "n_tile": n_tile, "n_valid_lead": n_valid_lead,
           "thr": thr_counts, "obs_mass": obs_mass,
           "rv_matched": rv_matched, "nwp_mask_mean": float(np.mean(nwp_mask)) if nwp_mask.size else 0.0}
    if want_case:
        out["case"] = {"pred": case_pred, "obs": case_obs, "pers": case_pers}
    return out


def eval_day(model, grid, arch, W_nwp, rv_records, root, day_str, issue_times, cache_dirs, download_dir,
             workers=8, want_case_for=None, record_live=False, log=None):
    """Evaluate one UTC day at the given HH:MM issue times. Returns day_result."""
    d0 = dt.datetime.strptime(day_str, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    base_ms = int(d0.timestamp() * 1000)
    issue_ms = []
    for hm in issue_times:
        hh, mm = [int(x) for x in hm.split(":")]
        issue_ms.append(base_ms + (hh * 60 + mm) * 60000)
    need = set()
    for ts in issue_ms:
        for off in (-10, -5, 0):
            need.add(ts + off * 60000)
        for l in range(1, N_LEADS + 1):
            need.add(ts + l * 300000)
    need = sorted(need)
    t0 = time.time()
    n_dl = ensure_frames(need, cache_dirs, download_dir, workers, log=log)
    if log:
        log("eval %s: %d slot, %d frame (download %d) in %.1fs" % (day_str, len(issue_ms), len(need), n_dl, time.time() - t0))
    q_cache = {}
    for t in need:
        q_cache[t] = load_q(t, cache_dirs, download_dir)
    n_t = len(grid["r0"])
    day_sse_ml = np.zeros((n_t, N_LEADS), np.float64)
    day_sse_pers = np.zeros((n_t, N_LEADS), np.float64)
    day_n_valid_lead = np.zeros((N_LEADS,), np.float64)
    day_thr = {}
    obs_mass = 0.0
    rv_hits = 0
    nwp_mask_means = []
    case_by_issue = {}
    for ii, ts in enumerate(issue_ms):
        q_by_off = {int((t - ts) // 60000): fr for t, fr in q_cache.items() if abs(t - ts) <= 60 * 60000 + 60000}
        in_offs = [-10, -5, 0]
        tgt_offs = [5 * (l + 1) for l in range(N_LEADS)]
        case_ii = min(1, len(issue_ms) - 1)
        want_case = bool(want_case_for == day_str) and ii == case_ii
        res = run_issue(model, grid, arch, W_nwp, rv_records, root, ts, q_by_off, in_offs, tgt_offs,
                        want_case=want_case, model_version=None)
        day_sse_ml += res["sse_ml"]
        day_sse_pers += res["sse_pers"]
        day_n_valid_lead += res["n_valid_lead"]
        obs_mass += res["obs_mass"]
        rv_hits += int(res["rv_matched"])
        nwp_mask_means.append(float(res.get("nwp_mask_mean") or 0.0))
        for k, v in res["thr"].items():
            a = day_thr.setdefault(k, [0, 0, 0, 0, 0, 0])
            for j in range(6):
                a[j] += v[j]
        if want_case:
            case_by_issue[ii] = (ts, res["case"], res["obs_mass"])
        if record_live:
            record_live_issue(root, grid, ts, q_by_off, in_offs, tgt_offs, arch, W_nwp, rv_records, model_version=None)
    n_pix = float(grid["n_tile"].sum()) * len(issue_ms)
    leads_rec = []
    for li, lead in enumerate(LEADS):
        sm = float(day_sse_ml[:, li].sum())
        sp = float(day_sse_pers[:, li].sum())
        nv = float(day_n_valid_lead[li])
        leads_rec.append({"lead_min": int(lead),
                          "n_pixels_valid": int(round(nv)),
                          "mse_model_q": round(sm / nv, 4) if nv > 0 else None,
                          "mse_persistence_q": round(sp / nv, 4) if nv > 0 else None,
                          "skill_vs_persistence": round(1.0 - sm / sp, 6) if (nv > 0 and sp > 0) else None})
    return {
        "date": day_str,
        "issue_times_utc": list(issue_times),
        "n_issues": len(issue_ms),
        "n_tiles": int(n_t),
        "n_pixels": int(round(n_pix)),
        "obs_mass": round(float(obs_mass), 2),
        "rv_matched_slots": int(rv_hits),
        "nwp_mask_mean": round(float(np.mean(nwp_mask_means)), 6) if nwp_mask_means else 0.0,
        "leads": leads_rec,
        "thresholds": day_thr,
        "sse_ml_tile": day_sse_ml,
        "sse_pers_tile": day_sse_pers,
        "n_tile": grid["n_tile"].copy(),
        "case": case_by_issue,
    }


def select_live_tiles_no_target(n_t, n_pick, ts):
    """Deterministic tile selection independent of target/future frames (seed from ts only)."""
    rng = np.random.default_rng(20261230 + int(ts // 86400000) * 10 + int((ts // 300000) % 12))
    k = min(int(n_pick), int(n_t))
    return [int(t) for t in rng.choice(int(n_t), size=k, replace=False)]


def record_live_issue(root, grid, ts, q_by_off, in_offs, tgt_offs, arch, W_nwp, rv_records,
                      model_version=None, selection="uniform_no_target"):
    """Append compact live record (idempotent by issue time).

    Phase 1 fix: tile selection NEVER looks at the target frames. Default is
    deterministic uniform selection over all land tiles from a seed based only
    on the issue timestamp; the legacy target-scored selection is available as
    selection='legacy_target' only for reproducing old archives.
    """
    try:
        n_t = len(grid["r0"])
        P = ML.PATCH
        if selection == "legacy_target":
            r0, c0 = grid["r0"], grid["c0"]
            r1, c1 = r0 + P, c0 + P
            score = np.zeros(n_t, np.float64)
            for o in tgt_offs:
                q = q_by_off[o]["q"].astype(np.int64)
                ii = np.zeros((q.shape[0] + 1, q.shape[1] + 1), np.int64)
                ii[1:, 1:] = q.cumsum(0).cumsum(1)
                score += (ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0])
            order = np.argsort(score, kind="stable")[::-1]
            active = [int(t) for t in order if score[t] > 0][:4]
            rng = np.random.default_rng(20261230 + int(ts // 86400000) * 10 + int((ts // 300000) % 12))
            rand = [int(t) for t in rng.choice(n_t, size=6, replace=False)]
            chosen = list(dict.fromkeys(active + rand))
        else:
            chosen = select_live_tiles_no_target(n_t, 10, ts)
        X = np.stack([tile_patches(q_by_off[o]["q"], grid)[chosen] for o in in_offs], axis=1).astype(np.uint8)
        Y = np.stack([tile_patches(q_by_off[o]["q"], grid)[chosen] for o in tgt_offs], axis=1).astype(np.uint8)
        VIN = np.stack([tile_patches(q_by_off[o]["valid"], grid)[chosen] for o in in_offs], axis=1).astype(np.uint8)
        VTGT = np.stack([tile_patches(q_by_off[o]["valid"], grid)[chosen] for o in tgt_offs], axis=1).astype(np.uint8)
        VALID = np.concatenate([VIN, VTGT], axis=1)
        nwp_vals, nwp_mask = nwp.features_at(arch, ts, W_nwp)
        rv_vec, rv_meta = dpc.rv_context_for_time(root, int(ts // 1000), _cache=rv_records)
        ctx_all = F.build_context(n_t, ts, grid["orog_norm"], nwp_vals, nwp_mask, rv_vec, bool(rv_meta.get("matched")))
        ctx = ctx_all[chosen].astype(np.float16)
        rec = live_store.make_record(ts, chosen, X, Y, ctx, model_version=model_version,
                                     valid=VALID, selection=selection)
        ok = live_store.append_record(root, rec)
        return ok
    except Exception as exc:  # noqa: BLE001
        print("live record failed:", repr(exc)[:200])
        return False


def add_day_to_state(st, day_res, period, model_version=None):
    day = day_res["date"]
    if day in st["days"]:
        return False
    targets = []
    if period in PERIODS:
        targets.append(period)
    if period in ("val", "train") and "all81" not in targets:
        targets.append("all81")
    for per in targets:
        pd = st["periods"][per]
        pd["sse_ml"] += day_res["sse_ml_tile"]
        pd["sse_pers"] += day_res["sse_pers_tile"]
        pd["n"] += day_res["n_tile"] * day_res["n_issues"]
    rec = {
        "date": day, "period": period, "issue_times_utc": day_res["issue_times_utc"],
        "n_issues": day_res["n_issues"], "n_tiles": day_res["n_tiles"], "n_pixels": day_res["n_pixels"],
        "obs_mass": day_res["obs_mass"], "rv_matched_slots": day_res["rv_matched_slots"],
        "nwp_mask_mean": day_res.get("nwp_mask_mean"),
        "leads": day_res["leads"], "thresholds": day_res["thresholds"],
        "model_version": model_version,
    }
    st["days"][day] = rec
    return True


def _lead_valid_count(day_rec, lead_idx):
    lead = (day_rec.get("leads") or [{}] * (lead_idx + 1))[lead_idx]
    nv = lead.get("n_pixels_valid")
    if nv is not None and int(nv) > 0:
        return float(nv)
    return float(day_rec.get("n_pixels") or 0)


def bootstrap_period(days, lead_idx, n_boot=5000, seed=20261230):
    n_d = len(days)
    if n_d == 0:
        return {"n_days": 0, "delta_mse_q": None, "ci90": None, "ci95": None}
    w = np.asarray([_lead_valid_count(d, lead_idx) for d in days], np.float64)
    if w.sum() <= 0:
        return {"n_days": n_d, "delta_mse_q": None, "ci90": None, "ci95": None}
    w = w / w.sum()
    m = np.asarray([d["leads"][lead_idx].get("mse_model_q") for d in days], np.float64)
    p = np.asarray([d["leads"][lead_idx].get("mse_persistence_q") for d in days], np.float64)
    ok = np.isfinite(m) & np.isfinite(p)
    if not np.any(ok):
        return {"n_days": 0, "delta_mse_q": None, "ci90": None, "ci95": None}
    w, m, p = w[ok], m[ok], p[ok]
    if w.sum() > 0:
        w = w / w.sum()
    point = float(np.sum(w * p) - np.sum(w * m))
    rng = np.random.default_rng(int(seed) + lead_idx)
    idx = rng.integers(0, len(m), size=(int(n_boot), len(m)))
    wb = w[idx]
    wb = wb / np.where(wb.sum(axis=1, keepdims=True) > 0, wb.sum(axis=1, keepdims=True), 1.0)
    mb = np.sum(wb * m[idx], axis=1)
    pb = np.sum(wb * p[idx], axis=1)
    d = pb - mb
    return {"n_days": int(len(m)), "delta_mse_q": round(point, 4),
            "ci90": [round(float(np.quantile(d, 0.05)), 4), round(float(np.quantile(d, 0.95)), 4)],
            "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)]}


def csi_pod_far(hits, misses, fa):
    h, m, f = float(hits), float(misses), float(fa)
    den = h + m + f
    csi = h / den if den > 0 else None
    pod = h / (h + m) if (h + m) > 0 else None
    far = f / (h + f) if (h + f) > 0 else None
    return {"csi": round(csi, 4) if csi is not None else None,
            "pod": round(pod, 4) if pod is not None else None,
            "far": round(far, 4) if far is not None else None,
            "hits": int(h), "misses": int(m), "false_alarms": int(f)}


def period_aggregate(st, period, current_model_version=None):
    days = [d for d in st["days"].values() if (period == "all81" and d["period"] in ("val", "train", "all81")) or d["period"] == period]
    days.sort(key=lambda d: d["date"])
    if not days:
        return None
    n_tot = float(sum(d.get("n_pixels") or 0 for d in days))
    out_leads = []
    for li, lead in enumerate(LEADS):
        ws = np.asarray([_lead_valid_count(d, li) for d in days], np.float64)
        mm = np.asarray([d["leads"][li].get("mse_model_q") for d in days], np.float64)
        pp = np.asarray([d["leads"][li].get("mse_persistence_q") for d in days], np.float64)
        ok = np.isfinite(mm) & np.isfinite(pp) & (ws > 0)
        if np.any(ok):
            wn = ws[ok] / ws[ok].sum()
            sm = float(np.sum(wn * mm[ok]))
            sp = float(np.sum(wn * pp[ok]))
            n_valid = int(round(float(ws[ok].sum())))
        else:
            sm = sp = None
            n_valid = 0
        boot = bootstrap_period(days, li)
        thr = {}
        for t in THRESHOLDS:
            key = "%d|%s" % (lead, t)
            h = sum(d["thresholds"].get(key, [0, 0, 0, 0, 0, 0])[0] for d in days)
            m = sum(d["thresholds"].get(key, [0, 0, 0, 0, 0, 0])[1] for d in days)
            f = sum(d["thresholds"].get(key, [0, 0, 0, 0, 0, 0])[2] for d in days)
            ph = sum(d["thresholds"].get(key, [0, 0, 0, 0, 0, 0])[3] for d in days)
            pm = sum(d["thresholds"].get(key, [0, 0, 0, 0, 0, 0])[4] for d in days)
            pf = sum(d["thresholds"].get(key, [0, 0, 0, 0, 0, 0])[5] for d in days)
            thr[str(t)] = {"ml": csi_pod_far(h, m, f), "persistence": csi_pod_far(ph, pm, pf)}
        out_leads.append({
            "lead_min": int(lead),
            "n_pixels": n_valid,
            "n_pixels_valid": n_valid,
            "mse_model_q": round(sm, 4) if sm is not None else None,
            "mse_persistence_q": round(sp, 4) if sp is not None else None,
            "skill_vs_persistence": round(1.0 - sm / sp, 6) if (sm is not None and sp and sp > 0) else None,
            "delta_mse_q_bootstrap": boot,
            "thresholds": thr,
        })
    versions = sorted(set(str(d.get("model_version")) for d in days if d.get("model_version")))
    stale = bool(current_model_version and any(v != str(current_model_version) for v in versions))
    return {"period": period, "label": PERIOD_LABELS.get(period, period),
            "n_days": len(days), "n_issues": int(sum(d["n_issues"] for d in days)),
            "n_pixels": int(n_tot), "dates": [d["date"] for d in days], "leads": out_leads,
            "model_versions": versions,
            "current_model_version": current_model_version,
            "stale": stale}


def encode_skill_map(sse_ml, sse_pers, n):
    """uint8 map: value = clamp(round((skill_pct+100)/2), 0, 254); 255 = n.d."""
    out = np.full(len(n), 255, np.uint8)
    ok = (n > 0) & (sse_pers > 0)
    sk = np.zeros(len(n), np.float64)
    sk[ok] = 1.0 - sse_ml[ok] / sse_pers[ok]
    v = np.rint((sk[ok] * 100.0 + 100.0) / 2.0)
    out[ok] = np.clip(v, 0, 254).astype(np.uint8)
    return b64_bytes(out)


def build_maps(st, grid, periods=("val", "prod", "live")):
    maps = {}
    for per in periods:
        if not any((per == "all81" and d["period"] in ("val", "train")) or d["period"] == per for d in st["days"].values()):
            continue
        pd = st["periods"][per]
        m = {}
        for li, lead in enumerate(LEADS):
            m[str(lead)] = encode_skill_map(pd["sse_ml"][:, li], pd["sse_pers"][:, li], pd["n"])
        maps[per] = m
    return maps


def production_comparison(prod_json, prod_days_records, grid):
    """Compare ML vs v2 verification series on matched slots (orog/no_orog)."""
    p = Path(prod_json)
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    series = (d.get("series") or {}).get("rows") or []
    slots = set()
    for r in prod_days_records:
        day = r["date"]
        for hm in r["issue_times_utc"]:
            slots.add("%sT%s:00Z" % (day, hm))
    matched = [r for r in series if r.get("source_slot") in slots]
    if not matched:
        return None
    variants = ["orog", "no_orog"]
    # aggregate production/persistence counts by (variant, lead, threshold)
    agg = {}
    for v in variants:
        for lead in (15, 30, 60):
            for thr in THRESHOLDS:
                agg[(v, lead, thr)] = [0, 0, 0, 0, 0, 0]
    slots_with = set()
    rows_used = 0
    for r in matched:
        v = r.get("variant")
        if v not in variants:
            continue
        if r.get("status") != "verified":
            continue
        lead, thr = int(r.get("lead_min")), float(r.get("threshold_mmh"))
        if lead not in (15, 30, 60) or thr not in THRESHOLDS:
            continue
        a = agg[(v, lead, thr)]
        a[0] += int(r.get("hits") or 0)
        a[1] += int(r.get("misses") or 0)
        a[2] += int(r.get("false_alarms") or 0)
        a[3] += int(r.get("hits_persistenza") or 0)
        a[4] += int(r.get("misses_persistenza") or 0)
        a[5] += int(r.get("false_alarms_persistenza") or 0)
        if v == "orog":
            slots_with.add(r["source_slot"])
        rows_used += 1
    # ML counts on the same prod days (pooled per lead/threshold)
    ml_agg = {}
    for lead in (15, 30, 60):
        for thr in THRESHOLDS:
            key = "%d|%s" % (lead, thr)
            tot = [0, 0, 0, 0, 0, 0]
            for r in prod_days_records:
                a = r["thresholds"].get(key, [0, 0, 0, 0, 0, 0])
                for j in range(6):
                    tot[j] += a[j]
            ml_agg[(lead, thr)] = tot
    table = []
    for lead in (15, 30, 60):
        for thr in THRESHOLDS:
            row = {"lead_min": lead, "threshold_mmh": thr,
                   "ml_italia": csi_pod_far(*ml_agg[(lead, thr)][:3]),
                   "persistence_italia": csi_pod_far(ml_agg[(lead, thr)][3], ml_agg[(lead, thr)][4], ml_agg[(lead, thr)][5])}
            for v in variants:
                a = agg[(v, lead, thr)]
                row["v2_%s" % v] = csi_pod_far(a[0], a[1], a[2])
                row["v2_persistenza_%s" % v] = csi_pod_far(a[3], a[4], a[5])
            table.append(row)
    # mean CSI across the 9 cells (leads x thresholds), matching the v2 decision rule style
    def mean_csi(field):
        vals = [row[field]["csi"] for row in table if row.get(field) and row[field].get("csi") is not None]
        return round(float(np.mean(vals)), 4) if vals else None
    return {
        "schema": "meteorisk-nowcast-ml-italia-prodcompare/1",
        "source": "MeteoRisk-Light-v2 data/radar/nowcast_verification.json series",
        "variants": variants,
        "n_slots_requested": len(slots),
        "n_slots_matched_orog_verified": len(slots_with),
        "n_rows_used": rows_used,
        "mean_csi_9cells": {"ml_italia": mean_csi("ml_italia"),
                            "persistence_italia": mean_csi("persistence_italia"),
                            "v2_orog": mean_csi("v2_orog"),
                            "v2_no_orog": mean_csi("v2_no_orog"),
                            "v2_persistenza_orog": mean_csi("v2_persistenza_orog")},
        "table": table,
        "caveats": [
            "Domini diversi: ML e persistenza Italia sono calcolati sui 304.935 pixel di terra italiana (griglia 1 km, tile 16 km); la verifica v2 e' calcolata sul dominio del nowcast (circa 0,89 M di pixel, maschera valida nowcast & osservato).",
            "La serie v2 pubblica solo CSI/POD/FAR alle soglie 0,5/2/5 mm/h per i lead 15/30/60; niente MSE. Il confronto con ML e' quindi possibile solo su CSI/POD/FAR e sugli stessi slot (source_slot) e stessi valid_time.",
            "Lo slot ML e' valutato con la stessa finestra 3 frame (SRI) e predizione multi-lead diretta; la persistenza Italia e' l'ultimo frame di input.",
        ],
    }


def compute_nwp_coverage(arch, day_records):
    """NWP coverage from the actual mask used when the day was evaluated (nwp_mask_mean > 0).

    Falls back to the old archive-hour-presence heuristic only for legacy day
    records that do not carry `nwp_mask_mean`.
    """
    have = set(iso_ms(t)[:13] for t in arch["times_ms"])
    out = {"archive_hours": len(have), "by_period": {}}
    by = {}
    for d in day_records:
        per = d.get("period")
        by.setdefault(per, {"days": 0, "days_with_nwp": 0})
        by[per]["days"] += 1
        if "nwp_mask_mean" in d:
            ok = float(d.get("nwp_mask_mean") or 0.0) > 0.0
        else:
            day = d["date"]
            hrs = [int(t.split(":")[0]) for t in (d.get("issue_times_utc") or ["11:00"])]
            ok = any("%sT%02d" % (day, h if per not in ("val", "train") else 11) in have for h in hrs) or ("%sT11" % day) in have and per in ("val", "train", "all81")
        if ok:
            by[per]["days_with_nwp"] += 1
    out["by_period"] = by
    out["note"] = ("Archivio Open-Meteo historical-forecast-api (6 punti Italia, IDW, ricerca causale: sola ora <= issue entro 3 h). "
                   "I giorni senza NWP disponibile usano maschera 0 (cold start). Per i record legacy senza nwp_mask_mean "
                   "la copertura e' stimata dalla presenza dell'ora in archivio (non dalla maschera CTX).")
    out["mask_based"] = True
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoint(root, model_arg="models/nowcast_ml/multilead.npz"):
    """Resolve the CURRENT multi-lead checkpoint and declare its version.

    Reads the checkpoint metadata and models/nowcast_ml/multilead.json and
    reports whether version and sha256 agree (a stale/undeclared checkpoint is
    flagged instead of being silently mixed with metrics of another version).
    """
    root = Path(root)
    model_path = root / model_arg
    if not model_path.exists():
        raise EvalError("multi-lead model checkpoint missing: %s" % model_path)
    model, ckpt_meta = ML.load_weights(model_path)
    meta_path = root / "models" / "nowcast_ml" / "multilead.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
    declared = meta.get("model_version")
    ckpt_version = ckpt_meta.get("model_version")
    version = ckpt_version or declared
    sha = sha256_file(model_path)
    decl_sha = meta.get("checkpoint_sha256")
    return {
        "model": model,
        "path": str(model_path),
        "rel_path": str(model_arg),
        "model_version": version,
        "ckpt_version": ckpt_version,
        "declared_version": declared,
        "version_matches_declared": bool(not declared or not ckpt_version or str(declared) == str(ckpt_version)),
        "checkpoint_sha256": sha,
        "declared_checkpoint_sha256": decl_sha,
        "sha_matches_declared": bool(not decl_sha or decl_sha == sha),
        "meta": meta,
        "ckpt_meta": ckpt_meta,
    }


def stale_days(st, model_version):
    """Days stored in the evaluation state that were evaluated with another model version."""
    return sorted(d for d, r in (st.get("days") or {}).items() if str(r.get("model_version")) != str(model_version))


def apply_stale_policy(st, model_version, n_tiles, n_leads, recompute_stale=False):
    """Declare stale days; with recompute_stale=True reset the state to re-evaluate with the current model.

    The aggregate state sums cannot subtract a single day's tile SSE, so a
    recomputation with the current checkpoint restarts from an empty state and
    re-evaluates the sources requested in the same run (from-cache / prod / live).
    """
    stale = stale_days(st, model_version)
    out = {"model_version": model_version, "stale": bool(stale), "stale_days": stale,
           "recomputed_from_scratch": False,
           "stored_model_versions": sorted(set(str(r.get("model_version")) for r in (st.get("days") or {}).values()))}
    if recompute_stale and stale:
        return new_state(n_tiles, n_leads), dict(out, recomputed_from_scratch=True, stale=False,
                                                 stale_days_dropped=stale)
    return st, out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Italy national multi-lead evaluation for Engine A")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--grid", default="data/nowcast_ml/italia_grid.npz")
    ap.add_argument("--model", default="models/nowcast_ml/multilead.npz")
    ap.add_argument("--nwp", default="data/nowcast_ml/nwp/nwp_context.npz")
    ap.add_argument("--state", default="data/nowcast_ml/italia_eval_state.npz")
    ap.add_argument("--out", default="metrics/nowcast_ml_italia.json")
    ap.add_argument("--case-out", default="predictions/nowcast_ml/italia_case.json")
    ap.add_argument("--sri-cache", default="")
    ap.add_argument("--download-dir", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--prod-days", default="")
    ap.add_argument("--production-json", default="")
    ap.add_argument("--prod-window", default="08:00-13:00")
    ap.add_argument("--live-lookback", type=int, default=0)
    ap.add_argument("--live-issue-times", default="09:00,10:00,11:00,12:00")
    ap.add_argument("--record-live", action="store_true")
    ap.add_argument("--case-day", default="")
    ap.add_argument("--fetch-nwp", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--recompute-stale", action="store_true",
                    help="reset the evaluation state and re-evaluate requested days with the current checkpoint when stored days belong to another model version")
    ap.add_argument("--no-state-save", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--full-shards", default="", help="REAL_RADAR_FULL day-shards dir: full-territory all-frames evaluation (full_grid, 6600 tiles)")
    ap.add_argument("--full-splits", default="val,test,extra")
    ap.add_argument("--full-stride", type=int, default=6)
    ap.add_argument("--full-offset", type=int, default=0)
    ap.add_argument("--full-chunk-tiles", type=int, default=512)
    ap.add_argument("--full-max-issues-per-day", type=int, default=None)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    log = None if args.quiet else (lambda *a: print(*a, flush=True))
    if args.full_shards:
        # Full-territory (land+sea, 6600 tiles) + all-frames mode -> new output
        # (metrics/nowcast_ml_italia_full.json); never overwrites the old
        # land-only metrics/nowcast_ml_italia.json.
        from engines.nowcast_ml import full_territory as FT
        FT.run_eval_file(root, Path(args.full_shards).resolve(), args.grid, args.model, args.out,
                         splits=args.full_splits, stride=args.full_stride, offset=args.full_offset,
                         chunk_tiles=args.full_chunk_tiles, max_issues_per_day=args.full_max_issues_per_day,
                         log=print if log is None else log)
        return 0

    grid_path = root / args.grid
    grid = load_grid(grid_path)
    n_t = len(grid["r0"])
    ck = resolve_checkpoint(root, args.model)
    model = ck["model"]
    ckpt_meta = ck["ckpt_meta"]
    model_meta = ck["meta"]
    model_version = ck["model_version"]
    if not ck["version_matches_declared"] or not ck["sha_matches_declared"]:
        if log:
            log("WARN checkpoint declaration mismatch: ckpt_version=%s declared=%s sha_match=%s" % (
                ck["ckpt_version"], ck["declared_version"], ck["sha_matches_declared"]))

    arch = nwp.load_archive(root / args.nwp)
    # NWP spatial weights on the fixed 6 archive points
    W_nwp = nwp.idw_matrix(np.stack([arch["lat"], arch["lon"]], axis=1),
                           np.stack([grid["lat"], grid["lon"]], axis=1), k=4)
    rv_records = dpc.load_rainviewer_records(root)
    cache_dirs = []
    if args.sri_cache:
        for part in str(args.sri_cache).split(";"):
            if part.strip():
                cache_dirs.append(Path(part.strip()))
    dl_dir = Path(args.download_dir) if args.download_dir else (Path(os.environ.get("RUNNER_TEMP", str(Path.home() / ".cache"))) / "mnext_sri_cache")
    dl_dir.mkdir(parents=True, exist_ok=True)

    st, st_meta = load_state(root / args.state, n_t, N_LEADS)
    if args.force:
        st = new_state(n_t, N_LEADS)
    st, stale_info = apply_stale_policy(st, model_version, n_t, N_LEADS, recompute_stale=args.recompute_stale)
    if stale_info.get("recomputed_from_scratch") and log:
        log("stale state reset: %d days from %s re-evaluated with %s" % (
            len(stale_info.get("stale_days_dropped") or []), stale_info.get("stored_model_versions"), model_version))
    # provisional live NWP archive (fetched hours for live days, not committed)
    live_arch = arch
    live_nwp_path = dl_dir / "nwp_live_extra.npz"
    if live_nwp_path.exists():
        try:
            live_arch = merge_archives(arch, nwp.load_archive(live_nwp_path))
        except Exception:  # noqa: BLE001
            live_arch = arch

    evaluated_now = []

    # 1) seed cache days
    if args.from_cache:
        if not cache_dirs:
            raise SystemExit("--from-cache requires --sri-cache")
        days = sorted({os.path.basename(p).split("_")[1] for d in cache_dirs for p in glob.glob(str(d / "sri1km_*.npz"))})
        val_days = set(str(x) for x in (model_meta.get("dataset", {}).get("seed", {}).get("val_days") or []))
        if not val_days:
            seed_meta = root / "data" / "nowcast_ml" / "seed_multilead_meta.json"
            if seed_meta.exists():
                val_days = set(json.loads(seed_meta.read_text(encoding="utf-8")).get("val_days") or [])
        for d in days:
            day = "%s-%s-%s" % (d[:4], d[4:6], d[6:8])
            if day in st["days"] and not args.force:
                continue
            period = "val" if d in val_days else "train"
            try:
                res = eval_day(model, grid, live_arch, W_nwp, rv_records, root, day, ("10:45", "10:50", "10:55"),
                               cache_dirs, dl_dir, workers=args.workers, log=log)
            except Exception as exc:  # noqa: BLE001
                if log:
                    log("skip %s: %r" % (day, exc))
                continue
            add_day_to_state(st, res, period, model_version)
            evaluated_now.append(day)

    # 2) production comparison days (slots from verification series in window)
    if args.prod_days:
        days = [x.strip() for x in args.prod_days.split(",") if x.strip()]
        slots_by_day = {}
        if args.production_json and Path(args.production_json).exists():
            doc = json.loads(Path(args.production_json).read_text(encoding="utf-8"))
            rows = (doc.get("series") or {}).get("rows") or []
            for r in rows:
                if r.get("variant") != "orog" or r.get("status") != "verified":
                    continue
                s = str(r.get("source_slot") or "")
                if len(s) >= 16:
                    slots_by_day.setdefault(s[:10], set()).add(s[11:16])
        w0, w1 = args.prod_window.split("-")
        for day in days:
            if day in st["days"] and not args.force:
                continue
            if day in slots_by_day:
                times = sorted(t for t in slots_by_day[day] if w0 <= t <= w1)
            else:
                times = []
            if not times:
                if log:
                    log("prod day %s: no verified series slots in window %s" % (day, args.prod_window))
                continue
            try:
                res = eval_day(model, grid, live_arch, W_nwp, rv_records, root, day, times, cache_dirs, dl_dir,
                               workers=args.workers, log=log)
            except Exception as exc:  # noqa: BLE001
                if log:
                    log("skip prod %s: %r" % (day, exc))
                continue
            add_day_to_state(st, res, "prod", model_version)
            evaluated_now.append(day)

    # 3) live days (workflow daily)
    if args.live_lookback > 0:
        today = dt.datetime.now(dt.timezone.utc).date()
        wanted = [(today - dt.timedelta(days=k)).isoformat() for k in range(1, args.live_lookback + 1)]
        issue_times = tuple(x.strip() for x in args.live_issue_times.split(",") if x.strip())
        for day in wanted:
            if day in st["days"] and not args.force:
                continue
            # ensure NWP hours for this day
            hours = sorted({int(t.split(":")[0]) for t in issue_times})
            try:
                if args.fetch_nwp:
                    extra, added = nwp.extend_archive(nwp.load_archive(live_nwp_path) if live_nwp_path.exists() else nwp.empty_archive(),
                                                      {day: set(hours)}, workers=1, log=log)
                    if added:
                        nwp.save_archive(live_nwp_path, extra)
                        live_arch = merge_archives(arch, extra)
            except Exception as exc:  # noqa: BLE001
                if log:
                    log("NWP live fetch failed %s: %r" % (day, exc))
            try:
                res = eval_day(model, grid, live_arch, W_nwp, rv_records, root, day, issue_times, cache_dirs, dl_dir,
                               workers=args.workers, record_live=args.record_live, log=log)
            except Exception as exc:  # noqa: BLE001
                if log:
                    log("skip live %s: %r" % (day, exc))
                continue
            add_day_to_state(st, res, "live", model_version)
            evaluated_now.append(day)

    # 4) case viewer: choose/explicit held-out val day, recompute issue 10:50
    case_day = args.case_day
    val_days_avail = sorted([d["date"] for d in st["days"].values() if d["period"] == "val"], key=lambda x: x)
    if case_day == "auto" or (not case_day and not (root / args.case_out).exists()):
        cand = [st["days"][dd] for dd in val_days_avail]
        if cand:
            best = max(cand, key=lambda r: (r.get("obs_mass") or 0))
            case_day = best["date"]
    if case_day and case_day in st["days"]:
        day = case_day
        # prefer the day's middle issue time (rainiest among the standard three)
        issue_times = st["days"][day].get("issue_times_utc") or ["10:45", "10:50", "10:55"]
        pick = issue_times[min(1, len(issue_times) - 1)]
        try:
            res = eval_day(model, grid, live_arch, W_nwp, rv_records, root, day, (pick,), cache_dirs, dl_dir,
                           workers=args.workers, want_case_for=day, log=log)
            cs = res.get("case") or {}
            if cs:
                (ts, case_arrays, _mass) = list(cs.values())[0]
                case_doc = {
                    "schema": "meteorisk-nowcast-ml-italia-case/1",
                    "generated_at": now_iso(),
                    "model_version": model_version,
                    "day": day,
                    "issue_time_utc": iso_ms(ts),
                    "valid_times_utc": [iso_ms(ts + 5 * (l + 1) * 60000) for l in range(N_LEADS)],
                    "leads_min": list(CASE_LEADS),
                    "n_tiles": int(n_t),
                    "encoding": "uint8 tile-mean q per lead, base64 row-major (lead-major arrays [12, n_tiles]); q = round(255*log1p(clip(R,0,100))/log1p(100))",
                    "tiles_ref": "metrics/nowcast_ml_italia.json tiles",
                    "pred_b64": [b64_bytes(case_arrays["pred"][li]) for li in range(N_LEADS)],
                    "obs_b64": [b64_bytes(case_arrays["obs"][li]) for li in range(N_LEADS)],
                    "pers_b64": [b64_bytes(case_arrays["pers"][li]) for li in range(N_LEADS)],
                    "day_metrics": st["days"][day]["leads"],
                    "note": "Giorno della validazione seed (fuori training); il caso mostra la previsione ML diretta multi-lead, l'osservato SRI e la persistenza (ultimo frame di input) sulla griglia dei tile Italia.",
                }
                cp = root / args.case_out
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(case_doc, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
                if log:
                    log("case written", cp, cp.stat().st_size, "day", day, "issue", iso_ms(ts))
        except Exception as exc:  # noqa: BLE001
            if log:
                log("case write failed: %r" % (exc,))

    # 5) save state + build metrics document
    day_records = st["days"]
    prod_days_records = [d for d in day_records.values() if d["period"] == "prod"]
    if args.production_json:
        pc = production_comparison(args.production_json, prod_days_records, grid)
        if pc:
            st_meta["production_comparison"] = pc
    if evaluated_now:
        st_meta["last_evaluated"] = evaluated_now

    periods_doc = {}
    for per in PERIODS:
        agg = period_aggregate(st, per, current_model_version=model_version)
        if agg:
            periods_doc[per] = agg
    maps = build_maps(st, grid, periods=("val", "prod", "live", "all81"))
    # drop all81 maps if large? keep only if <= size; included for completeness
    tiles_b64 = b64_bytes(np.stack([np.rint(grid["lat"] * 100).astype(np.uint16),
                                    np.rint(grid["lon"] * 100).astype(np.uint16)], axis=1).astype("<u2"))
    days_sorted = sorted(day_records.values(), key=lambda d: d["date"])
    metrics = {
        "schema": "meteorisk-nowcast-ml-italia/1",
        "generated_at": now_iso(),
        "engine": "nowcast_ml",
        "model": {
            "model_version": model_version,
            "created_at": model_meta.get("created_at"),
            "status": model_meta.get("status", "shadow_candidate"),
            "active": False,
            "checkpoint": args.model,
            "checkpoint_sha256": ck["checkpoint_sha256"],
            "declared_checkpoint_sha256": ck["declared_checkpoint_sha256"],
            "declared_model_version": ck["declared_version"],
            "version_matches_declared": ck["version_matches_declared"],
            "sha_matches_declared": ck["sha_matches_declared"],
            "leads_min": list(LEADS),
            "features": F.manifest(),
        },
        "state_freshness": stale_info,
        "grid": {
            "source": "data/nowcast_ml/italia_grid.npz",
            "n_tiles": int(n_t), "patch_km": 16, "stride_km": 12,
            "land_pixels": int(round(grid["n_tile"].sum())), "land_area_km2": round(float(grid["n_tile"].sum()), 1),
            "coverage_of_land": 1.0,
            "tiles_latlon_b64": tiles_b64,
            "latlon_scale": 100,
            "map_encoding": "uint8 per tile per lead: value=clamp(round((skill_pct+100)/2),0,254), 255=n.d.; base64",
        },
        "periods": periods_doc,
        "maps": maps,
        "days": days_sorted,
        "production_comparison": st_meta.get("production_comparison"),
        "nwp_coverage": compute_nwp_coverage(live_arch, days_sorted),
        "tiles_ref": "metrics/nowcast_ml_italia.json",
        "limits": [
            "Motore A multi-lead e' shadow_candidate, active=false: nessuna attivazione in MeteoRisk-Light-v2.",
            "Seed radar: 81 giorni DPC SRI 1 km (21 mag-16 dic 2026), 3 slot/giorno (10:45/10:50/10:55 UTC); split cronologico: 65 giorni train (usati anche nel seed: patch attive + 2 tile casuali per slot), 16 giorni val (1-16 dic) mai usati nel training. Le metriche 'val' sono out-of-sample sul seed; eventuali giorni live successivi sono out-of-sample rispetto al seed ma possono entrare nel training successivo (warm start).",
            "Persistenza = ultimo frame di input ripetuto a tutti i lead (+5..+60).",
            "Ogni periodo riporta i model_versions dei giorni che lo compongono: i giorni storici (val/all81/prod) restano quelli valutati col modello iniziale nel file esistente; i nuovi output marcano periodi/giorni stale (model_versions != current_model_version) e state_freshness. Per rivalutare i giorni seed col modello corrente serve --recompute-stale con la cache SRI disponibile (--from-cache --sri-cache ...): lo stato viene azzerato e i giorni richiesti rivalutati col checkpoint corrente (resolve_checkpoint ne dichiara versione e sha256); i giorni live usano il modello in vigore il giorno della valutazione (warm-start ogni 6 h).",
            "RainViewer: nessuna copertura storica per i giorni del seed -> maschera di validita' 0; il contesto RV e' attivo solo per gli slot live coperti dal recorder.",
            "NWP: Open-Meteo historical-forecast-api (best_match) su 6 punti grezzi in Italia, IDW sui centri dei tile, ricerca CAUSALE (solo ora di validita' <= issue entro 3 h; mai ore future); la maschera riflette la disponibilita' reale (nwp_coverage usa nwp_mask_mean dei giorni valutati; i record legacy senza maschera usano la vecchia stima per presenza ora). Gli 81 giorni del seed storico hanno CTX costruito con il vecchio clamp (difetto noto dichiarato, non riscritto); i nuovi contesti usano nwp.features_at corretto. Live: 306 punti v2 (ora troncata all'ora precedente) o fetch storico del giorno.",
            "Maschera di validita' radar: nei nuovi record eval_italia i pixel non validi (valid=False in input o target) sono ESCLUSI da MSE, soglie e conteggi per modello e persistenza; i giorni/record legacy non hanno maschera e restano affetti dal difetto (pixel invalidi conteggiati come zero).",
            "Bootstrap: delta MSE in q^2; il bootstrap multi-lead per giorno e' in q^2 (corretto il fattore x65025 dei file storici); per i nuovi dataset e' disponibile anche il bootstrap a blocchi per evento (dataset_splits.bootstrap_delta_by_event).",
            "Orografia: DEM SRTM 0,02 deg pubblico (MeteoRisk-Light-v2 data/geography/orography_it_0p05.json) ricampionato a 1 km e aggregato sui tile (6 feature statiche).",
            "Case viewer: tile-mean q (media sui pixel di terra posseduti dal tile), non la griglia 1 km completa.",
            "Confronto con produzione v2: solo CSI/POD/FAR 0,5/2/5 mm/h ai lead 15/30/60 dalla serie ufficiale nowcast_verification.json, su slot corrispondenti; domini diversi (terra italiana 304.935 px vs dominio nowcast ~0,89 M px) e nessun MSE di produzione disponibile.",
            "Nessuna soglia tarata e nessun gate di attivazione superato: per l'aggancio a v2 serve battere la produzione a +30 e +60 su piu' giorni out-of-sample (IC90).",
        ],
        "code": {"eval": "engines/nowcast_ml/eval_italia.py", "model": "engines/nowcast_ml/multilead.py",
                 "features": "engines/nowcast_ml/features.py", "nwp": "engines/nowcast_ml/nwp.py"},
    }
    outp = root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(metrics, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    st_meta["model_version"] = model_version
    st_meta["generated_at"] = metrics["generated_at"]
    if not args.no_state_save:
        save_state(root / args.state, st, {"days": st["days"], "model_version": model_version,
                                           "generated_at": metrics["generated_at"],
                                           "state_freshness": stale_info,
                                           "production_comparison": st_meta.get("production_comparison")})
    if log:
        log("wrote", outp, outp.stat().st_size, "bytes; state", (root / args.state).stat().st_size if (root / args.state).exists() else 0,
            "evaluated_now", evaluated_now)
        for per, agg in periods_doc.items():
            l5 = agg["leads"][0]
            l60 = agg["leads"][-1]
            log("  %s: days=%d skill +5=%s +60=%s" % (per, agg["n_days"], l5["skill_vs_persistence"], l60["skill_vs_persistence"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
