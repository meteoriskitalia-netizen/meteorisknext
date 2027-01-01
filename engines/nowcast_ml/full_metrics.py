# -*- coding: utf-8 -*-
"""Complete quality metrics for Engine A FULL-TERRITORY (land + sea) v2.

Extends full_territory.evaluate_days (kept unchanged for legacy outputs) with:
  - thresholds 0.5 / 2 / 5 / 10 / 20 / 50 mm/h (q thresholds declared, gaps = None);
  - MSE/RMSE/MAE/bias/Pearson correlation for model and persistence;
  - CSI/POD(recall)/FAR/precision/F1 per threshold, lead and scope (all/land/sea);
  - FSS (Roberts & Lean 2008) on a deterministic subset of issues, scales 5/20 px
    (1 px = 1 km), scopes all/land/sea; pooled numerator/denominator;
  - paired day-cluster bootstrap (5000 draws, fixed seed) for skill, delta MSE,
    delta CSI and correlation (pixels are NEVER resampled i.i.d.);
  - optional exact issue-time selection (production v2 verification slots) and
    optional per-slot threshold counts for matching v2 rows;
  - optional parallel evaluation across days (ProcessPoolExecutor, workers).

All metrics use only pixels valid in input AND target and owned by the tile;
invalid pixels are excluded, never zero-filled. Checkpoint stays EXPERIMENTAL.
"""
import argparse
import datetime as dt
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from engines.nowcast_ml import features as F, full_store as FS, full_territory as FT, multilead as ML

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
N_TILES = FS.N_TILES
PATCH = FS.PATCH
N_LEADS = FS.N_LEADS
LEADS = FS.LEADS_MIN
OUT_PER_LEAD = PATCH * PATCH
SCOPES = ("all", "land", "sea")
THRESHOLDS = (0.5, 2.0, 5.0, 10.0, 20.0, 50.0)
Q_THR = tuple(float(ML.q_from_mmh(t)) for t in THRESHOLDS)
FSS_SCALES = (5, 20)
FSS_MODEL = 0
FSS_PERS = 1
BOOT_SEED = 20270101
BOOT_N = 5000
SCHEMA = "meteorisk-nowcast-ml-italia-full/2"


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _conv(o):
        if isinstance(o, dict):
            return {str(k): _conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_conv(v) for v in o]
        if isinstance(o, (np.floating,)):
            v = float(o)
            return None if not math.isfinite(v) else v
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, float):
            return None if not math.isfinite(o) else o
        return o

    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(_conv(obj), fh, ensure_ascii=False, indent=1)
        fh.write("\n")


# ---------------------------------------------------------------------------#
# State accumulator
# ---------------------------------------------------------------------------#
def new_state(n_thr=len(THRESHOLDS), n_scales=len(FSS_SCALES)):
    return {
        "n": np.zeros((N_LEADS, 3), np.int64),
        "sse_m": np.zeros((N_LEADS, 3), np.float64),
        "sse_p": np.zeros((N_LEADS, 3), np.float64),
        "sae_m": np.zeros((N_LEADS, 3), np.float64),
        "sae_p": np.zeros((N_LEADS, 3), np.float64),
        "bias_m": np.zeros((N_LEADS, 3), np.float64),
        "bias_p": np.zeros((N_LEADS, 3), np.float64),
        "mom": np.zeros((N_LEADS, 3, 8), np.float64),
        "tc": np.zeros((N_LEADS, 3, n_thr, 6), np.int64),
        "fss_num": np.zeros((N_LEADS, 3, n_thr, 2, n_scales), np.float64),
        "fss_den": np.zeros((N_LEADS, 3, n_thr, 2, n_scales), np.float64),
        "fss_n_leads": np.zeros((N_LEADS,), np.int64),
    }


def add_state(dst, src):
    for k in dst:
        if isinstance(dst[k], np.ndarray):
            if k in src:
                dst[k] = dst[k] + np.asarray(src[k], dtype=dst[k].dtype)
    return dst


def state_from_serializable(d):
    st = new_state()
    for k in st:
        if k in d:
            st[k] = np.asarray(d[k], dtype=st[k].dtype)
    return st


def state_to_serializable(st):
    return {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in st.items()}


# ---------------------------------------------------------------------------#
# Stats helpers
# ---------------------------------------------------------------------------#
def _dotc(a, b):
    n = a.size
    if n == 0:
        return 0.0
    step = 65536
    tot = 0.0
    for i in range(0, n, step):
        tot += float(np.dot(a[i:i + step], b[i:i + step]))
    return tot


def _stats_block(p, o, pe):
    """p, o, pe float32 1-D arrays on valid pixels. Returns additive stats tuple."""
    n = int(p.size)
    dm = p - o
    dp = pe - o
    return (
        n,
        FT._dot32(dm), FT._dot32(dp),
        float(np.abs(dm).sum(dtype=np.float64)), float(np.abs(dp).sum(dtype=np.float64)),
        float(dm.sum(dtype=np.float64)), float(dp.sum(dtype=np.float64)),
        (float(p.sum(dtype=np.float64)), float(o.sum(dtype=np.float64)), float(pe.sum(dtype=np.float64)),
         FT._dot32(p), FT._dot32(o), FT._dot32(pe), _dotc(p, o), _dotc(pe, o)),
    )


def _add_stats_tuple(st, lead, sc_idx, tup):
    n, sse_m, sse_p, sae_m, sae_p, bias_m, bias_p, mom = tup
    st["n"][lead, sc_idx] += int(n)
    st["sse_m"][lead, sc_idx] += sse_m
    st["sse_p"][lead, sc_idx] += sse_p
    st["sae_m"][lead, sc_idx] += sae_m
    st["sae_p"][lead, sc_idx] += sae_p
    st["bias_m"][lead, sc_idx] += bias_m
    st["bias_p"][lead, sc_idx] += bias_p
    st["mom"][lead, sc_idx] += np.asarray(mom, np.float64)


def _sub_stats_tuple(a, b):
    n, sse_m, sse_p, sae_m, sae_p, bias_m, bias_p, mom = a
    bn, bsm, bsp, bam, bap, bbm, bbp, bmom = b
    return (n - bn, sse_m - bsm, sse_p - bsp, sae_m - bam, sae_p - bap, bias_m - bbm, bias_p - bbp,
            tuple(x - y for x, y in zip(mom, bmom)))


def _thr_counts_v2(pv, ov, pev, landv, q_thr):
    """Contingency counts for thresholds; returns int64 (T,3,6): all/land/sea x h,m,fa,ph,pm,pf."""
    n = pv.size
    out = np.zeros((len(q_thr), 3, 6), np.int64)
    if n == 0:
        return out
    landf = landv.astype(np.float32)
    for ti, qt in enumerate(q_thr):
        qtf = np.float32(qt)
        pb = np.greater_equal(pv, qtf).astype(np.float32)
        ob = np.greater_equal(ov, qtf).astype(np.float32)
        qb = np.greater_equal(pev, qtf).astype(np.float32)
        ob_l = ob * landf
        pb_l = pb * landf
        qb_l = qb * landf
        hit = float(np.dot(pb, ob)); obs = float(ob.sum()); pred = float(pb.sum())
        phit = float(np.dot(qb, ob)); ppred = float(qb.sum())
        hit_l = float(np.dot(pb_l, ob)); obs_l = float(ob_l.sum()); pred_l = float(pb_l.sum())
        phit_l = float(np.dot(qb_l, ob)); ppred_l = float(qb_l.sum())
        a = (hit, obs - hit, pred - hit, phit, obs - phit, ppred - phit)
        l = (hit_l, obs_l - hit_l, pred_l - hit_l, phit_l, obs_l - phit_l, ppred_l - phit_l)
        out[ti, 0] = np.rint(np.asarray(a)).astype(np.int64)
        out[ti, 1] = np.rint(np.asarray(l)).astype(np.int64)
        out[ti, 2] = out[ti, 0] - out[ti, 1]
    return out


def _add_lead_metrics(st, lead, pv, ov, pev, landv, q_thr):
    tup_all = _stats_block(pv, ov, pev)
    _add_stats_tuple(st, lead, 0, tup_all)
    if landv.any():
        tup_land = _stats_block(pv[landv], ov[landv], pev[landv])
    else:
        tup_land = (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, (0.0,) * 8)
    _add_stats_tuple(st, lead, 1, tup_land)
    _add_stats_tuple(st, lead, 2, _sub_stats_tuple(tup_all, tup_land))
    tc = _thr_counts_v2(pv, ov, pev, landv, q_thr)
    st["tc"][lead] += np.transpose(tc, (1, 0, 2))
    return tc


# ---------------------------------------------------------------------------#
# FSS
# ---------------------------------------------------------------------------#
def _prefix_sum2d(a, rmax):
    """Integral of a (bool/uint8) padded by rmax zeros; int32 prefix (h+2rmax+1,w+2rmax+1)."""
    h, w = a.shape
    p = np.zeros((h + 2 * rmax, w + 2 * rmax), np.int32)
    p[rmax:rmax + h, rmax:rmax + w] = np.asarray(a, np.int32)
    c = np.cumsum(p, axis=1, dtype=np.int32)
    c2 = np.cumsum(np.ascontiguousarray(c.T), axis=1, dtype=np.int32).T
    I = np.zeros((h + 2 * rmax + 1, w + 2 * rmax + 1), np.int32)
    I[1:, 1:] = c2
    return I


def _box_from_integral(I, h, w, rmax, r):
    win = 2 * r + 1
    off = rmax - r
    return (I[off + win:off + win + h, off + win:off + win + w]
            - I[off:off + h, off + win:off + win + w]
            - I[off + win:off + win + h, off:off + w]
            + I[off:off + h, off:off + w])


def fss_stats_maps(p_map, o_map, pe_map, valid_map, land_map, q_thr, scales=FSS_SCALES):
    """FSS numerator/denominator per scope/threshold/scale for one issue+lead.

    Same formula as multilead.fss_score (box window = 2*(scale//2)+1, zero
    padding, valid mask required), computed with integral images. Returns
    {scope: {"num_m": (T,S), "den_m": (T,S), "num_p": (T,S), "den_p": (T,S)}}.
    """
    h, w = valid_map.shape
    radii = [int(s) // 2 for s in scales]
    rmax = max(radii) if radii else 0
    T = len(q_thr)
    S = len(radii)
    out = {sc: {"num_m": np.zeros((T, S)), "den_m": np.zeros((T, S)),
                "num_p": np.zeros((T, S)), "den_p": np.zeros((T, S))} for sc in SCOPES}
    scope_masks = {
        "all": valid_map,
        "land": valid_map & land_map,
        "sea": valid_map & (~land_map),
    }
    for sc in SCOPES:
        vm = scope_masks[sc]
        if not vm.any():
            continue
        I_v = _prefix_sum2d(vm, rmax)
        boxes = {}
        for si, r in enumerate(radii):
            vsum = _box_from_integral(I_v, h, w, rmax, r)
            ok = vsum > 0
            if not ok.any():
                continue
            inv = np.zeros((h, w), np.float32)
            inv[ok] = 1.0 / vsum[ok].astype(np.float32)
            boxes[si] = (ok, inv)
        if not boxes:
            continue
        for ti, qt in enumerate(q_thr):
            qtf = np.float32(qt)
            ob = (o_map >= qtf) & vm
            pb = (p_map >= qtf) & vm
            peb = (pe_map >= qtf) & vm
            if not (ob.any() or pb.any() or peb.any()):
                continue
            I_o = _prefix_sum2d(ob, rmax)
            I_p = _prefix_sum2d(pb, rmax)
            I_pe = _prefix_sum2d(peb, rmax)
            for si, (ok, inv) in boxes.items():
                r = radii[si]
                ofrac = _box_from_integral(I_o, h, w, rmax, r).astype(np.float32) * inv
                pfrac = _box_from_integral(I_p, h, w, rmax, r).astype(np.float32) * inv
                pefrac = _box_from_integral(I_pe, h, w, rmax, r).astype(np.float32) * inv
                dm = pfrac - ofrac
                dp = pefrac - ofrac
                out[sc]["num_m"][ti, si] = float(np.where(ok, dm * dm, 0.0).sum(dtype=np.float64))
                out[sc]["den_m"][ti, si] = float(np.where(ok, pfrac * pfrac + ofrac * ofrac, 0.0).sum(dtype=np.float64))
                out[sc]["num_p"][ti, si] = float(np.where(ok, dp * dp, 0.0).sum(dtype=np.float64))
                out[sc]["den_p"][ti, si] = float(np.where(ok, pefrac * pefrac + ofrac * ofrac, 0.0).sum(dtype=np.float64))
    return out


def _flat_tiles_to_grid(a):
    """(6600,256) tile-pixel array -> (1400,1200) SRI grid (drops 8 padding rows)."""
    arr = np.asarray(a)
    return arr.reshape(88, 75, 16, 16).transpose(0, 2, 1, 3).reshape(1408, 1200)[:1400, :1200]


# ---------------------------------------------------------------------------#
# Issue selection and day evaluation (worker-safe top level)
# ---------------------------------------------------------------------------#
def slot_hm(t_ms):
    return dt.datetime.fromtimestamp(int(t_ms) / 1000.0, dt.timezone.utc).strftime("%H:%M")


def slot_iso(t_ms):
    return dt.datetime.fromtimestamp(int(t_ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:00Z")


def select_issues(shard, stride=48, offset=0, max_issues_per_day=None, issue_times=None):
    all_issues = shard.issues()
    if issue_times is not None:
        wanted = set(str(x) for x in issue_times)
        issues = [it for it in all_issues if slot_hm(it["t_ms"]) in wanted]
    else:
        issues = all_issues[int(offset)::int(stride)]
    if max_issues_per_day is not None:
        issues = issues[:int(max_issues_per_day)]
    return issues


def _eval_day_worker(payload):
    t0 = time.time()
    root = Path(payload["root"])
    shards_dir = Path(payload["shards_dir"])
    grid_path = Path(payload["grid_path"])
    day = payload["day"]
    thresholds = tuple(payload.get("thresholds") or THRESHOLDS)
    q_thr = tuple(float(ML.q_from_mmh(t)) for t in thresholds)
    scales = tuple(payload.get("fss_scales") or FSS_SCALES)
    fss = bool(payload.get("fss", False))
    fss_issues_per_day = int(payload.get("fss_issues_per_day", 1))
    lead_indices = payload.get("lead_indices")
    if lead_indices is not None:
        lead_indices = set(int(x) for x in lead_indices)
    per_slot = bool(payload.get("per_slot", False))
    grid = FS.load_full_grid(grid_path)
    model, _meta = ML.load_weights(payload["model_path"])
    rv = FT.prepare_rv(root) if payload.get("use_rv", True) else {"times": [], "recs": [], "vecs": []}
    shard_path = shards_dir / ("%s.npz" % day)
    if not shard_path.exists():
        return {"day": day, "missing": True, "state": state_to_serializable(new_state(len(thresholds), len(scales))),
                "n_issues": 0, "n_issues_requested_times": 0, "n_missing_times": 0,
                "slot_counts": {}, "elapsed_s": round(time.time() - t0, 2), "slots": []}
    shard = FS.DayShard(shard_path, day=day)
    issues = select_issues(shard, stride=payload.get("stride", 48), offset=payload.get("offset", 0),
                           max_issues_per_day=payload.get("max_issues_per_day"),
                           issue_times=payload.get("issue_times_by_day", {}).get(day))
    requested_times = payload.get("issue_times_by_day", {}).get(day)
    got_times = set(slot_hm(it["t_ms"]) for it in issues)
    n_missing_times = len([x for x in (requested_times or []) if x not in got_times])
    state = new_state(len(thresholds), len(scales))
    all_tiles = np.arange(N_TILES, dtype=np.int32)
    owned = grid["w_bits"]
    land_g = grid["land_bits"]
    tq = shard.tiles_q_all()
    slot_counts = {}
    fss_pos = 0
    slots_seen = []
    for issue in issues:
        rv_vec, rv_matched = FT.rv_context(rv, issue["t_ms"])
        lead_obs = issue["lead_obs"]
        X = np.stack([shard.tiles_q(grid, fi, None) for fi in issue["in_idx"]], axis=1)
        vin = np.ones((N_TILES, PATCH * PATCH), bool)
        for fi in issue["in_idx"]:
            vin &= shard.tiles_valid_flat(fi, grid)
        pers = X[:, 2].reshape(N_TILES, PATCH * PATCH).astype(np.float32)
        ctx = FT.build_ctx(grid, all_tiles, issue["t_ms"], rv_vec, rv_matched)
        x = F.make_x(X, ctx)
        pred = FT.predict_q_blocks(model, x, pers)
        del x, X, ctx
        valid0 = owned & vin
        use_fss_issue = bool(fss and fss_pos < fss_issues_per_day)
        iso = slot_iso(issue["t_ms"])
        slots_seen.append(iso)
        if per_slot:
            slot_counts[iso] = {}
        for l in range(N_LEADS):
            fi = issue["tgt_idx"][l]
            if fi < 0 or not lead_obs[l]:
                continue
            if lead_indices is not None and l not in lead_indices:
                continue
            o = tq[fi]
            vt = shard.tiles_valid_flat(fi, grid)
            v = valid0 & vt
            nv = int(v.sum())
            if nv == 0:
                continue
            p_lead = pred[:, l, :]
            pv = p_lead[v]
            ov = o[v].astype(np.float32)
            pev = pers[v]
            landv = land_g[v]
            tc = _add_lead_metrics(state, l, pv, ov, pev, landv, q_thr)
            if per_slot:
                lm = str(int(LEADS[l]))
                slot_counts[iso][lm] = {}
                for ti, t in enumerate(thresholds):
                    key_t = str(float(t))
                    slot_counts[iso][lm][key_t] = {
                        sc: [int(x) for x in tc[ti, sc_idx]]
                        for sc_idx, sc in enumerate(SCOPES)
                    }
            if use_fss_issue:
                p_map = _flat_tiles_to_grid(p_lead)
                o_map = _flat_tiles_to_grid(o.astype(np.float32))
                pe_map = _flat_tiles_to_grid(pers)
                valid_map = _flat_tiles_to_grid(v)
                land_map = _flat_tiles_to_grid(land_g)
                fr = fss_stats_maps(p_map, o_map, pe_map, valid_map, land_map, q_thr, scales)
                for sc_idx, sc in enumerate(SCOPES):
                    # model=0, persistence=1; arrays (T, 2, S)
                    state["fss_num"][l, sc_idx, :, FSS_MODEL, :] += fr[sc]["num_m"]
                    state["fss_den"][l, sc_idx, :, FSS_MODEL, :] += fr[sc]["den_m"]
                    state["fss_num"][l, sc_idx, :, FSS_PERS, :] += fr[sc]["num_p"]
                    state["fss_den"][l, sc_idx, :, FSS_PERS, :] += fr[sc]["den_p"]
                state["fss_n_leads"][l] += 1
        if use_fss_issue:
            fss_pos += 1
    return {
        "day": day, "missing": False,
        "state": state_to_serializable(state),
        "n_issues": len(issues),
        "n_issues_requested_times": len(requested_times) if requested_times is not None else None,
        "n_missing_times": n_missing_times,
        "slot_counts": slot_counts,
        "slots": slots_seen,
        "elapsed_s": round(time.time() - t0, 2),
    }


def evaluate_days_v2(root, shards_dir, grid_path, model_path, days, stride=48, offset=0,
                     issue_times_by_day=None, max_issues_per_day=None, thresholds=THRESHOLDS,
                     fss=False, fss_issues_per_day=1, fss_scales=FSS_SCALES,
                     lead_indices=None, per_slot=False, workers=1, log=None):
    """Evaluate selected days with complete metrics; deterministic across worker counts."""
    log = log or (lambda *a: None)
    days = list(days)
    payload_base = {
        "root": str(Path(root).resolve()), "shards_dir": str(Path(shards_dir).resolve()),
        "grid_path": str(Path(grid_path).resolve()), "model_path": str(Path(model_path).resolve()),
        "stride": int(stride), "offset": int(offset),
        "issue_times_by_day": issue_times_by_day or {},
        "max_issues_per_day": max_issues_per_day,
        "thresholds": [float(t) for t in thresholds],
        "fss": bool(fss), "fss_issues_per_day": int(fss_issues_per_day),
        "fss_scales": [int(s) for s in fss_scales],
        "lead_indices": list(lead_indices) if lead_indices is not None else None,
        "per_slot": bool(per_slot), "use_rv": True,
    }
    t0 = time.time()
    results = []
    if int(workers) <= 1 or len(days) <= 1:
        for day in days:
            p = dict(payload_base)
            p["day"] = day
            r = _eval_day_worker(p)
            results.append(r)
            log("eval_v2 %s issues=%d %.1fs" % (day, r["n_issues"], r["elapsed_s"]))
    else:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(days))) as ex:
            futs = []
            for day in days:
                p = dict(payload_base)
                p["day"] = day
                futs.append((day, ex.submit(_eval_day_worker, p)))
            for day, fut in futs:
                r = fut.result()
                results.append(r)
                log("eval_v2 %s issues=%d %.1fs" % (day, r["n_issues"], r["elapsed_s"]))
    total = new_state(len(thresholds), len(fss_scales))
    day_results = []
    slot_counts = {}
    for r in results:
        st = state_from_serializable(r["state"])
        add_state(total, st)
        day_results.append(r)
        if per_slot:
            slot_counts.update(r.get("slot_counts") or {})
    doc = aggregate_state_v2(total, day_results, results, thresholds, fss_scales,
                             bootstrap=True, seed=BOOT_SEED, n_boot=BOOT_N)
    doc["elapsed_s"] = round(time.time() - t0, 2)
    doc["n_days"] = len([r for r in results if not r.get("missing")])
    doc["days"] = [r["day"] for r in results if not r.get("missing")]
    doc["n_issues"] = int(sum(r["n_issues"] for r in results))
    doc["missing_days"] = [r["day"] for r in results if r.get("missing")]
    doc["missing_issue_times"] = int(sum(r.get("n_missing_times") or 0 for r in results))
    doc["day_records"] = [{
        "day": r["day"], "n_issues": r["n_issues"], "elapsed_s": r["elapsed_s"],
        "n_issues_requested_times": r.get("n_issues_requested_times"),
        "n_missing_times": r.get("n_missing_times"),
    } for r in results if not r.get("missing")]
    if per_slot:
        doc["slot_counts"] = slot_counts
    return doc, total, day_results


# ---------------------------------------------------------------------------#
# Metrics from state + bootstrap
# ---------------------------------------------------------------------------#
def _scores(h, m, fa):
    h, m, fa = int(h), int(m), int(fa)
    obs = h + m
    pred = h + fa
    den = h + m + fa
    return {
        "hits": h, "misses": m, "false_alarms": fa,
        "observed_events": obs, "predicted_events": pred,
        "csi": round(h / den, 4) if den > 0 else None,
        "pod": round(h / obs, 4) if obs > 0 else None,
        "recall": round(h / obs, 4) if obs > 0 else None,
        "far": round(fa / pred, 4) if pred > 0 else None,
        "precision": round(h / pred, 4) if pred > 0 else None,
        "f1": round(2.0 * h / (2.0 * h + m + fa), 4) if (2 * h + m + fa) > 0 else None,
        "evaluable_observed": bool(obs > 0),
        "evaluable_predicted": bool(pred > 0),
    }


def _pearson(n, sp, so, spp, soo, spo):
    n = np.asarray(n, np.float64)
    cov = n * spo - sp * so
    vp = n * spp - sp * sp
    vo = n * soo - so * so
    den = np.sqrt(np.maximum(vp, 0.0) * np.maximum(vo, 0.0))
    ok = (n >= 2) & (vp > 0) & (vo > 0) & (den > 0)
    out = np.full(np.broadcast(n, cov).shape, np.nan)
    np.divide(cov, den, out=out, where=ok)
    return out


def _nanmean_axis(a, axis):
    a = np.asarray(a, float)
    cnt = np.isfinite(a).sum(axis=axis)
    s = np.nansum(a, axis=axis)
    out = np.full(s.shape, np.nan)
    np.divide(s, cnt, out=out, where=cnt > 0)
    return out


def _ci90(arr):
    arr = np.asarray(arr)
    if arr.size == 0 or not np.isfinite(arr).any():
        return None
    return [round(float(np.nanquantile(arr, 0.05)), 4), round(float(np.nanquantile(arr, 0.95)), 4)]


def _ci95(arr):
    arr = np.asarray(arr)
    if arr.size == 0 or not np.isfinite(arr).any():
        return None
    return [round(float(np.nanquantile(arr, 0.025)), 4), round(float(np.nanquantile(arr, 0.975)), 4)]


def _scope_lead_metrics(st, l, sc_idx, thresholds, scales, fss_n):
    n = int(st["n"][l, sc_idx])
    m = {
        "n_pixels": n,
        "mse_model_q": round(float(st["sse_m"][l, sc_idx] / n), 4) if n else None,
        "mse_persistence_q": round(float(st["sse_p"][l, sc_idx] / n), 4) if n else None,
        "mae_model_q": round(float(st["sae_m"][l, sc_idx] / n), 4) if n else None,
        "mae_persistence_q": round(float(st["sae_p"][l, sc_idx] / n), 4) if n else None,
        "bias_model_q": round(float(st["bias_m"][l, sc_idx] / n), 4) if n else None,
        "bias_persistence_q": round(float(st["bias_p"][l, sc_idx] / n), 4) if n else None,
    }
    if m["mse_model_q"] is not None:
        m["rmse_model_q"] = round(math.sqrt(max(m["mse_model_q"], 0.0)), 4)
        m["rmse_persistence_q"] = round(math.sqrt(max(m["mse_persistence_q"], 0.0)), 4)
        m["skill_vs_persistence"] = round(1.0 - m["mse_model_q"] / m["mse_persistence_q"], 6) if m["mse_persistence_q"] else None
        m["mae_skill_vs_persistence"] = round(1.0 - m["mae_model_q"] / m["mae_persistence_q"], 6) if m["mae_persistence_q"] else None
    else:
        m["rmse_model_q"] = m["rmse_persistence_q"] = None
        m["skill_vs_persistence"] = m["mae_skill_vs_persistence"] = None
    mom = st["mom"][l, sc_idx]
    if n:
        sp, so, spe, spp, soo, spepe, spo, speo = [float(x) for x in mom]
        cm = _pearson(np.array([n]), np.array([sp]), np.array([so]), np.array([spp]), np.array([soo]), np.array([spo]))[0]
        cp = _pearson(np.array([n]), np.array([spe]), np.array([so]), np.array([spepe]), np.array([soo]), np.array([speo]))[0]
        m["corr_model_obs"] = round(float(cm), 4) if np.isfinite(cm) else None
        m["corr_persistence_obs"] = round(float(cp), 4) if np.isfinite(cp) else None
    else:
        m["corr_model_obs"] = m["corr_persistence_obs"] = None
    thr = {}
    for ti, t in enumerate(thresholds):
        c = st["tc"][l, sc_idx, ti]
        thr[str(float(t))] = {
            "threshold_mmh": float(t),
            "q_threshold": round(float(ML.q_from_mmh(t)), 4),
            "model": _scores(c[0], c[1], c[2]),
            "persistence": _scores(c[3], c[4], c[5]),
        }
    m["thresholds"] = thr
    fss = {}
    for ti, t in enumerate(thresholds):
        fs = {}
        for si, sc in enumerate(scales):
            fm_n = float(st["fss_den"][l, sc_idx, ti, FSS_MODEL, si])
            fp_n = float(st["fss_den"][l, sc_idx, ti, FSS_PERS, si])
            fs[str(int(sc))] = {
                "model": round(1.0 - float(st["fss_num"][l, sc_idx, ti, FSS_MODEL, si]) / fm_n, 4) if fm_n > 0 else None,
                "persistence": round(1.0 - float(st["fss_num"][l, sc_idx, ti, FSS_PERS, si]) / fp_n, 4) if fp_n > 0 else None,
            }
        fss[str(float(t))] = fs
    m["fss"] = fss
    m["fss_n_issues"] = int(fss_n[l])
    return m


def _mean_valid(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(np.mean(vals)), 4) if vals else None


def aggregate_state_v2(total, day_results, raw_results, thresholds=THRESHOLDS, scales=FSS_SCALES,
                       bootstrap=True, seed=BOOT_SEED, n_boot=BOOT_N):
    leads_out = []
    for l in range(N_LEADS):
        row = {"lead_min": int(LEADS[l]), "scopes": {}}
        for sc_idx, sc in enumerate(SCOPES):
            row["scopes"][sc] = _scope_lead_metrics(total, l, sc_idx, thresholds, scales, total["fss_n_leads"])
        leads_out.append(row)

    def agg_scope(sc):
        vals = []
        for l in range(N_LEADS):
            m = leads_out[l]["scopes"][sc]
            if m.get("n_pixels", 0) > 0:
                vals.append(m)
        mm = [x["mse_model_q"] for x in vals if x.get("mse_model_q") is not None]
        pp = [x["mse_persistence_q"] for x in vals if x.get("mse_persistence_q") is not None]
        out = {
            "n_leads_used": len(mm),
            "mse_model_q_mean_leads": _mean_valid(mm),
            "mse_persistence_q_mean_leads": _mean_valid(pp),
            "skill_mean_leads": round(1.0 - float(np.mean(mm)) / float(np.mean(pp)), 6) if (mm and pp and np.mean(pp) > 0) else None,
            "rmse_model_q_mean_leads": _mean_valid([x.get("rmse_model_q") for x in vals]),
            "rmse_persistence_q_mean_leads": _mean_valid([x.get("rmse_persistence_q") for x in vals]),
            "mae_model_q_mean_leads": _mean_valid([x.get("mae_model_q") for x in vals]),
            "mae_persistence_q_mean_leads": _mean_valid([x.get("mae_persistence_q") for x in vals]),
            "mae_skill_mean_leads": _mean_valid([x.get("mae_skill_vs_persistence") for x in vals]),
            "bias_model_q_mean_leads": _mean_valid([x.get("bias_model_q") for x in vals]),
            "bias_persistence_q_mean_leads": _mean_valid([x.get("bias_persistence_q") for x in vals]),
            "corr_model_obs_mean_leads": _mean_valid([x.get("corr_model_obs") for x in vals]),
            "corr_persistence_obs_mean_leads": _mean_valid([x.get("corr_persistence_obs") for x in vals]),
        }
        thr_out = {}
        for t in thresholds:
            tk = str(float(t))
            tm, tp = ["model", "persistence"]
            ds = {}
            for side in (tm, tp):
                ds[side] = {
                    "csi_mean_leads": _mean_valid([leads_out[l]["scopes"][sc]["thresholds"][tk][side]["csi"] for l in range(N_LEADS)]),
                    "pod_mean_leads": _mean_valid([leads_out[l]["scopes"][sc]["thresholds"][tk][side]["pod"] for l in range(N_LEADS)]),
                    "far_mean_leads": _mean_valid([leads_out[l]["scopes"][sc]["thresholds"][tk][side]["far"] for l in range(N_LEADS)]),
                    "precision_mean_leads": _mean_valid([leads_out[l]["scopes"][sc]["thresholds"][tk][side]["precision"] for l in range(N_LEADS)]),
                    "recall_mean_leads": _mean_valid([leads_out[l]["scopes"][sc]["thresholds"][tk][side]["recall"] for l in range(N_LEADS)]),
                    "f1_mean_leads": _mean_valid([leads_out[l]["scopes"][sc]["thresholds"][tk][side]["f1"] for l in range(N_LEADS)]),
                }
            n_obs_leads = sum(1 for l in range(N_LEADS) if leads_out[l]["scopes"][sc]["thresholds"][tk]["model"]["evaluable_observed"])
            n_pred_leads = sum(1 for l in range(N_LEADS) if leads_out[l]["scopes"][sc]["thresholds"][tk]["model"]["evaluable_predicted"])
            n_csi = sum(1 for l in range(N_LEADS) if leads_out[l]["scopes"][sc]["thresholds"][tk]["model"]["csi"] is not None)
            ds["n_leads_evaluable_csi"] = n_csi
            ds["n_leads_with_observed_events"] = n_obs_leads
            ds["n_leads_with_predicted_events"] = n_pred_leads
            ds["gap_note"] = None if n_obs_leads > 0 else "no observed pixels >= threshold in any lead (metrics None)"
            thr_out[tk] = ds
        fss_out = {}
        for t in thresholds:
            tk = str(float(t))
            fss_out[tk] = {}
            for sc_px in scales:
                sk = str(int(sc_px))
                fss_out[tk][sk] = {
                    "model_mean_leads": _mean_valid([leads_out[l]["scopes"][sc]["fss"][tk][sk]["model"] for l in range(N_LEADS)]),
                    "persistence_mean_leads": _mean_valid([leads_out[l]["scopes"][sc]["fss"][tk][sk]["persistence"] for l in range(N_LEADS)]),
                    "n_leads_evaluable": sum(1 for l in range(N_LEADS) if leads_out[l]["scopes"][sc]["fss"][tk][sk]["model"] is not None),
                }
        out["thresholds"] = thr_out
        out["fss"] = fss_out
        return out

    aggregate = {sc: agg_scope(sc) for sc in SCOPES}

    # ---- bootstrap by day (clusters = UTC days) ----
    boot = None
    if bootstrap:
        states = [state_from_serializable(r["state"]) for r in raw_results if not r.get("missing")]
        D = len(states)
        if D >= 2:
            boot = {
                "method": "paired day-cluster bootstrap; unit = UTC day; pixels/issues within a day are NOT resampled independently",
                "unit": "day", "n_days": D, "n_boot": int(n_boot), "seed": int(seed),
                "event_bootstrap": "not applicable: full-grid issues have no event grouping; day clusters are the declared resampling unit",
                "scopes": {},
            }
            for sc_idx, sc in enumerate(SCOPES):
                rng = np.random.default_rng(int(seed) + sc_idx * 101)
                idx = rng.integers(0, D, size=(int(n_boot), D))
                n_d = np.stack([s["n"][:, sc_idx].astype(np.float64) for s in states], 0)         # (D,12)
                sm_d = np.stack([s["sse_m"][:, sc_idx] for s in states], 0)
                sp_d = np.stack([s["sse_p"][:, sc_idx] for s in states], 0)
                mom_d = np.stack([s["mom"][:, sc_idx, :] for s in states], 0)                      # (D,12,8)
                tc_d = np.stack([s["tc"][:, sc_idx, :, :] for s in states], 0)                    # (D,12,T,6)
                nb = n_d[idx].sum(axis=1)
                smb = sm_d[idx].sum(axis=1)
                spb = sp_d[idx].sum(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mse_m_b = np.where(nb > 0, smb / nb, np.nan)
                    mse_p_b = np.where(nb > 0, spb / nb, np.nan)
                    # mean-lead skill, same formula as aggregate
                    mean_m = _nanmean_axis(mse_m_b, 1)
                    mean_p = _nanmean_axis(mse_p_b, 1)
                    skill_b = 1.0 - mean_m / mean_p
                    dmse_mean_b = _nanmean_axis(mse_p_b - mse_m_b, 1)
                point_skill = aggregate[sc]["skill_mean_leads"]
                point_dmse = None
                if aggregate[sc]["mse_model_q_mean_leads"] is not None:
                    point_dmse = round(aggregate[sc]["mse_persistence_q_mean_leads"] - aggregate[sc]["mse_model_q_mean_leads"], 4)
                momb = mom_d[idx].sum(axis=1)  # (n_boot,12,8)
                corr_m_b = _pearson(nb, momb[:, :, 0], momb[:, :, 1], momb[:, :, 3], momb[:, :, 4], momb[:, :, 6])
                corr_p_b = _pearson(nb, momb[:, :, 2], momb[:, :, 1], momb[:, :, 5], momb[:, :, 4], momb[:, :, 7])
                per_lead = {}
                csi_mean_delta_by_thr = {}
                for l in range(N_LEADS):
                    lk = str(int(LEADS[l]))
                    out_l = {}
                    dm_lead = mse_p_b[:, l] - mse_m_b[:, l]
                    out_l["delta_mse_q"] = {
                        "point": round(leads_out[l]["scopes"][sc]["mse_persistence_q"] - leads_out[l]["scopes"][sc]["mse_model_q"], 4)
                        if leads_out[l]["scopes"][sc]["mse_model_q"] is not None else None,
                        "ci90": _ci90(dm_lead), "ci95": _ci95(dm_lead),
                    }
                    if np.isfinite(corr_m_b[:, l]).any():
                        out_l["corr_model_obs"] = {
                            "point": leads_out[l]["scopes"][sc]["corr_model_obs"],
                            "ci90": _ci90(corr_m_b[:, l]),
                        }
                    if np.isfinite(corr_p_b[:, l]).any():
                        out_l["corr_persistence_obs"] = {
                            "point": leads_out[l]["scopes"][sc]["corr_persistence_obs"],
                            "ci90": _ci90(corr_p_b[:, l]),
                        }
                    per_lead[lk] = out_l
                for ti, t in enumerate(thresholds):
                    tk = str(float(t))
                    cm_b = np.full((int(n_boot), N_LEADS), np.nan)
                    cp_b = np.full((int(n_boot), N_LEADS), np.nan)
                    for l in range(N_LEADS):
                        tcl = tc_d[:, l, ti, :]  # (D,6)
                        tcb = tcl[idx].sum(axis=1)  # (n_boot, 6)
                        h, m, fa = tcb[:, 0].astype(np.float64), tcb[:, 1].astype(np.float64), tcb[:, 2].astype(np.float64)
                        ph, pm, pf = tcb[:, 3].astype(np.float64), tcb[:, 4].astype(np.float64), tcb[:, 5].astype(np.float64)
                        den = h + m + fa
                        denp = ph + pm + pf
                        with np.errstate(divide="ignore", invalid="ignore"):
                            cm = np.where(den > 0, h / den, np.nan)
                            cp = np.where(denp > 0, ph / denp, np.nan)
                        cm_b[:, l] = cm
                        cp_b[:, l] = cp
                        delta = cm - cp
                        lk = str(int(LEADS[l]))
                        entry = per_lead[lk].setdefault("csi_delta_model_minus_persistence", {})
                        if np.isfinite(delta).any():
                            entry[tk] = {
                                "point": (round(leads_out[l]["scopes"][sc]["thresholds"][tk]["model"]["csi"]
                                                - leads_out[l]["scopes"][sc]["thresholds"][tk]["persistence"]["csi"], 4)
                                          if (leads_out[l]["scopes"][sc]["thresholds"][tk]["model"]["csi"] is not None
                                              and leads_out[l]["scopes"][sc]["thresholds"][tk]["persistence"]["csi"] is not None)
                                          else None),
                                "ci90": _ci90(delta),
                            }
                        else:
                            entry[tk] = {"point": None, "ci90": None}
                    mean_cm = _nanmean_axis(cm_b, 1)
                    mean_cp = _nanmean_axis(cp_b, 1)
                    db = mean_cm - mean_cp
                    point_m = aggregate[sc]["thresholds"][tk]["model"]["csi_mean_leads"]
                    point_p = aggregate[sc]["thresholds"][tk]["persistence"]["csi_mean_leads"]
                    model_mean_delta = None if (point_m is None or point_p is None) else round(point_m - point_p, 4)
                    if np.isfinite(db).any():
                        t_out = {"point": model_mean_delta, "ci90": _ci90(db), "ci95": _ci95(db)}
                    else:
                        t_out = {"point": model_mean_delta, "ci90": None, "ci95": None}
                    csi_mean_delta_by_thr[tk] = t_out
                fin_skill = skill_b[np.isfinite(skill_b)]
                fin_dmse = dmse_mean_b[np.isfinite(dmse_mean_b)]
                boot["scopes"][sc] = {
                    "csi_mean_leads_delta_model_minus_persistence_by_threshold": csi_mean_delta_by_thr,
                    "skill_mean_leads": {
                        "point": point_skill,
                        "ci90": _ci90(skill_b), "ci95": _ci95(skill_b),
                        "p_skill_le_0": round(float(np.mean(fin_skill <= 0.0)), 4) if fin_skill.size else None,
                    },
                    "delta_mse_q_mean_leads": {
                        "point": point_dmse,
                        "ci90": _ci90(dmse_mean_b),
                        "p_delta_le_0": round(float(np.mean(fin_dmse <= 0.0)), 4) if fin_dmse.size else None,
                    },
                    "per_lead": per_lead,
                }
    return {
        "thresholds_mmh": [float(t) for t in thresholds],
        "q_thresholds": [round(float(ML.q_from_mmh(t)), 4) for t in thresholds],
        "fss_scales_px": [int(s) for s in scales],
        "leads": leads_out,
        "aggregate": aggregate,
        "bootstrap": boot,
    }


# ---------------------------------------------------------------------------#
# v2 production comparison (matched source_slot rows from verification series)
# ---------------------------------------------------------------------------#
def build_production_comparison(prod_doc, verification_json_path, source_note=None):
    """Match full2 prod-slot counts against MeteoRisk-Light-v2 verification rows.

    prod_doc must come from evaluate_days_v2(..., per_slot=True) with
    thresholds (0.5,2,5) and lead_indices for 15/30/60.
    """
    ver_path = Path(verification_json_path)
    ver = json.loads(ver_path.read_text(encoding="utf-8"))
    series = ver.get("series") or {}
    rows = series.get("rows") or []
    slot_counts = prod_doc.get("slot_counts") or {}
    slot_set = set(slot_counts.keys())
    our_leads = set()
    for r in prod_doc.get("leads", []):
        scopes = r.get("scopes") or {}
        if any((scopes.get(sc) or {}).get("n_pixels", 0) > 0 or (scopes.get(sc) or {}).get("mse_model_q") is not None
               for sc in SCOPES):
            our_leads.add(str(int(r["lead_min"])))
    for scd in slot_counts.values():
        if isinstance(scd, dict):
            our_leads.update(str(k) for k in scd.keys())
    ours_thr = set(str(float(t)) for t in prod_doc.get("thresholds_mmh", []))
    variants = ("orog", "no_orog")
    agg = {(v, l, t): [0] * 6 for v in variants for l in our_leads for t in ours_thr}
    matched_slots = {(l, t): set() for l in our_leads for t in ours_thr}
    slots_with = set()
    rows_used = 0
    for r in rows:
        if r.get("status") != "verified":
            continue
        v = r.get("variant")
        if v not in variants:
            continue
        src = str(r.get("source_slot") or "")
        lead = str(int(r.get("lead_min")))
        thr = str(float(r.get("threshold_mmh")))
        if src not in slot_set or lead not in our_leads or thr not in ours_thr:
            continue
        a = agg[(v, lead, thr)]
        a[0] += int(r.get("hits") or 0)
        a[1] += int(r.get("misses") or 0)
        a[2] += int(r.get("false_alarms") or 0)
        a[3] += int(r.get("hits_persistenza") or 0)
        a[4] += int(r.get("misses_persistenza") or 0)
        a[5] += int(r.get("false_alarms_persistenza") or 0)
        if v == "orog":
            slots_with.add(src)
            matched_slots[(lead, thr)].add(src)
        rows_used += 1
    our_agg = {}
    for l in our_leads:
        for t in ours_thr:
            for sc in SCOPES:
                tot = [0] * 6
                slots_used = 0
                for src in sorted(matched_slots.get((l, t), set())):
                    ent = ((slot_counts.get(src) or {}).get(l) or {}).get(t)
                    if not ent or sc not in ent:
                        continue
                    c = ent[sc]
                    for j in range(6):
                        tot[j] += int(c[j])
                    slots_used += 1
                our_agg[(l, t, sc)] = (tot, slots_used)
    leads_sorted = sorted(our_leads, key=lambda x: int(x))
    thrs_sorted = sorted(ours_thr, key=lambda x: float(x))
    table = []
    for l in leads_sorted:
        for t in thrs_sorted:
            row = {"lead_min": int(l), "threshold_mmh": float(t)}
            for sc in SCOPES:
                c, nsl = our_agg[(l, t, sc)]
                row["full2_" + sc] = _scores(c[0], c[1], c[2])
                row["full2_" + sc]["n_slots_used"] = nsl
                row["full2_" + sc]["persistence"] = _scores(c[3], c[4], c[5])
                row["full2_" + sc]["delta_csi_vs_persistence"] = (
                    round(row["full2_" + sc]["csi"] - row["full2_" + sc]["persistence"]["csi"], 4)
                    if row["full2_" + sc]["csi"] is not None and row["full2_" + sc]["persistence"]["csi"] is not None else None)
            for v in variants:
                a = agg.get((v, l, t), [0] * 6)
                row["v2_" + v] = _scores(a[0], a[1], a[2])
                row["v2_%s_persistence" % v] = _scores(a[3], a[4], a[5])
            table.append(row)

    def mean_csi(field, persistence=False):
        vals = []
        for row in table:
            if field.startswith("full2_"):
                obj = row[field]["persistence"] if persistence else row[field]
                x = obj["csi"]
            else:
                x = row[field]["csi"]
            if x is not None:
                vals.append(x)
        return round(float(np.mean(vals)), 4) if vals else None

    mean_csi_9 = {}
    for sc in SCOPES:
        mean_csi_9["full2_" + sc] = mean_csi("full2_" + sc)
        mean_csi_9["persistence_full2_" + sc] = mean_csi("full2_" + sc, persistence=True)
    for v in variants:
        mean_csi_9["v2_" + v] = mean_csi("v2_" + v)
        mean_csi_9["v2_%s_persistence" % v] = mean_csi("v2_%s_persistence" % v)

    # MSE available only from our full2 prod evaluation (v2 series has no MSE)
    mse_by_lead = {}
    for row in prod_doc.get("leads", []):
        lk = str(int(row["lead_min"]))
        mse_by_lead[lk] = {sc: {
            "mse_model_q": row["scopes"][sc].get("mse_model_q"),
            "mse_persistence_q": row["scopes"][sc].get("mse_persistence_q"),
            "skill_vs_persistence": row["scopes"][sc].get("skill_vs_persistence"),
        } for sc in SCOPES}
    return {
        "schema": "meteorisk-nowcast-ml-italia-full-v2-prodcompare/1",
        "source": source_note or "MeteoRisk-Light-v2 data/radar/nowcast_verification.json series",
        "verification_json_source": str(ver_path.name),
        "verification_sha256": FS.sha256_file(ver_path),
        "verification_generated_at": series.get("generated_at"),
        "n_slots_in_full2_eval": len(slot_set),
        "n_slots_matched_orog_verified": len(slots_with),
        "n_rows_used": rows_used,
        "mean_csi_9cells": mean_csi_9,
        "table": table,
        "mse_by_lead": mse_by_lead,
        "v2_mse_available": False,
        "caveats": [
            "Domini diversi: full2_* e' calcolato sulla griglia SRI 1400x1200 (1.68M px: all/tutti i validi; land=304.935 px terra italiana; sea=mare), "
            "la verifica v2 e' calcolata sul dominio del nowcast v2 (~0.84M px, maschera valida nowcast & osservato). La serie v2 non pubblica MSE.",
            "Slot accoppiati esattamente per source_slot/valid_time/lead/threshold (righe verified); CSI/POD/FAR sono rapporti normalizzati, ma il campione di pixel non e' identico.",
            "v2_orog e' la variante ufficiale; v2_no_orog e' l'ablation senza orografia. Persistenza v2 = persistenza dentro il dominio v2.",
            "MSE/RMSE/MAE/bias/corr di full2 sono disponibili solo sul nostro dominio (mse_by_lead) e non hanno controparte v2.",
        ],
    }


# ---------------------------------------------------------------------------#
# CLI
# ---------------------------------------------------------------------------#
def _load_issue_times_from_verification(path, days=None, window=None):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = (d.get("series") or {}).get("rows") or []
    out = {}
    for r in rows:
        if r.get("variant") != "orog" or r.get("status") != "verified":
            continue
        s = str(r.get("source_slot") or "")
        if len(s) < 16:
            continue
        day = s[:10]
        hm = s[11:16]
        if days is not None and day not in days:
            continue
        if window is not None:
            w0, w1 = window
            if not (w0 <= hm <= w1):
                continue
        out.setdefault(day, set()).add(hm)
    return {k: sorted(v) for k, v in out.items()}


def cmd_eval(args):
    root = Path(args.root).resolve()
    shards_dir = Path(args.shards_dir).resolve()
    grid_path = root / args.grid if not Path(args.grid).is_absolute() else Path(args.grid)
    model_path = root / args.model if not Path(args.model).is_absolute() else Path(args.model)
    model_meta_ckpt = {}
    try:
        _m, model_meta_ckpt = ML.load_weights(model_path)
    except Exception:
        pass
    splits = FT.load_split_days(root, shards_dir)
    days = []
    if args.days:
        days = [d for d in args.days.split(",") if d]
    else:
        for sp in args.splits.split(","):
            days += [d for d in splits.get(sp, []) if d not in days]
    issue_times_by_day = None
    if args.issue_times_json:
        raw = json.loads(Path(args.issue_times_json).read_text(encoding="utf-8"))
        issue_times_by_day = {str(k): list(v) for k, v in raw.items()}
    elif args.prod_verification:
        days_arg = set(days) if args.days else None
        issue_times_by_day = _load_issue_times_from_verification(
            args.prod_verification, days=days_arg,
            window=tuple(args.prod_window.split("-")) if args.prod_window else None)
        if not days:
            days = sorted(issue_times_by_day.keys())
    lead_indices = None
    if args.leads:
        wanted = set(int(x) for x in args.leads.split(","))
        lead_indices = [i for i, l in enumerate(LEADS) if int(l) in wanted]
    thresholds = tuple(float(x) for x in args.thresholds.split(",")) if args.thresholds else THRESHOLDS
    log = lambda *a: print(*a, flush=True)
    doc, total, day_results = evaluate_days_v2(
        root, shards_dir, grid_path, model_path, days,
        stride=args.stride, offset=args.offset, issue_times_by_day=issue_times_by_day,
        max_issues_per_day=args.max_issues_per_day, thresholds=thresholds,
        fss=args.fss, fss_issues_per_day=args.fss_issues_per_day,
        fss_scales=tuple(int(x) for x in args.fss_scales.split(",")) if args.fss_scales else FSS_SCALES,
        lead_indices=lead_indices, per_slot=args.per_slot, workers=args.workers, log=log)
    version = model_meta_ckpt.get("model_version") or model_path.parent.name
    rel_ckpt = str(model_path.relative_to(root)).replace("\\", "/") if str(model_path).startswith(str(root)) else str(model_path)
    out = {
        "schema": SCHEMA,
        "generated_at": now_iso(),
        "engine": "nowcast_ml_full_territory_v2",
        "model": {
            "model_version": version,
            "checkpoint": rel_ckpt,
            "checkpoint_sha256": FS.sha256_file(model_path),
            "status": "EXPERIMENTAL", "active": False, "promoted": False,
            "leads_min": list(LEADS), "features": F.manifest(),
        },
        "grid": {
            "path": args.grid, "sha256": FS.sha256_file(grid_path), "n_tiles": N_TILES,
            "grid_pixels": 1400 * 1200,
        },
        "evaluation_design": {
            "split_or_days": days,
            "issue_schedule": ("explicit issue times from verification slots" if issue_times_by_day
                               else "every %d-th 5-min issue (stride=%d, offset=%d) of every day; all 6600 tiles" % (args.stride, args.stride, args.offset)),
            "stride": int(args.stride), "offset": int(args.offset),
            "n_days": doc.get("n_days"), "n_issues": doc.get("n_issues"),
            "thresholds_mmh": [float(t) for t in thresholds],
            "units": "MSE/RMSE/MAE/bias/correlation in q units, q=255*log1p(clip(R_mmh,0,100))/log1p(100); thresholds compared on q>=q_from_mmh(threshold)",
            "valid_masks": "pixels invalid in input/target frames or not owned by tile excluded; never zero-filled",
            "persistence": "last input frame (T) repeated at all leads",
            "fss": {
                "enabled": bool(args.fss),
                "scales_px": [int(x) for x in args.fss_scales.split(",")] if args.fss_scales else list(FSS_SCALES),
                "issues_per_day": int(args.fss_issues_per_day) if args.fss else 0,
                "n_issues_days": len(days) if args.fss else 0,
                "window": "win = 2*(scale_px//2)+1, zero padding, valid pixels only (same formula as multilead.fss_score); pooled numerator/denominator over selected issues",
                "note": "FSS e' calcolato su un sottoinsieme deterministico di issue (primi N issue selezionati di ogni giorno) per costo CPU; vedi fss_n_issues per lead.",
            },
            "bootstrap": {
                "method": "paired day-cluster bootstrap; unit = UTC day; pixels/issues within a day NOT resampled i.i.d.",
                "n_boot": BOOT_N, "seed": BOOT_SEED,
                "event_bootstrap": "non applicabile (nessun raggruppamento per evento nel dataset full-grid); si dichiara il bootstrap per giorno",
            },
            "workers": int(args.workers),
        },
        "periods": {"selected": doc},
        "limits": [
            "Modello EXPERIMENTAL livello 1: nessuna promozione, nessuna attivazione in produzione.",
            "MSE/RMSE/MAE/bias/corr sono in unita' q (log1p quantizzato), coerenti con le metriche Engine A esistenti; le soglie sono in mm/h.",
            "I bootstrap sono per giorno (cluster UTC): con 16 giorni test gli IC sono larghi e non coprono l'incertezza dentro il giorno.",
            "FSS calcolato su un sottoinsieme deterministico di issue (1/giorno) e 2 scale (5, 20 px = 5, 20 km); non su tutti gli issue.",
            "Soglie alte (10/20/50 mm/h) possono non avere eventi osservati in alcuni lead/scope: i campi sono None con gap_note e n_leads_with_observed_events.",
            "Contesto NWP mai disponibile storicamente (maschera 0); RainViewer attivo solo dove esistono record archiviati.",
        ],
    }
    if args.out:
        outp = Path(args.out)
        if not outp.is_absolute():
            outp = root / outp
        write_json(outp, out)
        log("wrote", outp, outp.stat().st_size, "bytes")
    return 0


def cmd_compare_v2(args):
    prod_doc = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    # extract the evaluation document: support {periods:{selected:...}} or raw
    if "periods" in prod_doc and isinstance(prod_doc["periods"], dict) and "selected" in prod_doc["periods"]:
        doc = prod_doc["periods"]["selected"]
        doc.setdefault("thresholds_mmh", prod_doc.get("evaluation_design", {}).get("thresholds_mmh"))
        doc.setdefault("leads", doc.get("leads") or [])
    else:
        doc = prod_doc
    cmp_doc = build_production_comparison(doc, args.verification_json, source_note=args.source_note)
    out = Path(args.out)
    if not out.is_absolute():
        out = Path(args.root).resolve() / out
    write_json(out, cmp_doc)
    print("wrote", out, out.stat().st_size, "bytes")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Complete metrics FULL-TERRITORY v2 (EXPERIMENTAL)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ep = sub.add_parser("eval")
    ep.add_argument("--root", default=str(ROOT_DEFAULT))
    ep.add_argument("--shards-dir", required=True)
    ep.add_argument("--grid", default="data/nowcast_ml/full_grid.npz")
    ep.add_argument("--model", required=True)
    ep.add_argument("--splits", default="test")
    ep.add_argument("--days", default="")
    ep.add_argument("--stride", type=int, default=48)
    ep.add_argument("--offset", type=int, default=0)
    ep.add_argument("--issue-times-json", default="")
    ep.add_argument("--prod-verification", default="")
    ep.add_argument("--prod-window", default="")
    ep.add_argument("--max-issues-per-day", type=int, default=None)
    ep.add_argument("--thresholds", default="")
    ep.add_argument("--leads", default="")
    ep.add_argument("--fss", action="store_true")
    ep.add_argument("--fss-issues-per-day", type=int, default=1)
    ep.add_argument("--fss-scales", default="")
    ep.add_argument("--per-slot", action="store_true")
    ep.add_argument("--workers", type=int, default=1)
    ep.add_argument("--out", default="metrics/nowcast_ml_italia_full_v2.json")
    ep.set_defaults(func=cmd_eval)
    cp = sub.add_parser("compare-v2")
    cp.add_argument("--root", default=str(ROOT_DEFAULT))
    cp.add_argument("--metrics", required=True)
    cp.add_argument("--verification-json", required=True)
    cp.add_argument("--source-note", default="")
    cp.add_argument("--out", default="metrics/nowcast_ml_italia_full_v2_vs_v2.json")
    cp.set_defaults(func=cmd_compare_v2)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
