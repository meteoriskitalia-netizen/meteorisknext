# -*- coding: utf-8 -*-
"""Fase 3A — Motore A: esperimenti controllati su REAL_RADAR (DPC SRI 1 km, 5 min).

Cosa fa (e cosa NON fa):
  - carica i dataset reali congelati in Fase 2:
      data/datasets/real_radar/REAL_RADAR_{TRAIN,VALIDATION,TEST}.npz
    (X (N,3,16,16), Y (N,12,16,16), VALID (N,15,16,16), LEAD_OBSERVED (N,12),
     day, time_ms, tile_id, issue_idx, split). Il SEED_DATASET non viene letto
    ne' mescolato: nessun campione seed entra in training/valutazione.
  - contesto (CTX, 69 dim) costruito SOLO con informazione disponibile e causale:
      * orografia statica dei tile da data/nowcast_ml/italia_grid.npz (tile_id);
      * tempo ciclico (ora UTC e giorno dell'anno) da time_ms (istante di issue);
      * RainViewer e NWP ASSENTI nel dataset REAL_RADAR -> valori 0 e maschera 0
        (mai inventati, mai riempiti con dati futuri o di altre date).
  - addestra la famiglia MLP multi-lead diretta ESISTENTE (multilead.MultiLeadMLP,
    encoder condiviso + 12 uscite distinte, skip di persistenza, NON ricorsiva)
    sui lead con target osservati in train E validation (i lead senza target,
    es. +50 e +55 nella cache Fase 2, sono esclusi: peso 0 nel loss e metriche
    marcate not_trainable). I target mancanti non diventano mai zero: il loss
    usa solo i pixel con VALID input (3 frame) & VALID target & LEAD_OBSERVED.
  - confronta varianti di sbilanciamento (baseline senza correzioni, loss pesate
    per pixel forti, focal-MSE, pesi stratificati secco/bagnato, pesi per evento
    — sempre RI-pesatura, nessuna duplicazione di campioni) e due ablation di
    architettura (hidden 32/16, 64/32) + warm start dal checkpoint seed esistente.
    Ogni variante e' addestrata da zero con lo stesso seed, stessi dati (train),
    stessi epoche/lr/batch, e valutata sugli stessi campioni di VALIDATION.
  - selezione PRE-REGISTRATA: min MSE media per lead (q^2) in validation sui lead
    utilizzabili; il TEST (16 giorni, mai usato per training o selezione) viene
    valutato UNA SOLA VOLTA dal run ufficiale (--skip-test solo per sviluppo).
  - baseline confrontate sugli stessi campioni validi: persistenza (ultimo frame
    di input), advezione/optical-flow globale translazionale (phase correlation
    fra gli ultimi due frame, implementata e verificata qui), rollout ricorsivo
    del modello legacy +5 (models/nowcast_ml/latest.npz) e modello multi-lead
    seed congelato (models/nowcast_ml/multilead.npz, addestrato sul SEED).
  - metriche per lead: MSE, RMSE, MAE, bias, correlazione, POD/FAR/CSI/
    precision/recall/F1 a 0.5/2/5/10/20/50 mm/h, FSS (1/5/10/20 px), bootstrap
    per giorno e per evento (blocchi di giorni contigui gap<=1) sul delta MSE
    vs persistenza; analisi separate asciutto/debole/moderato/intenso, celle
    (componenti connesse 4-conn) ed errori di posizione/intensita'/estensione.
    Soglie senza eventi osservati -> None (n.d.), mai 0 inventato.
  - salva un checkpoint NUOVO e IMMUTABILE per versione:
      models/nowcast_ml/experimental/real_radar/<version>/
        model.npz (variante selezionata), variants/<nome>.npz, metadata.json
      + index.json (append-only; una versione esistente non viene mai riscritta).
    NON tocca models/nowcast_ml/latest.npz, multilead.npz, candidates/,
    checkpoints/ del modello seed: il nuovo modello resta EXPERIMENTAL (livello 1
    della direttiva), active:false, promoted:false, production_ready:false.
  - output metriche: metrics/nowcast_ml_real/<version>.json (completo) e
    metrics/nowcast_ml_real/latest.json (puntatore + numeri chiave).
"""
import argparse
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

from engines.nowcast_ml import dataset_splits as DS  # noqa: E402
from engines.nowcast_ml import features as F  # noqa: E402
from engines.nowcast_ml import multilead as ML  # noqa: E402
from engines.nowcast_ml.model import load_weights as load_legacy  # noqa: E402

SCHEMA_METRICS = "meteorisk-nowcast-ml-real-metrics-v1"
SCHEMA_INDEX = "meteorisk-nowcast-ml-real-index-v1"
SCHEMA_META = "meteorisk-nowcast-ml-real-metadata-v1"
STATUS = "EXPERIMENTAL"
LEVEL = 1

LEADS = tuple(ML.LEADS)                      # 5,10,...,60
N_LEADS = len(LEADS)                         # 12
PATCH = ML.PATCH                             # 16
OUT_PER_LEAD = ML.OUT_PER_LEAD               # 256
THRESHOLDS_MMH = (0.5, 2.0, 5.0, 10.0, 20.0, 50.0)
FSS_SCALES_PX = (1, 5, 10, 20)
SPLITS = ("TRAIN", "VALIDATION", "TEST")
Q_WET = float(ML.q_from_mmh(0.5))
REGIMES = ("dry", "weak", "moderate", "intense")

# Varianti dichiarate (pre-registrate PRIMA di vedere la validation/test).
VARIANTS = {
    "no_correction": {
        "hidden": (48, 32), "loss": "baseline", "init": "he",
        "description": "baseline senza correzioni: solo maschera di validita' (peso 1 a ogni pixel valido), lead weight 1.0, pixel_alpha 0",
    },
    "lead_weighted_existing": {
        "hidden": (48, 32), "loss": "lead_weights", "init": "he",
        "description": "pesi per lead del trainer esistente (1.0..1.25), nessun altro peso",
    },
    "weighted_pixels": {
        "hidden": (48, 32), "loss": "pixel_alpha", "pixel_alpha": 1.0, "init": "he",
        "description": "loss pesate: pixel con target forte q>22 (~0.5 mm/h) con peso 1+alpha (alpha=1.0); lead weight 1.0",
    },
    "focal_mse_gamma2": {
        "hidden": (48, 32), "loss": "focal", "focal_gamma": 2.0, "init": "he",
        "description": "focal-MSE: peso per pixel (|errore|/scala_batch)^gamma (stop-gradient, clip 5, rinormalizzato a media 1 sui pixel validi), gamma=2.0",
    },
    "stratified_wet_dry": {
        "hidden": (48, 32), "loss": "stratified", "init": "he",
        "description": "campionamento stratificato per RI-pesatura (non duplicazione): peso campione 0.5*n/n_wet per campioni con almeno un target valido >=0.5 mm/h, 0.5*n/n_dry per gli altri",
    },
    "event_balanced": {
        "hidden": (48, 32), "loss": "event_balanced", "init": "he",
        "description": "campionamento per evento per RI-pesatura (non duplicazione): ogni blocco evento (giorni contigui gap<=1) ha peso totale uguale",
    },
    "arch_small_32_16": {
        "hidden": (32, 16), "loss": "baseline", "init": "he",
        "description": "ablation architettura: MLP 843->32->16->3072 (stessa loss baseline)",
    },
    "arch_large_64_32": {
        "hidden": (64, 32), "loss": "baseline", "init": "he",
        "description": "ablation architettura: MLP 843->64->32->3072 (stessa loss baseline)",
    },
    "warmstart_seed_multilead": {
        "hidden": (48, 32), "loss": "baseline", "init": "seed_multilead",
        "description": "stessa loss baseline, inizializzata dal checkpoint multi-lead seed esistente (models/nowcast_ml/multilead.npz) poi addestrata su REAL_RADAR",
    },
}
VARIANT_ORDER = list(VARIANTS.keys())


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


def q_to_mmh(q):
    qq = np.clip(np.asarray(q, np.float64), 0.0, 255.0)
    return np.expm1(qq / 255.0 * np.log1p(100.0))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def dataset_paths(root):
    base = Path(root) / "data" / "datasets" / "real_radar"
    return {
        "manifest": base / "manifest.json",
        "TRAIN": base / "REAL_RADAR_TRAIN.npz",
        "VALIDATION": base / "REAL_RADAR_VALIDATION.npz",
        "TEST": base / "REAL_RADAR_TEST.npz",
    }


def load_split(root, split):
    path = dataset_paths(root)[split]
    z = np.load(path, allow_pickle=False)
    ds = {k: z[k] for k in z.files}
    ds["day"] = np.asarray([str(d) for d in ds["day"]])
    return ds


def load_manifest(root):
    p = dataset_paths(root)["manifest"]
    return json.loads(p.read_text(encoding="utf-8"))


def observed_counts(ds):
    lo = ds["LEAD_OBSERVED"].astype(bool)
    return {str(lead): int(lo[:, li].sum()) for li, lead in enumerate(LEADS)}


def usable_leads(train, val):
    """Lead addestrabili/valutabili: target osservati sia in train sia in validation."""
    c_tr = observed_counts(train)
    c_va = observed_counts(val)
    usable, excluded = [], []
    for li, lead in enumerate(LEADS):
        key = str(lead)
        if c_tr[key] > 0 and c_va[key] > 0:
            usable.append(li)
        else:
            reason = []
            if c_tr[key] == 0:
                reason.append("no_observed_targets_in_train")
            if c_va[key] == 0:
                reason.append("no_observed_targets_in_validation")
            excluded.append({"lead_min": int(lead), "lead_index": int(li),
                             "reason": ",".join(reason),
                             "observed_train": c_tr[key], "observed_validation": c_va[key]})
    return usable, excluded


def build_context(root, time_ms, tile_id):
    """CTX (N, 69) causale e disponibile: orografia statica + tempo ciclico.

    RainViewer e NWP sono ASSENTI nel dataset REAL_RADAR: restano 0 con
    maschera 0 (nessun valore inventato). Layout identico a features.CTX_DIM:
      [rv 18 | rv_mask 1 | orog 6 | time 4 | nwp 20 | nwp_mask 20]
    """
    grid = np.load(Path(root) / "data" / "nowcast_ml" / "italia_grid.npz", allow_pickle=False)
    orog_raw = grid["tile_orog_raw"]
    tid = np.asarray(tile_id, np.int64)
    if tid.min() < 0 or tid.max() >= len(orog_raw):
        raise ValueError("tile_id fuori range griglia Italia: %d..%d" % (int(tid.min()), int(tid.max())))
    orog = F.normalize_orog(orog_raw[tid])
    n = len(tid)
    ctx = np.zeros((n, F.CTX_DIM), np.float32)
    off_rv = 0
    off_orog = F.RV_DIM + F.RV_MASK_DIM
    off_time = off_orog + F.OROG_DIM
    off_nwp = off_time + F.TIME_DIM
    off_mask = off_nwp + F.NWP_DIM
    assert off_mask + F.NWP_DIM == F.CTX_DIM
    ctx[:, off_rv:off_rv + F.RV_DIM] = 0.0                  # RV assente
    ctx[:, off_rv + F.RV_DIM] = 0.0                         # rv_mask=0
    ctx[:, off_orog:off_orog + F.OROG_DIM] = orog
    ts = np.asarray(time_ms, np.int64)
    for t in np.unique(ts):
        ctx[ts == t, off_time:off_time + F.TIME_DIM] = F.time_features(int(t))[None, :]
    ctx[:, off_nwp:off_nwp + F.NWP_DIM] = 0.0               # NWP assente
    ctx[:, off_mask:off_mask + F.NWP_DIM] = 0.0             # nwp_mask=0
    return ctx


def valid_mask_4d(ds, usable_idx):
    """(N,12,16,16) bool: input 3 frame validi & target valido & lead osservato & lead utilizzabile."""
    valid_in = np.all(ds["VALID"][:, :3].astype(bool), axis=1)        # (N,16,16)
    valid_t = ds["VALID"][:, 3:].astype(bool)                        # (N,12,16,16)
    lo = ds["LEAD_OBSERVED"].astype(bool)                            # (N,12)
    mask_leads = np.zeros(N_LEADS, bool)
    mask_leads[list(usable_idx)] = True
    return valid_t & valid_in[:, None, :, :] & lo[:, :, None, None] & mask_leads[None, :, None, None]


def valid_mask_flat(ds, usable_idx):
    return valid_mask_4d(ds, usable_idx).reshape(len(ds["X"]), N_LEADS, OUT_PER_LEAD)


def data_audit(ds, name):
    """Distribuzione reale per split/lead (asciutto/bagnato, soglie) per trasparenza."""
    lo = ds["LEAD_OBSERVED"].astype(bool)
    out = {"split": name, "n_samples": int(len(ds["X"])),
           "n_days": int(len(set(ds["day"].tolist()))),
           "days": sorted(set(ds["day"].tolist())),
           "n_tiles": int(len(set(ds["tile_id"].tolist()))),
           "input_valid_frac_mean": round(float(np.all(ds["VALID"][:, :3].astype(bool), axis=1).mean()), 4),
           "observed_samples_total": int(lo.sum()),
           "leads": {}}
    for li, lead in enumerate(LEADS):
        m = lo[:, li]
        vt = ds["VALID"][m, 3 + li].astype(bool)
        y = ds["Y"][m, li]
        vals = y[vt]
        if m.sum() == 0 or vals.size == 0:
            out["leads"][str(lead)] = {"observed_samples": int(m.sum()), "valid_px": int(vals.size),
                                       "wet_px_frac": None, "any_wet_samples": 0, "px_ge_mmh": {str(t): None for t in THRESHOLDS_MMH}}
            continue
        samp_wet = 0
        if vals.size:
            for i in range(m.sum()):
                vv = vt[i]
                if np.any(y[i][vv] >= Q_WET):
                    samp_wet += 1
        out["leads"][str(lead)] = {
            "observed_samples": int(m.sum()),
            "valid_px": int(vals.size),
            "wet_px_frac": round(float((vals > 0).mean()), 6),
            "any_wet_samples": int(samp_wet),
            "px_ge_mmh": {str(t): int((vals >= ML.q_from_mmh(t)).sum()) for t in THRESHOLDS_MMH},
        }
    return out


# ---------------------------------------------------------------------------
# Pesi di training (sbilanciamento) — nessuna duplicazione di campioni
# ---------------------------------------------------------------------------
def event_ids_for_days(days):
    ev, _ = DS.derive_events(days, max_gap_days=1)
    return ev


def variant_sample_weights(ds, usable_idx, variant):
    """Pesi per campione (N,) per le varianti di ri-pesatura; None per le altre.

    Sono RI-pesi applicati al loss: nessun campione viene duplicato.
    """
    n = len(ds["X"])
    if variant == "event_balanced":
        ev = event_ids_for_days(ds["day"])
        uq, cnt = np.unique(ev, return_counts=True)
        w_ev = {int(e): float(n) / (len(uq) * float(c)) for e, c in zip(uq, cnt)}
        return np.asarray([w_ev[int(e)] for e in ev], np.float32)
    if variant == "stratified_wet_dry":
        valid = valid_mask_4d(ds, usable_idx)
        y = ds["Y"].astype(np.float32)
        wet = np.any(valid & (y >= Q_WET), axis=(1, 2, 3))
        n_wet = int(wet.sum())
        n_dry = n - n_wet
        w = np.ones(n, np.float32)
        if n_wet > 0 and n_dry > 0:
            w[wet] = 0.5 * n / n_wet
            w[~wet] = 0.5 * n / n_dry
        # se uno strato e' assente non c'e' sbilanciamento da correggere: pesi unitari
        return w.astype(np.float32)
    return None


def build_training_weights(ds, usable_idx, variant):
    """Pesi elemento (N, 12*256) float32 per il loss; 0 su pixel/lead non validi."""
    cfg = VARIANTS[variant]
    x = np.asarray(ds["X"])
    y = ds["Y"]
    n = len(x)
    valid = valid_mask_flat(ds, usable_idx).astype(np.float32)       # (N,12,256)
    lead_w = np.ones(N_LEADS, np.float32)
    if cfg["loss"] == "lead_weights":
        lead_w = ML._default_lead_weights()
    w = lead_w[None, :, None] * valid
    if cfg["loss"] == "pixel_alpha":
        strong = (y.reshape(n, N_LEADS, OUT_PER_LEAD) > float(ML.STRONG_Q)).astype(np.float32)
        w = w * (1.0 + float(cfg.get("pixel_alpha", 1.0)) * strong)
    sw = variant_sample_weights(ds, usable_idx, variant)
    if sw is not None:
        w = w * sw[:, None, None]
    return np.ascontiguousarray(w.reshape(n, -1).astype(np.float32))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_variant(ds, ctx, usable_idx, variant, epochs=25, lr=1e-3, batch_size=32,
                  seed=ML.DEFAULT_SEED, weight_decay=1e-5, log=None, model=None):
    """Addestra una variante su TRAIN (solo lead utilizzabili, maschera di validita').

    model: se passato (es. warm start dal checkpoint seed) viene addestrato in
    place; altrimenti inizializzazione He deterministica con `seed`.
    """
    cfg = VARIANTS[variant]
    n = len(ds["X"])
    if n == 0:
        raise ValueError("train split vuoto")
    hidden = tuple(cfg.get("hidden", ML.DEFAULT_HIDDEN))
    if model is None:
        model = ML.MultiLeadMLP(seed=seed, hidden=hidden)
    x = F.make_x(ds["X"], ctx)
    y = (ds["Y"].astype(np.float32).reshape(n, -1) / 255.0)
    w_base = build_training_weights(ds, usable_idx, variant)
    rng = np.random.default_rng(int(seed) + 17)
    opt = ML.Adam(model.weights, lr=lr)
    bs = max(1, min(int(batch_size), n))
    losses_q2 = []
    for ep in range(int(epochs)):
        order = rng.permutation(n)
        tot, cnt = 0.0, 0
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            wb = w_base[idx].astype(np.float32, copy=False)
            if cfg["loss"] == "focal":
                out = model.predict(x[idx])
                diff = np.abs(out - y[idx])
                wsum = float(wb.sum())
                if wsum > 0:
                    scale = float((diff * wb).sum() / wsum)
                    wf = np.clip((diff / (scale + 1e-6)) ** float(cfg.get("focal_gamma", 2.0)), 0.0, 5.0)
                    # media 1 sui soli elementi validi (conserva la scala del loss baseline)
                    mean_wf = float((wf * (wb > 0)).sum() / max(1.0, float((wb > 0).sum())))
                    wb = wb * (wf / max(mean_wf, 1e-6))
            loss, grads = model.loss_and_grads(x[idx], y[idx], w=wb, weight_decay=weight_decay)
            opt.step(model.weights, grads)
            tot += loss * len(idx)
            cnt += len(idx)
        lq = (tot / max(1, cnt)) * (255.0 ** 2)
        losses_q2.append(round(float(lq), 4))
        if log is not None:
            log("    [%s] epoch %d/%d loss_q2=%.4f" % (variant, ep + 1, epochs, lq))
    return model, losses_q2


# ---------------------------------------------------------------------------
# Baseline: advezione / optical flow globale translazionale
# ---------------------------------------------------------------------------
def estimate_global_shift(prev_q, curr_q):
    """Shift intero (dy, dx) in pixel fra due patch 16x16 via phase correlation."""
    a = np.asarray(prev_q, np.float64)
    b = np.asarray(curr_q, np.float64)
    a = a - a.mean()
    b = b - b.mean()
    if not np.any(a) or not np.any(b):
        return 0, 0
    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    cross = fb * np.conj(fa)
    cross = cross / (np.abs(cross) + 1e-9)
    corr = np.real(np.fft.ifft2(cross))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    h, w = corr.shape
    dy = iy if iy <= h // 2 else iy - h
    dx = ix if ix <= w // 2 else ix - w
    return int(dy), int(dx)


def advect_predict_q(ds):
    """Baseline advezione (optical flow globale translazionale).

    Per ogni campione stima lo spostamento globale fra T-5 e T (phase
    correlation) e trasla l'ultimo frame di shift * (lead/5) con interpolazione
    bilineare (scipy.ndimage.shift, bordi a 0). Nessuna informazione futura:
    usa solo X[:,1] e X[:,2].
    """
    from scipy import ndimage as ndi
    X = np.asarray(ds["X"], np.float64)
    n = len(X)
    out = np.zeros((n, N_LEADS, PATCH, PATCH), np.float32)
    shifts = []
    for i in range(n):
        dy, dx = estimate_global_shift(X[i, 1], X[i, 2])
        shifts.append([int(dy), int(dx)])
        curr = X[i, 2]
        for li, lead in enumerate(LEADS):
            frac = float(lead) / 5.0
            if dy == 0 and dx == 0:
                out[i, li] = curr.astype(np.float32)
            else:
                moved = ndi.shift(curr, shift=(dy * frac, dx * frac), order=1, mode="constant", cval=0.0)
                out[i, li] = np.clip(moved, 0.0, 255.0).astype(np.float32)
    return out, shifts


# ---------------------------------------------------------------------------
# Valutazione
# ---------------------------------------------------------------------------
def persistence_predict_q(ds):
    X = np.asarray(ds["X"], np.float32)
    last = X[:, -1]                                        # (N,16,16)
    return np.repeat(last[:, None, :, :], N_LEADS, axis=1)


def model_predict_q(model, ds, ctx):
    n = len(ds["X"])
    out = model.predict(F.make_x(ds["X"], ctx))
    return (out.reshape(n, N_LEADS, PATCH, PATCH) * 255.0).astype(np.float32)


def _binary_scores(h, m, fa, cn):
    den_csi = h + m + fa
    return {
        "hits": int(h), "misses": int(m), "false_alarms": int(fa), "correct_negatives": int(cn),
        "obs_pos": int(h + m), "pred_pos": int(h + fa),
        "pod": round(h / (h + m), 4) if (h + m) > 0 else None,
        "recall": round(h / (h + m), 4) if (h + m) > 0 else None,
        "far": round(fa / (h + fa), 4) if (h + fa) > 0 else None,
        "csi": round(h / den_csi, 4) if den_csi > 0 else None,
        "precision": round(h / (h + fa), 4) if (h + fa) > 0 else None,
        "f1": round(2.0 * h / (2.0 * h + m + fa), 4) if (2 * h + m + fa) > 0 else None,
    }


def _box_sum_fast(a, win):
    """Somma su finestra win x win (zero-padding), stessa definizione di multilead._box_sum_2d."""
    if win <= 1:
        return np.asarray(a, np.float64)
    from scipy import ndimage as ndi
    out = ndi.uniform_filter(np.asarray(a, np.float32), size=(1, win, win), mode="constant", cval=0.0)
    return out.astype(np.float64) * float(win * win)


def fss_fast(pred_bin, obs_bin, valid, scale_px):
    """FSS (Roberts & Lean 2008) equivalente a multilead.fss_score ma con box sum C-veloce."""
    win = 2 * (int(scale_px) // 2) + 1
    v = np.asarray(valid, np.float32)
    vsum = _box_sum_fast(v, win)
    ok = vsum > 0
    if not np.any(ok):
        return None
    pfrac = _box_sum_fast(pred_bin.astype(np.float32) * v, win) / np.where(ok, vsum, 1.0)
    ofrac = _box_sum_fast(obs_bin.astype(np.float32) * v, win) / np.where(ok, vsum, 1.0)
    num = float(np.sum(((pfrac - ofrac) ** 2)[ok]))
    den = float(np.sum(((pfrac ** 2) + (ofrac ** 2))[ok]))
    if den <= 0.0:
        return None
    return round(1.0 - num / den, 4)


def _pearson(p, o):
    if len(p) < 2:
        return None
    sp, so = float(np.std(p)), float(np.std(o))
    if sp <= 0.0 or so <= 0.0:
        return None
    return round(float(np.corrcoef(p, o)[0, 1]), 4)


def _lead_metrics_core(pred_q, ds, li, valid4, thresholds, fss_scales):
    lead = int(LEADS[li])
    lo = ds["LEAD_OBSERVED"][:, li].astype(bool)
    n_obs_samples = int(lo.sum())
    obs_q = ds["Y"][:, li].astype(np.float64)
    pred = np.asarray(pred_q[:, li], np.float64)
    pers = ds["X"][:, -1].astype(np.float64)
    v = valid4[:, li, :, :] & lo[:, None, None]
    n_px = int(v.sum())
    base = {"lead_min": lead, "lead_index": li, "n_observed_samples": n_obs_samples,
            "n_samples_valid": int((v.reshape(len(v), -1).sum(axis=1) > 0).sum()),
            "n_pixels_valid": n_px}
    if n_px == 0:
        base.update({"status": "no_valid_pixels", "mse_model_q": None, "mse_persistence_q": None})
        return base, None
    p = pred[v]
    o = obs_q[v]
    pe = pers[v]
    mse_m = float(np.mean((p - o) ** 2))
    mse_p = float(np.mean((pe - o) ** 2))
    pm_mmh = q_to_mmh(p)
    om_mmh = q_to_mmh(o)
    pe_mmh = q_to_mmh(pe)
    res = dict(base)
    res.update({
        "status": "ok",
        "mse_model_q": round(mse_m, 4),
        "mse_persistence_q": round(mse_p, 4),
        "rmse_model_q": round(float(np.sqrt(mse_m)), 4),
        "rmse_persistence_q": round(float(np.sqrt(mse_p)), 4),
        "mae_model_q": round(float(np.mean(np.abs(p - o))), 4),
        "mae_persistence_q": round(float(np.mean(np.abs(pe - o))), 4),
        "bias_model_q": round(float(np.mean(p - o)), 4),
        "bias_persistence_q": round(float(np.mean(pe - o)), 4),
        "corr_model": _pearson(p, o),
        "corr_persistence": _pearson(pe, o),
        "rmse_model_mmh": round(float(np.sqrt(np.mean((pm_mmh - om_mmh) ** 2))), 4),
        "rmse_persistence_mmh": round(float(np.sqrt(np.mean((pe_mmh - om_mmh) ** 2))), 4),
        "mae_model_mmh": round(float(np.mean(np.abs(pm_mmh - om_mmh))), 4),
        "mae_persistence_mmh": round(float(np.mean(np.abs(pe_mmh - om_mmh))), 4),
        "bias_model_mmh": round(float(np.mean(pm_mmh - om_mmh)), 4),
        "skill_vs_persistence": round(1.0 - mse_m / mse_p, 6) if mse_p > 0 else None,
        "mae_skill_vs_persistence": round(1.0 - float(np.mean(np.abs(p - o))) / float(np.mean(np.abs(pe - o))), 6)
        if float(np.mean(np.abs(pe - o))) > 0 else None,
        "mean_obs_mmh": round(float(np.mean(om_mmh)), 4),
        "mean_pred_mmh": round(float(np.mean(pm_mmh)), 4),
        "obs_wet_px_frac": round(float((o >= Q_WET).mean()), 6),
        "pred_wet_px_frac": round(float((p >= Q_WET).mean()), 6),
        "pers_wet_px_frac": round(float((pe >= Q_WET).mean()), 6),
    })
    thr_out = {}
    fss_out = {}
    pred3 = np.asarray(pred_q[:, li], np.float64)
    for t in thresholds:
        qt = float(ML.q_from_mmh(t))
        pb = pred3 >= qt
        ob = obs_q >= qt
        qb = pers >= qt
        vv = v
        h = int(np.sum(pb & ob & vv))
        m = int(np.sum((~pb) & ob & vv))
        fa = int(np.sum(pb & (~ob) & vv))
        cn = int(np.sum((~pb) & (~ob) & vv))
        ph = int(np.sum(qb & ob & vv))
        pm = int(np.sum((~qb) & ob & vv))
        pf = int(np.sum(qb & (~ob) & vv))
        pcn = int(np.sum((~qb) & (~ob) & vv))
        entry = {"q_threshold": round(qt, 4), "model": _binary_scores(h, m, fa, cn),
                 "persistence": _binary_scores(ph, pm, pf, pcn)}
        if (h + m) == 0:
            entry["note"] = "no_observed_events_above_threshold_in_split"
        thr_out[str(t)] = entry
        fs = {}
        for sc in fss_scales:
            fs[str(sc)] = {"model": fss_fast(pb, ob, vv, sc),
                           "persistence": fss_fast(qb, ob, vv, sc)}
        fss_out[str(t)] = fs
    res["thresholds"] = thr_out
    res["fss"] = fss_out

    # errori per campione (per bootstrap e aggregazione)
    n = len(obs_q)
    sq_m = ((pred - obs_q) ** 2) * v
    sq_p = ((pers - obs_q) ** 2) * v
    cnt = v.reshape(n, -1).sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        err_m = np.where(cnt > 0, sq_m.reshape(n, -1).sum(axis=1) / cnt, np.nan)
        err_p = np.where(cnt > 0, sq_p.reshape(n, -1).sum(axis=1) / cnt, np.nan)
    return res, {"err_m": err_m, "err_p": err_p, "v": v}


def _attach_bootstrap(lead_res, sample_err, days, seed, n_boot):
    err_m, err_p = sample_err["err_m"], sample_err["err_p"]
    ok = np.isfinite(err_m) & np.isfinite(err_p)
    if not np.any(ok):
        lead_res["bootstrap_vs_persistence"] = {"day": None, "event": None}
        return
    em, ep, dd = err_m[ok], err_p[ok], np.asarray(days)[ok]
    boot_day = ML.bootstrap_delta_by_day(em, ep, dd, seed=seed, n_boot=n_boot)
    boot_ev = DS.bootstrap_delta_by_event(em, ep, dd, seed=seed, n_boot=n_boot, max_gap_days=1)
    lead_res["bootstrap_vs_persistence"] = {"day": boot_day, "event": boot_ev}


def _regime_and_cell_metrics(pred_q, ds, li, valid4):
    """Analisi separata per classi di intensita' + errori posizione/intensita'/estensione."""
    from scipy import ndimage as ndi
    lo = ds["LEAD_OBSERVED"][:, li].astype(bool)
    obs = ds["Y"][:, li].astype(np.float64)
    pred = np.asarray(pred_q[:, li], np.float64)
    pers = ds["X"][:, -1].astype(np.float64)
    v = valid4[:, li, :, :] & lo[:, None, None]
    q_thr = {"weak": float(ML.q_from_mmh(0.5)), "moderate": float(ML.q_from_mmh(2.0)),
             "intense": float(ML.q_from_mmh(5.0))}
    acc = {r: {"n_samples": 0, "n_px": 0, "sse_m": 0.0, "sse_p": 0.0, "sae_m": 0.0,
               "sae_p": 0.0, "bias": 0.0, "obs_sum": 0.0, "pred_sum": 0.0,
               "obs_mmh_sum": 0.0, "pred_mmh_sum": 0.0, "wet_obs": 0,
               "wet_pred": 0, "dry_fa_samples_m": 0, "dry_fa_samples_p": 0, "dry_fa_px_m": 0,
               "dry_fa_px_p": 0} for r in REGIMES}
    cell = {"n_obs_wet_samples": 0, "n_both_wet_samples": 0, "centroid_dist_px": [],
            "area_ratio": [], "area_diff_px": [], "intensity_bias_wet_q": [],
            "intensity_bias_wet_mmh": [], "max_bias_q": [], "obs_components": [],
            "pred_components": [], "n_pred_all_dry_when_obs_wet": 0}
    for i in range(len(obs)):
        vi = v[i]
        if not np.any(vi):
            continue
        ov = obs[i][vi]
        pv = pred[i][vi]
        pev = pers[i][vi]
        omax = float(ov.max())
        if omax < q_thr["weak"]:
            reg = "dry"
        elif omax < q_thr["moderate"]:
            reg = "weak"
        elif omax < q_thr["intense"]:
            reg = "moderate"
        else:
            reg = "intense"
        a = acc[reg]
        a["n_samples"] += 1
        a["n_px"] += int(vi.sum())
        a["sse_m"] += float(np.sum((pv - ov) ** 2))
        a["sse_p"] += float(np.sum((pev - ov) ** 2))
        a["sae_m"] += float(np.sum(np.abs(pv - ov)))
        a["sae_p"] += float(np.sum(np.abs(pev - ov)))
        a["bias"] += float(np.sum(pv - ov))
        a["obs_sum"] += float(np.sum(ov))
        a["pred_sum"] += float(np.sum(pv))
        a["obs_mmh_sum"] += float(np.sum(q_to_mmh(ov)))
        a["pred_mmh_sum"] += float(np.sum(q_to_mmh(pv)))
        a["wet_obs"] += int(np.sum(ov >= Q_WET))
        a["wet_pred"] += int(np.sum(pv >= Q_WET))
        if reg == "dry":
            fa_m = int(np.sum((pred[i] >= Q_WET) & vi))
            fa_p = int(np.sum((pers[i] >= Q_WET) & vi))
            a["dry_fa_px_m"] += fa_m
            a["dry_fa_px_p"] += fa_p
            if fa_m > 0:
                a["dry_fa_samples_m"] += 1
            if fa_p > 0:
                a["dry_fa_samples_p"] += 1
        # celle / oggetti: solo campioni con pioggia osservata >= 0.5 mm/h
        ow = (obs[i] >= Q_WET) & vi
        if np.any(ow):
            pw = (pred[i] >= Q_WET) & vi
            cell["n_obs_wet_samples"] += 1
            _, n_comp_o = ndi.label(ow)
            cell["obs_components"].append(int(n_comp_o))
            cell["mean_wet_area_obs_sum"] = cell.get("mean_wet_area_obs_sum", 0.0) + float(ow.sum())
            if np.any(pw):
                cell["n_both_wet_samples"] += 1
                _, n_comp_p = ndi.label(pw)
                cell["pred_components"].append(int(n_comp_p))
                cell["mean_wet_area_pred_sum"] = cell.get("mean_wet_area_pred_sum", 0.0) + float(pw.sum())
                yy, xx = np.mgrid[0:PATCH, 0:PATCH]
                co_y, co_x = float((yy[ow]).mean()), float((xx[ow]).mean())
                cp_y, cp_x = float((yy[pw]).mean()), float((xx[pw]).mean())
                cell["centroid_dist_px"].append(float(np.hypot(co_y - cp_y, co_x - cp_x)))
                cell["area_ratio"].append(float(pw.sum()) / float(ow.sum()))
                cell["area_diff_px"].append(float(pw.sum() - ow.sum()))
                dp = pred[i][ow] - obs[i][ow]
                cell["intensity_bias_wet_q"].append(float(dp.mean()))
                cell["intensity_bias_wet_mmh"].append(float(q_to_mmh(pred[i][ow]).mean() - q_to_mmh(obs[i][ow]).mean()))
                cell["max_bias_q"].append(float(pred[i][ow].max() - obs[i][ow].max()))
            else:
                cell["n_pred_all_dry_when_obs_wet"] += 1

    def _fin(a):
        n = a["n_px"]
        if n == 0:
            return {"n_samples": a["n_samples"], "n_px_valid": 0}
        out = {
            "n_samples": int(a["n_samples"]), "n_px_valid": int(n),
            "mse_model_q": round(a["sse_m"] / n, 4),
            "mse_persistence_q": round(a["sse_p"] / n, 4),
            "skill_vs_persistence": round(1.0 - (a["sse_m"] / a["sse_p"]), 6) if a["sse_p"] > 0 else None,
            "mae_model_q": round(a["sae_m"] / n, 4),
            "mae_persistence_q": round(a["sae_p"] / n, 4),
            "bias_model_q": round(a["bias"] / n, 4),
            "mean_obs_mmh": round(a["obs_mmh_sum"] / n, 4),
            "mean_pred_mmh": round(a["pred_mmh_sum"] / n, 4),
            "mean_obs_q": round(a["obs_sum"] / n, 4),
            "mean_pred_q": round(a["pred_sum"] / n, 4),
            "obs_wet_px_frac": round(a["wet_obs"] / n, 6),
            "pred_wet_px_frac": round(a["wet_pred"] / n, 6),
        }
        if a["n_samples"] > 0 and a["wet_obs"] == 0:
            out["dry_false_alarm_sample_rate_model"] = round(a["dry_fa_samples_m"] / a["n_samples"], 4)
            out["dry_false_alarm_sample_rate_persistence"] = round(a["dry_fa_samples_p"] / a["n_samples"], 4)
            out["dry_false_alarm_px_per_sample_model"] = round(a["dry_fa_px_m"] / a["n_samples"], 4)
            out["dry_false_alarm_px_per_sample_persistence"] = round(a["dry_fa_px_p"] / a["n_samples"], 4)
        return out

    regimes = {r: _fin(acc[r]) for r in REGIMES}
    regimes["definitions"] = {
        "dry": "max target observed (valid px) < 0.5 mm/h",
        "weak": "0.5 <= max < 2 mm/h", "moderate": "2 <= max < 5 mm/h",
        "intense": "max >= 5 mm/h (le soglie 10/20/50 restano nei contingency per-pixel)",
    }

    def _arr_stats(vals):
        if not vals:
            return {"n": 0, "mean": None, "median": None}
        a = np.asarray(vals, np.float64)
        return {"n": int(len(a)), "mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4)}

    n_ow = cell["n_obs_wet_samples"]
    cells = {
        "definition": "pioggia >=0.5 mm/h su pixel validi; componenti connesse 4-conn su patch 16x16 (1 px = 1 km); euristica, non tracking di temporali",
        "n_obs_wet_samples": int(n_ow),
        "n_both_wet_samples": int(cell["n_both_wet_samples"]),
        "n_pred_all_dry_when_obs_wet": int(cell["n_pred_all_dry_when_obs_wet"]),
        "mean_wet_area_obs_px": round(cell.get("mean_wet_area_obs_sum", 0.0) / n_ow, 4) if n_ow else None,
        "mean_wet_area_pred_px": round(cell.get("mean_wet_area_pred_sum", 0.0) / max(1, cell["n_both_wet_samples"]), 4) if cell["n_both_wet_samples"] else None,
        "centroid_distance_px": _arr_stats(cell["centroid_dist_px"]),
        "area_ratio_pred_over_obs": _arr_stats(cell["area_ratio"]),
        "area_diff_px": _arr_stats(cell["area_diff_px"]),
        "intensity_bias_wet_q": _arr_stats(cell["intensity_bias_wet_q"]),
        "intensity_bias_wet_mmh": _arr_stats(cell["intensity_bias_wet_mmh"]),
        "max_bias_q": _arr_stats(cell["max_bias_q"]),
        "obs_components_per_wet_sample": _arr_stats(cell["obs_components"]),
        "pred_components_per_both_wet_sample": _arr_stats(cell["pred_components"]),
    }
    return regimes, cells


def evaluate_real(pred_q, ds, usable_idx, split_name="validation", thresholds=THRESHOLDS_MMH,
                  fss_scales=FSS_SCALES_PX, bootstrap=True, detailed=False,
                  seed=ML.DEFAULT_SEED, n_boot=5000):
    """Valutazione per lead sui campioni validi; lead esclusi = not_trainable."""
    pred_q = np.asarray(pred_q, np.float32)
    if pred_q.shape != (len(ds["X"]), N_LEADS, PATCH, PATCH):
        raise ValueError("pred_q shape %r inatteso" % (pred_q.shape,))
    valid4 = valid_mask_4d(ds, usable_idx)
    days = np.asarray(ds["day"])
    usable_set = set(int(i) for i in usable_idx)
    leads = []
    for li, lead in enumerate(LEADS):
        if li not in usable_set:
            leads.append({"lead_min": int(lead), "lead_index": int(li), "status": "not_trainable",
                          "reason": "no_observed_targets_in_train_and_validation (lead escluso dal training e dalle metriche)",
                          "n_observed_samples": int(ds["LEAD_OBSERVED"][:, li].sum())})
            continue
        res, serr = _lead_metrics_core(pred_q, ds, li, valid4, thresholds, fss_scales)
        if res.get("status") == "ok":
            if bootstrap and serr is not None:
                _attach_bootstrap(res, serr, days, seed, n_boot)
            if detailed:
                regimes, cells = _regime_and_cell_metrics(pred_q, ds, li, valid4)
                res["regimes"] = regimes
                res["cells"] = cells
        leads.append(res)
    ok = [l for l in leads if l.get("status") == "ok" and l.get("mse_model_q") is not None]
    agg = {"n_leads_usable": len(ok)}
    if ok:
        mm = [l["mse_model_q"] for l in ok]
        pp = [l["mse_persistence_q"] for l in ok]
        agg.update({
            "mse_model_q_mean_leads": round(float(np.mean(mm)), 4),
            "mse_persistence_q_mean_leads": round(float(np.mean(pp)), 4),
            "skill_mean_leads": round(float(1.0 - np.mean(mm) / np.mean(pp)), 6) if np.mean(pp) > 0 else None,
            "mae_model_q_mean_leads": round(float(np.mean([l["mae_model_q"] for l in ok])), 4),
            "mae_persistence_q_mean_leads": round(float(np.mean([l["mae_persistence_q"] for l in ok])), 4),
            "csi_0.5_mean_leads": _mean_opt([l["thresholds"]["0.5"]["model"]["csi"] for l in ok]),
            "csi_2.0_mean_leads": _mean_opt([l["thresholds"]["2.0"]["model"]["csi"] for l in ok]),
            "csi_5.0_mean_leads": _mean_opt([l["thresholds"]["5.0"]["model"]["csi"] for l in ok]),
            "csi_0.5_persistence_mean_leads": _mean_opt([l["thresholds"]["0.5"]["persistence"]["csi"] for l in ok]),
            "csi_2.0_persistence_mean_leads": _mean_opt([l["thresholds"]["2.0"]["persistence"]["csi"] for l in ok]),
            "csi_5.0_persistence_mean_leads": _mean_opt([l["thresholds"]["5.0"]["persistence"]["csi"] for l in ok]),
        })
    return {
        "split": split_name, "n": int(len(ds["X"])),
        "n_days": int(len(set(days.tolist()))),
        "n_events_block_gap1": int(len(set(event_ids_for_days(days).tolist()))),
        "leads": leads,
        "aggregate": agg,
        "excluded_leads_not_trainable": [
            {"lead_min": int(LEADS[li]), "reason": "not_trainable_no_observed_targets"} for li in range(N_LEADS) if li not in usable_set
        ],
    }


def _mean_opt(vals):
    v = [x for x in vals if x is not None]
    return round(float(np.mean(v)), 4) if v else None


# ---------------------------------------------------------------------------
# Salvataggio checkpoint immutabile
# ---------------------------------------------------------------------------
def save_experiment_artifacts(root, version, created, variant_models, variant_losses,
                              variant_cfg, selected_variant, selected_model,
                              validation_summary, test_summary, metadata_extra,
                              selected_metrics_full, skip_test=False, full_extra=None):
    """Salva checkpoint versionato e immutabile + metriche; mai sovrascrive."""
    root = Path(root)
    base = root / "models" / "nowcast_ml" / "experimental" / "real_radar"
    vdir = base / version
    if vdir.exists():
        raise RuntimeError("versione sperimentale gia' esistente, nessuna sovrascrittura: %s" % vdir)
    vdir.mkdir(parents=True, exist_ok=False)
    variants_dir = vdir / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)

    variant_files = {}
    for name in variant_models:
        p = variants_dir / (name + ".npz")
        ML.save_weights(p, variant_models[name], metadata={
            "model_version": version, "variant": name, "created_at": created,
            "status": STATUS, "level": LEVEL, "active": False,
        })
        variant_files[name] = {"path": str(p.relative_to(root)).replace("\\", "/"),
                               "sha256": sha256_file(p), "bytes": p.stat().st_size}

    model_path = vdir / "model.npz"
    ML.save_weights(model_path, selected_model, metadata={
        "model_version": version, "variant": selected_variant, "created_at": created,
        "status": STATUS, "level": LEVEL, "active": False, "production_ready": False,
        "leads_min": list(LEADS), "usable_leads_min": metadata_extra.get("usable_leads_min"),
    })
    reloaded, _ = ML.load_weights(model_path)
    if reloaded.n_params != selected_model.n_params:
        raise RuntimeError("checkpoint selezionato non coerente")

    meta = {
        "schema": SCHEMA_META,
        "engine": "nowcast_ml",
        "engine_id": "A",
        "model_type": "numpy_mlp_multilead_patch_nowcast",
        "architecture": {
            "hidden": list(selected_model.hidden), "in_dim": ML.IN_DIM, "out_dim": ML.OUT_DIM,
            "out_per_lead": ML.OUT_PER_LEAD, "n_leads": N_LEADS, "n_params": selected_model.n_params,
            "direct_multilead": True, "recursive": False,
            "residual_skip": "persistence_last_input_frame_clip_0_1",
        },
        "model_version": version,
        "status": STATUS,
        "level": LEVEL,
        "level_label": "EXPERIMENTAL",
        "active": False,
        "promoted": False,
        "production_ready": False,
        "created_at": created,
        "checkpoint": str(model_path.relative_to(root)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(model_path),
        "checkpoint_bytes": model_path.stat().st_size,
        "variants_checkpoints": variant_files,
        "selected_variant": selected_variant,
        "selection_rule": "pre-registered: minima MSE media per lead (q^2) su VALIDATION sui soli lead utilizzabili; test mai usato per la selezione",
        "test_evaluated": not skip_test,
        "test_used_for_selection": False,
        "variants": variant_cfg,
        "selected_training": {
            "losses_q2_per_epoch": variant_losses[selected_variant],
        },
        "validation_summary": {
            "selected_variant": selected_variant,
            "selected_aggregate": validation_summary.get("selected", {}).get("aggregate"),
            "variants_aggregate": {
                name: v.get("validation", {}).get("aggregate")
                for name, v in (validation_summary.get("variants") or {}).items()
            },
            "detailed_baselines_aggregate": {
                name: ev.get("aggregate") for name, ev in
                ((validation_summary.get("detailed") or {}).get("baselines") or {}).items()
            },
        },
        "test_summary": ({
            "selected_aggregate": test_summary.get("selected", {}).get("aggregate"),
            "baselines_aggregate": {k: v.get("aggregate") for k, v in (test_summary.get("baselines") or {}).items()},
            "comparison_by_lead": test_summary.get("comparison_by_lead"),
        } if test_summary else None),
        "metrics_file": "metrics/nowcast_ml_real/%s.json" % version,
    }
    meta.update(metadata_extra)
    write_json(vdir / "metadata.json", meta)

    # index append-only
    idx_path = base / "index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        if idx.get("schema") != SCHEMA_INDEX:
            raise RuntimeError("index schema inatteso: %r" % (idx.get("schema"),))
    else:
        idx = {"schema": SCHEMA_INDEX, "note": "indice append-only dei checkpoint sperimentali Motore A su REAL_RADAR; nessuna promozione automatica",
               "versions": []}
    if any(v.get("model_version") == version for v in idx["versions"]):
        raise RuntimeError("versione gia' presente in index.json: %s" % version)
    idx["versions"].append({
        "model_version": version, "created_at": created, "status": STATUS, "level": LEVEL,
        "active": False, "selected_variant": selected_variant,
        "checkpoint": meta["checkpoint"], "checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_bytes": meta["checkpoint_bytes"],
        "variants_checkpoints": variant_files,
        "validation_aggregate": validation_summary.get("selected", {}).get("aggregate"),
        "test_aggregate": (test_summary or {}).get("selected", {}).get("aggregate") if test_summary else None,
        "test_evaluated": not skip_test,
    })
    write_json(idx_path, idx)

    # metriche complete
    metrics_dir = root / "metrics" / "nowcast_ml_real"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    full = {
        "schema": SCHEMA_METRICS,
        "generated_at": created,
        "model_version": version,
        "engine": "nowcast_ml",
        "status": STATUS,
        "level": LEVEL,
        "active": False,
        "promoted": False,
        "checkpoint": meta["checkpoint"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "dataset": metadata_extra.get("dataset"),
        "usable_leads_min": metadata_extra.get("usable_leads_min"),
        "excluded_leads": metadata_extra.get("excluded_leads"),
        "selected_variant": selected_variant,
        "selection_rule": meta["selection_rule"],
        "test_evaluated": not skip_test,
        "test_used_for_selection": False,
        "variants_validation": validation_summary.get("variants"),
        "validation": validation_summary.get("detailed"),
        "validation_comparison_by_lead": (full_extra or {}).get("validation_comparison_by_lead"),
        "test": test_summary,
        "audit": (full_extra or {}).get("data_audit", metadata_extra.get("data_audit")),
        "limits": LIMITS,
        "elapsed_s": metadata_extra.get("elapsed_s"),
    }
    write_json(metrics_dir / (version + ".json"), full)
    # latest.json = puntatore + numeri chiave (sovrascrittura del solo puntatore)
    latest = {
        "schema": "meteorisk-nowcast-ml-real-latest-v1",
        "generated_at": created,
        "model_version": version,
        "status": STATUS, "level": LEVEL, "active": False, "promoted": False,
        "selected_variant": selected_variant,
        "checkpoint": meta["checkpoint"], "checkpoint_sha256": meta["checkpoint_sha256"],
        "metrics_file": "metrics/nowcast_ml_real/%s.json" % version,
        "usable_leads_min": metadata_extra.get("usable_leads_min"),
        "excluded_leads": metadata_extra.get("excluded_leads"),
        "validation_aggregate": validation_summary.get("selected", {}).get("aggregate"),
        "test_aggregate": (test_summary or {}).get("selected", {}).get("aggregate") if test_summary else None,
        "test_evaluated": not skip_test,
        "note": "modello SPERIMENTALE (livello 1): non validato, non attivo, non promosso; vedi docs/NOWCAST_EXPERIMENTS.md",
    }
    if selected_metrics_full is not None:
        latest["selected_model_key_metrics"] = selected_metrics_full
    write_json(metrics_dir / "latest.json", latest)
    return meta


LIMITS = [
    "Dataset REAL_RADAR dalla cache Fase 2: 81 giorni (21 mag - 16 dic 2026), 4 issue/giorno nella fascia 10:45-11:00 UTC, 6 tile uniformi per issue; nessuna copertura notturna/pomeridiana.",
    "Lead +50 e +55 senza alcun target osservato nella cache: esclusi da training e metriche; il modello li produce ma non sono utilizzabili e non vengono registrati in LIVE_SHADOW.",
    "Test 1-16 dic 2026 (16 giorni contigui, 1 solo blocco evento con gap<=1): il bootstrap per evento sul test non e' informativo (n_events=1); il bootstrap per giorno tratta 16 giorni correlati come unita'.",
    "Test secco: pioggia >=0.5 mm/h su 0.45-2.5% dei pixel validi, >=10 mm/h ZERO pixel osservati in tutti i lead del test (>=5 solo 20 px in +25 e +40): POD/CSI/F1 a 10/20/50 mm/h sono n.d. sul test e non vanno inventati.",
    "VALIDATION (30 ott - 29 nov) e' piu' umida del train (mag-ott): possibile shift stagionale; la validation ha 12 giorni (72-216 campioni osservati per lead) e non e' rappresentativa di tutti i regimi.",
    "Contesto: RainViewer e NWP assenti nel dataset REAL_RADAR -> maschera 0; solo orografia statica e tempo ciclico. I modelli seed (baseline) erano stati addestrati con CTX diverso (NWP mask=1): confronto dichiarato come dominio diverso.",
    "Metriche primarie in unita' q (q=255*log1p(R)/log1p(100), q^2 per MSE); mm/h solo per soglie e diagnostica (conversione esponenziale, code pesanti).",
    "MLP denso senza condivisione spaziale/conv: 16x16 px, nessun tracking esplicito; gli errori di posizione sono misurati come distanza fra centroidi della pioggia >=0.5 mm/h (1 px = 1 km), non come verifica di celle temporalesche.",
    "Campioni tutti-asciutti duplicati nel dataset (1.688 occorrenze su 1.944): le varianti di ri-pesatura (evento/strato) riducono il peso degli eventi secchi senza duplicare campioni; la baseline no_correction li lascia pesare per numero di pixel/campione.",
    "Il modello resta EXPERIMENTAL (livello 1): nessuna promozione, nessun gate superato, nessuna produzione; il test e' valutato UNA volta dal run ufficiale.",
]


# ---------------------------------------------------------------------------
# Run completo
# ---------------------------------------------------------------------------
def run_experiment(root, epochs=25, lr=1e-3, batch_size=32, seed=ML.DEFAULT_SEED,
                   variants=None, skip_test=False, log=None, n_boot=5000, created=None):
    root = Path(root).resolve()
    log = log or (lambda m: print(m, flush=True))
    t0 = time.time()
    created = created or now_iso()
    stamp = created.replace("-", "").replace(":", "")
    version = "nowcast_ml_real-%s" % stamp
    variants = list(variants or VARIANT_ORDER)
    for v in variants:
        if v not in VARIANTS:
            raise ValueError("variante sconosciuta: %s" % v)

    tr = load_split(root, "TRAIN")
    va = load_split(root, "VALIDATION")
    te = None if skip_test else load_split(root, "TEST")
    paths = dataset_paths(root)
    manifest = load_manifest(root)
    sha = {k: sha256_file(p) for k, p in paths.items() if p.exists()}
    usable_idx, excluded = usable_leads(tr, va)
    if not usable_idx:
        raise RuntimeError("nessun lead utilizzabile (target osservati in train e validation)")
    usable_min = [int(LEADS[i]) for i in usable_idx]
    log("usable leads: %s | excluded: %s" % (usable_min, [e["lead_min"] for e in excluded]))

    ctx_tr = build_context(root, tr["time_ms"], tr["tile_id"])
    ctx_va = build_context(root, va["time_ms"], va["tile_id"])
    ctx_te = build_context(root, te["time_ms"], te["tile_id"]) if te is not None else None

    audit = {
        "TRAIN": data_audit(tr, "TRAIN"),
        "VALIDATION": data_audit(va, "VALIDATION"),
    }
    if te is not None:
        audit["TEST"] = data_audit(te, "TEST")
    log("dataset: train=%d val=%d%s | days %d/%d%s" % (
        len(tr["X"]), len(va["X"]), (" test=%d" % len(te["X"])) if te is not None else " test=skip",
        len(set(tr["day"].tolist())), len(set(va["day"].tolist())),
        ("/%d" % len(set(te["day"].tolist()))) if te is not None else ""))

    # ---- training di tutte le varianti su TRAIN, valutazione su VALIDATION ----
    variant_models, variant_losses, variant_val = {}, {}, {}
    for name in variants:
        cfg = VARIANTS[name]
        t1 = time.time()
        init_model = None
        if cfg.get("init") == "seed_multilead":
            warm_path = root / "models" / "nowcast_ml" / "multilead.npz"
            if not warm_path.exists():
                raise RuntimeError("warm start richiesto ma manca %s" % warm_path)
            init_model, wmeta = ML.load_weights(warm_path)
            if tuple(init_model.hidden) != tuple(cfg.get("hidden", ML.DEFAULT_HIDDEN)):
                raise RuntimeError("hidden del checkpoint seed %r != variante %r" % (init_model.hidden, cfg["hidden"]))
            log("  [%s] warm start da %s (%s)" % (name, warm_path.relative_to(root), wmeta.get("model_version")))
        model, losses = train_variant(tr, ctx_tr, usable_idx, name, epochs=epochs, lr=lr,
                                      batch_size=batch_size, seed=seed, log=None, model=init_model)
        pred_va = model_predict_q(model, va, ctx_va)
        ev_va = evaluate_real(pred_va, va, usable_idx, split_name="validation",
                              bootstrap=False, detailed=False, seed=seed)
        variant_models[name] = model
        variant_losses[name] = losses
        variant_val[name] = {
            "variant": name, "config": cfg, "losses_q2_per_epoch": losses,
            "loss_final_q2": losses[-1] if losses else None,
            "hidden": list(model.hidden), "n_params": model.n_params,
            "validation": ev_va,
            "elapsed_s": round(time.time() - t1, 2),
        }
        log("  [%s] val mean-lead MSE=%.4f q2 skill=%s (%.1fs)" % (
            name, ev_va["aggregate"]["mse_model_q_mean_leads"], ev_va["aggregate"]["skill_mean_leads"],
            time.time() - t1))

    # selezione pre-registrata su validation (solo lead utilizzabili)
    def _key(name):
        return (float(variant_val[name]["validation"]["aggregate"]["mse_model_q_mean_leads"]), VARIANT_ORDER.index(name))
    selected_variant = min(variants, key=_key)
    selected_model = variant_models[selected_variant]
    log("selected variant (validation-only): %s" % selected_variant)

    # valutazione dettagliata: validation (selected + baselines)
    det_va = {"selected": evaluate_real(model_predict_q(selected_model, va, ctx_va), va, usable_idx,
                                        split_name="validation", bootstrap=True, detailed=True, seed=seed, n_boot=n_boot),
              "variants_core": variant_val}

    # baseline su validation (non addestrate / non selezionate)
    def baseline_preds(ds, ctx, name):
        if name == "persistence":
            return persistence_predict_q(ds), {}
        if name == "advection_global_phasecorr":
            pred, shifts = advect_predict_q(ds)
            sh = np.asarray(shifts, np.float64)
            return pred, {"n": int(len(shifts)),
                          "mean_abs_shift_px": round(float(np.mean(np.abs(sh))), 4) if len(sh) else None,
                          "frac_zero_shift": round(float(np.mean(np.all(sh == 0, axis=1))), 4) if len(sh) else None}
        if name == "legacy_plus5_rollout_recursive":
            legacy_path = root / "models" / "nowcast_ml" / "latest.npz"
            legacy_model, _ = load_legacy(legacy_path)
            pred = ML.rollout_legacy(legacy_model, ds["X"], steps=N_LEADS, rv_zeros=True)
            return (pred.reshape(len(ds["X"]), N_LEADS, PATCH, PATCH) * 255.0).astype(np.float32), {"checkpoint": "models/nowcast_ml/latest.npz"}
        if name == "seed_multilead_frozen":
            seed_path = root / "models" / "nowcast_ml" / "multilead.npz"
            sm, smeta = ML.load_weights(seed_path)
            return model_predict_q(sm, ds, ctx), {"checkpoint": "models/nowcast_ml/multilead.npz",
                                                  "seed_model_version": smeta.get("model_version")}
        raise ValueError(name)

    baseline_names = ["advection_global_phasecorr", "legacy_plus5_rollout_recursive", "seed_multilead_frozen"]
    baseline_val = {}
    for bn in baseline_names:
        pred_b, info = baseline_preds(va, ctx_va, bn)
        baseline_val[bn] = evaluate_real(pred_b, va, usable_idx, split_name="validation",
                                         bootstrap=True, detailed=True, seed=seed, n_boot=n_boot)
        baseline_val[bn]["baseline_info"] = info
        log("  baseline val [%s] mean-lead MSE=%.4f skill=%s" % (
            bn, baseline_val[bn]["aggregate"]["mse_model_q_mean_leads"], baseline_val[bn]["aggregate"]["skill_mean_leads"]))

    validation_summary = {
        "selected": variant_val[selected_variant]["validation"],
        "selected_variant": selected_variant,
        "variants": variant_val,
        "detailed": {"selected_model": det_va["selected"], "baselines": baseline_val,
                     "persistence_computed_inside_each_evaluation": True},
    }

    # ---- TEST: valutazione UNA SOLA VOLTA del modello selezionato e delle baseline ----
    test_summary = None
    test_key = None
    if te is not None:
        test_summary = {"selected": evaluate_real(model_predict_q(selected_model, te, ctx_te), te, usable_idx,
                                                  split_name="test", bootstrap=True, detailed=True, seed=seed, n_boot=n_boot),
                        "selected_variant": selected_variant,
                        "baselines": {}}
        for bn in baseline_names:
            pred_b, info = baseline_preds(te, ctx_te, bn)
            test_summary["baselines"][bn] = evaluate_real(pred_b, te, usable_idx, split_name="test",
                                                          bootstrap=True, detailed=True, seed=seed, n_boot=n_boot)
            test_summary["baselines"][bn]["baseline_info"] = info
            log("  baseline test [%s] mean-lead MSE=%.4f skill=%s" % (
                bn, test_summary["baselines"][bn]["aggregate"]["mse_model_q_mean_leads"],
                test_summary["baselines"][bn]["aggregate"]["skill_mean_leads"]))
        test_summary["persistence_baseline"] = "persistence e' calcolata dentro ogni evaluate_real (lead.mse_persistence_q, thresholds.*.persistence); nessuna addestrata"
        test_summary["test_evaluated_once"] = True
        test_summary["test_used_for_selection"] = False
        # comparison table per lead (valori chiave per il report e la dashboard)
        test_summary["comparison_by_lead"] = build_comparison(
            [("new_model_selected", test_summary["selected"])] +
            [(bn, test_summary["baselines"][bn]) for bn in baseline_names], te, usable_idx)
        test_key = compact_lead_table(test_summary["selected"])
        log("  TEST [selected=%s] mean-lead MSE=%.4f skill=%s" % (
            selected_variant, test_summary["selected"]["aggregate"]["mse_model_q_mean_leads"],
            test_summary["selected"]["aggregate"]["skill_mean_leads"]))

    val_comparison = build_comparison(
        [("new_model_selected", det_va["selected"])] +
        [(bn, baseline_val[bn]) for bn in baseline_names], va, usable_idx)

    metadata_extra = {
        "dataset": {
            "set": "REAL_RADAR",
            "paths": {k: str(p.relative_to(root)).replace("\\", "/") for k, p in paths.items()},
            "sha256": sha,
            "manifest_schema": manifest.get("schema"),
            "manifest_created_at": manifest.get("created_at"),
            "mixed_with_seed": False,
            "seed_used_for_training_or_eval": False,
            "n_train": int(len(tr["X"])), "n_validation": int(len(va["X"])),
            "n_test": int(len(te["X"])) if te is not None else None,
            "n_days_train": int(len(set(tr["day"].tolist()))),
            "n_days_validation": int(len(set(va["day"].tolist()))),
            "n_days_test": int(len(set(te["day"].tolist()))) if te is not None else None,
            "leakage_days_shared_from_manifest": manifest.get("leakage_check", {}).get("n_days_shared"),
            "leakage_nonzero_pairs_cross_split": manifest.get("leakage_check", {}).get("n_identical_pairs_cross_split_nonzero"),
        },
        "usable_leads_min": usable_min,
        "excluded_leads": excluded,
        "context": {
            "blocks": "orografia statica (tile_id da italia_grid.npz) + tempo ciclico da time_ms; RainViewer mask=0 e NWP mask=0 (assenti nel dataset REAL_RADAR, non inventati)",
            "in_dim": F.IN_DIM, "ctx_dim": F.CTX_DIM,
        },
        "training_config": {"epochs": int(epochs), "lr": float(lr), "batch_size": int(batch_size),
                            "seed": int(seed), "weight_decay": 1e-5, "variants_trained": variants},
        "selection": {"selected_variant": selected_variant,
                      "criterion": "min validation aggregate mse_model_q_mean_leads (lead utilizzabili)",
                      "validation_mean_lead_mse": {k: variant_val[k]["validation"]["aggregate"]["mse_model_q_mean_leads"] for k in variants}},
        "limits": LIMITS,
        "elapsed_s": round(time.time() - t0, 2),
    }
    full_extra = {"validation_comparison_by_lead": val_comparison, "data_audit": audit}

    meta = save_experiment_artifacts(
        root, version, created, variant_models, variant_losses, VARIANTS, selected_variant,
        selected_model, validation_summary, test_summary, metadata_extra,
        selected_metrics_full=test_key, skip_test=skip_test, full_extra=full_extra)
    log("saved version %s -> %s (%.1fs)" % (version, meta["checkpoint"], time.time() - t0))
    return {"model_version": version, "checkpoint": meta["checkpoint"],
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "selected_variant": selected_variant,
            "usable_leads_min": usable_min, "excluded_leads": excluded,
            "validation_selected_aggregate": variant_val[selected_variant]["validation"]["aggregate"],
            "test_selected_aggregate": test_summary["selected"]["aggregate"] if test_summary else None,
            "test_evaluated": te is not None}


def compact_lead_table(ev):
    """Tabella compatta per lead (metriche chiave) usata in latest.json/dashboard."""
    rows = []
    for l in ev["leads"]:
        if l.get("status") != "ok":
            rows.append({"lead_min": l["lead_min"], "status": l.get("status")})
            continue
        row = {"lead_min": l["lead_min"], "n_samples": l["n_observed_samples"],
               "n_px": l["n_pixels_valid"], "mse_model_q": l["mse_model_q"],
               "mse_persistence_q": l["mse_persistence_q"],
               "skill_vs_persistence": l["skill_vs_persistence"],
               "mae_model_q": l["mae_model_q"], "bias_model_q": l["bias_model_q"],
               "corr_model": l["corr_model"]}
        for t in ("0.5", "2.0", "5.0", "10.0", "20.0", "50.0"):
            row["csi_%s" % t] = l["thresholds"][t]["model"]["csi"]
            row["pod_%s" % t] = l["thresholds"][t]["model"]["pod"]
            row["far_%s" % t] = l["thresholds"][t]["model"]["far"]
            row["fss1_%s" % t] = l["fss"][t]["1"]["model"]
        rows.append(row)
    return {"aggregate": ev["aggregate"], "leads": rows}


def build_comparison(named_evals, ds, usable_idx):
    """Confronto per lead fra modelli/baseline sugli stessi campioni validi."""
    by_lead = {}
    for li, lead in enumerate(LEADS):
        if li not in set(int(i) for i in usable_idx):
            by_lead[str(lead)] = {"status": "not_trainable"}
            continue
        row = {"lead_min": int(lead), "mse_q": {}, "skill_vs_persistence": {}, "mae_q": {},
               "corr": {}, "csi_0.5": {}, "pod_0.5": {}, "far_0.5": {}, "fss1_0.5": {},
               "csi_2.0": {}, "csi_5.0": {}, "bootstrap_delta_vs_persistence_day_ci90": {}}
        for name, ev in named_evals:
            l = ev["leads"][li]
            if l.get("status") != "ok":
                row["mse_q"][name] = None
                continue
            row["mse_q"][name] = l["mse_model_q"]
            row["skill_vs_persistence"][name] = l["skill_vs_persistence"]
            row["mae_q"][name] = l["mae_model_q"]
            row["corr"][name] = l["corr_model"]
            row["csi_0.5"][name] = l["thresholds"]["0.5"]["model"]["csi"]
            row["pod_0.5"][name] = l["thresholds"]["0.5"]["model"]["pod"]
            row["far_0.5"][name] = l["thresholds"]["0.5"]["model"]["far"]
            row["fss1_0.5"][name] = l["fss"]["0.5"]["1"]["model"]
            row["csi_2.0"][name] = l["thresholds"]["2.0"]["model"]["csi"]
            row["csi_5.0"][name] = l["thresholds"]["5.0"]["model"]["csi"]
            b = l.get("bootstrap_vs_persistence", {}).get("day")
            row["bootstrap_delta_vs_persistence_day_ci90"][name] = b.get("ci90") if isinstance(b, dict) else None
        # reference: persistence values (computed inside each eval; take first)
        first = named_evals[0][1]["leads"][li] if named_evals else None
        if first and first.get("status") == "ok":
            row["mse_q"]["persistence"] = first["mse_persistence_q"]
            row["mae_q"]["persistence"] = first["mae_persistence_q"]
            row["csi_0.5"]["persistence"] = first["thresholds"]["0.5"]["persistence"]["csi"]
            row["csi_2.0"]["persistence"] = first["thresholds"]["2.0"]["persistence"]["csi"]
            row["csi_5.0"]["persistence"] = first["thresholds"]["5.0"]["persistence"]["csi"]
            row["pod_0.5"]["persistence"] = first["thresholds"]["0.5"]["persistence"]["pod"]
            row["far_0.5"]["persistence"] = first["thresholds"]["0.5"]["persistence"]["far"]
            row["fss1_0.5"]["persistence"] = first["fss"]["0.5"]["1"]["persistence"]
            row["skill_vs_persistence"]["persistence"] = 0.0
            row["bootstrap_delta_vs_persistence_day_ci90"]["persistence"] = [0.0, 0.0]
        by_lead[str(lead)] = row
    return {"models": [n for n, _ in named_evals] + ["persistence"], "by_lead": by_lead}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Motore A: esperimenti ML su REAL_RADAR (Fase 3A)")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=ML.DEFAULT_SEED)
    ap.add_argument("--variants", default="", help="lista varianti separate da virgola (default: tutte)")
    ap.add_argument("--skip-test", action="store_true", help="solo sviluppo: non valuta il test")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args(argv)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()] or None
    res = run_experiment(args.root, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                         seed=args.seed, variants=variants, skip_test=args.skip_test, n_boot=args.n_boot)
    print(json.dumps({k: res[k] for k in ("model_version", "checkpoint", "selected_variant",
                                          "usable_leads_min", "test_evaluated")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
