# -*- coding: utf-8 -*-
"""Multi-lead residual MLP for Engine A (direct +5..+60 min, 12 leads).

Same family as the legacy +5 model (numpy MLP, residual skip from the last
input frame, clip [0,1], Adam, no deep-learning runtime), extended with:
  - input vector 837 dims (radar 3x16x16 + RainViewer 18+mask + orography 6 +
    cyclic time 4 + NWP 20 fields + 20 per-field masks; see features.py);
  - 12 output heads concatenated (lead-major, 256 values each): prediction at
    lead L = clip(last_input_frame + delta_L, 0, 1).
Trained with a weighted MSE on the quantised log1p rain rate (q/255) that
emphasises strong echoes and longer leads (both are declared hyper-parameters,
not tuned on the validation split).
"""
import json
from pathlib import Path

import numpy as np

from engines.nowcast_ml import features as F

PATCH = F.PATCH
N_IN = F.N_IN
LEADS = tuple(range(5, 61, 5))
N_LEADS = len(LEADS)              # 12
OUT_PER_LEAD = PATCH * PATCH      # 256
OUT_DIM = N_LEADS * OUT_PER_LEAD  # 3072
IN_DIM = F.IN_DIM                 # 837
DEFAULT_HIDDEN = (48, 32)
DEFAULT_SEED = 20261230

# q threshold corresponding to 0.5 mm/h: round(255*log1p(0.5)/log1p(100)) = 22
STRONG_Q = 22
DEFAULT_LEAD_WEIGHTS = (1.0, 1.0, 1.0, 1.05, 1.05, 1.1, 1.1, 1.15, 1.15, 1.2, 1.2, 1.25)
DEFAULT_PIXEL_ALPHA = 1.0


def _default_lead_weights(leads=LEADS):
    return np.asarray(DEFAULT_LEAD_WEIGHTS[:len(leads)], np.float32)


def init_weights(seed=DEFAULT_SEED, hidden=DEFAULT_HIDDEN, in_dim=IN_DIM, n_leads=N_LEADS):
    rng = np.random.default_rng(int(seed))
    h1, h2 = hidden
    out_dim = n_leads * OUT_PER_LEAD
    return {
        "W1": (rng.standard_normal((in_dim, h1)) * np.sqrt(2.0 / in_dim)).astype(np.float32),
        "b1": np.zeros(h1, np.float32),
        "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
        "b2": np.zeros(h2, np.float32),
        "W3": (rng.standard_normal((h2, out_dim)) * 0.005).astype(np.float32),
        "b3": np.zeros(out_dim, np.float32),
    }


class MultiLeadMLP:
    def __init__(self, weights=None, seed=DEFAULT_SEED, hidden=DEFAULT_HIDDEN):
        self.hidden = tuple(hidden)
        self.weights = weights if weights is not None else init_weights(seed=seed, hidden=self.hidden)

    @property
    def n_params(self):
        return int(sum(v.size for v in self.weights.values()))

    @staticmethod
    def persistence_slice(x):
        lo = (N_IN - 1) * PATCH * PATCH
        return x[:, lo:lo + OUT_PER_LEAD]

    def forward(self, x):
        w = self.weights
        z1 = x @ w["W1"] + w["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ w["W2"] + w["b2"]
        a2 = np.maximum(z2, 0.0)
        raw = a2 @ w["W3"] + w["b3"]
        out_dim = raw.shape[1]
        n_leads = out_dim // OUT_PER_LEAD
        persist = np.tile(self.persistence_slice(x), (1, n_leads))
        pre = persist + raw
        out = np.clip(pre, 0.0, 1.0)
        return out, (x, z1, a1, z2, a2, out, pre, persist)

    def predict(self, x):
        out, _ = self.forward(x)
        return out

    def predict_leads(self, x, n_leads=N_LEADS):
        out = self.predict(x)
        return out.reshape(len(x), n_leads, OUT_PER_LEAD)

    def loss_and_grads(self, x, y, w=None, weight_decay=1e-5):
        """y: (B, n_leads*256) in [0,1]; w optional same-shape element weights."""
        out, (x, z1, a1, z2, a2, out, pre, persist) = self.forward(x)
        diff = out - y
        if w is None:
            loss = float(np.mean(diff * diff))
            d_out = (2.0 / diff.size) * diff
        else:
            wsum = float(np.sum(w)) + 1e-12
            loss = float(np.sum(w * diff * diff) / wsum)
            d_out = (2.0 / wsum) * w * diff
        d_raw = d_out * ((pre > 0.0) & (pre < 1.0))
        wt = self.weights
        gW3 = a2.T @ d_raw + weight_decay * wt["W3"]
        gb3 = d_raw.sum(axis=0)
        da2 = d_raw @ wt["W3"].T
        dz2 = da2 * (z2 > 0.0)
        gW2 = a1.T @ dz2 + weight_decay * wt["W2"]
        gb2 = dz2.sum(axis=0)
        da1 = dz2 @ wt["W2"].T
        dz1 = da1 * (z1 > 0.0)
        gW1 = x.T @ dz1 + weight_decay * wt["W1"]
        gb1 = dz1.sum(axis=0)
        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
        norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
        if norm > 5.0:
            s = 5.0 / (norm + 1e-12)
            for k in grads:
                grads[k] = grads[k] * s
        return loss, grads

    def to_dict(self):
        return {k: v.astype(np.float32) for k, v in self.weights.items()}

    @classmethod
    def from_dict(cls, d, hidden=DEFAULT_HIDDEN):
        w = {k: np.asarray(d[k], np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        if w["W1"].shape[0] != IN_DIM:
            raise ValueError("checkpoint input dim %s != %s" % (w["W1"].shape[0], IN_DIM))
        return cls(weights=w, hidden=hidden)


class Adam:
    def __init__(self, weights, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = float(lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in weights.items()}
        self.v = {k: np.zeros_like(v) for k, v in weights.items()}

    def step(self, weights, grads):
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for k in weights:
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mhat = self.m[k] / (1.0 - b1 ** self.t)
            vhat = self.v[k] / (1.0 - b2 ** self.t)
            weights[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def save_weights(path, model, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = model.to_dict()
    if metadata is not None:
        arrays["metadata_json"] = np.array(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")))
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_weights(path):
    z = np.load(path, allow_pickle=False)
    w = {k: np.asarray(z[k], np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    meta = {}
    if "metadata_json" in z.files:
        try:
            meta = json.loads(str(z["metadata_json"]))
        except Exception:  # noqa: BLE001
            meta = {}
    return MultiLeadMLP(weights=w), meta


def init_from_legacy(path, seed=DEFAULT_SEED):
    """Warm start from the legacy +5 checkpoint (786->48->32->256).

    First 786 input rows (768 radar + 18 RV) are copied; the 51 new context
    rows (RV mask + orography + time + NWP values/masks) start small random.
    Both hidden layers are copied and the +5 head is replicated on all 12 leads
    (the model starts as the legacy +5 predictor applied at every lead and
    learns lead-specific residual corrections).
    """
    z = np.load(path, allow_pickle=False)
    old = {k: np.asarray(z[k], np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    if old["W1"].shape[0] != 786:
        raise ValueError("legacy checkpoint input dim %s != 786" % (old["W1"].shape[0],))
    h1, h2 = old["W1"].shape[1], old["W2"].shape[1]
    rng = np.random.default_rng(int(seed))
    w1 = np.zeros((IN_DIM, h1), np.float32)
    w1[:786] = old["W1"]
    w1[786:] = (rng.standard_normal((IN_DIM - 786, h1)) * 0.005).astype(np.float32)
    w3 = np.concatenate([old["W3"]] * N_LEADS, axis=1)
    b3 = np.concatenate([old["b3"]] * N_LEADS, axis=0)
    w = {
        "W1": w1, "b1": old["b1"].copy(),
        "W2": old["W2"].copy(), "b2": old["b2"].copy(),
        "W3": w3, "b3": b3,
    }
    return MultiLeadMLP(weights=w, hidden=(h1, h2))


def train_epochs(model, patches_q, y_q, ctx, epochs, lr=1e-3, batch_size=32, seed=DEFAULT_SEED,
                 lead_weights=None, pixel_alpha=DEFAULT_PIXEL_ALPHA, strong_q=STRONG_Q, log=None):
    """Train on (patches_q (N,3,16,16), y_q (N,12,16,16), ctx (N,CTX_DIM))."""
    n = len(patches_q)
    if n == 0:
        return []
    x = F.make_x(patches_q, ctx)
    y = np.asarray(y_q, np.float32).reshape(n, -1) / 255.0
    if lead_weights is None:
        lead_weights = _default_lead_weights()
    lw = np.asarray(lead_weights, np.float32)[None, :, None]  # (1,12,1)
    strong = (np.asarray(y_q).reshape(n, N_LEADS, OUT_PER_LEAD) > float(strong_q)).astype(np.float32)
    w = (lw * (1.0 + float(pixel_alpha) * strong)).reshape(n, -1).astype(np.float32)
    rng = np.random.default_rng(int(seed))
    opt = Adam(model.weights, lr=lr)
    bs = min(int(batch_size), n)
    losses = []
    for ep in range(int(epochs)):
        order = rng.permutation(n)
        total, nb = 0.0, 0
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            loss, grads = model.loss_and_grads(x[idx], y[idx], w[idx])
            opt.step(model.weights, grads)
            total += loss * len(idx)
            nb += len(idx)
        ep_loss = total / max(1, nb)
        losses.append(round(float(ep_loss), 6))
        if log:
            log("  epoch %d/%d loss=%.6f" % (ep + 1, epochs, ep_loss))
    return losses


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def bootstrap_delta_by_day(m_err2, p_err2, days, seed=DEFAULT_SEED, n_boot=5000):
    """Paired bootstrap by day of delta = persistence MSE - model MSE (q^2)."""
    m_err2 = np.asarray(m_err2, np.float64)
    p_err2 = np.asarray(p_err2, np.float64)
    days = np.asarray(days)
    uniq = sorted(set(days.tolist()))
    if not uniq:
        return {"n_days": 0, "delta_mse_q": None, "ci90": None, "ci95": None, "std_q": None}
    m_days = np.asarray([float(m_err2[days == d].mean()) for d in uniq])
    p_days = np.asarray([float(p_err2[days == d].mean()) for d in uniq])
    point = float(p_days.mean() - m_days.mean())
    scale = 255.0 ** 2
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(uniq), size=(int(n_boot), len(uniq)))
    d_boot = p_days[idx].mean(axis=1) - m_days[idx].mean(axis=1)
    return {
        "n_days": int(len(uniq)),
        "delta_mse_q": round(point * scale, 4),
        "ci90": [round(float(np.quantile(d_boot, 0.05)) * scale, 4),
                 round(float(np.quantile(d_boot, 0.95)) * scale, 4)],
        "ci95": [round(float(np.quantile(d_boot, 0.025)) * scale, 4),
                 round(float(np.quantile(d_boot, 0.975)) * scale, 4)],
        "std_q": round(float(np.std(p_days - m_days, ddof=1)) * scale, 4) if len(uniq) > 1 else None,
    }


def _day_metrics_from_errors(m_err2, p_err2, days):
    """m_err2/p_err2: (N, n_leads) per-sample q^2 MSE. Returns per-lead aggregate."""
    days = np.asarray(days)
    uniq = sorted(set(days.tolist()))
    out = []
    for li, lead in enumerate(LEADS):
        me = m_err2[:, li]
        pe = p_err2[:, li]
        mse_m = float(me.mean())
        mse_p = float(pe.mean())
        boot = bootstrap_delta_by_day(me, pe, days)
        out.append({
            "lead_min": int(lead),
            "n": int(len(me)),
            "n_days": int(len(uniq)),
            "mse_model_q": round(mse_m, 4),
            "mse_persistence_q": round(mse_p, 4),
            "skill_vs_persistence": round(1.0 - mse_m / mse_p, 6) if mse_p > 0 else None,
            "delta_mse_q_bootstrap": boot,
        })
    return out


def evaluate_patches(model, patches_q, y_q, ctx, days):
    """Per-lead MSE / skill / day-bootstrap CI on patch samples."""
    if len(patches_q) == 0:
        return {"n": 0, "leads": []}
    x = F.make_x(patches_q, ctx)
    pred = model.predict(x).reshape(len(x), N_LEADS, OUT_PER_LEAD)
    y = np.asarray(y_q, np.float32).reshape(len(x), N_LEADS, OUT_PER_LEAD) / 255.0
    persist = np.repeat(np.asarray(patches_q[:, -1], np.float32).reshape(len(x), 1, OUT_PER_LEAD) / 255.0, N_LEADS, axis=1)
    m_err2 = ((pred - y) ** 2).mean(axis=2) * (255.0 ** 2)
    p_err2 = ((persist - y) ** 2).mean(axis=2) * (255.0 ** 2)
    leads = _day_metrics_from_errors(m_err2, p_err2, days)
    return {"n": int(len(x)), "n_days": int(len(set(np.asarray(days).tolist()))), "leads": leads}


def rollout_legacy(legacy_model, patches_q, steps=N_LEADS, rv_zeros=True):
    """Recursive rollout of the legacy +5 model: feed each prediction back.

    Returns predictions (N, steps, 256) normalised [0,1].
    """
    n = len(patches_q)
    window = np.asarray(patches_q, np.float32).reshape(n, N_IN, OUT_PER_LEAD).copy()  # q units
    rv = np.zeros((n, 18), np.float32) if rv_zeros else None
    preds = []
    for s in range(int(steps)):
        flat = window.reshape(n, -1) / 255.0
        x = np.concatenate([flat, rv], axis=1) if rv is not None else flat
        p = legacy_model.predict(x)  # (N,256) normalised
        preds.append(p)
        window = np.concatenate([window[:, 1:, :], (p * 255.0)[:, None, :]], axis=1)
    return np.stack(preds, axis=1)


def evaluate_rollout(legacy_model, patches_q, y_q, days):
    """Recursive rollout of the legacy +5 model vs persistence at every lead."""
    n = len(patches_q)
    if n == 0:
        return {"n": 0, "leads": []}
    pred = rollout_legacy(legacy_model, patches_q)
    y = np.asarray(y_q, np.float32).reshape(n, N_LEADS, OUT_PER_LEAD) / 255.0
    persist = np.repeat(np.asarray(patches_q[:, -1], np.float32).reshape(n, 1, OUT_PER_LEAD) / 255.0, N_LEADS, axis=1)
    m_err2 = ((pred - y) ** 2).mean(axis=2) * (255.0 ** 2)
    p_err2 = ((persist - y) ** 2).mean(axis=2) * (255.0 ** 2)
    return {"n": int(n), "n_days": int(len(set(np.asarray(days).tolist()))),
            "leads": _day_metrics_from_errors(m_err2, p_err2, days)}
