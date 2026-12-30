# -*- coding: utf-8 -*-
"""Numpy residual MLP for self-supervised patch nowcasting (real learned weights, CPU).

Architecture: input (3 * 16 * 16 patch pixels + 18 RainViewer context features)
 -> Linear(48) + ReLU -> Linear(32) + ReLU -> Linear(16 * 16) delta,
added to the persistence frame (last input patch) and clipped to [0, 1].
The residual skip starts the untrained network exactly at persistence and lets
gradient descent learn corrections (growth/decay/motion) from the data.
Loss: MSE against the next-frame quantised rain-rate patch (q/255).
Optimiser: Adam with weight decay + gradient norm clipping.
Checkpoints are plain .npz weight files so no deep-learning runtime is needed.
"""
import json
from pathlib import Path

import numpy as np

PATCH = 16
N_IN = 3
RV_DIM = 18
IN_DIM = N_IN * PATCH * PATCH + RV_DIM
OUT_DIM = PATCH * PATCH


def sigmoid(z):
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def init_weights(seed=20261230, hidden=(48, 32), in_dim=IN_DIM, out_dim=OUT_DIM):
    rng = np.random.default_rng(int(seed))
    h1, h2 = hidden
    w = {
        "W1": (rng.standard_normal((in_dim, h1)) * np.sqrt(2.0 / in_dim)).astype(np.float32),
        "b1": np.zeros(h1, np.float32),
        "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
        "b2": np.zeros(h2, np.float32),
        "W3": (rng.standard_normal((h2, out_dim)) * 0.01).astype(np.float32),
        "b3": np.zeros(out_dim, np.float32),
    }
    return w


class NowcastMLP:
    def __init__(self, weights=None, seed=20261230, hidden=(48, 32)):
        self.hidden = tuple(hidden)
        self.weights = weights if weights is not None else init_weights(seed=seed, hidden=self.hidden)

    @property
    def n_params(self):
        return int(sum(v.size for v in self.weights.values()))

    @staticmethod
    def persistence_slice(x):
        lo = (N_IN - 1) * PATCH * PATCH
        return x[:, lo:lo + OUT_DIM]

    def forward(self, x):
        w = self.weights
        z1 = x @ w["W1"] + w["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ w["W2"] + w["b2"]
        a2 = np.maximum(z2, 0.0)
        raw = a2 @ w["W3"] + w["b3"]
        pre = self.persistence_slice(x) + raw
        out = np.clip(pre, 0.0, 1.0)
        return out, (x, z1, a1, z2, a2, out, pre)

    def predict(self, x):
        out, _ = self.forward(x)
        return out

    def loss_and_grads(self, x, y_true, weight_decay=1e-5):
        out, (x, z1, a1, z2, a2, out, pre) = self.forward(x)
        b = x.shape[0]
        diff = out - y_true
        loss = float(np.mean(diff * diff))
        d_out = (2.0 / (b * OUT_DIM)) * diff
        # gradient of the clipped residual: zero where the clip is saturated
        d_raw = d_out * ((pre > 0.0) & (pre < 1.0))
        w = self.weights
        gW3 = a2.T @ d_raw + weight_decay * w["W3"]
        gb3 = d_raw.sum(axis=0)
        da2 = d_raw @ w["W3"].T
        dz2 = da2 * (z2 > 0.0)
        gW2 = a1.T @ dz2 + weight_decay * w["W2"]
        gb2 = dz2.sum(axis=0)
        da1 = dz2 @ w["W2"].T
        dz1 = da1 * (z1 > 0.0)
        gW1 = x.T @ dz1 + weight_decay * w["W1"]
        gb1 = dz1.sum(axis=0)
        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
        # global gradient norm clip
        norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
        if norm > 5.0:
            scale = 5.0 / (norm + 1e-12)
            for k in grads:
                grads[k] = grads[k] * scale
        return loss, grads

    def to_dict(self):
        return {k: v.astype(np.float32) for k, v in self.weights.items()}

    @classmethod
    def from_dict(cls, d, hidden=(48, 32)):
        w = {k: np.asarray(d[k], np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        if w["W1"].shape[0] != IN_DIM:
            raise ValueError("checkpoint input dim %s != %s" % (w["W1"].shape[0], IN_DIM))
        return cls(weights=w, hidden=hidden)


class Adam:
    def __init__(self, weights, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = float(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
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
    np.savez_compressed(path, **arrays)


def load_weights(path):
    z = np.load(path, allow_pickle=False)
    w = {k: np.asarray(z[k], np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    meta = {}
    if "metadata_json" in z.files:
        try:
            meta = json.loads(str(z["metadata_json"]))
        except Exception:
            meta = {}
    return NowcastMLP(weights=w), meta
