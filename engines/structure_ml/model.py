# -*- coding: utf-8 -*-
"""Small learned classifiers (numpy) for structure_ml: L2 logistic + 1-hidden MLP."""
import numpy as np


def sigmoid(z):
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X, y, lam=5.0, max_iter=100, tol=1e-8, w_init=None):
    """L2 logistic regression via damped Newton (bias unpenalised).

    Objective: sum(log(1+exp(z)) - y*z) + 0.5*lam*||w[1:]||^2.
    Returns parameter vector [bias, coef...].
    """
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    n, p = X.shape
    A = np.empty((n, p + 1), np.float64)
    A[:, 0] = 1.0
    A[:, 1:] = X
    reg = np.eye(p + 1) * float(lam)
    reg[0, 0] = 0.0
    if w_init is not None and len(w_init) == p + 1:
        w = np.asarray(w_init, np.float64).copy()
    else:
        w = np.zeros(p + 1, np.float64)
        rate = (y.sum() + 0.5) / (len(y) + 1.0)
        w[0] = np.log(rate / (1.0 - rate))

    def obj(wv):
        z = A @ wv
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(reg * (wv[:, None] * wv[None, :])))

    cur = obj(w)
    for _ in range(int(max_iter)):
        z = A @ w
        pr = sigmoid(z)
        grad = A.T @ (pr - y) + reg @ w
        if float(np.max(np.abs(grad))) < tol:
            break
        W = np.clip(pr * (1.0 - pr), 1e-9, None)
        H = (A * W[:, None]).T @ A + reg + 1e-8 * np.eye(p + 1)
        step = np.linalg.solve(H, grad)
        t = 1.0
        while t > 1e-6:
            wn = w - t * step
            val = obj(wn)
            if val <= cur - 1e-4 * t * float(np.dot(grad, step)):
                break
            t *= 0.5
        if t <= 1e-6:
            break
        w = wn
        cur = val
    return w


class MLPClassifier:
    """One hidden layer tanh MLP, sigmoid output, Adam full-batch."""

    def __init__(self, n_features, hidden=8, seed=20261230, weights=None):
        self.n_features = int(n_features)
        self.hidden = int(hidden)
        self.seed = int(seed)
        if weights is not None:
            self.W1 = np.asarray(weights["W1"], np.float64)
            self.b1 = np.asarray(weights["b1"], np.float64)
            self.W2 = np.asarray(weights["W2"], np.float64)
            self.b2 = np.asarray(weights["b2"], np.float64)
        else:
            rng = np.random.default_rng(self.seed)
            self.W1 = rng.standard_normal((self.n_features, self.hidden)) * np.sqrt(2.0 / (self.n_features + self.hidden))
            self.b1 = np.zeros(self.hidden)
            self.W2 = rng.standard_normal((self.hidden, 1)) * np.sqrt(1.0 / self.hidden)
            self.b2 = np.zeros(1)

    def predict_proba(self, X):
        X = np.asarray(X, np.float64)
        h = np.tanh(X @ self.W1 + self.b1)
        return sigmoid((h @ self.W2 + self.b2).ravel())

    def fit(self, X, y, epochs=80, lr=0.03, l2=1e-3, seed=None, verbose=False):
        X = np.asarray(X, np.float64)
        y = np.asarray(y, np.float64).reshape(-1, 1)
        n = len(X)
        params = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(val) for k, val in params.items()}
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        t = 0
        history = []
        for ep in range(int(epochs)):
            order = rng.permutation(n)
            Xb, yb = X[order], y[order]
            h_pre = Xb @ self.W1 + self.b1
            h = np.tanh(h_pre)
            out = sigmoid((h @ self.W2 + self.b2).ravel())
            loss = float(-np.mean(yb.ravel() * np.log(out + 1e-12) + (1 - yb.ravel()) * np.log(1 - out + 1e-12))
                         + 0.5 * l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2)))
            history.append(round(loss, 6))
            d_out = ((out.reshape(-1, 1) - yb) / n)
            gW2 = h.T @ d_out + l2 * self.W2
            gb2 = d_out.sum(axis=0)
            d_h = (d_out @ self.W2.T) * (1.0 - h * h)
            gW1 = Xb.T @ d_h + l2 * self.W1
            gb1 = d_h.sum(axis=0)
            grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
            t += 1
            for k in params:
                g = np.clip(grads[k], -5.0, 5.0)
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                mh = m[k] / (1.0 - 0.9 ** t)
                vh = v[k] / (1.0 - 0.999 ** t)
                params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            self.W1, self.b1, self.W2, self.b2 = params["W1"], params["b1"], params["W2"], params["b2"]
        return history

    def to_dict(self):
        return {
            "W1": [round(float(x), 7) for x in self.W1.ravel()],
            "b1": [round(float(x), 7) for x in self.b1.ravel()],
            "W2": [round(float(x), 7) for x in self.W2.ravel()],
            "b2": [round(float(x), 7) for x in self.b2.ravel()],
            "n_features": self.n_features,
            "hidden": self.hidden,
        }

    @classmethod
    def from_dict(cls, d):
        w = {
            "W1": np.asarray(d["W1"], np.float64).reshape(int(d["n_features"]), int(d["hidden"])),
            "b1": np.asarray(d["b1"], np.float64),
            "W2": np.asarray(d["W2"], np.float64).reshape(int(d["hidden"]), 1),
            "b2": np.asarray(d["b2"], np.float64).reshape(1),
        }
        return cls(int(d["n_features"]), int(d["hidden"]), weights=w)
