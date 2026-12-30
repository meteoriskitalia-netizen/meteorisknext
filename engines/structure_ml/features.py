# -*- coding: utf-8 -*-
"""Feature extraction and metrics for the structure_ml cells (12 scalar 2D features)."""
import math

import numpy as np

FEATURE_NAMES = [
    "log_area", "maxZ", "meanZ", "p95Z", "log1p_a45", "frac45",
    "grad95", "texture", "compactness", "eccentricity", "log_major", "range_km",
]


def feature_vector(row):
    a = float(row["area_km2"])
    return [
        math.log(max(a, 1.0)),
        float(row["max_dbz"]),
        float(row["mean_dbz"]),
        float(row["p95_dbz"]),
        math.log1p(float(row["area45_km2"]) * 4.0),
        float(row["frac45"]),
        float(row["grad95_dbz_km"]),
        float(row["texture_dbz"]),
        float(row["compactness"]),
        float(row["eccentricity"]),
        math.log(max(float(row["major_km"]), 1.0)),
        float(row["range_km"]),
    ]


def matrix(rows):
    X = np.asarray([feature_vector(r) for r in rows], np.float64)
    y = np.asarray([int(r["label"]) for r in rows], np.int64)
    return X, y


def standardize_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return mu, sd


def roc_auc(y, score):
    y = np.asarray(y, np.int64)
    score = np.asarray(score, np.float64)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    sp = score[order]
    ranks = np.empty(len(score), np.float64)
    i = 0
    r = 1.0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (r + (r + (j - i))) / 2.0
        r += (j - i + 1)
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(y, score):
    y = np.asarray(y, np.int64)
    score = np.asarray(score, np.float64)
    n1 = int((y == 1).sum())
    if n1 == 0:
        return None
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    ss = score[order]
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    while i < len(ys):
        j = i
        while j + 1 < len(ys) and ss[j + 1] == ss[i]:
            j += 1
        block = ys[i:j + 1]
        tp += int((block == 1).sum())
        fp += int((block == 0).sum())
        recall = tp / n1
        precision = tp / max(1, tp + fp)
        if recall > prev_recall:
            ap += (recall - prev_recall) * precision
            prev_recall = recall
        i = j + 1
    return float(ap)


def brier_score(y, p):
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    return float(np.mean((p - y) ** 2)) if len(y) else None


def ece_score(y, p, bins=5):
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    if len(y) == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for k in range(bins):
        lo, hi = edges[k], edges[k + 1]
        m = (p >= lo) & (p < hi if k < bins - 1 else p <= hi)
        if m.any():
            ece += abs(float(p[m].mean()) - float(y[m].mean())) * float(m.sum()) / len(y)
    return float(ece)


def reliability_table(y, p, bins=5):
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = []
    for k in range(bins):
        lo, hi = edges[k], edges[k + 1]
        m = (p >= lo) & (p < hi if k < bins - 1 else p <= hi)
        if m.any():
            out.append({"bin": "%.1f-%.1f" % (lo, hi), "n": int(m.sum()),
                        "p_mean": round(float(p[m].mean()), 5),
                        "obs_freq": round(float(y[m].mean()), 5)})
    return out
