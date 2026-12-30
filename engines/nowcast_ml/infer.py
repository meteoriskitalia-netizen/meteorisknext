# -*- coding: utf-8 -*-
"""Engine A inference: learned patch nowcast for the latest live DPC VMI frames.

Fetches the latest 3 DPC VMI frames (5 min spacing), selects the strongest
16x16 px (1 km) blocks, joins the RainViewer context at the latest frame,
predicts the next +5 min patch and writes a compact JSON (no activation).
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.nowcast_ml import dpc  # noqa: E402
from engines.nowcast_ml.model import load_weights  # noqa: E402

RAIN_CLIP = dpc.RAIN_CLIP


def dequantize_rain(q):
    return np.expm1(np.asarray(q, np.float32) / 255.0 * np.log1p(RAIN_CLIP))


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_input_windows(grids, blocks, patch=dpc.PATCH):
    xs = []
    for by, bx in blocks:
        r0, c0 = by * patch, bx * patch
        xs.append(np.stack([g[r0:r0 + patch, c0:c0 + patch] for g in grids]))
    if not xs:
        return np.zeros((0, len(grids), patch, patch), np.uint8)
    return np.stack(xs).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Engine A nowcast ML inference")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--offline-frames", default=None,
                    help="optional .npy/.npz with uint8 frames (for tests)")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    out_path = Path(args.out) if args.out else root / "predictions" / "nowcast_ml" / "latest.json"
    ckpt = root / "models" / "nowcast_ml" / "latest.npz"
    meta_path = root / "models" / "nowcast_ml" / "latest.json"

    if not ckpt.exists():
        doc = {"schema": "meteorisk-nowcast-ml-prediction-v1", "status": "no_model",
               "active": False, "created_at": now_iso(), "reason": "checkpoint_missing"}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print("no model checkpoint; wrote", out_path)
        return 0

    model, ckpt_meta = load_weights(ckpt)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else ckpt_meta

    try:
        times_ms, grids, _ = dpc.fetch_recent_vmi(n=3, step_s=dpc.STEP_S)
        input_grids = grids[-3:]
        latest_ts_ms = int(times_ms[-1])
    except Exception as exc:
        doc = {"schema": "meteorisk-nowcast-ml-prediction-v1", "status": "no_input",
               "active": False, "created_at": now_iso(), "model_version": meta.get("model_version"),
               "error": repr(exc)}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print("input fetch failed:", repr(exc))
        return 0

    blocks = dpc.choose_blocks(input_grids[-1], k=args.k)
    X = extract_input_windows(input_grids, blocks)
    rv, rv_meta = dpc.rv_context_for_time(root, latest_ts_ms // 1000)
    patches = []
    if X.shape[0] > 0:
        rv_all = np.repeat(rv[None, :], X.shape[0], axis=0)
        x = np.concatenate([X.reshape(len(X), -1).astype(np.float32) / 255.0, rv_all], axis=1)
        pred = model.predict(x).reshape(len(X), dpc.PATCH, dpc.PATCH)
        for i, (by, bx) in enumerate(blocks):
            p = pred[i]
            last = X[i, -1].astype(np.float32) / 255.0
            p_rain = dequantize_rain(np.clip(np.round(p * 255.0), 0, 255))
            last_rain = dequantize_rain(X[i, -1])
            patches.append({
                "block": [int(by), int(bx)],
                "block_center_px": [int(by * dpc.PATCH + dpc.PATCH // 2), int(bx * dpc.PATCH + dpc.PATCH // 2)],
                "pred_mean_q": round(float(p.mean()) * 255.0, 2),
                "pred_max_q": round(float(p.max()) * 255.0, 2),
                "pred_mean_mmh_approx": round(float(p_rain.mean()), 3),
                "pred_max_mmh_approx": round(float(p_rain.max()), 3),
                "persistence_mean_mmh_approx": round(float(last_rain.mean()), 3),
                "persistence_max_mmh_approx": round(float(last_rain.max()), 3),
                "mae_vs_persistence_q": round(float(np.abs(p - last).mean()) * 255.0, 2),
            })
    valid_ms = latest_ts_ms + dpc.STEP_S * 1000
    doc = {
        "schema": "meteorisk-nowcast-ml-prediction-v1",
        "engine": "nowcast_ml",
        "status": "shadow_prediction",
        "active": False,
        "created_at": now_iso(),
        "model_version": meta.get("model_version"),
        "lead_min": dpc.LEAD_MIN,
        "latest_input_iso": dpc.iso_ms(latest_ts_ms),
        "valid_time_iso": dpc.iso_ms(valid_ms),
        "input_times_iso": [dpc.iso_ms(t) for t in times_ms[-3:]],
        "source": "dpc_vmi_public+rainviewer_context",
        "rv_context": rv_meta,
        "blocks": patches,
        "grid_note": "predizioni su patch 16x16 px a 1 km (16 km); non e' un campo nazionale completo",
        "label": "previsione sperimentale appresa (nowcast_ml) - NON attiva in MeteoRisk-Light-v2",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out_path, "patches", len(patches), "model", meta.get("model_version"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
