#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interactive static generator for the meteorisknext results page (GitHub Pages).

Reads metrics/, models/, data/ and predictions/ and writes:
  - index.html  (self-contained: inline CSS + inline JS + embedded JSON data, no CDN)
  - data.json   (the same extracted data, machine readable)

Only the Python standard library is used. Missing, empty or malformed files are
tolerated: the page renders what is available and shows "n.d." / empty states.

Usage:
  python site/build.py [--root <repo-root>] [--out <output-dir>]

Defaults: --root is the parent of this file's directory; --out is <root>/site.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import json
import math
import re
import sys
from pathlib import Path

SCHEMA = "meteorisknext-pages-v2"
REPO_SLUG = "meteoriskitalia-netizen/meteorisknext"
REPO_URL = "https://github.com/" + REPO_SLUG
V2_URL = "https://github.com/meteoriskitalia-netizen/MeteoRisk-Light-v2"
V2_SITE = "https://meteoriskitalia-netizen.github.io/MeteoRisk-Light-v2/"
RAINVIEWER_URL = "https://www.rainviewer.com/"
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = Path(__file__).resolve().parent

GATE_LABELS = {
    "n_val_ge_100": "n >= 100",
    "skill_ge_0": "skill >= 0",
    "relative_skill_ge_2pct": "skill >= 2%",
    "delta_ci90_low_gt_0": "IC90 delta MSE > 0",
    "folds_with_ge10_positives_ge_2": ">=2 fold con >=10 positivi",
    "candidate_roc_auc_gt_max_dbz": "ROC-AUC > max_dbz",
    "candidate_pr_auc_gt_max_dbz": "PR-AUC > max_dbz",
    "calibration_ece_le_0.10": "ECE <= 0,10",
}

LIMITS = [
    "Dati invernali (dicembre 2026) e campioni piccoli: i risultati non sono rappresentativi "
    "della stagione convettiva.",
    "Motore A (nowcast_ml): validazione su 16 giorni del seed (288 patch 16x16 km, non un campo "
    "nazionale); conversione VMI dBZ -> mm/h approssimata (Marshall-Palmer); RainViewer non "
    "retrocoperto nel seed (zeri in training). Gate superato = candidato revisionabile, non attivazione.",
    "Motore A - viewer: i campioni sono output reali del checkpoint committato (4 patch/giorno seed "
    "di validazione, fino a 8/giorno live, selezione equispaziata). La persistenza coincide con "
    "l'ultimo frame di input (skip residuale del modello): i due pannelli mostrano lo stesso frame.",
    "Motore B (structure_ml): 6 eventi / 6 positivi = demo di pipeline, non evidenza statistica; "
    "logistic non batte la baseline max_dbz; Teacher Doppler non addestrato (cold); recorder ORD 24 h "
    "non implementato. Le probabilita per cella sono out-of-fold leave-one-event-out; lo slider di "
    "soglia e la matrice di confusione sono esplorativi, non una soglia operativa calibrata.",
    "Recorder RainViewer: l'API pubblica espone solo ~2 h di storico (accumulo dal 2026-12-30); uso di "
    "ricerca non commerciale con attribuzione obbligatoria. Il recorder DWD salva solo le celle estratte "
    "in data/structure_ml/events/YYYY-MM.jsonl, non i volumi HDF5.",
    "Nessun modello e' attivo in MeteoRisk-Light-v2: active e' sempre false; l'attivazione sarebbe un "
    "passo manuale, esplicito e reversibile con fallback.",
    "Pagina interattiva generata da site/build.py (solo Python stdlib; CSS e JS inline, nessuna CDN, "
    "nessuna richiesta esterna). I dati vengono da metrics/, models/, data/ e predictions/; se un file "
    "manca la sezione mostra n.d. o uno stato vuoto.",
]


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------

def esc(value):
    return html.escape("" if value is None else str(value), quote=True)


def read_json(path):
    try:
        txt = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return None
    if not txt.strip():
        return None
    try:
        return json.loads(txt)
    except ValueError:
        return None


def read_jsonl(path):
    rows = []
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except ValueError:
                    continue
                if isinstance(doc, dict):
                    rows.append(doc)
    except OSError:
        pass
    return rows


def as_float(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        try:
            f = float(value.strip().replace(",", "."))
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def as_int(value):
    f = as_float(value)
    if f is None:
        return None
    try:
        return int(round(f))
    except (ValueError, OverflowError):
        return None


def parse_iso(value):
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    s = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    d = None
    try:
        d = dt.datetime.fromisoformat(s)
    except ValueError:
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?", raw)
        if m:
            try:
                d = dt.datetime(*(int(g) if g else 0 for g in m.groups()))
            except ValueError:
                d = None
    if d is None:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d.astimezone(dt.timezone.utc)


def parse_stamp(stamp):
    m = re.match(r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z?$", str(stamp or ""))
    if not m:
        return None
    try:
        return dt.datetime(*(int(g) for g in m.groups()), tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def iso_z(d):
    if d is None:
        return None
    if isinstance(d, str):
        d = parse_iso(d)
        if d is None:
            return None
    return d.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt_dt(d, with_time=True):
    if isinstance(d, str):
        d = parse_iso(d)
    if d is None:
        return "n.d."
    return d.strftime("%Y-%m-%d %H:%M UTC" if with_time else "%Y-%m-%d")


def fmt_num(value, nd=2, sign=False):
    f = as_float(value)
    if f is None:
        return "n.d."
    if abs(f) < 0.5 * (10 ** -nd):
        f = 0.0
    s = "{:,.{}f}".format(abs(f), nd)
    s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    if f < 0:
        s = "-" + s
    elif sign and f > 0:
        s = "+" + s
    return s


def fmt_int(value):
    f = as_float(value)
    if f is None:
        return "n.d."
    return "{:,}".format(int(round(f))).replace(",", ".")


def fmt_bytes(value):
    f = as_float(value)
    if f is None:
        return "n.d."
    if f < 1024:
        return "%d B" % int(f)
    if f < 1024 * 1024:
        return "%s KB" % fmt_num(f / 1024.0, 1)
    return "%s MB" % fmt_num(f / (1024.0 * 1024.0), 2)


def _short_date(date_str):
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", str(date_str or ""))
    if not m:
        return str(date_str or "")
    return "%s/%s" % (m.group(3), m.group(2))


def _is_positive_label(label):
    if label is True:
        return True
    if isinstance(label, (int, float)) and not isinstance(label, bool):
        return label == 1
    if isinstance(label, str):
        return label.strip().lower() in ("1", "true", "yes")
    return False


def _valid_grid_b64(value):
    if not isinstance(value, str) or not value:
        return False
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=False)
    except Exception:
        return False
    return len(raw) == 256


# ---------------------------------------------------------------------------
# extraction: Engine A (nowcast_ml)
# ---------------------------------------------------------------------------

def _record_time(doc):
    d = parse_iso(doc.get("created_at"))
    if d:
        return d
    mv = str(doc.get("model_version") or "")
    m = re.search(r"(\d{8}T\d{6}Z)", mv)
    if m:
        d = parse_stamp(m.group(1))
        if d:
            return d
    return parse_stamp(doc.get("_stamp") or "")


def _load_engine_history(root, engine):
    base = root / "metrics" / engine
    docs = []
    seen = set()

    def add(doc, stamp_hint=None):
        if not isinstance(doc, dict) or not doc:
            return
        key = doc.get("model_version") or doc.get("created_at") or stamp_hint
        if key in seen:
            return
        seen.add(key)
        item = dict(doc)
        if stamp_hint and not item.get("_stamp"):
            item["_stamp"] = stamp_hint
        docs.append(item)

    hist = base / "history"
    if hist.is_dir():
        for p in sorted(hist.glob("*.json")):
            doc = read_json(p)
            if isinstance(doc, dict):
                add(doc, p.stem)
    add(read_json(base / "latest.json"), "latest")
    return docs, bool(hist.is_dir())


def _nowcast_from_summary(summary):
    if not isinstance(summary, dict):
        return None
    n = summary.get("nowcast_ml")
    if not isinstance(n, dict):
        return None
    return {
        "model_version": n.get("model_version"),
        "status": n.get("status"),
        "active": n.get("active", False),
        "warm_start": n.get("warm_start"),
        "validation": n.get("validation") if isinstance(n.get("validation"), dict) else {},
        "gate": n.get("gate") if isinstance(n.get("gate"), dict) else {"passed": n.get("gate_passed")},
        "gate_passed": n.get("gate_passed"),
        "created_at": summary.get("generated_at"),
        "_stamp": "fallback-summary",
        "_fallback": True,
    }


def _nowcast_run(doc):
    t = _record_time(doc)
    val = doc.get("validation") if isinstance(doc.get("validation"), dict) else {}
    live = doc.get("live_after_update_diagnostic")
    if not isinstance(live, dict) or not live:
        live = doc.get("live_before_update") if isinstance(doc.get("live_before_update"), dict) else {}
    gate = doc.get("gate") if isinstance(doc.get("gate"), dict) else {}
    dataset = doc.get("dataset") if isinstance(doc.get("dataset"), dict) else {}
    delta = val.get("delta_mse_q_bootstrap") if isinstance(val.get("delta_mse_q_bootstrap"), dict) else {}
    ci90 = delta.get("ci90") if isinstance(delta.get("ci90"), list) else [None, None]
    checks = gate.get("checks") if isinstance(gate.get("checks"), dict) else {}
    reasons = gate.get("reasons") if isinstance(gate.get("reasons"), list) else []
    gate_passed = gate.get("passed") if isinstance(gate.get("passed"), bool) else None
    if gate_passed is None and isinstance(doc.get("gate_passed"), bool):
        gate_passed = doc["gate_passed"]
    active = doc.get("active") if isinstance(doc.get("active"), bool) else False
    status = doc.get("status") or ("shadow_candidate" if gate_passed else ("shadow" if gate_passed is not None else "n.d."))
    return {
        "date": t.strftime("%Y-%m-%d") if t else "n.d.",
        "time_hm": t.strftime("%H:%M") if t else "n.d.",
        "created_at": iso_z(t),
        "model_version": doc.get("model_version") or "n.d.",
        "warm_start": doc.get("warm_start") if isinstance(doc.get("warm_start"), bool) else None,
        "training_mode": doc.get("training_mode"),
        "val_n": as_int(val.get("n")),
        "val_days": as_int(val.get("n_days")),
        "mse_model": as_float(val.get("mse_model_q")),
        "mse_persist": as_float(val.get("mse_persistence_q")),
        "mae_model": as_float(val.get("mae_model_q")),
        "mae_persist": as_float(val.get("mae_persistence_q")),
        "skill": as_float(val.get("skill_vs_persistence")),
        "delta_ci90_low": as_float(ci90[0]) if len(ci90) > 0 else None,
        "delta_ci90_high": as_float(ci90[1]) if len(ci90) > 1 else None,
        "live_n": as_int(live.get("n")),
        "live_days": as_int(live.get("n_days")),
        "live_skill": as_float(live.get("skill_vs_persistence")),
        "live_batches_dataset": as_int(dataset.get("live_batches")),
        "live_samples_dataset": as_int(dataset.get("live_samples")),
        "gate_passed": gate_passed,
        "gate_status": gate.get("status"),
        "gate_spec": gate.get("spec"),
        "gate_note": gate.get("note"),
        "gate_reasons": [str(r) for r in reasons if r is not None],
        "gate_checks": {str(k): (v if isinstance(v, bool) else None) for k, v in checks.items()},
        "status": status,
        "active": active,
        "note": doc.get("note"),
        "fallback": bool(doc.get("_fallback")),
    }


def _nowcast_live_by_day(root):
    out = {}
    live_dir = root / "data" / "nowcast_ml" / "live"
    if live_dir.is_dir():
        for p in sorted(live_dir.glob("*.jsonl")):
            for row in read_jsonl(p):
                t = parse_iso(row.get("target_time_iso"))
                if t is None:
                    ms = as_float(row.get("target_time_ms"))
                    if ms is not None:
                        try:
                            t = dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc)
                        except (OverflowError, OSError, ValueError):
                            t = None
                day = t.strftime("%Y-%m-%d") if t else p.stem
                slot = out.setdefault(day, {"batches": 0, "patches": 0})
                slot["batches"] += 1
                n = as_int(row.get("n"))
                if n is None and isinstance(row.get("blocks"), list):
                    n = len(row["blocks"])
                slot["patches"] += max(0, n or 0)
    return out


def _clean_nowcast_samples(doc):
    empty = {"available": False, "schema": None, "model_version": None, "created_at": None,
             "lead_min": None, "patch_px": 16, "grid_encoding": None, "note": None,
             "n_samples": 0, "samples": [], "val_days": [], "live_days": []}
    if not isinstance(doc, dict):
        return empty
    samples = []
    for s in doc.get("samples") or []:
        if not isinstance(s, dict):
            continue
        if not all(_valid_grid_b64(s.get(k)) for k in ("input_q_b64", "pred_q_b64", "obs_q_b64", "persist_q_b64")):
            continue
        block = s.get("block")
        block = [as_int(block[0]), as_int(block[1])] if isinstance(block, list) and len(block) == 2 else None
        samples.append({
            "id": str(s.get("id") or "sample-%d" % len(samples)),
            "source": str(s.get("source") or ""),
            "split": str(s.get("split") or ""),
            "day": str(s.get("day") or ""),
            "target_time_iso": iso_z(s.get("target_time_iso")) if s.get("target_time_iso") else None,
            "block": block,
            "input_q_b64": s["input_q_b64"],
            "persist_q_b64": s["persist_q_b64"],
            "pred_q_b64": s["pred_q_b64"],
            "obs_q_b64": s["obs_q_b64"],
            "mse_model_q": as_float(s.get("mse_model_q")),
            "mse_persist_q": as_float(s.get("mse_persist_q")),
            "skill_vs_persistence": as_float(s.get("skill_vs_persistence")),
            "obs_mean_q": as_float(s.get("obs_mean_q")),
            "pred_mean_q": as_float(s.get("pred_mean_q")),
            "persist_mean_q": as_float(s.get("persist_mean_q")),
        })
    days = []
    for key in ("val_days", "live_days"):
        for d in doc.get(key) or []:
            if not isinstance(d, dict) or not d.get("day"):
                continue
            days.append({
                "day": str(d.get("day")),
                "source": str(d.get("source") or ("seed_val" if key == "val_days" else "live")),
                "n": as_int(d.get("n")),
                "n_selected": as_int(d.get("n_selected")),
                "mse_model_q": as_float(d.get("mse_model_q")),
                "mse_persist_q": as_float(d.get("mse_persist_q")),
                "skill_vs_persistence": as_float(d.get("skill_vs_persistence")),
            })
    return {
        "available": bool(samples),
        "schema": doc.get("schema"),
        "model_version": doc.get("model_version"),
        "created_at": iso_z(doc.get("created_at")) if doc.get("created_at") else None,
        "lead_min": as_int(doc.get("lead_min")),
        "patch_px": as_int(doc.get("patch_px")) or 16,
        "grid_encoding": doc.get("grid_encoding"),
        "note": doc.get("note"),
        "n_samples": len(samples),
        "samples": samples,
        "val_days": [d for d in days if d["source"] == "seed_val"],
        "live_days": [d for d in days if d["source"] == "live"],
    }


def _clean_latest_prediction(doc):
    if not isinstance(doc, dict) or not doc:
        return {"available": False, "blocks": []}
    blocks = []
    for b in doc.get("blocks") or []:
        if not isinstance(b, dict):
            continue
        blocks.append({
            "block": b.get("block") if isinstance(b.get("block"), list) else None,
            "block_center_px": b.get("block_center_px") if isinstance(b.get("block_center_px"), list) else None,
            "pred_mean_q": as_float(b.get("pred_mean_q")),
            "pred_max_q": as_float(b.get("pred_max_q")),
            "pred_mean_mmh_approx": as_float(b.get("pred_mean_mmh_approx")),
            "pred_max_mmh_approx": as_float(b.get("pred_max_mmh_approx")),
            "persistence_mean_mmh_approx": as_float(b.get("persistence_mean_mmh_approx")),
            "persistence_max_mmh_approx": as_float(b.get("persistence_max_mmh_approx")),
            "mae_vs_persistence_q": as_float(b.get("mae_vs_persistence_q")),
        })
    return {
        "available": bool(doc),
        "status": doc.get("status"),
        "model_version": doc.get("model_version"),
        "created_at": iso_z(doc.get("created_at")) if doc.get("created_at") else None,
        "latest_input_iso": iso_z(doc.get("latest_input_iso")) if doc.get("latest_input_iso") else None,
        "valid_time_iso": iso_z(doc.get("valid_time_iso")) if doc.get("valid_time_iso") else None,
        "rv_context": doc.get("rv_context") if isinstance(doc.get("rv_context"), dict) else None,
        "blocks": blocks,
        "grid_note": doc.get("grid_note"),
    }


def extract_nowcast(root, summary_doc):
    docs, _ = _load_engine_history(root, "nowcast_ml")
    if not docs:
        for cand in (
            _nowcast_from_summary(summary_doc),
            read_json(root / "models" / "nowcast_ml" / "latest.json"),
        ):
            if isinstance(cand, dict):
                item = dict(cand)
                item["_fallback"] = True
                item.setdefault("_stamp", "fallback")
                docs = [item]
                break
    runs = [_nowcast_run(d) for d in docs]
    runs.sort(key=lambda r: (r.get("created_at") or "", r.get("model_version") or ""))
    live_by_day = _nowcast_live_by_day(root)

    by_day = {}
    for r in runs:
        by_day.setdefault(r["date"], []).append(r)

    rows = []
    for date, day_runs in by_day.items():
        latest = dict(day_runs[-1])
        lb = live_by_day.get(date, {})
        latest["runs_that_day"] = len(day_runs)
        latest["live_batches_day"] = lb.get("batches")
        latest["live_patches_day"] = lb.get("patches")
        rows.append(latest)
    rows.sort(key=lambda r: r["date"], reverse=True)

    chrono = sorted(rows, key=lambda r: r["date"])
    chart = [
        {"date": r["date"], "skill_pct": r["skill"] * 100.0}
        for r in chrono
        if r.get("skill") is not None
    ]
    samples = _clean_nowcast_samples(read_json(root / "predictions" / "nowcast_ml" / "samples.json"))
    val_chart = [
        {
            "date": d["day"],
            "skill_pct": d["skill_vs_persistence"] * 100.0,
            "mse_model": d.get("mse_model_q"),
            "mse_persist": d.get("mse_persist_q"),
            "n": d.get("n"),
        }
        for d in sorted(samples.get("val_days") or [], key=lambda x: x["day"])
        if d.get("skill_vs_persistence") is not None
    ]
    live_chart = [
        {
            "date": d["day"],
            "skill_pct": d["skill_vs_persistence"] * 100.0,
            "mse_model": d.get("mse_model_q"),
            "mse_persist": d.get("mse_persist_q"),
            "n": d.get("n"),
        }
        for d in sorted(samples.get("live_days") or [], key=lambda x: x["day"])
        if d.get("skill_vs_persistence") is not None
    ]
    latest_run = runs[-1] if runs else None
    return {
        "rows": rows,
        "chart": chart,
        "samples": samples,
        "val_chart": val_chart,
        "live_chart": live_chart,
        "latest_prediction": _clean_latest_prediction(read_json(root / "predictions" / "nowcast_ml" / "latest.json")),
        "summary": {
            "available": bool(runs),
            "fallback": bool(runs) and all(r.get("fallback") for r in runs),
            "latest": latest_run,
            "runs_total": len(runs),
            "days": len(rows),
            "live_batches_total": sum(v["batches"] for v in live_by_day.values()),
            "live_patches_total": sum(v["patches"] for v in live_by_day.values()),
            "samples_available": samples["available"],
            "samples_n": samples["n_samples"],
        },
    }


# ---------------------------------------------------------------------------
# extraction: Engine B (structure_ml)
# ---------------------------------------------------------------------------

def _structure_from_summary(summary):
    if not isinstance(summary, dict):
        return None
    s = summary.get("structure_ml")
    if not isinstance(s, dict):
        return None
    loeo = s.get("loeo") if isinstance(s.get("loeo"), dict) else {}
    auc_log = as_float(loeo.get("logistic_roc_auc"))
    auc_base = as_float(loeo.get("baseline_max_dbz_roc_auc"))
    delta = (auc_log - auc_base) if (auc_log is not None and auc_base is not None) else None
    return {
        "model_version": s.get("model_version"),
        "state": s.get("state"),
        "active": s.get("active", False),
        "warm_start": s.get("warm_start"),
        "created_at": summary.get("generated_at"),
        "dataset": {"n_cells": loeo.get("n"), "n_positives": loeo.get("positives")},
        "validation": {
            "n_folds": None,
            "folds_with_ge10_positives": loeo.get("folds_with_ge10_positives"),
            "pooled": {
                "n": loeo.get("n"),
                "positives": loeo.get("positives"),
                "logistic": {"roc_auc": loeo.get("logistic_roc_auc")},
                "mlp": {"roc_auc": loeo.get("mlp_roc_auc")},
                "baseline_max_dbz": {"roc_auc": loeo.get("baseline_max_dbz_roc_auc")},
                "best_candidate": loeo.get("best_candidate"),
                "delta_vs_max_dbz": delta,
            },
        },
        "gate": s.get("gate") if isinstance(s.get("gate"), dict) else {"passed": s.get("gate_passed")},
        "teacher_state": s.get("teacher_state"),
        "_stamp": "fallback-summary",
        "_fallback": True,
    }


def _structure_run(doc, teacher_fallback=None):
    t = _record_time(doc)
    dataset = doc.get("dataset") if isinstance(doc.get("dataset"), dict) else {}
    validation = doc.get("validation") if isinstance(doc.get("validation"), dict) else {}
    pooled = validation.get("pooled") if isinstance(validation.get("pooled"), dict) else {}
    logistic = pooled.get("logistic") if isinstance(pooled.get("logistic"), dict) else {}
    mlp = pooled.get("mlp") if isinstance(pooled.get("mlp"), dict) else {}
    baseline = pooled.get("baseline_max_dbz") if isinstance(pooled.get("baseline_max_dbz"), dict) else {}
    gate = doc.get("gate") if isinstance(doc.get("gate"), dict) else {}
    checks = gate.get("checks") if isinstance(gate.get("checks"), dict) else {}
    reasons = gate.get("reasons") if isinstance(gate.get("reasons"), list) else []
    gate_passed = gate.get("passed") if isinstance(gate.get("passed"), bool) else None
    if gate_passed is None and isinstance(doc.get("gate_passed"), bool):
        gate_passed = doc["gate_passed"]
    active = doc.get("active") if isinstance(doc.get("active"), bool) else False
    dataset_days = dataset.get("days") if isinstance(dataset.get("days"), list) else []
    return {
        "date": t.strftime("%Y-%m-%d") if t else "n.d.",
        "time_hm": t.strftime("%H:%M") if t else "n.d.",
        "created_at": iso_z(t),
        "model_version": doc.get("model_version") or "n.d.",
        "state": doc.get("state") or doc.get("status") or "n.d.",
        "active": active,
        "warm_start": doc.get("warm_start") if isinstance(doc.get("warm_start"), bool) else None,
        "n_cells": as_int(dataset.get("n_cells", pooled.get("n"))),
        "n_positives": as_int(dataset.get("n_positives", pooled.get("positives"))),
        "n_events": as_int(dataset.get("n_events")),
        "dataset_days": [str(d) for d in dataset_days],
        "auc_logistic": as_float(logistic.get("roc_auc")),
        "pr_auc_logistic": as_float(logistic.get("pr_auc")),
        "ece_logistic": as_float(logistic.get("ece_5bin")),
        "brier_logistic": as_float(logistic.get("brier")),
        "auc_mlp": as_float(mlp.get("roc_auc")),
        "pr_auc_mlp": as_float(mlp.get("pr_auc")),
        "auc_baseline": as_float(baseline.get("roc_auc")),
        "pr_auc_baseline": as_float(baseline.get("pr_auc")),
        "best_candidate": pooled.get("best_candidate"),
        "delta_vs_max_dbz": as_float(pooled.get("delta_vs_max_dbz")),
        "n_folds": as_int(validation.get("n_folds")),
        "folds_ge10": as_int(validation.get("folds_with_ge10_positives")),
        "gate_passed": gate_passed,
        "gate_status": gate.get("status"),
        "gate_spec": gate.get("spec"),
        "gate_note": gate.get("note"),
        "gate_reasons": [str(r) for r in reasons if r is not None],
        "gate_checks": {str(k): (v if isinstance(v, bool) else None) for k, v in checks.items()},
        "teacher_state": doc.get("teacher_state") or teacher_fallback,
        "label": doc.get("label"),
        "fallback": bool(doc.get("_fallback")),
    }


def _clean_structure_predictions(doc):
    empty = {"available": False, "schema": None, "evaluation": None, "model_version": None,
             "created_at": None, "n": 0, "positives": 0, "n_events": 0, "days": [], "note": None,
             "cells": [], "events": []}
    if not isinstance(doc, dict):
        return empty
    cells = []
    for i, c in enumerate(doc.get("cells") or []):
        if not isinstance(c, dict):
            continue
        lab = as_int(c.get("label"))
        pl = as_float(c.get("prob_logistic"))
        pm = as_float(c.get("prob_mlp"))
        mz = as_float(c.get("max_dbz"))
        if lab not in (0, 1) or pl is None or pm is None or mz is None:
            continue
        cells.append({
            "id": str(c.get("id") or ("cell-%03d" % i)),
            "idx": as_int(c.get("idx")) if as_int(c.get("idx")) is not None else i,
            "event": str(c.get("event") or ""),
            "site": c.get("site"),
            "event_time": str(c.get("event_time") or "") or None,
            "day": str(c.get("day") or (str(c.get("event_time") or "")[:10])) or None,
            "lat": as_float(c.get("lat")),
            "lon": as_float(c.get("lon")),
            "label": lab,
            "prob_logistic": pl,
            "prob_mlp": pm,
            "max_dbz": mz,
            "p95_dbz": as_float(c.get("p95_dbz")),
            "mean_dbz": as_float(c.get("mean_dbz")),
            "area_km2": as_float(c.get("area_km2")),
            "area45_km2": as_float(c.get("area45_km2")),
            "frac45": as_float(c.get("frac45")),
            "grad95_dbz_km": as_float(c.get("grad95_dbz_km")),
            "texture_dbz": as_float(c.get("texture_dbz")),
            "compactness": as_float(c.get("compactness")),
            "eccentricity": as_float(c.get("eccentricity")),
            "range_km": as_float(c.get("range_km")),
            "dmin_km": as_float(c.get("dmin_km")),
            "centdist_km": as_float(c.get("centdist_km")),
        })
    events = []
    for e in doc.get("events") or []:
        if not isinstance(e, dict):
            continue
        events.append({
            "event": str(e.get("event") or ""),
            "site": e.get("site"),
            "day": e.get("day"),
            "event_time": e.get("event_time"),
            "n": as_int(e.get("n")),
            "positives": as_int(e.get("positives")),
            "max_dbz_max": as_float(e.get("max_dbz_max")),
            "logistic_max_prob": as_float(e.get("logistic_max_prob")),
            "mlp_max_prob": as_float(e.get("mlp_max_prob")),
        })
    return {
        "available": bool(cells),
        "schema": doc.get("schema"),
        "evaluation": doc.get("evaluation"),
        "model_version": doc.get("model_version"),
        "created_at": iso_z(doc.get("created_at")) if doc.get("created_at") else None,
        "n": as_int(doc.get("n")) if as_int(doc.get("n")) is not None else len(cells),
        "positives": as_int(doc.get("positives")),
        "n_events": as_int(doc.get("n_events")),
        "days": doc.get("days") if isinstance(doc.get("days"), list) else [],
        "note": doc.get("note"),
        "cells": cells,
        "events": events,
    }


def extract_structure(root, summary_doc):
    docs, _ = _load_engine_history(root, "structure_ml")
    teacher = read_json(root / "models" / "structure_ml" / "teacher_latest.json")
    teacher_state = teacher.get("state") if isinstance(teacher, dict) else None
    if not docs:
        cands = [
            read_json(root / "models" / "structure_ml" / "student_latest.json"),
            read_json(root / "models" / "structure_ml" / "manifest.json"),
            _structure_from_summary(summary_doc),
        ]
        for cand in cands:
            if isinstance(cand, dict):
                item = dict(cand)
                item["_fallback"] = True
                item.setdefault("_stamp", "fallback")
                docs = [item]
                break
    runs = [_structure_run(d, teacher_state) for d in docs]
    runs.sort(key=lambda r: (r.get("created_at") or "", r.get("model_version") or ""))

    by_day = {}
    for r in runs:
        by_day.setdefault(r["date"], []).append(r)

    rows = []
    for date, day_runs in by_day.items():
        latest = dict(day_runs[-1])
        latest["runs_that_day"] = len(day_runs)
        rows.append(latest)
    rows.sort(key=lambda r: r["date"], reverse=True)

    chrono = sorted(rows, key=lambda r: r["date"])
    chart = []
    for r in chrono:
        if r.get("auc_logistic") is not None or r.get("auc_baseline") is not None:
            chart.append({
                "date": r["date"],
                "logistic": r.get("auc_logistic"),
                "mlp": r.get("auc_mlp"),
                "baseline": r.get("auc_baseline"),
            })
    predictions = _clean_structure_predictions(read_json(root / "predictions" / "structure_ml" / "latest.json"))
    latest_run = runs[-1] if runs else None
    return {
        "rows": rows,
        "chart": chart,
        "predictions": predictions,
        "summary": {
            "available": bool(runs),
            "fallback": bool(runs) and all(r.get("fallback") for r in runs),
            "latest": latest_run,
            "runs_total": len(runs),
            "days": len(rows),
            "teacher_state": teacher_state or (latest_run or {}).get("teacher_state"),
            "predictions_available": predictions["available"],
            "predictions_n": len(predictions["cells"]),
        },
    }


# ---------------------------------------------------------------------------
# extraction: recorders (RainViewer + DWD + seed)
# ---------------------------------------------------------------------------

def extract_recorder(root):
    rv = {}
    frames = []
    rv_dir = root / "data" / "rainviewer"
    if rv_dir.is_dir():
        for p in sorted(rv_dir.glob("*.jsonl")):
            try:
                file_bytes = p.stat().st_size
            except OSError:
                file_bytes = 0
            rows = read_jsonl(p)
            times = []
            echo = []
            tiles = 0
            for r in rows:
                t = parse_iso(r.get("frame_iso"))
                if t is None:
                    ft = as_float(r.get("frame_time"))
                    if ft is not None:
                        try:
                            t = dt.datetime.fromtimestamp(ft, tz=dt.timezone.utc)
                        except (OverflowError, OSError, ValueError):
                            t = None
                if t is not None:
                    times.append(t)
                e = as_float(r.get("echo_frac"))
                if e is not None:
                    echo.append(e)
                tb = as_int(r.get("tiles_bytes"))
                if tb:
                    tiles += tb
                frames.append({
                    "frame_iso": iso_z(t) if t else (r.get("frame_iso") or None),
                    "frame_time": as_int(r.get("frame_time")),
                    "echo_frac": e,
                    "tiles_bytes": tb,
                    "n_tiles": as_int(r.get("n_tiles")),
                    "kind": r.get("kind"),
                })
            if re.match(r"^\d{4}-\d{2}-\d{2}$", p.stem):
                date = p.stem
            elif times:
                date = min(times).strftime("%Y-%m-%d")
            else:
                date = p.stem
            slot = rv.setdefault(date, {
                "frames": 0, "files": [], "bytes": 0, "tiles_bytes": 0,
                "echo_sum": 0.0, "echo_n": 0, "first": None, "last": None,
            })
            slot["frames"] += len(rows)
            slot["files"].append(p.name)
            slot["bytes"] += file_bytes
            slot["tiles_bytes"] += tiles
            if times:
                mn, mx = min(times), max(times)
                slot["first"] = mn if slot["first"] is None else min(slot["first"], mn)
                slot["last"] = mx if slot["last"] is None else max(slot["last"], mx)
            if echo:
                slot["echo_sum"] += sum(echo)
                slot["echo_n"] += len(echo)
    for slot in rv.values():
        slot["echo_pct"] = (slot["echo_sum"] / slot["echo_n"] * 100.0) if slot["echo_n"] else None
    frames.sort(key=lambda f: (f.get("frame_iso") or "", f.get("frame_time") or 0))
    frames = frames[-300:]

    dwd = {}
    event_files = []
    dwd_dir = root / "data" / "structure_ml" / "events"
    if dwd_dir.is_dir():
        for p in sorted(dwd_dir.glob("*.jsonl")):
            rows = read_jsonl(p)
            try:
                fbytes = p.stat().st_size
            except OSError:
                fbytes = 0
            event_files.append({"name": p.name, "rows": len(rows), "bytes": fbytes})
            for r in rows:
                et = parse_iso(r.get("event_time"))
                day = et.strftime("%Y-%m-%d") if et else p.stem
                slot = dwd.setdefault(day, {"cells": 0, "positives": 0, "events": set(), "files": set()})
                slot["cells"] += 1
                if _is_positive_label(r.get("label")):
                    slot["positives"] += 1
                ev = r.get("event")
                if ev is None:
                    ev = r.get("event_time") or r.get("site")
                if ev is not None:
                    slot["events"].add(str(ev))
                slot["files"].add(p.name)

    seed = read_json(root / "data" / "structure_ml" / "seed_cells_108.json")
    seed_rows = seed.get("rows") if isinstance(seed, dict) else seed
    if not isinstance(seed_rows, list):
        seed_rows = []
    seed_pos = 0
    seed_events = set()
    seed_days = set()
    seed_by_day = {}
    for r in seed_rows:
        if not isinstance(r, dict):
            continue
        pos = _is_positive_label(r.get("label"))
        if pos:
            seed_pos += 1
        if r.get("event") is not None:
            seed_events.add(str(r.get("event")))
        et = parse_iso(r.get("event_time"))
        if et is not None:
            day = et.strftime("%Y-%m-%d")
            seed_days.add(day)
            slot = seed_by_day.setdefault(day, {"cells": 0, "positives": 0, "events": set()})
            slot["cells"] += 1
            if pos:
                slot["positives"] += 1
            if r.get("event") is not None:
                slot["events"].add(str(r.get("event")))
    seed_info = {
        "n_cells": len(seed_rows),
        "n_positives": seed_pos,
        "n_events": len(seed_events),
        "days": sorted(seed_days),
    }

    state = read_json(root / "data" / "structure_ml" / "recorder_state.json")
    if not isinstance(state, dict):
        state = {}
    processed = state.get("processed_events")
    state_info = {
        "last_meso_file": state.get("last_meso_file"),
        "updated_at": iso_z(state.get("updated_at")),
        "processed_events": len(processed) if isinstance(processed, list) else 0,
    }

    days = sorted(set(rv.keys()) | set(dwd.keys()) | set(seed_by_day.keys()), reverse=True)
    rows = []
    for date in days:
        r = rv.get(date, {})
        d = dwd.get(date, {})
        s = seed_by_day.get(date, {})
        rows.append({
            "date": date,
            "rv_frames": r.get("frames"),
            "rv_files": list(r.get("files") or []),
            "rv_bytes": r.get("bytes"),
            "rv_first": iso_z(r.get("first")) if r.get("first") else None,
            "rv_last": iso_z(r.get("last")) if r.get("last") else None,
            "rv_echo_pct": r.get("echo_pct"),
            "dwd_cells": d.get("cells", 0) if d else 0,
            "dwd_positives": d.get("positives", 0) if d else 0,
            "dwd_events": len(d.get("events", set())) if d else 0,
            "dwd_files": sorted(d.get("files", set())) if d else [],
            "seed_cells": s.get("cells", 0) if s else 0,
            "seed_positives": s.get("positives", 0) if s else 0,
            "seed_events": len(s.get("events", set())) if s else 0,
        })

    rv_items = list(rv.values())
    rv_first = min((s["first"] for s in rv_items if s.get("first")), default=None)
    rv_last = max((s["last"] for s in rv_items if s.get("last")), default=None)
    all_events = set()
    for v in dwd.values():
        all_events |= v["events"]
    summary = {
        "rv_frames_total": sum(s["frames"] for s in rv_items),
        "rv_days": sum(1 for s in rv_items if s["frames"] > 0 or s["files"]),
        "rv_files_total": sum(len(s["files"]) for s in rv_items),
        "rv_bytes_total": sum(s["bytes"] for s in rv_items),
        "rv_first": iso_z(rv_first),
        "rv_last": iso_z(rv_last),
        "dwd_recorded_cells": sum(v["cells"] for v in dwd.values()),
        "dwd_recorded_positives": sum(v["positives"] for v in dwd.values()),
        "dwd_recorded_events": len(all_events),
        "dwd_event_files": event_files,
        "seed": seed_info,
        "state": state_info,
        "frames_n": len(frames),
    }
    return {"rows": rows, "summary": summary, "frames": frames}


# ---------------------------------------------------------------------------
# collect everything
# ---------------------------------------------------------------------------

def extract_italia(root):
    """National Italy multi-lead evaluation (metrics/nowcast_ml_italia.json + case)."""
    root = Path(root)
    metrics = read_json(root / "metrics" / "nowcast_ml_italia.json")
    case = read_json(root / "predictions" / "nowcast_ml" / "italia_case.json")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("periods"), dict) or not metrics["periods"]:
        return {"available": False, "generated_at": None, "limits": [], "periods": {}, "maps": {}, "days": [],
                "case": case if isinstance(case, dict) else None, "production_comparison": None,
                "grid": {}, "model": {}, "labels": {}}
    periods = {}
    for k, v in metrics["periods"].items():
        if not isinstance(v, dict):
            continue
        periods[k] = {
            "period": k, "label": v.get("label") or k, "n_days": v.get("n_days"), "n_issues": v.get("n_issues"),
            "n_pixels": v.get("n_pixels"), "dates": v.get("dates") or [],
            "leads": v.get("leads") or [], "model_versions": v.get("model_versions") or [],
        }
    maps = {}
    for k, m in (metrics.get("maps") or {}).items():
        if k == "all81":
            continue  # keep the payload light: all81 table/metrics only, maps for val/prod/live
        if isinstance(m, dict):
            maps[k] = m
    days = []
    for d in metrics.get("days") or []:
        if not isinstance(d, dict):
            continue
        days.append({
            "date": d.get("date"), "period": d.get("period"), "issue_times_utc": d.get("issue_times_utc") or [],
            "n_issues": d.get("n_issues"), "n_tiles": d.get("n_tiles"), "n_pixels": d.get("n_pixels"),
            "obs_mass": d.get("obs_mass"), "rv_matched_slots": d.get("rv_matched_slots"),
            "leads": d.get("leads") or [],
        })
    cur_model = read_json(root / "models" / "nowcast_ml" / "multilead.json")
    cur_version = cur_model.get("model_version") if isinstance(cur_model, dict) else None
    return {
        "available": True,
        "generated_at": metrics.get("generated_at"),
        "schema": metrics.get("schema"),
        "current_model_version": cur_version,
        "current_model_created_at": cur_model.get("created_at") if isinstance(cur_model, dict) else None,
        "model": metrics.get("model") or {},
        "grid": metrics.get("grid") or {},
        "periods": periods,
        "maps": maps,
        "days": days,
        "production_comparison": metrics.get("production_comparison"),
        "limits": metrics.get("limits") or [],
        "labels": {
            "val": "Validazione 16 gg (fuori training)",
            "all81": "Tutte le 81 gg seed (65 in training)",
            "prod": "Produzione v2 · 24-30 dic (slot 08-13 UTC)",
            "live": "Live accumulato",
        },
        "case": case if isinstance(case, dict) else None,
    }


def collect_all(root):
    root = Path(root)
    summary_doc = read_json(root / "metrics" / "latest.json")
    if not isinstance(summary_doc, dict):
        summary_doc = {}
    gate_doc = read_json(root / "metrics" / "gate.json")
    if not isinstance(gate_doc, dict):
        gate_doc = {}

    nowcast = extract_nowcast(root, summary_doc)
    structure = extract_structure(root, summary_doc)
    recorder = extract_recorder(root)
    italia = extract_italia(root)

    generated = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    cands = []
    for block in (nowcast, structure):
        latest = block["summary"].get("latest") or {}
        t = parse_iso(latest.get("created_at"))
        if t is not None:
            cands.append(t)
    for t in (parse_iso(recorder["summary"].get("rv_last")),
              parse_iso(recorder["summary"]["state"].get("updated_at")),
              parse_iso(nowcast.get("samples", {}).get("created_at")),
              parse_iso(structure.get("predictions", {}).get("created_at")),
              parse_iso(italia.get("generated_at"))):
        if t is not None:
            cands.append(t)
    data_updated = max(cands) if cands else None

    return {
        "schema": SCHEMA,
        "generated_at": iso_z(generated),
        "data_updated_at": iso_z(data_updated),
        "links": {
            "repo": REPO_URL,
            "meteorisk_v2_repo": V2_URL,
            "meteorisk_v2_site": V2_SITE,
            "rainviewer": RAINVIEWER_URL,
        },
        "summary": {
            "nowcast_ml": nowcast["summary"],
            "structure_ml": structure["summary"],
            "recorder": recorder["summary"],
            "any_gate_passed": bool(gate_doc.get("any_gate_passed")) if gate_doc else None,
            "activated": False if gate_doc.get("activated") is None else bool(gate_doc.get("activated")),
            "note": summary_doc.get("note"),
            "summary_generated_at": summary_doc.get("generated_at"),
        },
        "gate": {
            "generated_at": gate_doc.get("generated_at"),
            "any_gate_passed": gate_doc.get("any_gate_passed"),
            "activated": gate_doc.get("activated"),
            "nowcast_ml": gate_doc.get("nowcast_ml") if isinstance(gate_doc.get("nowcast_ml"), dict) else {},
            "structure_ml": gate_doc.get("structure_ml") if isinstance(gate_doc.get("structure_ml"), dict) else {},
            "note": gate_doc.get("note"),
        },
        "nowcast_ml": {
            "rows": nowcast["rows"],
            "chart": nowcast["chart"],
            "val_chart": nowcast["val_chart"],
            "live_chart": nowcast["live_chart"],
            "samples": nowcast["samples"],
            "latest_prediction": nowcast["latest_prediction"],
        },
        "structure_ml": {
            "rows": structure["rows"],
            "chart": structure["chart"],
            "predictions": structure["predictions"],
        },
        "recorder": recorder,
        "italia": italia,
        "limits": LIMITS,
    }


# ---------------------------------------------------------------------------
# HTML page
# ---------------------------------------------------------------------------

def _read_asset(name, fallback=""):
    try:
        return (SITE_DIR / name).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return fallback


def _badge(text, kind="neutral"):
    return '<span class="badge %s">%s</span>' % (kind, esc(text))


def _gate_labels_js():
    return json.dumps(GATE_LABELS, ensure_ascii=False)


def render_page(data):
    css = _read_asset("style.css", "body{font-family:system-ui,sans-serif;background:#0b1020;color:#e7eefc;margin:0;padding:16px}")
    js = _read_asset("app.js", "document.getElementById('site-data').insertAdjacentHTML('afterend','<p>app.js mancante</p>');")
    gen = data.get("generated_at")
    upd = data.get("data_updated_at")
    limits_html = "".join("<li>%s</li>\n" % esc(x) for x in (data.get("limits") or LIMITS))
    gate_rows = []
    for key, label in (("n_val_ge_100", "n >= 100"), ("skill_ge_0", "skill >= 0"),
                       ("relative_skill_ge_2pct", "skill >= 2%"), ("delta_ci90_low_gt_0", "IC90 delta MSE > 0"),
                       ("folds_with_ge10_positives_ge_2", ">=2 fold con >=10 positivi"),
                       ("candidate_roc_auc_gt_max_dbz", "ROC-AUC > max_dbz"),
                       ("candidate_pr_auc_gt_max_dbz", "PR-AUC > max_dbz"),
                       ("calibration_ece_le_0.10", "ECE <= 0,10")):
        gate_rows.append("<tr><td><code>%s</code></td><td>%s</td></tr>" % (esc(key), esc(label)))
    gate_table = "".join(gate_rows)
    json_blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    parts = []
    parts.append("<!doctype html>\n<html lang=\"it\">\n<head>\n<meta charset=\"utf-8\">\n")
    parts.append('<meta name="viewport" content="width=device-width, initial-scale=1">\n')
    parts.append('<meta name="color-scheme" content="dark">\n')
    parts.append("<title>MeteoRisk Next — motori ML in shadow: dashboard interattiva</title>\n")
    parts.append('<meta name="description" content="Dashboard interattiva dei motori ML nowcast_ml e structure_ml e dei recorder RainViewer e DWD: grafici, campioni reali, ROC, calibrazione, soglia e tabelle filtrabili. Nessun modello è attivo in produzione.">\n')
    parts.append('<link rel="icon" href="data:,">\n')
    parts.append("<style>\n" + css + "\n</style>\n</head>\n<body>\n")
    parts.append('<a class="skip" href="#contenuto">Salta al contenuto</a>\n')
    parts.append('<div class="wrap">\n')
    parts.append('<header class="hero">\n')
    parts.append('<p class="eyebrow">MeteoRisk Next · laboratorio ML</p>\n')
    parts.append('<h1>Motori ML in shadow — come si comportano</h1>\n')
    parts.append('<p class="lead">Dashboard interattiva di <strong>nowcast_ml</strong> (Motore A), <strong>structure_ml</strong> (Motore B) e dei recorder (RainViewer, DWD): grafici con tooltip e zoom, campioni reali input/predizione/osservato/persistenza, curva ROC, calibrazione, soglia interattiva e tabelle filtrabili. Entrambi i motori restano in <strong>shadow</strong>.</p>\n')
    parts.append('<p class="meta">Ultimo dato: <strong>%s</strong> · Pagina generata: <time datetime="%s">%s</time> · <a href="data.json">data.json</a> · <a href="%s" rel="noopener">repo GitHub</a> · <a href="%s" rel="noopener">MeteoRisk-Light-v2</a></p>\n' % (
        esc(fmt_dt(upd)), esc(gen or ""), esc(fmt_dt(gen)), REPO_URL, V2_SITE))
    parts.append('<p class="note" role="note"><strong>Nessun modello è attivo in produzione</strong> (MeteoRisk-Light-v2): <code>active: false</code> per entrambi i motori. Gate superato = candidato revisionabile, non attivazione automatica; l\'attivazione sarebbe un passo manuale, esplicito e reversibile.</p>\n')
    parts.append("</header>\n")

    parts.append('<nav class="tabs" role="tablist" aria-label="Sezioni della dashboard">\n')
    tabs = [
        ("panoramica", "Panoramica"),
        ("motore-a", "Motore A · nowcast_ml"),
        ("italia", "Italia · Motore A multi-lead"),
        ("motore-b", "Motore B · structure_ml"),
        ("recorder", "Recorder & confronti"),
        ("metodo", "Metodologia e limiti"),
    ]
    for i, (tid, label) in enumerate(tabs):
        parts.append('<button class="tab" role="tab" id="tab-%s" aria-controls="panel-%s" aria-selected="%s" tabindex="%s" data-tab="%s">%s</button>\n' % (
            tid, tid, "true" if i == 0 else "false", "0" if i == 0 else "-1", tid, esc(label)))
    parts.append("</nav>\n")
    parts.append('<noscript><p class="note">Questa dashboard usa JavaScript inline (nessuna CDN) per grafici e interazioni. Abilita JavaScript per vederla; i dati grezzi sono in <a href="data.json">data.json</a>.</p></noscript>\n')

    parts.append('<main id="contenuto">\n')

    # --- Panoramica
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-panoramica" aria-labelledby="tab-panoramica" tabindex="0">\n')
    parts.append('<h2 id="stato-h">Stato attuale</h2>\n')
    parts.append('<p class="sub">Riepilogo dell\'ultima run di ciascun motore e dello stato dei recorder. Tutti gli orari sono UTC. Le card si aggiornano dai file in <code>metrics/</code>, <code>models/</code>, <code>data/</code> e <code>predictions/</code>.</p>\n')
    parts.append('<div id="status-cards" class="cards" aria-label="Stato attuale dei motori e dei recorder"></div>\n')
    parts.append('<div id="overview-compare" class="panel" aria-live="polite"></div>\n')
    parts.append('<div class="quicknav"><button type="button" class="btn" data-goto="motore-a">Come si comporta il Motore A →</button> <button type="button" class="btn" data-goto="italia">Italia · Motore A multi-lead (+5…+60) →</button> <button type="button" class="btn" data-goto="motore-b">Come si comporta il Motore B →</button> <button type="button" class="btn" data-goto="recorder">Recorder &amp; confronti →</button></div>\n')
    parts.append('</section>\n')

    # --- Motore A
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-motore-a" aria-labelledby="tab-motore-a" tabindex="0" hidden>\n')
    parts.append('<h2>Motore A — nowcast_ml</h2>\n')
    parts.append('<p class="sub">MLP residuale numpy auto-supervisionato (3 patch DPC 1 km + 18 feature RainViewer → frame successivo, +5 min). Validazione su 16 giorni del seed tenuti fuori dal training; il gate si riferisce a quella validazione. Tutte le run restano <code>active: false</code>.</p>\n')
    parts.append('<div class="card">\n')
    parts.append('<div class="card-head"><h3>Andamento giornaliero interattivo</h3><div class="controls">'
                 '<label class="ctl">Fonte <select id="a-chart-source" aria-label="Fonte dati grafico Motore A"></select></label>'
                 '<div class="seg" role="group" aria-label="Finestra temporale"><button type="button" class="win-btn" data-a-window="7d">7 g</button><button type="button" class="win-btn" data-a-window="30d">30 g</button><button type="button" class="win-btn" data-a-window="all">Tutto</button></div>'
                 '<button type="button" class="btn ghost" id="a-reset-zoom">Reset zoom</button></div></div>\n')
    parts.append('<p class="small muted" id="a-chart-note"></p>\n')
    parts.append('<div class="charts">\n')
    parts.append('<div class="chart-card"><h4>Skill vs persistenza (%)</h4><div id="a-legend-skill" class="legend" aria-label="Legenda skill"></div><div id="a-chart-skill" class="chart-box" tabindex="0" role="img" aria-label="Grafico skill vs persistenza per giorno"></div></div>\n')
    parts.append('<div class="chart-card"><h4>MSE modello vs persistenza (q²)</h4><div id="a-legend-mse" class="legend" aria-label="Legenda MSE"></div><div id="a-chart-mse" class="chart-box" tabindex="0" role="img" aria-label="Grafico MSE modello e persistenza per giorno"></div></div>\n')
    parts.append('</div>\n<p class="small muted">Suggerimenti: passa il mouse per il tooltip, clicca per fissarlo, clicca la legenda per nascondere una serie, trascina sul grafico per zoomare, usa ←/→ da tastiera quando il grafico ha il focus. Skill = 1 − MSE_modello / MSE_persistenza.</p>\n')
    parts.append('</div>\n')

    parts.append('<div class="card">\n<h3>Come si comporta — campioni reali (input, predizione, osservato, persistenza)</h3>\n')
    parts.append('<div class="controls" id="a-sample-controls">'
                 '<label class="ctl">Giorno <select id="a-sample-day" aria-label="Giorno del campione"></select></label>'
                 '<label class="ctl">Campione <select id="a-sample-select" aria-label="Campione"></select></label>'
                 '<button type="button" class="btn" id="a-sample-prev" aria-label="Campione precedente">← Precedente</button>'
                 '<button type="button" class="btn" id="a-sample-next" aria-label="Campione successivo">Successivo →</button>'
                 '</div>\n')
    parts.append('<p class="small muted" id="a-sample-info" role="status" aria-live="polite"></p>\n')
    parts.append('<div id="a-sample-empty" class="empty" hidden></div>\n')
    parts.append('<div class="panels" id="a-panels">\n')
    for key, title in (("input", "Input (ultimo frame)"), ("pred", "Predizione +5 min"), ("obs", "Osservato +5 min"), ("persist", "Persistenza (baseline)")):
        parts.append('<figure class="panel"><figcaption>%s</figcaption><canvas class="grid-canvas" id="cv-%s" width="256" height="256" role="img" aria-label="Patch %s"></canvas><div class="panel-meta" id="meta-%s"></div></figure>\n' % (esc(title), key, esc(title), key))
    parts.append('</div>\n')
    parts.append('<div class="scale-row"><span class="small muted">Scala pioggia (mm/h, log):</span><span class="colorbar" aria-hidden="true"></span><span class="small muted">0 → 0,1 → 1 → 5 → 20 → 100 mm/h</span></div>\n')
    parts.append('<p class="small muted">La persistenza è l\'ultimo frame di input (skip residuale del modello): i pannelli Input e Persistenza mostrano lo stesso frame, per definizione. Le celle sono 16×16 px = 16×16 km a 1 km; la scala colori usa q = round(255·log1p(R)/log1p(100)).</p>\n')
    parts.append('</div>\n')

    parts.append('<div class="card">\n<h3>Ultima inferenza shadow (blocchi attivi)</h3>\n<div id="a-live-inference"></div>\n</div>\n')

    parts.append('<div class="card">\n<div class="card-head"><h3>Run giornaliere Motore A</h3></div>\n')
    parts.append('<div class="controls"><label class="ctl">Filtra <input type="search" id="a-table-filter" placeholder="data, stato, gate, versione…" aria-label="Filtra tabella Motore A"></label>'
                 '<label class="ctl">Gate <select id="a-table-gate" aria-label="Filtro gate Motore A"><option value="all">tutti</option><option value="passed">superato</option><option value="failed">non superato</option></select></label></div>\n')
    parts.append('<div id="a-table" class="table-wrap"></div>\n</div>\n')
    parts.append('</section>\n')

    # --- Italia (Engine A multi-lead national evaluation)
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-italia" aria-labelledby="tab-italia" tabindex="0" hidden>\n')
    parts.append('<h2>Italia — Motore A multi-lead (+5…+60 min)</h2>\n')
    parts.append('<p class="sub">Valutazione nazionale su <strong>tutta la terra italiana</strong> (304.935 pixel a 1 km, 2.610 tile 16×16 km con passo 12 km) del modello ML multi-lead <code>nowcast_ml</code> fino a <strong>+60 min</strong>, contro <strong>persistenza</strong> a ogni lead e — dove disponibile — contro il nowcast di produzione <strong>MeteoRisk-Light-v2</strong> (serie ufficiale <code>nowcast_verification.json</code>, lead 15/30/60). Modello <code>shadow_candidate</code>, <code>active: false</code>: nessuna attivazione.</p>\n')
    parts.append('<div id="it-empty" class="empty" hidden>Valutazione Italia non ancora disponibile: eseguire il workflow <code>eval-nowcast-ml</code> (metrics/nowcast_ml_italia.json assente).</div>\n')
    parts.append('<div id="it-body">\n')
    parts.append('<div id="it-cards" class="cards" aria-label="Numeri chiave Italia"></div>\n')
    parts.append('<div class="note" role="note"><strong>Onestà sui risultati</strong>: il modello è addestrato sul seed di 81 giorni (65 in training, 16 di validazione tenuti fuori) e aggiornato in warm-start con i lotti live; le mappe e le tabelle mostrano il periodo scelto. Dove il ML non batte la persistenza o la produzione il valore è negativo ed è mostrato così com\'è. Il confronto con v2 avviene su domini diversi (terra italiana vs dominio nowcast) e solo su CSI/POD/FAR (la serie v2 non pubblica MSE).</div>\n')
    parts.append('<div class="card">\n<div class="card-head"><h3>Mappa di skill per tile e lead</h3></div>\n')
    parts.append('<div class="controls">'
                 '<label class="ctl">Periodo <select id="it-period" aria-label="Periodo di valutazione"></select></label>'
                 '<label class="ctl">Lead <input type="range" id="it-lead" min="5" max="60" step="5" value="30" aria-label="Lead di previsione in minuti"><output id="it-lead-val" for="it-lead">+30 min</output></label>'
                 '<span class="stack small muted">Skill = 1 − MSE_ML / MSE_persistenza · verde = ML meglio · rosso = ML peggio</span>'
                 '</div>\n')
    parts.append('<div class="it-map-wrap" id="it-map-wrap"><canvas id="it-map-canvas" class="it-map-canvas" width="760" height="620" role="img" aria-label="Mappa di skill del Motore A multi-lead sui tile italiani"></canvas><div id="it-map-tip" class="chart-tip" role="status" aria-live="polite"></div></div>\n')
    parts.append('<div class="it-legend"><span class="small muted">−50%</span><span class="it-legend-bar" aria-hidden="true"></span><span class="small muted">0</span><span class="it-legend-bar2" aria-hidden="true"></span><span class="small muted">+50%</span><span class="small muted">(skill % per tile; scala troncata a ±50%)</span></div>\n')
    parts.append('<p class="small muted" id="it-map-note"></p>\n</div>\n')
    parts.append('<div class="charts">\n')
    parts.append('<div class="chart-card"><h4>Skill giornaliera (%) — lead selezionato</h4><div id="it-chart-skill" class="chart-box" tabindex="0" role="img" aria-label="Skill giornaliera Italia per lead selezionato"></div><p class="small muted">Ogni punto è un giorno del periodo (3 o più slot/giorno). Hover/tap per il tooltip, clic per fissare, trascina per zoomare, ←/→ da tastiera.</p></div>\n')
    parts.append('<div class="chart-card"><h4>MSE modello vs persistenza (q²) — lead selezionato</h4><div id="it-chart-mse" class="chart-box" tabindex="0" role="img" aria-label="MSE giornaliero modello e persistenza Italia"></div><p class="small muted">MSE in unità q² (q = 255·log1p(R)/log1p(100), R in mm/h) sui pixel di terra italiani.</p></div>\n')
    parts.append('</div>\n')
    parts.append('<div class="card"><h3>Tabella per lead — periodo selezionato</h3><div id="it-lead-table" class="table-wrap"></div><p class="small muted">Clic su un lead per selezionarlo nella mappa, nei grafici, nel viewer caso e nella tabella giorni. IC = bootstrap appaiato per giornata (5.000 ricampionamenti) del ΔMSE = MSE_persistenza − MSE_ML.</p></div>\n')
    parts.append('<div class="card"><h3>Confronto con il nowcast di produzione v2 (lead 15/30/60)</h3><div id="it-prod-table" class="table-wrap"></div><p class="small muted" id="it-prod-note"></p></div>\n')
    parts.append('<div class="card"><h3>Dettaglio per giorno — lead selezionato</h3><div class="controls">'
                 '<label class="ctl">Filtra <input type="search" id="it-day-filter" placeholder="data, periodo, slot…" aria-label="Filtra giorni Italia"></label>'
                 '<label class="ctl">Giorni <select id="it-day-scope" aria-label="Ambito giorni"><option value="period">solo periodo selezionato</option><option value="all">tutti i giorni valutati</option></select></label>'
                 '</div><div id="it-day-table" class="table-wrap"></div></div>\n')
    parts.append('<div class="card"><h3>Caso esemplare — predizione ML vs osservato vs persistenza</h3>\n')
    parts.append('<p class="small muted" id="it-case-info" role="status" aria-live="polite"></p>\n')
    parts.append('<div class="it-case-wrap" id="it-case-wrap"><div class="panels it-case-panels">\n')
    for key, title in (("pred", "Predizione ML"), ("obs", "Osservato SRI"), ("pers", "Persistenza")):
        parts.append('<figure class="panel"><figcaption>%s</figcaption><canvas class="it-case-canvas" id="it-case-%s" width="640" height="560" role="img" aria-label="Caso Italia: %s"></canvas><div class="panel-meta" id="it-case-%s-meta"></div></figure>\n' % (title, key, title, key))
    parts.append('</div><div id="it-case-tip" class="chart-tip" role="status" aria-live="polite"></div></div>\n')
    parts.append('<p class="small muted">Giorno della validazione seed (fuori training). Ogni quadrato è un tile 16×16 km (passo 12 km): valore = media sui pixel di terra del tile di q (scala colore pioggia). Il lead è quello selezionato sopra; l\'osservato è il frame SRI al tempo di validità e la persistenza è l\'ultimo frame di input.</p>\n')
    parts.append('</div>\n')
    parts.append('<div class="card"><h3>Limiti dichiarati</h3><ul class="limits" id="it-limits"></ul></div>\n')
    parts.append('</div>\n')
    parts.append('</section>\n')

    # --- Motore B
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-motore-b" aria-labelledby="tab-motore-b" tabindex="0" hidden>\n')
    parts.append('<h2>Motore B — structure_ml</h2>\n')
    parts.append('<p class="sub">Student 2D (logistic L2 + MLP) su 12 feature di celle ≥35 dBZ, etichette da eventi mesociclone DWD; valutazione leave-one-event-out (LOEO) contro la baseline obbligatoria <code>max_dbz</code>. Con 6 positivi è una demo di pipeline, non evidenza statistica.</p>\n')
    parts.append('<div class="card">\n<div class="card-head"><h3>ROC, AUC e soglia interattiva</h3><div class="controls">'
                 '<label class="ctl">Modello per soglia/calibrazione <select id="b-model-select" aria-label="Modello selezionato"><option value="logistic">logistic (candidato)</option><option value="mlp">MLP</option></select></label>'
                 '</div></div>\n')
    parts.append('<div class="charts">\n')
    parts.append('<div class="chart-card"><h4>Curva ROC (LOEO, 108 celle / 6 positivi)</h4><div id="b-legend-roc" class="legend" aria-label="Legenda ROC"></div><div id="b-chart-roc" class="chart-box" tabindex="0" role="img" aria-label="Curva ROC leave-one-event-out"></div><p class="small muted">Hover per FPR/TPR/soglia, clic per fissare. Clic su un punto della curva logistic/MLP per impostare la soglia. Trascina non necessario: la ROC usa tutti i punti.</p></div>\n')
    parts.append('<div class="chart-card"><h4>Confronto AUC: logistic / MLP / baseline max_dbz</h4><div id="b-chart-auc" class="chart-box" tabindex="0" role="img" aria-label="Barre ROC-AUC"></div><p class="small muted">ROC-AUC pooled LOEO. Baseline obbligatorio: singola feature <code>max_dbz</code>.</p></div>\n')
    parts.append('<div class="chart-card"><h4>Calibrazione: probabilità predette vs etichetta</h4><div id="b-legend-cal" class="legend" aria-label="Legenda calibrazione"></div><div id="b-chart-cal" class="chart-box" tabindex="0" role="img" aria-label="Istogramma probabilità predette ed etichette"></div><div id="b-reliability" class="table-wrap small"></div></div>\n')
    parts.append('<div class="chart-card" id="b-threshold-card"><h4>Matrice di confusione e metriche alla soglia</h4>\n')
    parts.append('<div class="thr-row"><label for="b-threshold" class="ctl">Soglia probabilità</label><input type="range" id="b-threshold" min="0" max="1" step="0.01" value="0.5" aria-label="Soglia probabilità"><output id="b-threshold-val" for="b-threshold">0,50</output></div>\n')
    parts.append('<div id="b-confusion" class="confusion" aria-live="polite"></div>\n<div id="b-thr-metrics" class="metrics-grid" aria-live="polite"></div>\n')
    parts.append('<p class="small muted">Esito calcolato sulle 108 celle con probabilità out-of-fold del modello selezionato. Soglia e matrice sono esplorative: con 6 positivi non c\'è una soglia operativa calibrata.</p></div>\n')
    parts.append('</div>\n</div>\n')

    parts.append('<div class="card">\n<div class="card-head"><h3>Celle etichettate — probabilità, label ed esito</h3></div>\n')
    parts.append('<div class="controls">'
                 '<label class="ctl">Filtra <input type="search" id="b-cell-filter" placeholder="cella, evento, sito, data…" aria-label="Filtra celle"></label>'
                 '<label class="ctl">Evento <select id="b-cell-event" aria-label="Filtro evento"><option value="all">tutti</option></select></label>'
                 '<label class="ctl">Label <select id="b-cell-label" aria-label="Filtro label"><option value="all">tutte</option><option value="1">positive (1)</option><option value="0">negative (0)</option></select></label>'
                 '<label class="ctl">Esito <select id="b-cell-outcome" aria-label="Filtro esito"><option value="all">tutti</option><option value="TP">TP</option><option value="FP">FP</option><option value="FN">FN</option><option value="TN">TN</option></select></label>'
                 '</div>\n')
    parts.append('<p class="small muted" id="b-cell-count" role="status" aria-live="polite"></p>\n')
    parts.append('<div id="b-cell-table" class="table-wrap cells-wrap"></div>\n</div>\n')

    parts.append('<div class="card">\n<div class="card-head"><h3>Run giornaliere Motore B</h3></div>\n')
    parts.append('<div class="controls"><label class="ctl">Filtra <input type="search" id="b-table-filter" placeholder="data, stato, gate, versione…" aria-label="Filtra tabella Motore B"></label>'
                 '<label class="ctl">Gate <select id="b-table-gate" aria-label="Filtro gate Motore B"><option value="all">tutti</option><option value="passed">superato</option><option value="failed">non superato</option></select></label></div>\n')
    parts.append('<div id="b-table" class="table-wrap"></div>\n</div>\n')
    parts.append('</section>\n')

    # --- Recorder & confronti
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-recorder" aria-labelledby="tab-recorder" tabindex="0" hidden>\n')
    parts.append('<h2>Recorder &amp; confronti</h2>\n')
    parts.append('<p class="sub">Conteggi per giorno dei recorder (RainViewer, DWD, seed statico), andamento dell\'echo RainViewer e confronto affiancato dei due motori con i rispettivi baseline e gate.</p>\n')
    parts.append('<div class="charts">\n')
    parts.append('<div class="chart-card"><h4>RainViewer — frame archiviati per giorno</h4><div id="rec-legend-frames" class="legend"></div><div id="rec-chart-frames" class="chart-box" tabindex="0" role="img" aria-label="Barre frame RainViewer per giorno"></div></div>\n')
    parts.append('<div class="chart-card"><h4>Celle etichettate per giorno (DWD recorder + seed)</h4><div id="rec-legend-cells" class="legend"></div><div id="rec-chart-cells" class="chart-box" tabindex="0" role="img" aria-label="Barre celle etichettate per giorno"></div></div>\n')
    parts.append('</div>\n')
    parts.append('<div class="card"><h4>RainViewer — frazione di echo nel tempo (%)</h4><div class="controls"><div class="seg" role="group" aria-label="Finestra temporale echo"><button type="button" class="win-btn" data-rec-window="6h">6 h</button><button type="button" class="win-btn" data-rec-window="24h">24 h</button><button type="button" class="win-btn" data-rec-window="all">Tutto</button></div><button type="button" class="btn ghost" id="rec-reset-zoom">Reset zoom</button></div><div id="rec-legend-echo" class="legend"></div><div id="rec-chart-echo" class="chart-box" tabindex="0" role="img" aria-label="Andamento echo RainViewer"></div><p class="small muted">Ogni punto è un frame RainViewer registrato (echo_frac × 100). Hover per il valore, clic per fissare, trascina per zoom, ←/→ da tastiera.</p></div>\n')
    parts.append('<div id="rec-compare" class="panel"></div>\n')
    parts.append('<div class="card"><h3>Recorder — dettaglio giornaliero</h3><div class="controls"><label class="ctl">Filtra <input type="search" id="rec-table-filter" placeholder="data, file…" aria-label="Filtra tabella recorder"></label></div><div id="rec-table" class="table-wrap"></div></div>\n')
    parts.append('</section>\n')

    # --- Metodologia
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-metodo" aria-labelledby="tab-metodo" tabindex="0" hidden>\n')
    parts.append('<h2>Metodologia e limiti</h2>\n')
    parts.append('<div class="card"><h3>Come usare la dashboard</h3><ul class="howto">'
                 '<li><strong>Schede</strong>: Panoramica, Motore A, Italia (multi-lead +5…+60), Motore B, Recorder &amp; confronti, Metodologia e limiti. Da tastiera: ←/→ sulla barra delle schede.</li>'
                 '<li><strong>Italia</strong>: scegli periodo e lead con lo slider (+5…+60); mappa di skill per tile (hover/tap per i valori, clic per fissare), grafici giornalieri, tabelle per lead/giorno, confronto con la produzione v2 dove disponibile e viewer caso predizione/osservato/persistenza. Clic su una riga della tabella per lead seleziona quel lead.</li>'
                 '<li><strong>Grafici</strong>: hover/tap per il tooltip; clic per fissarlo; clic sulla legenda per nascondere una serie; pulsanti 7 g / 30 g / Tutto; trascina sul grafico per zoomare (poi Reset zoom). Con focus sul grafico: ←/→ sposta il tooltip, Invio fissa, Esc rilascia.</li>'
                 '<li><strong>Motore A</strong>: scegli giorno e campione per vedere input, predizione, osservato e persistenza; MSE e skill del campione sono mostrati sotto. La persistenza coincide con l\'ultimo frame di input.</li>'
                 '<li><strong>Motore B</strong>: scegli logistic o MLP e muovi lo slider di soglia; matrice di confusione, metriche e colonna Esito si aggiornano. Clic su un punto ROC di logistic/MLP imposta la soglia.</li>'
                 '<li><strong>Tabelle</strong>: clic sulle intestazioni per ordinare, usa i filtri per data/gate/stato/esito/evento.</li>'
                 '</ul></div>\n')
    parts.append('<div class="card"><h3>Gate pre-registrati</h3><p class="small muted">Specifiche da <code>src/verify_gate.py</code>; nessun gate attiva automaticamente un modello.</p><div class="table-wrap"><table class="plain"><thead><tr><th scope="col">Chiave check</th><th scope="col">Significato</th></tr></thead><tbody>%s</tbody></table></div><div id="gate-method" class="gate-method"></div></div>\n' % gate_table)
    parts.append('<div class="card"><h3>Dati e fonti</h3><ul class="limits">'
                 '<li><strong>Motore A</strong>: <code>metrics/nowcast_ml/</code> (metriche e gate), <code>models/nowcast_ml/</code> (checkpoint), <code>data/nowcast_ml/seed_patches.npz</code> (seed 1458 patch, 81 giorni), <code>data/nowcast_ml/live/*.jsonl</code> (lotti live), <code>predictions/nowcast_ml/samples.json</code> (campioni reali per il viewer), <code>predictions/nowcast_ml/latest.json</code> (inferenza shadow).</li>'
                 '<li><strong>Motore B</strong>: <code>metrics/structure_ml/</code>, <code>models/structure_ml/</code>, <code>data/structure_ml/seed_cells_108.json</code>, <code>data/structure_ml/events/*.jsonl</code> (celle registrate dal recorder DWD), <code>predictions/structure_ml/latest.json</code> (probabilità out-of-fold per cella).</li>'
                 '<li><strong>Recorder</strong>: <code>data/rainviewer/*.jsonl</code> (frame e echo), <code>data/structure_ml/recorder_state.json</code>, <code>metrics/latest.json</code> e <code>metrics/gate.json</code>.</li>'
                 '<li><strong>Italia (Motore A multi-lead)</strong>: <code>metrics/nowcast_ml_italia.json</code> (metriche per periodo/lead/giorno, mappe di skill, confronto v2), <code>predictions/nowcast_ml/italia_case.json</code> (caso esemplare), <code>models/nowcast_ml/multilead.npz</code> + <code>multilead.json</code>, <code>data/nowcast_ml/seed_multilead.npz</code>, <code>data/nowcast_ml/italia_grid.npz</code> (griglia tile + orografia), <code>data/nowcast_ml/nwp/nwp_context.npz</code> (contesto NWP archivio), <code>data/nowcast_ml/live_multilead/*.jsonl</code> (lotti live, retention 30 gg).</li>'
                 '</ul></div>\n')
    parts.append('<div class="card"><h3>Limiti e note</h3><ul class="limits">%s</ul></div>\n' % limits_html)
    parts.append('<div class="card"><h3>Attribuzioni</h3><p class="small muted">Weather data by RainViewer — <a href="%s" rel="noopener">https://www.rainviewer.com/</a> (uso di ricerca non commerciale). DWD Open Data: celle derivate dai volumi <code>sweep_vol_z</code>/<code>sweep_vol_v</code> e XML <code>mesocyclones</code>. DPC Radar API pubblica (VMI).</p></div>\n' % RAINVIEWER_URL)
    parts.append('</section>\n')
    parts.append('</main>\n')

    parts.append('<footer class="foot">\n<ul class="links">\n')
    parts.append('<li><a href="%s" rel="noopener">GitHub · %s</a></li>\n' % (REPO_URL, REPO_SLUG))
    parts.append('<li><a href="%s" rel="noopener">MeteoRisk-Light-v2 (sito)</a></li>\n' % V2_SITE)
    parts.append('<li><a href="%s" rel="noopener">MeteoRisk-Light-v2 (repo)</a></li>\n' % V2_URL)
    parts.append('<li><a href="%s/blob/main/docs/LEARNING_ENGINE.md" rel="noopener">docs/LEARNING_ENGINE.md</a></li>\n' % REPO_URL)
    parts.append('<li><a href="%s/blob/main/.github/workflows/pages.yml" rel="noopener">workflow pages.yml</a></li>\n' % REPO_URL)
    parts.append('<li><a href="data.json">data.json</a></li>\n')
    parts.append('</ul>\n')
    parts.append('<p>Dati: <code>metrics/</code>, <code>models/</code>, <code>data/</code>, <code>predictions/</code>. Generato da <code>site/build.py</code> (Python stdlib, nessuna dipendenza, nessuna CDN esterna; CSS e JS inline).</p>\n')
    parts.append('<p>Weather data by RainViewer — <a href="%s" rel="noopener">https://www.rainviewer.com/</a> (uso di ricerca non commerciale).</p>\n' % RAINVIEWER_URL)
    parts.append('</footer>\n</div>\n')
    parts.append('<script type="application/json" id="site-data">%s</script>\n' % json_blob)
    parts.append('<script>\n' + js + '\n</script>\n')
    parts.append('</body>\n</html>\n')
    return "".join(parts)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the interactive meteorisknext GitHub Pages site")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="repository root (default: parent of site/)")
    ap.add_argument("--out", default=None, help="output directory (default: <root>/site)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    out = Path(args.out).resolve() if args.out else root / "site"
    data = collect_all(root)
    page = render_page(data)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "index.html", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(page)
    with open(out / "data.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    if not args.quiet:
        a = data["summary"]["nowcast_ml"]
        b = data["summary"]["structure_ml"]
        rec = data["summary"]["recorder"]
        print("[build_pages] root=%s out=%s" % (root, out))
        print("[build_pages] nowcast_ml: %s giorni (%s run, samples=%s/%s) | structure_ml: %s giorni (%s run, cells=%s) | recorder: %s giorni (RainViewer %s frame, DWD %s celle) | data_updated=%s" % (
            a.get("days"), a.get("runs_total"), a.get("samples_available"), a.get("samples_n"),
            b.get("days"), b.get("runs_total"), b.get("predictions_n"),
            len(data["recorder"]["rows"]), rec.get("rv_frames_total"), rec.get("dwd_recorded_cells"),
            data.get("data_updated_at")))
        print("[build_pages] wrote %s (%d bytes) and %s (%d bytes)" % (
            out / "index.html", (out / "index.html").stat().st_size,
            out / "data.json", (out / "data.json").stat().st_size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
