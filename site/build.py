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


def fmt_pct(value, nd=1):
    f = as_float(value)
    if f is None:
        return "n.d."
    return fmt_num(f * 100.0, nd) + "%"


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
        "folds": validation.get("folds") if isinstance(validation.get("folds"), list) else [],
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

ITALIA_MODEL_SPECS = (
    {
        "key": "seed",
        "label": "Seed multi-lead (110156Z)",
        "full_label": "Seed multi-lead - nowcast_ml_multi-20261231T110156Z",
        "metrics": "metrics/nowcast_ml_italia.json",
        "case": "predictions/nowcast_ml/italia_case.json",
        "labels": {
            "val": "Validazione 16 gg (fuori training)",
            "all81": "Tutte le 81 gg seed (65 in training)",
            "prod": "Produzione v2 · 24-30 dic (slot 08-13 UTC)",
            "live": "Live accumulato",
        },
    },
    {
        "key": "real",
        "label": "Real 3A (20261231T152909Z)",
        "full_label": "Real 3A - nowcast_ml_real-20261231T152909Z (REAL_RADAR)",
        "metrics": "metrics/nowcast_ml_italia_real.json",
        "case": "predictions/nowcast_ml/italia_case_real.json",
        "labels": {
            "val": "Test 16 gg REAL_RADAR (fuori training)",
            "all81": "Tutte le 81 gg REAL_RADAR (53 in training)",
            "prod": "Produzione v2 · 24-30 dic (slot 08-13 UTC)",
            "live": "Live 28-29 dic",
        },
    },
)


def _normalize_italia(root, metrics, case, spec):
    key = spec["key"]
    empty = {
        "key": key, "label": spec["label"], "full_label": spec["full_label"], "available": False,
        "generated_at": None, "limits": [], "periods": {}, "maps": {}, "days": [],
        "case": case if isinstance(case, dict) else None, "production_comparison": None,
        "grid": {}, "model": {}, "labels": {}, "excluded_leads": [], "context_mode": None,
        "metrics_file": spec["metrics"], "case_file": spec["case"],
        "current_model_version": None, "current_model_created_at": None,
    }
    if not isinstance(metrics, dict) or not isinstance(metrics.get("periods"), dict) or not metrics["periods"]:
        return empty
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
            "training_split": d.get("training_split"),
            "leads": d.get("leads") or [],
        })
    labels = dict(spec.get("labels") or {})
    for k, v in periods.items():
        if v.get("label"):
            labels.setdefault(k, v["label"])
    cur_version = None
    cur_created = None
    if key == "seed":
        cur_model = read_json(root / "models" / "nowcast_ml" / "multilead.json")
        cur_version = cur_model.get("model_version") if isinstance(cur_model, dict) else None
        cur_created = cur_model.get("created_at") if isinstance(cur_model, dict) else None
    mdl = metrics.get("model") or {}
    excluded = metrics.get("excluded_leads")
    if excluded is None:
        excluded = mdl.get("excluded_leads") or []
    out = dict(empty)
    out.update({
        "available": True,
        "generated_at": metrics.get("generated_at"),
        "schema": metrics.get("schema"),
        "current_model_version": cur_version,
        "current_model_created_at": cur_created,
        "model": mdl,
        "grid": metrics.get("grid") or {},
        "periods": periods,
        "maps": maps,
        "days": days,
        "production_comparison": metrics.get("production_comparison"),
        "limits": metrics.get("limits") or [],
        "labels": labels,
        "case": case if isinstance(case, dict) else None,
        "excluded_leads": [int(x) for x in excluded if isinstance(x, (int, float, str)) and str(x).lstrip("-").isdigit()],
        "context_mode": metrics.get("context_mode") or mdl.get("context_mode"),
    })
    return out


def extract_italia(root):
    """National Italy multi-lead evaluation for evaluated models (seed + real 3A).

    Each model has its own metrics JSON + case JSON:
      seed -> metrics/nowcast_ml_italia.json + predictions/nowcast_ml/italia_case.json
      real -> metrics/nowcast_ml_italia_real.json + predictions/nowcast_ml/italia_case_real.json
    The default model is the real 3A when its evaluation exists, otherwise the seed.
    Top-level legacy fields mirror the default model (and generated_at is the latest).
    """
    root = Path(root)
    models = []
    for spec in ITALIA_MODEL_SPECS:
        metrics = read_json(root / spec["metrics"])
        case = read_json(root / spec["case"])
        models.append(_normalize_italia(root, metrics, case, spec))
    avail = [m for m in models if m.get("available")]
    real_avail = any(m["key"] == "real" and m.get("available") for m in models)
    seed_avail = any(m["key"] == "seed" and m.get("available") for m in models)
    default = "real" if real_avail else ("seed" if seed_avail else None)
    gens = [m.get("generated_at") for m in avail if m.get("generated_at")]
    return {
        "available": bool(avail),
        "generated_at": max(gens) if gens else None,
        "default_model": default,
        "models": models,
        "real_available": real_avail,
        "seed_available": seed_avail,
        "n_models_available": len(avail),
    }


# ---------------------------------------------------------------------------
# extraction: status page (direttiva 6.1) + lab data (6.4-6.8)
# ---------------------------------------------------------------------------

STATUS_COLORS = [
    {"key": "green", "label": "Operativo e verificato"},
    {"key": "yellow", "label": "Sperimentale o con limitazioni"},
    {"key": "red", "label": "Errore o regressione"},
    {"key": "gray", "label": "Dati mancanti o funzione non disponibile"},
]
STATUS_STATES = ["Operativo", "Sperimentale", "In validazione", "Non conclusivo", "Non disponibile", "Errore"]
STATUS_FRESHNESS = ["LIVE", "RECENT", "DELAYED", "STALE", "MISSING", "ERROR"]
FRESHNESS_THRESHOLDS = {"live_max_s": 900, "recent_max_s": 1800, "delayed_max_s": 3600}


def _indicator(iid, n, label, value, state, color, detail, source, tip):
    if color not in ("green", "yellow", "red", "gray"):
        color = "gray"
    if state not in STATUS_STATES:
        state = "Non disponibile"
    return {"id": iid, "n": n, "label": label, "value": value, "state": state, "color": color,
            "detail": detail, "source": source, "tip": tip}


def _read_jsonl_records(path, limit=5000):
    recs = []
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if isinstance(d, dict):
                    recs.append(d)
    except OSError:
        return None
    return recs


def _raw_jsonl_lines(path):
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            return [ln.strip() for ln in fh if ln.strip()]
    except OSError:
        return None


def extract_multilead(root):
    root = Path(root)
    m = read_json(root / "metrics" / "nowcast_ml_multilead" / "latest.json")
    mm = read_json(root / "models" / "nowcast_ml" / "multilead.json")
    doc = m if isinstance(m, dict) else (mm if isinstance(mm, dict) else None)
    empty = {"available": False, "generated_at": None, "model_version": None, "status": None, "active": False,
             "promotion": None, "leads": [], "rollout_name": None, "rollout_available": False,
             "validation": {"n": None, "n_days": None, "aggregate": {}}, "model": {}, "note": None}
    if not isinstance(doc, dict):
        return empty
    val = doc.get("validation_seed_heldout") if isinstance(doc.get("validation_seed_heldout"), dict) else {}
    if not val and isinstance(mm, dict) and isinstance(mm.get("validation_seed_heldout"), dict):
        val = mm["validation_seed_heldout"]
    base = doc.get("baseline_rollout_legacy_plus5") if isinstance(doc.get("baseline_rollout_legacy_plus5"), dict) else {}
    if not base and isinstance(mm, dict) and isinstance(mm.get("baseline_rollout_legacy_plus5"), dict):
        base = mm["baseline_rollout_legacy_plus5"]
    base_val = base.get("val") if isinstance(base.get("val"), dict) else {}
    base_by = {}
    for l in base_val.get("leads") or []:
        if isinstance(l, dict):
            base_by[as_int(l.get("lead_min"))] = l
    leads = []
    for l in val.get("leads") or []:
        if not isinstance(l, dict):
            continue
        lm = as_int(l.get("lead_min"))
        b = base_by.get(lm) or {}
        db = l.get("delta_mse_q_bootstrap") if isinstance(l.get("delta_mse_q_bootstrap"), dict) else {}
        ci90 = db.get("ci90") if isinstance(db.get("ci90"), list) else [None, None]
        ci95 = db.get("ci95") if isinstance(db.get("ci95"), list) else [None, None]
        th = {}
        if isinstance(l.get("thresholds"), dict):
            for tk, tv in l["thresholds"].items():
                if isinstance(tv, dict):
                    th[str(tk)] = {
                        "model": {k: as_float(v) for k, v in (tv.get("model") or {}).items() if k in ("csi", "pod", "far")},
                        "persistence": {k: as_float(v) for k, v in (tv.get("persistence") or {}).items() if k in ("csi", "pod", "far")},
                    }
        leads.append({
            "lead_min": lm, "n": as_int(l.get("n")), "n_days": as_int(l.get("n_days")),
            "mse_model_q": as_float(l.get("mse_model_q")), "mse_persistence_q": as_float(l.get("mse_persistence_q")),
            "skill_vs_persistence": as_float(l.get("skill_vs_persistence")),
            "delta_mse_q": as_float(db.get("delta_mse_q")),
            "ci90": [as_float(ci90[0]) if len(ci90) > 0 else None, as_float(ci90[1]) if len(ci90) > 1 else None],
            "ci95": [as_float(ci95[0]) if len(ci95) > 0 else None, as_float(ci95[1]) if len(ci95) > 1 else None],
            "mae_model_q": as_float(l.get("mae_model_q")), "mae_persistence_q": as_float(l.get("mae_persistence_q")),
            "bias_model_q": as_float(l.get("bias_model_q")),
            "n_pixels_valid": as_int(l.get("n_pixels_valid")), "thresholds": th,
            "baseline_skill": as_float(b.get("skill_vs_persistence")),
            "baseline_mse_model_q": as_float(b.get("mse_model_q")),
            "baseline_mae_model_q": as_float(b.get("mae_model_q")),
        })
    leads.sort(key=lambda r: (r.get("lead_min") if r.get("lead_min") is not None else 999))
    promo = doc.get("promotion") if isinstance(doc.get("promotion"), dict) else None
    model = {}
    if isinstance(mm, dict):
        tr = mm.get("training") if isinstance(mm.get("training"), dict) else {}
        model = {
            "created_at": iso_z(mm.get("created_at")) if mm.get("created_at") else None,
            "model_version": mm.get("model_version"), "status": mm.get("status"), "active": mm.get("active"),
            "checkpoint": mm.get("checkpoint"), "checkpoint_sha256": mm.get("checkpoint_sha256"),
            "checkpoint_bytes": as_int(mm.get("checkpoint_bytes")), "n_params": as_int(mm.get("n_params")),
            "training": {"epochs": as_int(tr.get("epochs")), "lr": as_float(tr.get("lr")),
                         "batch_size": as_int(tr.get("batch_size")),
                         "seed_samples_train": as_int(tr.get("seed_samples_train")),
                         "live_samples": as_int(tr.get("live_samples")),
                         "samples_train_total": as_int(tr.get("samples_train_total")),
                         "losses_tail": tr.get("losses_tail") if isinstance(tr.get("losses_tail"), list) else [],
                         "live_days": tr.get("live_days") if isinstance(tr.get("live_days"), list) else []},
            "architecture": mm.get("architecture") if isinstance(mm.get("architecture"), dict) else {},
            "features": mm.get("features") if isinstance(mm.get("features"), dict) else {},
            "note": mm.get("note"),
        }
    agg = {}
    if isinstance(val.get("aggregate"), dict):
        agg = {"mse_model_q": as_float(val["aggregate"].get("mse_model_q_mean_leads")),
               "mse_persistence_q": as_float(val["aggregate"].get("mse_persistence_q_mean_leads")),
               "skill": as_float(val["aggregate"].get("skill_mean_leads"))}
    return {
        "available": bool(leads),
        "generated_at": iso_z(doc.get("generated_at") or doc.get("created_at")) if (doc.get("generated_at") or doc.get("created_at")) else None,
        "model_version": doc.get("model_version") or model.get("model_version"),
        "status": doc.get("status") or model.get("status"), "active": doc.get("active") is True,
        "promotion": promo, "leads": leads,
        "rollout_name": base.get("name"), "rollout_available": bool(base_by),
        "validation": {"n": as_int(val.get("n")), "n_days": as_int(val.get("n_days")), "aggregate": agg},
        "model": model, "note": doc.get("note") or model.get("note"),
    }


def extract_datasets(root, nowcast, structure):
    root = Path(root)
    out = {}
    # --- REAL_RADAR (Engine A dataset) ---
    rr = read_json(root / "data" / "datasets" / "real_radar" / "manifest.json")
    real = {"available": False, "splits": {}, "leads": [], "target_coverage": None}
    if isinstance(rr, dict):
        split = rr.get("split") if isinstance(rr.get("split"), dict) else {}
        counts = split.get("counts") if isinstance(split.get("counts"), dict) else {}
        splits = {}
        for k, v in counts.items():
            if isinstance(v, dict):
                splits[str(k)] = {"n_samples": as_int(v.get("n_samples")), "n_days": as_int(v.get("n_days")),
                                  "n_events": as_int(v.get("n_events"))}
        src = rr.get("source") if isinstance(rr.get("source"), dict) else {}
        seq = rr.get("sequences") if isinstance(rr.get("sequences"), dict) else {}
        lk = rr.get("leakage_check") if isinstance(rr.get("leakage_check"), dict) else {}
        sc = rr.get("sample_counts") if isinstance(rr.get("sample_counts"), dict) else {}
        leads = []
        obs_after = rr.get("observed_per_lead_after_dedupe") if isinstance(rr.get("observed_per_lead_after_dedupe"), dict) else {}
        for k in sorted(obs_after.keys(), key=lambda x: as_int(x) or 0):
            v = obs_after.get(k) if isinstance(obs_after.get(k), dict) else {}
            leads.append({"lead_min": as_int(k), "observed_samples": as_int(v.get("observed_samples")),
                          "missing_samples": as_int(v.get("missing_samples")),
                          "valid_px_observed": as_int(v.get("valid_px_observed")),
                          "valid_px_total_observed": as_int(v.get("valid_px_total_observed"))})
        obs_t = sum((x["observed_samples"] or 0) for x in leads)
        miss_t = sum((x["missing_samples"] or 0) for x in leads)
        cov = (obs_t / float(obs_t + miss_t)) if (obs_t + miss_t) > 0 else None
        real = {
            "available": True, "created_at": iso_z(rr.get("created_at")) if rr.get("created_at") else None,
            "phase": rr.get("phase"), "n_frames": as_int(src.get("n_frames")), "n_days": as_int(src.get("n_days")),
            "first_slot": iso_z(src.get("first_slot_utc")) if src.get("first_slot_utc") else None,
            "last_slot": iso_z(src.get("last_slot_utc")) if src.get("last_slot_utc") else None,
            "splits": splits, "n_events": as_int(split.get("n_events")), "split_method": split.get("method"),
            "split_params": split.get("params") if isinstance(split.get("params"), dict) else {},
            "leakage": bool(lk.get("leakage")) if isinstance(lk.get("leakage"), bool) else None,
            "n_days_shared": as_int(lk.get("n_days_shared")),
            "n_identical_pairs_cross_split": as_int(lk.get("n_identical_pairs_cross_split")),
            "leads": leads, "observed_total": obs_t, "missing_total": miss_t, "target_coverage": cov,
            "inputs_min": seq.get("inputs_min") if isinstance(seq.get("inputs_min"), list) else [],
            "leads_min": seq.get("leads_min") if isinstance(seq.get("leads_min"), list) else [],
            "tiles_per_issue": as_int(seq.get("tiles_per_issue")),
            "missing_target_rule": seq.get("missing_target_never_zero"),
            "n_samples_after_dedupe": as_int(sc.get("after_dedupe")),
            "issues": rr.get("issues") if isinstance(rr.get("issues"), dict) else {},
        }
    out["real_radar"] = real
    # --- seed datasets (frozen) ---
    sm = read_json(root / "data" / "nowcast_ml" / "seed_meta.json")
    smm = read_json(root / "data" / "nowcast_ml" / "seed_multilead_meta.json")
    sman = read_json(root / "data" / "datasets" / "SEED_DATASET" / "manifest.json")
    out["seed"] = {
        "legacy": {
            "available": isinstance(sm, dict), "created_at": iso_z(sm.get("created_at")) if isinstance(sm, dict) and sm.get("created_at") else None,
            "source": sm.get("source") if isinstance(sm, dict) else None,
            "source_days": as_int(sm.get("source_days")) if isinstance(sm, dict) else None,
            "n_samples": as_int(sm.get("n_samples")) if isinstance(sm, dict) else None,
            "n_train": as_int(sm.get("n_train")) if isinstance(sm, dict) else None,
            "n_val": as_int(sm.get("n_val")) if isinstance(sm, dict) else None,
            "lead_min": as_int(sm.get("lead_min")) if isinstance(sm, dict) else None,
            "frames_in": as_int(sm.get("frames_in")) if isinstance(sm, dict) else None,
            "patch_px": as_int(sm.get("patch_px")) if isinstance(sm, dict) else None,
            "val_days": sm.get("val_days") if isinstance(sm, dict) and isinstance(sm.get("val_days"), list) else [],
            "note": sm.get("note") if isinstance(sm, dict) else None,
        },
        "multilead": {
            "available": isinstance(smm, dict), "created_at": iso_z(smm.get("created_at")) if isinstance(smm, dict) and smm.get("created_at") else None,
            "source": smm.get("source") if isinstance(smm, dict) else None,
            "n_samples": as_int(smm.get("n_samples")) if isinstance(smm, dict) else None,
            "n_train": as_int(smm.get("n_train")) if isinstance(smm, dict) else None,
            "n_val": as_int(smm.get("n_val")) if isinstance(smm, dict) else None,
            "n_days": as_int(smm.get("n_days")) if isinstance(smm, dict) else None,
            "leads_min": smm.get("leads_min") if isinstance(smm, dict) and isinstance(smm.get("leads_min"), list) else [],
            "issue_times_utc": smm.get("issue_times_utc") if isinstance(smm, dict) and isinstance(smm.get("issue_times_utc"), list) else [],
            "features_dim": as_int(smm.get("features_dim")) if isinstance(smm, dict) else None,
            "val_days": smm.get("val_days") if isinstance(smm, dict) and isinstance(smm.get("val_days"), list) else [],
            "nwp": smm.get("nwp") if isinstance(smm, dict) else None,
            "note": smm.get("note") if isinstance(smm, dict) else None,
        },
        "manifest": {
            "available": isinstance(sman, dict), "frozen": sman.get("frozen") if isinstance(sman, dict) else None,
            "mixed_with_real_radar": sman.get("mixed_with_real_radar") if isinstance(sman, dict) else None,
            "provenance": sman.get("provenance") if isinstance(sman, dict) else None,
            "note": sman.get("note") if isinstance(sman, dict) else None,
        } if isinstance(sman, dict) else {"available": False},
    }
    # --- Engine B dataset: seed + real recorder events (kept separate) ---
    s_summary = (structure or {}).get("summary", {}).get("latest") or {}
    events_dir = root / "data" / "structure_ml" / "events"
    rec_rows = []
    event_files = []
    if events_dir.is_dir():
        for p in sorted(events_dir.glob("*.jsonl")):
            recs = _read_jsonl_records(p) or []
            rec_rows.extend(recs)
            if recs:
                event_files.append({"file": p.name, "rows": len(recs),
                                    "positives": sum(1 for r in recs if _is_positive_label(r.get("label")))})
    rec_events = sorted({str(r.get("event") or r.get("event_id")) for r in rec_rows if (r.get("event") or r.get("event_id"))})
    rec_times = [r.get("event_time") or r.get("timestamp_utc") for r in rec_rows if (r.get("event_time") or r.get("timestamp_utc"))]
    rec_times = sorted([str(t) for t in rec_times])
    seed_cells = read_json(root / "data" / "structure_ml" / "seed_cells_108.json")
    seed_rows = seed_cells.get("cells") if isinstance(seed_cells, dict) and isinstance(seed_cells.get("cells"), list) else (seed_cells if isinstance(seed_cells, list) else [])
    out["structure_ml"] = {
        "available": bool(s_summary) or bool(rec_rows),
        "n_cells": as_int(s_summary.get("n_cells")), "n_positives": as_int(s_summary.get("n_positives")),
        "n_events": as_int(s_summary.get("n_events")),
        "events": s_summary.get("dataset_events") if isinstance(s_summary.get("dataset_events"), list) else [],
        "days": s_summary.get("dataset_days") if isinstance(s_summary.get("dataset_days"), list) else [],
        "recorder": {"available": bool(rec_rows), "rows": len(rec_rows), "positives": sum(1 for r in rec_rows if _is_positive_label(r.get("label"))),
                     "events": len(rec_events), "event_ids": rec_events[:20], "files": event_files,
                     "first_time": rec_times[0] if rec_times else None, "last_time": rec_times[-1] if rec_times else None},
        "seed_cells": {"available": isinstance(seed_cells, (dict, list)), "rows": len(seed_rows) if seed_rows else None},
    }
    # --- LIVE_SHADOW ---
    lman = read_json(root / "data" / "datasets" / "LIVE_SHADOW" / "manifest.json")
    ls_dir = root / "data" / "datasets" / "LIVE_SHADOW"
    pred_lines = _read_jsonl_records(ls_dir / "predictions.jsonl")
    ver_lines = _read_jsonl_records(ls_dir / "verified.jsonl")
    mc = lman.get("counts") if isinstance(lman, dict) and isinstance(lman.get("counts"), dict) else {}
    m_pred = as_int(mc.get("predictions_total")) if mc else None
    m_ver = as_int(mc.get("verified_total")) if mc else None
    file_pred = len(pred_lines) if pred_lines is not None else None
    file_ver = len(ver_lines) if ver_lines is not None else None
    ptotal = max([x for x in (m_pred, file_pred) if x is not None]) if (m_pred is not None or file_pred is not None) else None
    vtotal = max([x for x in (m_ver, file_ver) if x is not None]) if (m_ver is not None or file_ver is not None) else None
    # verified LIVE_SHADOW summary (small sample: descriptive only, never a validation claim)
    vsum = {"available": False, "n": 0, "leads": [], "models": [], "first_issue": None, "last_issue": None}
    if ver_lines:
        by_lead = {}
        times = []
        models = set()
        for r in ver_lines:
            lm = as_int(r.get("lead_min"))
            mse = as_float(r.get("mse_q2"))
            pmse = as_float(r.get("persistence_mse_q2"))
            if lm is None or mse is None:
                continue
            slot = by_lead.setdefault(lm, {"n": 0, "mse": 0.0, "pmse": 0.0, "n_mse": 0, "mae": 0.0, "pmae": 0.0, "n_mae": 0})
            slot["n"] += 1
            slot["mse"] += mse
            if pmse is not None:
                slot["pmse"] += pmse; slot["n_mse"] += 1
            mae = as_float(r.get("mae_q")); pmae = as_float(r.get("persistence_mae_q"))
            if mae is not None:
                slot["mae"] += mae; slot["n_mae"] += 1
            if pmae is not None:
                slot["pmae"] += pmae
            if r.get("issue_iso"):
                times.append(str(r.get("issue_iso")))
            if r.get("model_version"):
                models.add(str(r.get("model_version")))
        leads_v = []
        for lm in sorted(by_lead.keys()):
            s = by_lead[lm]
            m = (s["mse"] / s["n"]) if s["n"] else None
            p = (s["pmse"] / s["n_mse"]) if s["n_mse"] else None
            leads_v.append({"lead_min": lm, "n": s["n"],
                            "mse_model_q2": round(m, 4) if m is not None else None,
                            "mse_persistence_q2": round(p, 4) if p is not None else None,
                            "delta_mse_q2": round(p - m, 4) if (m is not None and p is not None) else None,
                            "skill": round(1 - m / p, 6) if (m is not None and p) else None,
                            "mae_model_q": round(s["mae"] / s["n_mae"], 4) if s["n_mae"] else None,
                            "mae_persistence_q": round(s["pmae"] / s["n_mae"], 4) if s["n_mae"] else None})
        vsum = {"available": bool(ver_lines), "n": len(ver_lines), "leads": leads_v, "models": sorted(models),
                "first_issue": min(times) if times else None, "last_issue": max(times) if times else None,
                "note": "campione LIVE_SHADOW verificato molto piccolo: descrittivo, non conclusivo, nessuna promozione."}
    live = {
        "manifest_available": isinstance(lman, dict),
        "status": lman.get("status") if isinstance(lman, dict) else None,
        "predictions_total": ptotal, "verified_total": vtotal,
        "pending_total": (ptotal - vtotal) if (ptotal is not None and vtotal is not None) else (as_int(mc.get("pending_total")) if mc else None),
        "predictions_file_rows": file_pred, "verified_file_rows": file_ver,
        "rules": (lman.get("store") or {}).get("rules") if isinstance(lman, dict) and isinstance(lman.get("store"), dict) else [],
        "note": lman.get("phase2_note") if isinstance(lman, dict) else None,
        "updated_at": iso_z(lman.get("updated_at")) if isinstance(lman, dict) and lman.get("updated_at") else None,
        "leads_recorded": lman.get("leads_recorded") if isinstance(lman, dict) and isinstance(lman.get("leads_recorded"), list) else [],
        "model_versions": lman.get("model_versions") if isinstance(lman, dict) and isinstance(lman.get("model_versions"), list) else [],
        "verified_summary": vsum,
    }
    out["live_shadow"] = live
    # live training batches (NOT LIVE_SHADOW predictions)
    n_latest = (nowcast or {}).get("summary", {}).get("latest") or {}
    ml_recs = None
    ml_dir = root / "data" / "nowcast_ml" / "live_multilead"
    ml_count = 0
    ml_days = []
    if ml_dir.is_dir():
        ml_recs = 0
        for p in sorted(ml_dir.glob("*.jsonl")):
            recs = _read_jsonl_records(p) or []
            ml_recs += len(recs)
            for r in recs:
                t = r.get("time_iso") or r.get("created_at")
                if t:
                    ml_days.append(str(t)[:10])
        ml_count = ml_recs
    out["live_training"] = {
        "legacy_batches": as_int(n_latest.get("live_batches_dataset")),
        "legacy_samples": as_int(n_latest.get("live_samples_dataset")),
        "multilead_records": ml_count if ml_recs is not None else None,
        "multilead_days": sorted(set(ml_days))[:10],
        "note": "Lotti live usati per il training/aggiornamento (non sono previsioni LIVE_SHADOW).",
    }
    return out


def extract_extra_files(root):
    root = Path(root)
    cands = []
    seen = set()

    def add(p):
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            return
        if rel not in seen and p.is_file():
            seen.add(rel)
            cands.append((rel, p))

    metrics = root / "metrics"
    if metrics.is_dir():
        for p in sorted(metrics.glob("*.json")):
            if p.name.startswith(("nowcast_ml", "structure_ml")) and p.name not in ("nowcast_ml_italia.json", "nowcast_ml_italia_real.json"):
                add(p)
        for name in ("nowcast_ml", "structure_ml"):
            d = metrics / name
            if d.is_dir():
                for p in sorted(d.glob("*.json")):
                    if p.name not in ("latest.json", "candidate.json"):
                        add(p)
        for d in sorted(metrics.glob("nowcast_ml_*")):
            if d.is_dir() and d.name != "nowcast_ml_multilead":
                add(d / "latest.json")
        for d in sorted(metrics.glob("structure_ml_*")):
            if d.is_dir():
                add(d / "latest.json")
    models = root / "models"
    if models.is_dir():
        for p in sorted(models.rglob("manifest*.json")):
            add(p)
        for p in sorted(models.rglob("metadata.json")):
            add(p)
        for p in sorted(models.rglob("index.json")):
            add(p)
        for p in sorted(models.glob("*/experiments/*/*.json")):
            add(p)
        for p in sorted(models.glob("*/experiments/*/*/*.json")):
            add(p)
    preds = root / "predictions"
    if preds.is_dir():
        for d in sorted(preds.iterdir()):
            if d.is_dir():
                for p in sorted(d.glob("*.json")):
                    if p.name not in ("latest.json", "samples.json", "italia_case.json", "italia_case_real.json"):
                        add(p)

    def flatten(doc, limit=24):
        out = []

        def walk(v, path, depth):
            if len(out) >= limit:
                return
            if isinstance(v, dict):
                if depth > 4:
                    return
                for k, vv in v.items():
                    ks = str(k)
                    if ks.endswith("_b64") or "b64" in ks:
                        continue
                    walk(vv, (path + "." + ks) if path else ks, depth + 1)
            elif isinstance(v, list):
                if len(v) <= 4:
                    for i, vv in enumerate(v):
                        walk(vv, "%s[%d]" % (path, i), depth + 1)
                else:
                    out.append({"key": path + ".length", "value": len(v)})
            elif isinstance(v, bool) or isinstance(v, int) or isinstance(v, float):
                out.append({"key": path, "value": v})
            elif isinstance(v, str) and len(v) <= 80:
                out.append({"key": path, "value": v})
        walk(doc, "", 0)
        return out

    out = []
    for rel, p in cands[:24]:
        try:
            size = p.stat().st_size
        except OSError:
            continue
        doc = read_json(p)
        role = "manifest" if "manifest" in p.name else ("predictions" if rel.startswith("predictions/") else ("model" if rel.startswith("models/") else "metrics"))
        item = {"path": rel, "bytes": size, "role": role, "available": isinstance(doc, dict),
                "generated_at": None, "model_version": None, "status": None, "scalars": []}
        if isinstance(doc, dict) and size <= 2 * 1024 * 1024:
            item["generated_at"] = iso_z(doc.get("generated_at") or doc.get("created_at") or doc.get("updated_at")) if (doc.get("generated_at") or doc.get("created_at") or doc.get("updated_at")) else None
            item["model_version"] = doc.get("model_version") if isinstance(doc.get("model_version"), str) else None
            st = doc.get("status") or doc.get("state")
            item["status"] = st if isinstance(st, str) else None
            item["scalars"] = flatten(doc)
        out.append(item)
    return out


def extract_models_inventory(root, nowcast, structure):
    root = Path(root)
    models = []
    # --- Engine A legacy ---
    nc_doc = read_json(root / "metrics" / "nowcast_ml" / "latest.json")
    nc_model = read_json(root / "models" / "nowcast_ml" / "latest.json")
    if isinstance(nc_doc, dict) or isinstance(nc_model, dict):
        d = nc_doc if isinstance(nc_doc, dict) else {}
        mo = nc_model if isinstance(nc_model, dict) else {}
        val = d.get("validation") if isinstance(d.get("validation"), dict) else mo.get("validation", {})
        tr = d.get("training") if isinstance(d.get("training"), dict) else {}
        ds = d.get("dataset") if isinstance(d.get("dataset"), dict) else {}
        seed = ds.get("seed") if isinstance(ds.get("seed"), dict) else {}
        gate = d.get("gate") if isinstance(d.get("gate"), dict) else {}
        train = {
            "n_params": as_int(tr.get("n_params") or mo.get("n_params")),
            "seed_epochs": as_int(tr.get("seed_epochs")), "incremental_epochs": as_int(tr.get("incremental_epochs")),
            "replay_size": as_int(tr.get("replay_size")), "batch": as_int(tr.get("batch")),
            "lr": as_float(tr.get("lr")), "elapsed_s": as_float(tr.get("elapsed_s")),
            "seed_loss_history": tr.get("seed_loss_history") if isinstance(tr.get("seed_loss_history"), list) else [],
            "incremental_loss_history": tr.get("incremental_loss_history") if isinstance(tr.get("incremental_loss_history"), list) else [],
        }
        models.append({
            "id": "engine_a_legacy", "engine": "engine_a", "name": "Motore A · legacy +5 (nowcast_ml)",
            "model_type": mo.get("model_type") or "numpy_mlp_patch_nowcast",
            "version": d.get("model_version") or mo.get("model_version"),
            "created_at": iso_z(d.get("created_at") or mo.get("created_at")) if (d.get("created_at") or mo.get("created_at")) else None,
            "status": d.get("status") or mo.get("status"), "active": d.get("active") is True or mo.get("active") is True,
            "gate_passed": gate.get("passed") if isinstance(gate.get("passed"), bool) else None,
            "gate_reasons": [str(x) for x in gate.get("reasons") or []],
            "checkpoint": mo.get("checkpoint") or "models/nowcast_ml/latest.npz",
            "checkpoint_sha256": mo.get("checkpoint_sha256") or d.get("checkpoint_sha256"),
            "n_params": as_int(mo.get("n_params") or tr.get("n_params")),
            "lead_min": as_int(mo.get("lead_min")) or 5,
            "training_mode": d.get("training_mode"), "warm_start": d.get("warm_start") is True or mo.get("warm_start") is True,
            "previous_version": d.get("previous_model_version") or mo.get("previous_model_version"),
            "training": train,
            "validation": {
                "n": as_int(val.get("n")), "n_days": as_int(val.get("n_days")),
                "mse_model_q": as_float(val.get("mse_model_q")), "mse_persistence_q": as_float(val.get("mse_persistence_q")),
                "mae_model_q": as_float(val.get("mae_model_q")), "mae_persistence_q": as_float(val.get("mae_persistence_q")),
                "skill": as_float(val.get("skill_vs_persistence")),
            },
            "live": {"n": as_int((d.get("live_after_update_diagnostic") or {}).get("n")),
                     "n_days": as_int((d.get("live_after_update_diagnostic") or {}).get("n_days")),
                     "skill": as_float((d.get("live_after_update_diagnostic") or {}).get("skill_vs_persistence"))},
            "dataset": {"seed_n": as_int(seed.get("n")), "seed_n_train": as_int(seed.get("n_train")),
                        "seed_n_val": as_int(seed.get("n_val")), "seed_days": as_int(seed.get("days")),
                        "live_batches": as_int(ds.get("live_batches")), "live_samples": as_int(ds.get("live_samples"))},
            "note": d.get("note") or mo.get("note"),
        })
    # --- Engine A multi-lead ---
    ml = extract_multilead(root)
    if ml.get("available") or ml.get("model"):
        mm = ml.get("model") or {}
        tr = mm.get("training") if isinstance(mm.get("training"), dict) else {}
        val = ml.get("validation") or {}
        agg = val.get("aggregate") or {}
        promo = ml.get("promotion") or {}
        models.append({
            "id": "engine_a_multilead", "engine": "engine_a", "name": "Motore A · multi-lead +5…+60 (nowcast_ml)",
            "model_type": "numpy_mlp_multilead_patch_nowcast",
            "version": ml.get("model_version"), "created_at": mm.get("created_at"),
            "status": ml.get("status"), "active": ml.get("active") is True,
            "gate_passed": None,
            "gate_reasons": [],
            "gate_note": "Nessun gate pre-registrato per il multi-lead: solo diagnostica (verify_gate nowcast_ml_multilead).",
            "checkpoint": mm.get("checkpoint"), "checkpoint_sha256": mm.get("checkpoint_sha256"),
            "checkpoint_bytes": mm.get("checkpoint_bytes"), "n_params": mm.get("n_params"),
            "leads_min": [l.get("lead_min") for l in ml.get("leads") or []],
            "training": {"epochs": tr.get("epochs"), "lr": tr.get("lr"), "batch_size": tr.get("batch_size"),
                         "seed_samples_train": tr.get("seed_samples_train"), "live_samples": tr.get("live_samples"),
                         "samples_train_total": tr.get("samples_train_total"),
                         "losses_tail": tr.get("losses_tail") or [], "live_days": tr.get("live_days") or []},
            "validation": {"n": val.get("n"), "n_days": val.get("n_days"),
                           "mse_model_q": agg.get("mse_model_q"), "mse_persistence_q": agg.get("mse_persistence_q"),
                           "skill": agg.get("skill"), "n_leads": len(ml.get("leads") or [])},
            "promotion": {"promote": promo.get("promote"), "reason": promo.get("reason"), "rule": promo.get("rule"),
                          "delta_mse_model_q": as_float(promo.get("delta_mse_model_q"))} if promo else None,
            "previous_version": promo.get("current") if isinstance(promo, dict) else None,
            "dataset": {"seed_n": 2430, "seed_n_train": 1950, "seed_n_val": 480, "seed_days": 81},
            "note": ml.get("note"),
        })
    # --- Engine B student + teacher ---
    st_doc = read_json(root / "metrics" / "structure_ml" / "latest.json")
    st_student = read_json(root / "models" / "structure_ml" / "student_latest.json")
    st_manifest = read_json(root / "models" / "structure_ml" / "manifest.json")
    st_teacher = read_json(root / "models" / "structure_ml" / "teacher_latest.json")
    if isinstance(st_doc, dict) or isinstance(st_student, dict):
        d = st_doc if isinstance(st_doc, dict) else {}
        stu = st_student if isinstance(st_student, dict) else {}
        man = st_manifest if isinstance(st_manifest, dict) else {}
        ds = d.get("dataset") if isinstance(d.get("dataset"), dict) else stu.get("dataset", {})
        val = d.get("validation") if isinstance(d.get("validation"), dict) else {}
        pooled = val.get("pooled") if isinstance(val.get("pooled"), dict) else (stu.get("loeo") if isinstance(stu.get("loeo"), dict) else {})
        gate = d.get("gate") if isinstance(d.get("gate"), dict) else (stu.get("gate") if isinstance(stu.get("gate"), dict) else {})
        logi = pooled.get("logistic") if isinstance(pooled.get("logistic"), dict) else {}
        mlp = pooled.get("mlp") if isinstance(pooled.get("mlp"), dict) else {}
        base = pooled.get("baseline_max_dbz") if isinstance(pooled.get("baseline_max_dbz"), dict) else {}
        ckpt = (man.get("student") or {}).get("file") if isinstance(man.get("student"), dict) else None
        common = {
            "engine": "engine_b", "version": d.get("model_version") or stu.get("model_version"),
            "created_at": iso_z(d.get("created_at") or stu.get("created_at")) if (d.get("created_at") or stu.get("created_at")) else None,
            "status": d.get("state") or stu.get("state"), "active": d.get("active") is True or stu.get("active") is True,
            "gate_passed": gate.get("passed") if isinstance(gate.get("passed"), bool) else None,
            "gate_reasons": [str(x) for x in gate.get("reasons") or []],
            "checkpoint": ckpt, "checkpoint_sha256": (man.get("student") or {}).get("sha256") if isinstance(man.get("student"), dict) else None,
            "dataset": {"n_cells": as_int(ds.get("n_cells")), "n_positives": as_int(ds.get("n_positives")),
                        "n_events": as_int(ds.get("n_events")),
                        "days": ds.get("days") if isinstance(ds.get("days"), list) else [],
                        "sources": ds.get("sources") if isinstance(ds.get("sources"), list) else []},
            "validation": {"n": as_int(pooled.get("n")), "positives": as_int(pooled.get("positives")),
                           "n_folds": as_int(val.get("n_folds")),
                           "folds_with_ge10_positives": as_int(val.get("folds_with_ge10_positives")),
                           "best_candidate": pooled.get("best_candidate"),
                           "delta_vs_max_dbz": as_float(pooled.get("delta_vs_max_dbz"))},
            "features": stu.get("features") if isinstance(stu.get("features"), list) else [],
            "previous_version": d.get("previous_model_version") or stu.get("previous_model_version"),
            "teacher_state": d.get("teacher_state") or (st_teacher or {}).get("state"),
            "label": stu.get("label"), "note": d.get("note") or stu.get("note"),
        }
        def _cls_metrics(x):
            return {"roc_auc": as_float(x.get("roc_auc")), "pr_auc": as_float(x.get("pr_auc")),
                    "brier": as_float(x.get("brier")), "ece": as_float(x.get("ece_5bin") or x.get("ece"))}
        models.append(dict(common, id="engine_b_logistic", name="Motore B · Logistic L2 (structure_ml)",
                           model_type="logistic_regression_l2",
                           metrics=_cls_metrics(logi),
                           baseline=_cls_metrics(base),
                           training={"lambda": as_float((stu.get("logistic") or {}).get("lambda")) if isinstance(stu.get("logistic"), dict) else None}))
        models.append(dict(common, id="engine_b_mlp", name="Motore B · MLP 1 hidden (structure_ml)",
                           model_type="numpy_mlp_1hidden",
                           metrics=_cls_metrics(mlp),
                           baseline=_cls_metrics(base),
                           training={"hidden": as_int((stu.get("mlp") or {}).get("hidden")) if isinstance(stu.get("mlp"), dict) else None,
                                     "seed": as_int((stu.get("mlp") or {}).get("seed")) if isinstance(stu.get("mlp"), dict) else None}))
    if isinstance(st_teacher, dict):
        models.append({
            "id": "engine_b_teacher", "engine": "engine_b", "name": "Motore B · Teacher Doppler (VRADH)",
            "model_type": "teacher_doppler_stub", "version": None, "created_at": None,
            "status": st_teacher.get("state"), "active": False, "gate_passed": None, "gate_reasons": [],
            "checkpoint": st_teacher.get("data_file"), "training": {}, "validation": {},
            "label": st_teacher.get("label"), "note": st_teacher.get("note"), "trained": st_teacher.get("trained") is True,
        })
    # --- checkpoints on disk ---
    current_paths = set()
    for m in models:
        if isinstance(m.get("checkpoint"), str):
            current_paths.add(m["checkpoint"])
    checkpoints = []
    for base in ("models/nowcast_ml", "models/structure_ml"):
        d = root / base
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.npz")):
            rel = p.relative_to(root).as_posix()
            try:
                sz = p.stat().st_size
            except OSError:
                sz = None
            fam = "legacy"
            if "candidates" in rel:
                fam = "candidate"
            elif "multilead" in rel:
                fam = "multilead"
            elif "/structure_ml/" in rel:
                fam = "structure"
            checkpoints.append({"path": rel, "bytes": sz, "current": rel in current_paths, "family": fam,
                                "version": p.stem})
    # --- promotions log ---
    promos = []
    pl = root / "models" / "nowcast_ml" / "promotions.jsonl"
    for rec in (_read_jsonl_records(pl, limit=50) or [])[-10:]:
        dec = rec.get("decision") if isinstance(rec.get("decision"), dict) else {}
        promos.append({"generated_at": iso_z(rec.get("generated_at")) if rec.get("generated_at") else None,
                       "family": rec.get("family"), "version": rec.get("version"),
                       "promoted": rec.get("promoted") is True, "reason": dec.get("reason"), "rule": dec.get("rule")})
    return {"models": models, "checkpoints": checkpoints, "promotions": promos}


def extract_evolution(root):
    root = Path(root)
    def _ts(doc, stem):
        t = parse_iso(doc.get("created_at") or doc.get("generated_at")) if isinstance(doc, dict) else None
        return iso_z(t) if t else iso_z(parse_stamp(stem))
    nc = []
    nc_dir = root / "metrics" / "nowcast_ml" / "history"
    if nc_dir.is_dir():
        for p in sorted(nc_dir.glob("*.json")):
            d = read_json(p)
            if not isinstance(d, dict):
                continue
            val = d.get("validation") if isinstance(d.get("validation"), dict) else {}
            live = d.get("live_after_update_diagnostic") if isinstance(d.get("live_after_update_diagnostic"), dict) else {}
            gate = d.get("gate") if isinstance(d.get("gate"), dict) else {}
            nc.append({"version": d.get("model_version"), "created_at": _ts(d, p.stem),
                       "skill": as_float(val.get("skill_vs_persistence")), "mse_model_q": as_float(val.get("mse_model_q")),
                       "mse_persistence_q": as_float(val.get("mse_persistence_q")),
                       "live_n": as_int(live.get("n")), "live_skill": as_float(live.get("skill_vs_persistence")),
                       "gate_passed": gate.get("passed") if isinstance(gate.get("passed"), bool) else None})
    nc.sort(key=lambda r: (r.get("created_at") or "", r.get("version") or ""))
    st = []
    st_dir = root / "metrics" / "structure_ml" / "history"
    if st_dir.is_dir():
        for p in sorted(st_dir.glob("*.json")):
            d = read_json(p)
            if not isinstance(d, dict):
                continue
            val = d.get("validation") if isinstance(d.get("validation"), dict) else {}
            pooled = val.get("pooled") if isinstance(val.get("pooled"), dict) else {}
            logi = pooled.get("logistic") if isinstance(pooled.get("logistic"), dict) else {}
            mlp = pooled.get("mlp") if isinstance(pooled.get("mlp"), dict) else {}
            base = pooled.get("baseline_max_dbz") if isinstance(pooled.get("baseline_max_dbz"), dict) else {}
            ds = d.get("dataset") if isinstance(d.get("dataset"), dict) else {}
            gate = d.get("gate") if isinstance(d.get("gate"), dict) else {}
            st.append({"version": d.get("model_version"), "created_at": _ts(d, p.stem),
                       "roc_auc_logistic": as_float(logi.get("roc_auc")), "roc_auc_mlp": as_float(mlp.get("roc_auc")),
                       "roc_auc_baseline": as_float(base.get("roc_auc")),
                       "pr_auc_logistic": as_float(logi.get("pr_auc")), "brier_logistic": as_float(logi.get("brier")),
                       "n_cells": as_int(ds.get("n_cells")), "n_positives": as_int(ds.get("n_positives")),
                       "n_events": as_int(ds.get("n_events")),
                       "gate_passed": gate.get("passed") if isinstance(gate.get("passed"), bool) else None})
    st.sort(key=lambda r: (r.get("created_at") or "", r.get("version") or ""))
    ml = []
    ml_dir = root / "models" / "nowcast_ml" / "multilead_history"
    if ml_dir.is_dir():
        for p in sorted(ml_dir.glob("*.json")):
            d = read_json(p)
            if not isinstance(d, dict):
                continue
            val = d.get("validation") if isinstance(d.get("validation"), dict) else {}
            agg = val.get("aggregate") if isinstance(val.get("aggregate"), dict) else (d.get("aggregate") if isinstance(d.get("aggregate"), dict) else {})
            ml.append({"version": d.get("model_version"), "created_at": _ts(d, p.stem),
                       "skill": as_float(agg.get("skill_mean_leads")),
                       "mse_model_q": as_float(agg.get("mse_model_q_mean_leads")),
                       "mse_persistence_q": as_float(agg.get("mse_persistence_q_mean_leads")),
                       "promoted": d.get("promoted") if isinstance(d.get("promoted"), bool) else None})
    ml.sort(key=lambda r: (r.get("created_at") or "", r.get("version") or ""))
    return {"nowcast": nc, "structure": st, "multilead": ml}


def extract_ontology(root):
    root = Path(root)
    doc = read_json(root / "engines" / "structure_ml" / "schemas" / "ontology_v1.json")
    out = {"available": False, "version": None, "classes": [], "states": ["PRESENT", "NOT_PRESENT", "UNCERTAIN", "UNKNOWN"],
           "levels": ["L0", "L1", "L2", "L3"]}
    if isinstance(doc, dict):
        out["version"] = doc.get("version")
        out["states"] = doc.get("state_values") if isinstance(doc.get("state_values"), list) else out["states"]
        classes = []
        for c in doc.get("classes") or []:
            if isinstance(c, dict):
                classes.append({"id": c.get("id"), "index": as_int(c.get("index")), "name_it": c.get("name_it"),
                                "name_en": c.get("name_en"), "definition": c.get("definition")})
        out["classes"] = classes
        out["available"] = bool(classes)
    # tolerant: class coverage published by Engine B experiments (e.g. metrics/structure_ml/experiments_*.json)
    coverage = {}
    populated = None
    cands = []
    mdir = root / "metrics" / "structure_ml"
    if mdir.is_dir():
        cands.extend(sorted(mdir.glob("*.json")))
    if (root / "metrics").is_dir():
        cands.extend(sorted((root / "metrics").glob("structure_ml*.json")))
        for d in sorted((root / "metrics").glob("structure_ml_*")):
            if d.is_dir() and (d / "latest.json").is_file():
                cands.append(d / "latest.json")
    for p in cands:
        if p.name in ("latest.json", "candidate.json"):
            continue
        doc = read_json(p)
        if not isinstance(doc, dict):
            continue
        cc = doc.get("class_coverage")
        if isinstance(cc, dict) and isinstance(cc.get("classes"), dict):
            for cid, v in cc["classes"].items():
                if isinstance(v, dict) and cid not in coverage:
                    coverage[str(cid)] = {"labeled_examples": as_int(v.get("labeled_examples")),
                                          "status": v.get("status"), "note": v.get("note")}
            if as_int(cc.get("populated_classes")) is not None:
                populated = as_int(cc.get("populated_classes"))
            out["class_coverage_source"] = p.relative_to(root).as_posix()
            break
    out["class_coverage"] = coverage
    out["classes_populated"] = populated
    return out


def extract_real_experiments(root):
    """Tolerant discovery of Engine A/B REAL_RADAR experiment metrics (metrics/*_real/latest.json)."""
    root = Path(root)
    out = []
    metrics = root / "metrics"
    if not metrics.is_dir():
        return out
    for d in sorted(metrics.glob("*_real")):
        if not d.is_dir():
            continue
        doc = read_json(d / "latest.json")
        if not isinstance(doc, dict):
            continue
        rel = (d / "latest.json").relative_to(root).as_posix()
        va = doc.get("validation_aggregate") if isinstance(doc.get("validation_aggregate"), dict) else {}
        ta = doc.get("test_aggregate") if isinstance(doc.get("test_aggregate"), dict) else {}
        skill = va.get("skill_mean_leads")
        if skill is None and isinstance(doc.get("selected_model_key_metrics"), dict):
            agg = doc["selected_model_key_metrics"].get("aggregate")
            if isinstance(agg, dict):
                skill = agg.get("skill_mean_leads")
        excluded = []
        for e in doc.get("excluded_leads") or []:
            if isinstance(e, dict):
                excluded.append({"lead_min": as_int(e.get("lead_min")), "reason": e.get("reason")})
        out.append({
            "path": rel, "engine_dir": d.name, "generated_at": iso_z(doc.get("generated_at")) if doc.get("generated_at") else None,
            "model_version": doc.get("model_version"), "status": doc.get("status"), "level": as_int(doc.get("level")),
            "level_label": "EXPERIMENTAL" if as_int(doc.get("level")) == 1 else ("SHADOW VALIDATED" if as_int(doc.get("level")) == 2 else ("OPERATIONAL CANDIDATE" if as_int(doc.get("level")) == 3 else None)),
            "active": doc.get("active") is True, "promoted": doc.get("promoted") is True,
            "selected_variant": doc.get("selected_variant"), "checkpoint": doc.get("checkpoint"),
            "checkpoint_sha256": doc.get("checkpoint_sha256"),
            "usable_leads_min": doc.get("usable_leads_min") if isinstance(doc.get("usable_leads_min"), list) else [],
            "excluded_leads": excluded,
            "validation_aggregate": {k: as_float(v) for k, v in va.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
            "test_aggregate": {k: as_float(v) for k, v in ta.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
            "test_evaluated": doc.get("test_evaluated") is True,
            "note": doc.get("note") or doc.get("limits") if isinstance(doc.get("note") or doc.get("limits"), str) else doc.get("note"),
            "skill_validation": as_float(skill),
        })
    return out


def extract_lab(root, nowcast, structure, recorder, italia):
    root = Path(root)
    multilead = extract_multilead(root)
    datasets = extract_datasets(root, nowcast, structure)
    extra = extract_extra_files(root)
    inv = extract_models_inventory(root, nowcast, structure)
    evolution = extract_evolution(root)
    ontology = extract_ontology(root)
    real_exp = extract_real_experiments(root)
    radar = read_json(root / "data" / "radar_archive" / "index.json")
    radar_info = {"available": isinstance(radar, dict)}
    if isinstance(radar, dict):
        radar_info.update({
            "counts": radar.get("counts") if isinstance(radar.get("counts"), dict) else {},
            "freshness": radar.get("freshness") if isinstance(radar.get("freshness"), dict) else {},
            "last_valid_frame_id": radar.get("last_valid_frame_id"),
            "last_valid_slot_utc": iso_z(radar.get("last_valid_slot_utc")) if radar.get("last_valid_slot_utc") else None,
            "last_attempt": radar.get("last_attempt") if isinstance(radar.get("last_attempt"), dict) else {},
            "updated_at": iso_z(radar.get("updated_at")) if radar.get("updated_at") else None,
            "retention_days": as_int((radar.get("storage") or {}).get("retention_days")) if isinstance(radar.get("storage"), dict) else None,
        })
    return {
        "multilead": multilead,
        "datasets": datasets,
        "models": inv,
        "evolution": evolution,
        "ontology": ontology,
        "extra_files": extra,
        "real_experiments": real_exp,
        "radar_archive": radar_info,
        "limits": LIMITS,
    }


def extract_continuous(root):
    """Ciclo di apprendimento continuo (metrics/continuous/ + models/continuous/).

    Sola lettura, tollerante: ogni blocco e' opzionale. I numeri vengono dai JSON
    del ciclo (state.json, latest.json, registry.json, metadata.json del checkpoint);
    nulla viene inventato. Tutti i checkpoint restano EXPERIMENTAL.
    """
    root = Path(root)
    state = read_json(root / "metrics" / "continuous" / "state.json")
    latest = read_json(root / "metrics" / "continuous" / "latest.json")
    reg = read_json(root / "models" / "continuous" / "registry.json")
    state = state if isinstance(state, dict) else {}
    latest = latest if isinstance(latest, dict) else {}
    entries = reg.get("entries") if isinstance(reg, dict) and isinstance(reg.get("entries"), list) else []
    entries = [e for e in entries if isinstance(e, dict)]
    nc_entries = [e for e in entries if e.get("engine") == "nowcast_ml"]
    nc_entries.sort(key=lambda e: str(e.get("created_at") or ""))

    candidate = None
    if nc_entries:
        last = nc_entries[-1]
        meta = None
        mf = last.get("metadata_file")
        if isinstance(mf, str) and mf:
            meta = read_json(root / mf)
        if not isinstance(meta, dict):
            mv = last.get("model_version")
            if isinstance(mv, str) and mv:
                meta = read_json(root / "models" / "continuous" / "nowcast" / mv / "metadata.json")
        if not isinstance(meta, dict):
            meta = {}
        val = meta.get("validation") if isinstance(meta.get("validation"), dict) else {}
        cand_agg = val.get("candidate_aggregate") if isinstance(val.get("candidate_aggregate"), dict) else {}
        cur_agg = val.get("current_aggregate") if isinstance(val.get("current_aggregate"), dict) else {}
        dec = meta.get("decision") if isinstance(meta.get("decision"), dict) else {}
        paired = dec.get("paired_day_bootstrap_current_minus_candidate")
        if not isinstance(paired, dict):
            paired = val.get("paired_day_bootstrap") if isinstance(val.get("paired_day_bootstrap"), dict) else {}
        ds = meta.get("dataset") if isinstance(meta.get("dataset"), dict) else {}
        recent = ds.get("recent") if isinstance(ds.get("recent"), dict) else {}
        replay = ds.get("replay") if isinstance(ds.get("replay"), dict) else {}
        tr = meta.get("training_config") if isinstance(meta.get("training_config"), dict) else {}
        losses = tr.get("losses_q2_per_epoch") if isinstance(tr.get("losses_q2_per_epoch"), list) else []
        losses = [as_float(x) for x in losses if as_float(x) is not None]
        tdiag = meta.get("test_diagnostic") if isinstance(meta.get("test_diagnostic"), dict) else {}
        ci95 = paired.get("ci95") if isinstance(paired.get("ci95"), list) and len(paired.get("ci95")) == 2 else None
        created = meta.get("created_at") or last.get("created_at")
        candidate = {
            "model_version": meta.get("model_version") or last.get("model_version"),
            "created_at": iso_z(created) if created else None,
            "status": meta.get("status") or last.get("status"),
            "level": as_int(meta.get("level") if meta.get("level") is not None else last.get("level")),
            "active": meta.get("active") is True or last.get("active") is True,
            "promoted": meta.get("promoted") is True or last.get("promoted") is True,
            "parent_version": meta.get("parent_version") or last.get("parent_version"),
            "checkpoint": meta.get("checkpoint") or last.get("checkpoint"),
            "checkpoint_sha256": meta.get("checkpoint_sha256") or last.get("checkpoint_sha256"),
            "checkpoint_bytes": as_int(meta.get("checkpoint_bytes") if meta.get("checkpoint_bytes") is not None else last.get("checkpoint_bytes")),
            "variant": meta.get("variant"),
            "decision": dec.get("decision") or last.get("decision"),
            "decision_reason": dec.get("reason"),
            "decision_reasons": [str(x) for x in (dec.get("reasons") or [])],
            "selected_as_experimental_champion": dec.get("select_candidate_as_experimental_champion") is True or last.get("selected_as_experimental_champion") is True,
            "validation_guard_passed": dec.get("validation_guard_passed") if isinstance(dec.get("validation_guard_passed"), bool) else None,
            "beats_current_with_margin": dec.get("beats_current_with_margin") if isinstance(dec.get("beats_current_with_margin"), bool) else None,
            "margin_rel": as_float(dec.get("margin_rel")),
            "candidate_mse": as_float(cand_agg.get("mse_model_q_mean_leads")),
            "current_mse": as_float(cur_agg.get("mse_model_q_mean_leads")),
            "candidate_skill": as_float(cand_agg.get("skill_mean_leads")),
            "current_skill": as_float(cur_agg.get("skill_mean_leads")),
            "candidate_mae": as_float(cand_agg.get("mae_model_q_mean_leads")),
            "candidate_csi_0_5": as_float(cand_agg.get("csi_0.5_mean_leads")),
            "delta_mse_candidate_minus_current": as_float(dec.get("delta_mse_candidate_minus_current")),
            "relative_delta": as_float(dec.get("relative_delta")),
            "ci95_current_minus_candidate": [as_float(ci95[0]), as_float(ci95[1])] if ci95 else None,
            "n_leads_usable": as_int(cand_agg.get("n_leads_usable")),
            "n_validation": as_int(ds.get("n_validation")),
            "n_train_combined": as_int(ds.get("n_train_combined")),
            "n_train_days": as_int(ds.get("n_days_train_combined")),
            "usable_leads_min": ds.get("usable_leads_min") if isinstance(ds.get("usable_leads_min"), list) else [],
            "n_recent_samples": as_int(recent.get("n_samples_used")),
            "n_replay_samples": as_int(replay.get("n_samples")),
            "epochs": as_int(tr.get("epochs")),
            "lr": as_float(tr.get("lr")),
            "batch_size": as_int(tr.get("batch_size")),
            "n_params": as_int(tr.get("n_params")),
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "losses_q2_per_epoch": losses,
            "test_evaluated": tdiag.get("evaluated") is True,
            "test_delta_mse": as_float(tdiag.get("delta_mse_candidate_minus_current")),
            "cycle_run_id": meta.get("cycle_run_id") or last.get("cycle_run_id"),
        }

    acts = state.get("activities") if isinstance(state.get("activities"), dict) else {}
    tn = acts.get("train_nowcast") if isinstance(acts.get("train_nowcast"), dict) else {}
    latest_acts = latest.get("activities") if isinstance(latest.get("activities"), dict) else {}
    latest_tn = latest_acts.get("train_nowcast") if isinstance(latest_acts.get("train_nowcast"), dict) else {}
    latest_dec = latest_tn.get("decision") if isinstance(latest_tn.get("decision"), dict) else {}
    tn_status = tn.get("last_status")
    train_nowcast = {
        "last_run_at": iso_z(tn.get("last_run_at")) if tn.get("last_run_at") else None,
        "last_status": tn_status,
        "version": tn.get("version"),
        "decision": tn.get("decision"),
        "selected_as_experimental_champion": tn.get("selected_as_experimental_champion") is True,
        # l'errore si mostra solo se l'ultima esecuzione e' davvero fallita (un
        # errore vecchio non deve restare visibile dopo un run riuscito)
        "error": tn.get("error") if tn_status in ("error", "failed", "training_failed") else None,
    }
    if not train_nowcast["last_run_at"] and latest_tn:
        train_nowcast["last_run_at"] = iso_z(latest.get("generated_at")) if latest.get("generated_at") else None
        train_nowcast["last_status"] = latest_tn.get("status")
        train_nowcast["version"] = latest_tn.get("version")
        train_nowcast["decision"] = latest_dec.get("decision")
        train_nowcast["selected_as_experimental_champion"] = latest_dec.get("select_candidate_as_experimental_champion") is True
        if latest_tn.get("status") in ("error", "failed"):
            train_nowcast["error"] = latest_tn.get("reason")

    shadow = latest.get("shadow") if isinstance(latest.get("shadow"), dict) else {}
    sm = shadow.get("metrics") if isinstance(shadow.get("metrics"), dict) else {}
    state_shadow = state.get("shadow") if isinstance(state.get("shadow"), dict) else {}
    sm_state = state_shadow.get("metrics") if isinstance(state_shadow.get("metrics"), dict) else {}
    if not sm and sm_state:
        sm = sm_state
    scount = shadow.get("counts") if isinstance(shadow.get("counts"), dict) else {}
    if not scount:
        scount = state_shadow.get("counts") if isinstance(state_shadow.get("counts"), dict) else {}
    shadow_block = {
        "counts": {
            "predictions_total": as_int(scount.get("predictions_total")),
            "verified_total": as_int(scount.get("verified_total")),
            "pending_total": as_int(scount.get("pending_total")),
        },
        "n_verified": as_int(sm.get("n_verified")),
        "n_distinct_issues": as_int(sm.get("n_distinct_issues")),
        "mse_model_mean_q2": as_float(sm.get("mse_model_mean_q2")),
        "mse_persistence_mean_q2": as_float(sm.get("mse_persistence_mean_q2")),
        "skill_vs_persistence": as_float(sm.get("skill_vs_persistence")),
    }

    ch = None
    champs = state.get("champions") if isinstance(state.get("champions"), dict) else {}
    if isinstance(champs.get("nowcast"), dict):
        c = champs["nowcast"]
        ch = {"version": c.get("version"), "checkpoint": c.get("checkpoint"),
              "source": c.get("source"), "sha256": c.get("sha256"),
              "selected_at": iso_z(c.get("selected_at")) if c.get("selected_at") else None}
    hist_dir = root / "metrics" / "continuous" / "history"
    hist_count = len(list(hist_dir.glob("*.json"))) if hist_dir.is_dir() else 0
    runs = state.get("runs") if isinstance(state.get("runs"), dict) else {}
    last_cycle = {
        "run_id": latest.get("run_id") or state.get("last_run_id"),
        "generated_at": iso_z(latest.get("generated_at")) if latest.get("generated_at") else None,
        "status": latest.get("status") or runs.get("last_status"),
        "elapsed_s": as_float(latest.get("elapsed_s")),
    }
    available = bool(candidate or train_nowcast.get("last_run_at") or latest or state)
    return {
        "available": available,
        "schema": latest.get("schema") or state.get("schema"),
        "state_updated_at": iso_z(state.get("updated_at")) if state.get("updated_at") else None,
        "last_cycle": last_cycle,
        "train_nowcast": train_nowcast,
        "latest_candidate": candidate,
        "champion": ch,
        "shadow": shadow_block,
        "history_count": hist_count,
        "registry_count": len(entries),
        "last_decision": state.get("last_decision") if isinstance(state.get("last_decision"), dict) else None,
    }


def _compute_freshness(root, recorder, italia):
    now = dt.datetime.now(dt.timezone.utc)
    ra = read_json(root / "data" / "radar_archive" / "index.json")
    if isinstance(ra, dict) and isinstance(ra.get("freshness"), dict):
        fr = ra["freshness"]
        st = str(fr.get("state") or "").upper()
        if st in STATUS_FRESHNESS:
            thr = fr.get("thresholds_s") if isinstance(fr.get("thresholds_s"), dict) else FRESHNESS_THRESHOLDS
            return {"state": st, "age_s": as_float(fr.get("age_s")), "as_of_utc": iso_z(fr.get("as_of_utc") or ra.get("updated_at")),
                    "thresholds": thr, "source": "data/radar_archive/index.json"}
    times = []
    for t in (parse_iso((recorder.get("summary") or {}).get("rv_last")),
              parse_iso(((recorder.get("summary") or {}).get("state") or {}).get("updated_at")),
              parse_iso(italia.get("generated_at"))):
        if t is not None:
            times.append(t)
    if not times:
        return {"state": "MISSING", "age_s": None, "as_of_utc": None, "thresholds": FRESHNESS_THRESHOLDS, "source": "fallback"}
    last = max(times)
    age = max(0.0, (now - last).total_seconds())
    if age <= FRESHNESS_THRESHOLDS["live_max_s"]:
        st = "LIVE"
    elif age <= FRESHNESS_THRESHOLDS["recent_max_s"]:
        st = "RECENT"
    elif age <= FRESHNESS_THRESHOLDS["delayed_max_s"]:
        st = "DELAYED"
    else:
        st = "STALE"
    return {"state": st, "age_s": round(age, 1), "as_of_utc": iso_z(last), "thresholds": FRESHNESS_THRESHOLDS, "source": "fallback (timestamp dati)"}


def build_status(root, nowcast, structure, recorder, italia, lab, gate_doc, continuous=None):
    root = Path(root)
    rec = recorder.get("summary") or {}
    state_info = rec.get("state") or {}
    fresh = _compute_freshness(root, recorder, italia)
    ra = lab.get("radar_archive") or {}
    ra_counts = ra.get("counts") or {}
    ra_attempt = ra.get("last_attempt") or {}
    ind = []

    # 1. Engine A
    a_sum = nowcast.get("summary") or {}
    a_latest = a_sum.get("latest") or {}
    ml = lab.get("multilead") or {}
    cont = continuous if isinstance(continuous, dict) else {}
    cont_cand = cont.get("latest_candidate") if isinstance(cont.get("latest_candidate"), dict) else None
    cont_tn = cont.get("train_nowcast") if isinstance(cont.get("train_nowcast"), dict) else {}
    cont_avail = cont.get("available") is True
    if not a_sum.get("available") or not a_latest.get("model_version"):
        ind.append(_indicator("engine_a", 1, "Stato Motore A", "n.d.", "Non disponibile", "gray",
                              "Nessuna metrica nowcast_ml trovata in metrics/ o models/.",
                              "metrics/nowcast_ml/latest.json",
                              "Motore A (nowcasting radar). Verde solo se attivo e verificato; il training completato non basta."))
    else:
        active = a_latest.get("active") is True
        gate_passed = a_latest.get("gate_passed")
        status_txt = str(a_latest.get("status") or "").lower()
        is_err = status_txt in ("error", "failed", "training_failed") or bool(a_latest.get("error"))
        gate_reasons = a_latest.get("gate_reasons") or []
        detail = "Modello %s · active: %s · gate: %s · skill validazione %s · n=%s / %s gg" % (
            a_latest.get("model_version"), "true" if active else "false",
            "superato" if gate_passed is True else ("non superato" if gate_passed is False else "n.d."),
            ("%+.2f%%" % (a_latest.get("skill") * 100.0)) if a_latest.get("skill") is not None else "n.d.",
            a_latest.get("val_n"), a_latest.get("val_days"))
        if gate_reasons:
            detail += " · motivi gate: " + ", ".join(gate_reasons[:3])
        if ml.get("available"):
            detail += " · multi-lead %s (%s), gate non pre-registrato (solo diagnostica)" % (
                ml.get("model_version"), "active: true" if ml.get("active") else "active: false")
        rexp = (lab.get("real_experiments") or [])
        if rexp:
            rx = rexp[0]
            detail += " · esperimento %s %s (livello %s, active: %s, promosso: %s, lead esclusi: %s)" % (
                rx.get("engine_dir"), rx.get("model_version"), rx.get("level") if rx.get("level") is not None else "n.d.",
                "true" if rx.get("active") else "false", "sì" if rx.get("promoted") else "no",
                ", ".join(str(e.get("lead_min")) for e in rx.get("excluded_leads") or []) or "nessuno")
        if cont_avail:
            if cont_cand:
                detail += " · ciclo continuo: ultimo train A %s (%s, decisione %s, skill %s)" % (
                    fmt_dt(cont_cand.get("created_at")), cont_cand.get("model_version") or "n.d.",
                    cont_cand.get("decision") or "n.d.",
                    ("%+.2f%%" % (cont_cand["candidate_skill"] * 100.0)) if cont_cand.get("candidate_skill") is not None else "n.d.")
            elif cont_tn.get("last_run_at"):
                detail += " · ciclo continuo: ultimo train A %s (%s)" % (
                    fmt_dt(cont_tn.get("last_run_at")), cont_tn.get("decision") or cont_tn.get("last_status") or "n.d.")
            if cont_tn.get("error"):
                detail += " · ultimo errore ciclo continuo: " + str(cont_tn.get("error"))
        if is_err:
            state, color = "Errore", "red"
        elif active and gate_passed is True:
            state, color = "Operativo", "green"
        elif gate_passed is True:
            state, color = "In validazione", "yellow"
        elif gate_passed is False and "n_val_ge_100" in gate_reasons:
            state, color = "Non conclusivo", "yellow"
        else:
            state, color = "Sperimentale", "yellow"
        value = "%s · %s" % (state, a_latest.get("status") or "shadow")
        ind.append(_indicator("engine_a", 1, "Stato Motore A", value, state, color, detail,
                              "metrics/nowcast_ml/latest.json; metrics/nowcast_ml_multilead/latest.json",
                              "Verde = operativo e verificato; giallo = sperimentale/in validazione. Il training completato non rende verde."))

    # 2. Engine B
    b_sum = structure.get("summary") or {}
    b_latest = b_sum.get("latest") or {}
    if not b_sum.get("available") or not b_latest.get("model_version"):
        ind.append(_indicator("engine_b", 2, "Stato Motore B", "n.d.", "Non disponibile", "gray",
                              "Nessuna metrica structure_ml trovata in metrics/ o models/.",
                              "metrics/structure_ml/latest.json",
                              "Motore B (riconoscimento strutture). Experimental/shadow: mai verde senza validazione indipendente."))
    else:
        active_b = b_latest.get("active") is True
        gate_b = b_latest.get("gate_passed")
        reasons_b = b_latest.get("gate_reasons") or []
        status_b = str(b_latest.get("state") or "").lower()
        is_err_b = "error" in status_b or "failed" in status_b
        insufficient = (b_latest.get("n_events") is not None and b_latest.get("n_events") < 10) or \
                       ("folds_with_ge10_positives_ge_2" in reasons_b) or \
                       (b_latest.get("folds_ge10") == 0)
        detail_b = "Modello %s · state: %s · active: %s · celle %s · positivi %s · eventi %s · ROC-AUC logistic %s vs max_dbz %s" % (
            b_latest.get("model_version"), b_latest.get("state"), "true" if active_b else "false",
            b_latest.get("n_cells"), b_latest.get("n_positives"), b_latest.get("n_events"),
            ("%.4f" % b_latest["auc_logistic"]) if b_latest.get("auc_logistic") is not None else "n.d.",
            ("%.4f" % b_latest["auc_baseline"]) if b_latest.get("auc_baseline") is not None else "n.d.")
        if reasons_b:
            detail_b += " · gate non superato: " + ", ".join(reasons_b[:3])
        if is_err_b:
            state_b, color_b = "Errore", "red"
        elif active_b and gate_b is True:
            state_b, color_b = "Operativo", "green"
        elif gate_b is True:
            state_b, color_b = "In validazione", "yellow"
        elif insufficient:
            state_b, color_b = "Non conclusivo", "yellow"
        else:
            state_b, color_b = "Sperimentale", "yellow"
        ind.append(_indicator("engine_b", 2, "Stato Motore B", "%s · %s" % (state_b, b_latest.get("state") or "n.d."),
                              state_b, color_b, detail_b,
                              "metrics/structure_ml/latest.json; models/structure_ml/manifest.json",
                              "Con pochi eventi la valutazione e' NON CONCLUSIVA — CAMPIONI INSUFFICIENTI; nessuna conferma di supercella."))

    # 3. Recorder
    rv_frames = as_float(rec.get("rv_frames_total"))
    rv_last = rec.get("rv_last")
    raw_state = read_json(root / "data" / "structure_ml" / "recorder_state.json")
    last_run = raw_state.get("last_run") if isinstance(raw_state, dict) and isinstance(raw_state.get("last_run"), dict) else {}
    errs = as_int(last_run.get("errors")) or 0
    ra_error = ra_attempt.get("error")
    if not ra.get("available") and not (rv_frames or 0) and not isinstance(raw_state, dict):
        ind.append(_indicator("recorder", 3, "Stato recorder", "n.d.", "Non disponibile", "gray",
                              "Nessun dato recorder (RainViewer/DWD/radar archive).",
                              "data/rainviewer/; data/structure_ml/recorder_state.json; data/radar_archive/index.json",
                              "Recorder: verde se attivo e con dati freschi; rosso se ci sono errori."))
    else:
        detail_r = "RainViewer %s frame (ultimo %s) · DWD ultimo XML %s · radar archive ok %s / error %s · last_run errors %s" % (
            fmt_int(rv_frames), fmt_dt(rv_last), state_info.get("last_meso_file") or "n.d.",
            ra_counts.get("ok", "n.d."), ra_counts.get("error", "n.d."), errs)
        if ra_error or errs > 0:
            state_r, color_r = "Errore", "red"
        elif fresh["state"] in ("LIVE", "RECENT", "DELAYED") and (rv_frames or ra_counts.get("ok")):
            state_r, color_r = "Operativo", "green"
        elif rv_frames is None and not ra_counts:
            state_r, color_r = "Non disponibile", "gray"
        else:
            state_r, color_r = "Sperimentale", "yellow"
        ind.append(_indicator("recorder", 3, "Stato recorder", "%s · %s frame" % (state_r, fmt_int(rv_frames)),
                              state_r, color_r, detail_r,
                              "data/rainviewer/*.jsonl; data/structure_ml/recorder_state.json; data/radar_archive/index.json",
                              "Recorder RainViewer, DWD meso e archivio radar SRI."))

    # 4. Data freshness
    fmap = {"LIVE": ("Operativo", "green"), "RECENT": ("Operativo", "green"), "DELAYED": ("Sperimentale", "yellow"),
            "STALE": ("Non conclusivo", "yellow"), "MISSING": ("Non disponibile", "gray"), "ERROR": ("Errore", "red")}
    fstate, fcolor = fmap.get(fresh["state"], ("Non disponibile", "gray"))
    age_txt = "n.d."
    if fresh.get("age_s") is not None:
        age_s = fresh["age_s"]
        age_txt = ("%d s" % age_s) if age_s < 120 else ("%.1f min" % (age_s / 60.0))
    ind.append(_indicator("data_freshness", 4, "Ultimo aggiornamento dati", "%s · %s" % (fresh["state"], age_txt),
                          fstate, fcolor,
                          "Freschezza calcolata su %s (as_of %s); soglie: LIVE ≤ %s s, RECENT ≤ %s s, DELAYED ≤ %s s, oltre = STALE." % (
                              fresh.get("source"), fmt_dt(fresh.get("as_of_utc")),
                              (fresh.get("thresholds") or {}).get("live_max_s", 900),
                              (fresh.get("thresholds") or {}).get("recent_max_s", 1800),
                              (fresh.get("thresholds") or {}).get("delayed_max_s", 3600)),
                          "data/radar_archive/index.json (freshness); fallback timestamps dati",
                          "Stato freschezza: LIVE / RECENT / DELAYED / STALE / MISSING / ERROR."))

    # 5. Last training (legacy + multi-lead + continuous cycle: la data piu' recente fra tutti)
    tr_times = []
    for t in (parse_iso(a_latest.get("created_at")), parse_iso((ml.get("model") or {}).get("created_at")),
              parse_iso(b_latest.get("created_at")),
              parse_iso(cont_cand.get("created_at")) if cont_cand else None,
              parse_iso(cont_tn.get("last_run_at")) if (cont_tn.get("last_status") == "executed") else None):
        if t is not None:
            tr_times.append(t)
    cont_train_parts = []
    if cont_cand:
        cdt = "Ciclo continuo: ultimo train A %s" % fmt_dt(cont_cand.get("created_at"))
        cbits = []
        if cont_cand.get("model_version"):
            cbits.append(str(cont_cand.get("model_version")))
        if cont_cand.get("decision"):
            cbits.append("decisione %s" % cont_cand.get("decision"))
        if cont_cand.get("candidate_skill") is not None:
            cbits.append("skill %+.2f%%" % (cont_cand["candidate_skill"] * 100.0))
        if cbits:
            cdt += " (%s)" % ", ".join(cbits)
        cont_train_parts.append(cdt)
    elif cont_tn.get("last_run_at"):
        cont_train_parts.append("Ciclo continuo: ultimo train A %s (%s)" % (
            fmt_dt(cont_tn.get("last_run_at")), cont_tn.get("decision") or cont_tn.get("last_status") or "n.d."))
    if cont_tn.get("error"):
        cont_train_parts.append("Ciclo continuo: ultimo errore %s" % cont_tn.get("error"))
    if tr_times:
        last_tr = max(tr_times)
        detail_tr = "A legacy: %s (%s) · A multi-lead: %s (%s) · B: %s (%s)" % (
            a_latest.get("model_version"), fmt_dt(a_latest.get("created_at")),
            ml.get("model_version"), fmt_dt((ml.get("model") or {}).get("created_at")),
            b_latest.get("model_version"), fmt_dt(b_latest.get("created_at")))
        if cont_train_parts:
            detail_tr += " · " + " · ".join(cont_train_parts)
        src_tr = "metrics/nowcast_ml/*; metrics/nowcast_ml_multilead/latest.json; metrics/structure_ml/*"
        if cont_avail:
            src_tr += "; metrics/continuous/state.json; metrics/continuous/latest.json; models/continuous/nowcast/*/metadata.json"
        ind.append(_indicator("last_training", 5, "Ultimo training", fmt_dt(last_tr), "Sperimentale", "yellow",
                              detail_tr, src_tr,
                              "Il training completato NON e' di per se' verde: resta sperimentale finche' non validato e attivato. La data e' la piu' recente fra legacy, multi-lead, Motore B e ciclo continuo."))
    else:
        ind.append(_indicator("last_training", 5, "Ultimo training", "n.d.", "Non disponibile", "gray",
                              "Nessuna data di training trovata.", "metrics/**/latest.json", "Serve una metrica con created_at."))

    # 6. Last validation
    if tr_times or italia.get("available"):
        val_parts = []
        if a_latest.get("skill") is not None:
            val_parts.append("A skill %+.2f%% (n=%s/%s gg)" % (a_latest["skill"] * 100.0, a_latest.get("val_n"), a_latest.get("val_days")))
        if b_latest.get("auc_logistic") is not None:
            val_parts.append("B ROC-AUC %.4f vs baseline %.4f" % (b_latest["auc_logistic"], b_latest.get("auc_baseline") or float("nan")))
        if cont_cand:
            cval = "Ciclo continuo A: validazione %s" % fmt_dt(cont_cand.get("created_at"))
            if cont_cand.get("candidate_skill") is not None:
                cval += " skill %+.2f%%" % (cont_cand["candidate_skill"] * 100.0)
            if cont_cand.get("candidate_mse") is not None:
                cval += " MSE %s vs champion %s" % (
                    fmt_num(cont_cand.get("candidate_mse"), 2), fmt_num(cont_cand.get("current_mse"), 2))
            if cont_cand.get("decision"):
                cval += " · decisione %s" % cont_cand.get("decision")
            if cont_cand.get("decision_reason"):
                cval += " (%s)" % cont_cand.get("decision_reason")
            val_parts.append(cval)
        if italia.get("available"):
            val_parts.append("Italia %s" % fmt_dt(italia.get("generated_at")))
        if val_parts:
            vstate = "In validazione" if (a_latest.get("gate_passed") is True and a_latest.get("active") is not True) else (
                "Non conclusivo" if b_latest.get("gate_passed") is False else "Sperimentale")
            vdate = fmt_dt(max(tr_times) if tr_times else italia.get("generated_at"))
            ind.append(_indicator("last_validation", 6, "Ultima validazione", vdate,
                                  vstate, "yellow", " · ".join(val_parts),
                                  "metrics/nowcast_ml/; metrics/nowcast_ml_italia.json; metrics/nowcast_ml_italia_real.json; metrics/structure_ml/; metrics/continuous/state.json; models/continuous/nowcast/*/metadata.json",
                                  "Gate superato = candidato revisionabile, non attivazione. Validazione su 6 eventi = non conclusivo. Ciclo continuo: confronto diagnostico su VALIDATION congelata, nessuna promozione."))
        else:
            ind.append(_indicator("last_validation", 6, "Ultima validazione", "n.d.", "Non disponibile", "gray",
                                  "Nessun esito di validazione pubblicato.", "metrics/**", "Metriche di validazione assenti."))
    else:
        ind.append(_indicator("last_validation", 6, "Ultima validazione", "n.d.", "Non disponibile", "gray",
                              "Nessun esito di validazione pubblicato.", "metrics/**", "Metriche di validazione assenti."))

    # 7. Model versions
    vers = []
    if a_latest.get("model_version"):
        vers.append("A legacy " + str(a_latest.get("model_version")))
    if ml.get("model_version"):
        vers.append("A multi-lead " + str(ml.get("model_version")))
    if b_latest.get("model_version"):
        vers.append("B " + str(b_latest.get("model_version")))
    ck = (lab.get("models") or {}).get("checkpoints") or []
    if vers:
        ind.append(_indicator("model_versions", 7, "Versione dei modelli", " · ".join(vers), "Sperimentale", "yellow",
                              "%d checkpoint .npz presenti in models/ (nessuno sovrascritto dalla dashboard). Teacher: %s." % (
                                  len(ck), b_latest.get("teacher_state") or "n.d."),
                              "models/nowcast_ml/; models/structure_ml/",
                              "Versioni correnti; lo storico checkpoint e' in sola lettura."))
    else:
        ind.append(_indicator("model_versions", 7, "Versione dei modelli", "n.d.", "Non disponibile", "gray",
                              "Nessun modello pubblicato.", "models/", "Nessuna versione trovata."))

    # 8. Frames available
    radar_ok = as_int(ra_counts.get("ok"))
    rr = (lab.get("datasets") or {}).get("real_radar") or {}
    if (radar_ok is not None and radar_ok > 0) or (rv_frames or 0) > 0 or rr.get("n_frames"):
        val_f = "Radar SRI %s frame · RainViewer %s frame · REAL_RADAR %s frame (%s gg)" % (
            fmt_int(radar_ok), fmt_int(rv_frames), fmt_int(rr.get("n_frames")), fmt_int(rr.get("n_days")))
        ind.append(_indicator("frames_available", 8, "Numero di frame disponibili", "%s frame radar" % fmt_int(radar_ok if radar_ok is not None else rv_frames),
                              "Operativo", "green", val_f,
                              "data/radar_archive/index.json; data/rainviewer/; data/datasets/real_radar/manifest.json",
                              "Disponibilita' dei dati radar (non e' una promozione del modello)."))
    else:
        ind.append(_indicator("frames_available", 8, "Numero di frame disponibili", "n.d.", "Non disponibile", "gray",
                              "Nessun frame radar/archivio pubblicato.", "data/radar_archive/; data/rainviewer/",
                              "Conteggio frame disponibili."))

    # 9. Events available
    st_ds = (lab.get("datasets") or {}).get("structure_ml") or {}
    n_ev = st_ds.get("n_events")
    rec_ev = (st_ds.get("recorder") or {}).get("events")
    if n_ev is not None or (rec_ev or 0) > 0:
        enough = isinstance(n_ev, int) and n_ev >= 10
        ind.append(_indicator("events_available", 9, "Numero di eventi disponibili",
                              "%s eventi etichettati · %s eventi recorder" % (fmt_int(n_ev), fmt_int(rec_ev if rec_ev is not None else 0)),
                              "Sperimentale" if enough else "Non conclusivo", "yellow",
                              "Dataset structure_ml: %s celle, %s positivi, %s eventi (seed + recorder). Soglia di conclusivita' indicativa: >=10 eventi; con meno la valutazione e' NON CONCLUSIVA — CAMPIONI INSUFFICIENTI. Recorder reale: %s righe, %s eventi distinti." % (
                                  fmt_int(st_ds.get("n_cells")), fmt_int(st_ds.get("n_positives")), fmt_int(n_ev),
                                  fmt_int((st_ds.get("recorder") or {}).get("rows")), fmt_int(rec_ev if rec_ev is not None else 0)),
                              "metrics/structure_ml/latest.json; data/structure_ml/events/*.jsonl",
                              "Eventi indipendenti etichettati per il Motore B."))
    else:
        ind.append(_indicator("events_available", 9, "Numero di eventi disponibili", "n.d.", "Non disponibile", "gray",
                              "Nessun evento etichettato pubblicato.", "metrics/structure_ml/; data/structure_ml/events/",
                              "Conteggio eventi etichettati."))

    # 10. Data coverage
    cov = rr.get("target_coverage")
    if cov is not None:
        cstate = "Operativo" if (cov >= 0.95 and rr.get("leakage") is not True) else "Sperimentale"
        ind.append(_indicator("data_coverage", 10, "Copertura dei dati", "%s dei target osservati" % fmt_pct(cov),
                              cstate, "green" if cstate == "Operativo" else "yellow",
                              "REAL_RADAR: %s target osservati su %s coppie campione-lead (mancanti %s, mai riempiti con zero); split: %s; leakage tra split: %s. Griglia Italia: 100%% terra con 2.610 tile (304.935 px)." % (
                                  fmt_int(rr.get("observed_total")), fmt_int((rr.get("observed_total") or 0) + (rr.get("missing_total") or 0)),
                                  fmt_int(rr.get("missing_total")),
                                  ", ".join("%s %s" % (k, fmt_int((v or {}).get("n_samples"))) for k, v in (rr.get("splits") or {}).items() if k.startswith("REAL")),
                                  "sì" if rr.get("leakage") is True else ("no" if rr.get("leakage") is False else "n.d.")),
                              "data/datasets/real_radar/manifest.json",
                              "Copertura dei target e dei dati di input; i target mancanti restano mancanti."))
    else:
        ind.append(_indicator("data_coverage", 10, "Copertura dei dati", "n.d.", "Non disponibile", "gray",
                              "Manifest del dataset REAL_RADAR assente.", "data/datasets/real_radar/manifest.json",
                              "Copertura dei target."))

    # 11. Acquisition quality
    if ra_counts:
        ok_n = as_int(ra_counts.get("ok")) or 0
        bad_n = sum(as_int(ra_counts.get(k)) or 0 for k in ("error", "qc_failed", "missing", "slot_mismatch"))
        if ok_n > 0 and bad_n == 0:
            qstate, qcolor = "Operativo", "green"
        elif ok_n == 0 and bad_n > 0:
            qstate, qcolor = "Errore", "red"
        else:
            qstate, qcolor = "Sperimentale", "yellow"
        ind.append(_indicator("acquisition_quality", 11, "Qualità delle acquisizioni",
                              "ok %s · problemi %s" % (fmt_int(ok_n), fmt_int(bad_n)), qstate, qcolor,
                              "Archivio radar SRI: ok %s, error %s, qc_failed %s, missing %s, slot_mismatch %s, gap %s, longest_gap %s s. Ultimo tentativo: %s · %s." % (
                                  ra_counts.get("ok"), ra_counts.get("error"), ra_counts.get("qc_failed"),
                                  ra_counts.get("missing"), ra_counts.get("slot_mismatch"), ra_counts.get("n_gaps"),
                                  ra_counts.get("longest_gap_s"), ra_attempt.get("status") or "n.d.", ra_attempt.get("slot_utc") or "n.d."),
                              "data/radar_archive/index.json",
                              "Qualita' delle acquisizioni radar; errori => rosso."))
    else:
        ind.append(_indicator("acquisition_quality", 11, "Qualità delle acquisizioni", "n.d.", "Non disponibile", "gray",
                              "Indice archivio radar assente.", "data/radar_archive/index.json", "QC delle acquisizioni."))

    # 12. LIVE_SHADOW
    ls = (lab.get("datasets") or {}).get("live_shadow") or {}
    lt = (lab.get("datasets") or {}).get("live_training") or {}
    p_tot = ls.get("predictions_total")
    v_tot = ls.get("verified_total")
    if p_tot is None and v_tot is None and not ls.get("manifest_available"):
        ind.append(_indicator("live_shadow", 12, "Stato LIVE_SHADOW", "n.d.", "Non disponibile", "gray",
                              "Manifest LIVE_SHADOW assente.", "data/datasets/LIVE_SHADOW/manifest.json",
                              "LIVE_SHADOW: previsioni registrate prima del target e verificate quando arriva."))
    else:
        if (v_tot or 0) > 0:
            lstate, lcolor = "Operativo", "green"
        elif (p_tot or 0) > 0:
            lstate, lcolor = "In validazione", "yellow"
        else:
            lstate, lcolor = "Non disponibile", "gray"
        ind.append(_indicator("live_shadow", 12, "Stato LIVE_SHADOW",
                              "%s previsioni · %s verificate" % (fmt_int(p_tot), fmt_int(v_tot)), lstate, lcolor,
                              "Manifest: %s. Lotti live di training (NON LIVE_SHADOW): legacy %s lotti / %s campioni; multi-lead %s record (%s)." % (
                                  ls.get("status") or "n.d.", fmt_int(lt.get("legacy_batches")), fmt_int(lt.get("legacy_samples")),
                                  fmt_int(lt.get("multilead_records")), ", ".join(lt.get("multilead_days") or []) or "n.d."),
                              "data/datasets/LIVE_SHADOW/manifest.json; predictions.jsonl; verified.jsonl",
                              "LIVE_SHADOW e' verde solo con previsioni verificate contro il target osservato."))

    # 13. Gates and tests
    g = gate_doc or {}
    tests_yml = (root / ".github" / "workflows" / "tests.yml").is_file()
    if not g:
        ind.append(_indicator("gates_tests", 13, "Gate e test", "n.d.", "Non disponibile", "gray",
                              "metrics/gate.json assente; workflow test CI %s." % ("presente" if tests_yml else "assente"),
                              "metrics/gate.json; .github/workflows/tests.yml", "Gate pre-registrati e test automatici."))
    else:
        a_gate = "superato" if ((g.get("nowcast_ml") or {}).get("passed") is True) else "non superato"
        b_gate = "superato" if ((g.get("structure_ml") or {}).get("passed") is True) else "non superato"
        ml_gate = g.get("nowcast_ml_multilead") or {}
        any_g = g.get("any_gate_passed") is True
        gstate = "In validazione" if any_g else "Sperimentale"
        ind.append(_indicator("gates_tests", 13, "Gate e test",
                              "A %s · B %s · attivazione: %s" % (a_gate, b_gate, "sì" if g.get("activated") is True else "nessuna"),
                              gstate, "yellow",
                              "Gate A: %s. Gate B: %s. Multi-lead: %s. any_gate_passed=%s, activated=%s. Test CI: workflow %s (esito non pubblicato nel sito statico)." % (
                                  a_gate, b_gate, "solo diagnostica" if ml_gate.get("diagnostic_only") else ("superato" if ml_gate.get("passed") is True else "non valutato"),
                                  g.get("any_gate_passed"), g.get("activated"), "presente" if tests_yml else "assente"),
                              "metrics/gate.json; .github/workflows/tests.yml",
                              "Gate superato = candidato revisionabile, non attivazione automatica; nessun pulsante attiva modelli."))

    counts = {"green": 0, "yellow": 0, "red": 0, "gray": 0}
    for x in ind:
        counts[x["color"]] = counts.get(x["color"], 0) + 1
    return {"generated_at": iso_z(dt.datetime.now(dt.timezone.utc).replace(microsecond=0)),
            "freshness": fresh, "indicators": ind,
            "legend": {"colors": STATUS_COLORS, "states": STATUS_STATES, "freshness": STATUS_FRESHNESS},
            "summary": counts, "count": len(ind)}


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
    lab = extract_lab(root, nowcast, structure, recorder, italia)
    continuous = extract_continuous(root)
    status = build_status(root, nowcast, structure, recorder, italia, lab, gate_doc, continuous=continuous)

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
              parse_iso(italia.get("generated_at")),
              parse_iso((continuous.get("latest_candidate") or {}).get("created_at")) if isinstance(continuous.get("latest_candidate"), dict) else None,
              parse_iso(((continuous.get("last_cycle") or {}).get("generated_at"))) if isinstance(continuous.get("last_cycle"), dict) else None):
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
            "continuous": continuous,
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
        "continuous": continuous,
        "italia": italia,
        "status": status,
        "lab": lab,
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
    lab_logic_js = _read_asset("lab_logic.js", "window.MRNextLab = window.MRNextLab || {};")
    lab_ui_js = _read_asset("lab_ui.js", "")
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
    parts.append("<title>MeteoRisk Next — console operativa: stato, motori ML, laboratorio e revisione</title>\n")
    parts.append('<meta name="description" content="Console operativa MeteoRisk Next: stato generale con 13 indicatori, Motore A nowcast_ml, Motore B structure_ml, parametri e Experiment Lab (solo simulazioni locali), revisione manuale versionata, archivio annotazioni, sezione Machine Learning. Nessun modello è attivo in produzione.">\n')
    parts.append('<link rel="icon" href="data:,">\n')
    parts.append("<style>\n" + css + "\n</style>\n</head>\n<body class=\"mode-simple\">\n")
    parts.append('<a class="skip" href="#contenuto">Salta al contenuto</a>\n')
    parts.append('<div class="wrap">\n')
    parts.append('<header class="hero">\n')
    parts.append('<div class="hero-top"><p class="eyebrow">MeteoRisk Next · laboratorio ML</p>\n')
    parts.append('<div class="mode-toggle" role="group" aria-label="Modalità di visualizzazione (SEMPLICE o AVANZATA)"><button type="button" class="mode-btn" id="mode-simple" data-mode="simple" aria-pressed="true">SEMPLICE</button><button type="button" class="mode-btn" id="mode-advanced" data-mode="advanced" aria-pressed="false">AVANZATA</button></div></div>\n')
    parts.append('<h1>MeteoRisk Next — console operativa</h1>\n')
    parts.append('<p class="lead">Stato generale, <strong>Motore A</strong> (nowcasting radar, +5…+60 min), <strong>Motore B</strong> (riconoscimento strutture temporalesche), recorder, <strong>parametri</strong> ed <strong>Experiment Lab</strong> (solo simulazioni locali), <strong>revisione manuale</strong> versionata, <strong>archivio</strong> e sezione <strong>Machine Learning</strong>. Entrambi i motori restano <strong>sperimentali / shadow</strong>: nessun modello è attivo in produzione.</p>\n')
    parts.append('<p class="meta">Ultimo dato: <strong>%s</strong> · Pagina generata: <time datetime="%s">%s</time> · <a href="data.json">data.json</a> · <a href="%s" rel="noopener">repo GitHub</a> · <a href="%s" rel="noopener">MeteoRisk-Light-v2</a> · <a href="%s/blob/main/docs/DASHBOARD.md" rel="noopener">docs/DASHBOARD.md</a></p>\n' % (
        esc(fmt_dt(upd)), esc(gen or ""), esc(fmt_dt(gen)), REPO_URL, V2_SITE, REPO_URL))
    parts.append('<p class="note" role="note"><strong>Nessun modello è attivo in produzione</strong> (MeteoRisk-Light-v2): <code>active: false</code> per entrambi i motori. Gate superato = candidato revisionabile, non attivazione automatica; il training completato non rende un modello «verde». La dashboard è statica: nessuna scrittura sul repository, nessun token nel browser.</p>\n')
    parts.append("</header>\n")

    parts.append('<nav class="tabs" role="tablist" aria-label="Sezioni della dashboard">\n')
    tabs = [
        ("stato", "Stato generale", ""),
        ("panoramica", "Panoramica", ""),
        ("motore-a", "Motore A · nowcast_ml", ""),
        ("italia", "Italia · Motore A multi-lead", ""),
        ("motore-b", "Motore B · structure_ml", ""),
        ("recorder", "Recorder & confronti", ""),
        ("lab", "Parametri · Experiment Lab", " adv-tab"),
        ("revisione", "Revisione manuale", " adv-tab"),
        ("archivio", "Archivio revisioni", " adv-tab"),
        ("ml", "Machine Learning", ""),
        ("metodo", "Metodologia e limiti", ""),
    ]
    for i, (tid, label, extra) in enumerate(tabs):
        parts.append('<button class="tab%s" role="tab" id="tab-%s" aria-controls="panel-%s" aria-selected="%s" tabindex="%s" data-tab="%s">%s</button>\n' % (
            extra, tid, tid, "true" if i == 0 else "false", "0" if i == 0 else "-1", tid, esc(label)))
    parts.append("</nav>\n")
    parts.append('<noscript><p class="note">Questa dashboard usa JavaScript inline (nessuna CDN) per grafici e interazioni. Abilita JavaScript per vederla; i dati grezzi sono in <a href="data.json">data.json</a>.</p></noscript>\n')

    parts.append('<main id="contenuto">\n')

    # --- Stato generale (6.1): 13 indicatori, 4 colori, 6 stati
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-stato" aria-labelledby="tab-stato" tabindex="0">\n')
    parts.append('<h2>Stato MeteoRisk Next</h2>\n')
    parts.append('<p class="sub">Tredici indicatori calcolati dai file pubblicati (<code>metrics/</code>, <code>models/</code>, <code>data/</code>, <code>predictions/</code>). Ogni indicatore ha un <strong>colore</strong> (verde = operativo e verificato, giallo = sperimentale o con limitazioni, rosso = errore o regressione, grigio = dato mancante o funzione non disponibile) e uno dei <strong>sei stati</strong>: Operativo, Sperimentale, In validazione, Non conclusivo, Non disponibile, Errore. <strong>Il training completato non rende verde un modello</strong>: verde solo con evidenza operativa verificata; se un dato manca si mostra «n.d.» e non si inventa nulla.</p>\n')
    parts.append('<div id="status-legend" class="status-legend" aria-label="Legenda colori e stati"></div>\n')
    parts.append('<p class="small muted" id="status-summary" role="status" aria-live="polite"></p>\n')
    parts.append('<div id="status-indicators" class="status-grid" aria-live="polite"></div>\n')
    parts.append('<div class="card"><h3>Come leggere gli indicatori</h3><ul class="limits">'
                 '<li><strong>Verde</strong>: operativo e verificato (es. raccolta dati con archivio fresco e senza errori, LIVE_SHADOW con previsioni verificate).</li>'
                 '<li><strong>Giallo</strong>: sperimentale, in validazione o non conclusivo (es. gate superato ma modello non attivo; pochi eventi).</li>'
                 '<li><strong>Rosso</strong>: errore o regressione dichiarati nei file (es. errori del recorder).</li>'
                 '<li><strong>Grigio</strong>: dato mancante o funzione non disponibile (n.d.).</li>'
                 '<li>I dettagli e la fonte di ogni indicatore sono nella card stessa; la sezione <button type="button" class="linkbtn" data-goto="ml">Machine Learning</button> spiega modelli, dataset e limiti.</li></ul></div>\n')
    parts.append('</section>\n')

    # --- Panoramica
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-panoramica" aria-labelledby="tab-panoramica" tabindex="0" hidden>\n')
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
    parts.append('<div class="card" id="a-continuous-card">\n<h3>Ciclo di apprendimento continuo — Motore A (EXPERIMENTAL, nessuna promozione)</h3>\n<div id="a-continuous"></div>\n<p class="small muted">Fonte: <code>metrics/continuous/state.json</code>, <code>metrics/continuous/latest.json</code>, <code>models/continuous/nowcast/*/metadata.json</code>. Ogni checkpoint resta <code>active: false</code>, <code>promoted: false</code>; la decisione elegge solo il champion sperimentale interno per il warm start.</p>\n</div>\n')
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
    _sdoc = ((data.get("nowcast_ml") or {}).get("samples") or {})
    _smodel = _sdoc.get("model_version") or "nowcast_ml-20261231T110149Z"
    parts.append(
        '<p class="note small" id="a-sample-caption" role="note"><strong>Campioni di esempio (non l\'intero dataset):</strong> '
        '4/giorno del seed (validazione, 16 gg) + 8/giorno live (2 gg) = 80 campioni mostrati. '
        'Il dataset completo del training è <strong>1.944 campioni = 81 giorni × 4 emissioni × 6 patch da 16×16 km</strong>: '
        'il modello lavora a patch, non sull\'intera Italia (24 patch/giorno da 16×16 km ≈ 2% della terra italiana, su 2.610 tile). '
        'I campioni qui mostrati vengono dal <strong>modello seed legacy +5 min</strong> <code>' + esc(_smodel) + '</code> e dai lotti live — '
        '<strong>NON</strong> dal modello multi-lead né dal modello reale 3A <code>nowcast_ml_real-20261231T152909Z</code> '
        '(valutato nella scheda <button type="button" class="linkbtn" data-goto="italia">Italia</button>, selettore «Modelli valutati»).</p>\n')
    parts.append('<p class="small muted" id="a-sample-info" role="status" aria-live="polite"></p>\n')
    parts.append('<div id="a-sample-empty" class="empty" hidden></div>\n')
    parts.append('<div class="panels" id="a-panels">\n')
    for key, title in (("input", "Input (ultimo frame)"), ("pred", "Predizione +5 min"), ("obs", "Osservato +5 min"), ("persist", "Persistenza (baseline)")):
        parts.append('<figure class="panel"><figcaption>%s</figcaption><canvas class="grid-canvas" id="cv-%s" width="256" height="256" role="img" aria-label="Patch %s"></canvas><div class="panel-meta" id="meta-%s"></div></figure>\n' % (esc(title), key, esc(title), key))
    parts.append('<figure class="panel"><figcaption>Differenza (predizione − osservato)</figcaption><canvas class="grid-canvas diff-canvas" id="cv-diff" width="256" height="256" role="img" aria-label="Mappa della differenza tra predizione e osservato"></canvas><div class="panel-meta" id="meta-diff"></div></figure>\n')
    parts.append('</div>\n')
    parts.append('<div class="scale-row"><span class="small muted">Scala pioggia (mm/h, log):</span><span class="colorbar" aria-hidden="true"></span><span class="small muted">0 → 0,1 → 1 → 5 → 20 → 100 mm/h</span> <span class="small muted">· Differenza: <span class="diff-legend-over">rosso = sovrastima</span> / <span class="diff-legend-under">blu = sottostima</span> (unità q)</span></div>\n')
    parts.append('<p class="small muted">La persistenza è l\'ultimo frame di input (skip residuale del modello): i pannelli Input e Persistenza mostrano lo stesso frame, per definizione. Le celle sono 16×16 px = 16×16 km a 1 km; la scala colori usa q = round(255·log1p(R)/log1p(100)). Il pannello Differenza mostra q_pred − q_obs per cella.</p>\n')
    parts.append('</div>\n')

    parts.append('<div class="card" id="a-multilead-card">\n')
    parts.append('<div class="card-head"><h3>Motore A multi-lead (+5…+60 min) — stato esperimento, metriche per lead e confronto baseline</h3><div class="controls">'
                 '<label class="ctl">Lead <select id="a-ml-lead" aria-label="Lead multi-lead selezionato"></select></label>'
                 '</div></div>\n')
    parts.append('<p class="small muted">Fonte: <code>metrics/nowcast_ml_multilead/latest.json</code> e <code>models/nowcast_ml/multilead.json</code> (validazione seed 16 giorni tenuti fuori dal training). Baseline confrontate: <strong>persistenza</strong> (ultimo frame ripetuto a ogni lead) e <strong>rollout ricorsivo del modello legacy +5</strong>. Il multi-lead non ha un gate pre-registrato: solo diagnostica.</p>\n')
    parts.append('<div id="a-multilead-status" class="kv-wrap"></div>\n')
    parts.append('<div id="a-real-exp" hidden></div>\n')
    parts.append('<div class="charts">\n')
    parts.append('<div class="chart-card"><h4>Skill vs persistenza per lead (%, modello e baseline rollout)</h4><div id="a-ml-legend" class="legend"></div><div id="a-ml-chart-skill" class="chart-box" tabindex="0" role="img" aria-label="Grafico skill per lead Motore A multi-lead"></div></div>\n')
    parts.append('<div class="chart-card"><h4>MSE modello vs persistenza per lead (q²)</h4><div id="a-ml-legend-mse" class="legend"></div><div id="a-ml-chart-mse" class="chart-box" tabindex="0" role="img" aria-label="Grafico MSE per lead Motore A multi-lead"></div></div>\n')
    parts.append('</div>\n')
    parts.append('<div id="a-ml-lead-detail" class="panel"></div>\n')
    parts.append('<div id="a-ml-table" class="table-wrap"></div>\n')
    parts.append('<p class="small muted">Seleziona un lead dal menu (o clicca una riga della tabella): grafici, dettaglio e confronti si aggiornano. I lead senza dati sufficienti restano «n.d.».</p>\n')
    parts.append('</div>\n')

    parts.append('<div class="card" id="a-live-shadow-card">\n<h3>LIVE_SHADOW — previsioni registrate prima del target e verificate</h3>\n<div id="a-live-shadow"></div>\n</div>\n')

    parts.append('<div class="card">\n<h3>Ultima inferenza shadow (blocchi attivi)</h3>\n<div id="a-live-inference"></div>\n</div>\n')

    parts.append('<div class="card">\n<div class="card-head"><h3>Run giornaliere Motore A</h3></div>\n')
    parts.append('<div class="controls"><label class="ctl">Filtra <input type="search" id="a-table-filter" placeholder="data, stato, gate, versione…" aria-label="Filtra tabella Motore A"></label>'
                 '<label class="ctl">Gate <select id="a-table-gate" aria-label="Filtro gate Motore A"><option value="all">tutti</option><option value="passed">superato</option><option value="failed">non superato</option></select></label></div>\n')
    parts.append('<div id="a-table" class="table-wrap"></div>\n</div>\n')
    parts.append('</section>\n')

    # --- Italia (Engine A multi-lead national evaluation)
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-italia" aria-labelledby="tab-italia" tabindex="0" hidden>\n')
    parts.append('<h2>Italia — Motore A multi-lead (+5…+60 min)</h2>\n')
    parts.append('<p class="sub">Valutazione nazionale su <strong>tutta la terra italiana</strong> (304.935 pixel a 1 km, 2.610 tile 16×16 km con passo 12 km) dei modelli ML multi-lead <code>nowcast_ml</code> fino a <strong>+60 min</strong>, contro <strong>persistenza</strong> a ogni lead e — dove disponibile — contro il nowcast di produzione <strong>MeteoRisk-Light-v2</strong> (serie ufficiale <code>nowcast_verification.json</code>, lead 15/30/60). Modelli sperimentali/<code>shadow_candidate</code>, <code>active: false</code>: nessuna attivazione.</p>\n')
    parts.append('<div id="it-empty" class="empty" hidden>Valutazione Italia non ancora disponibile: eseguire il workflow <code>eval-nowcast-ml</code> (metrics/nowcast_ml_italia.json assente).</div>\n')
    parts.append('<div id="it-body">\n')
    parts.append('<div class="card" id="it-intro"><h3>A cosa serve questa scheda</h3>'
                 '<p><strong>Risponde a:</strong> il modello batte la persistenza e il nowcast di produzione? Dove? Ogni tile da 16 km dell\'Italia (2.610) × 12 lead: verde = ML meglio della persistenza, rosso = peggio; sotto: confronto col nowcast di produzione (CSI).</p>'
                 '<div class="controls"><label class="ctl">Modelli valutati <select id="it-model-select" aria-label="Modello valutato sulla scheda Italia"></select></label><span class="small muted" id="it-model-note" role="status" aria-live="polite"></span></div>'
                 '<p class="small muted" id="it-model-line"></p></div>\n')
    parts.append('<div id="it-cards" class="cards" aria-label="Numeri chiave Italia"></div>\n')
    parts.append('<div class="note" role="note"><strong>Onestà sui risultati</strong>: ogni modello ha il proprio JSON (selettore «Modelli valutati») e i propri limiti (elencati in fondo). Il <strong>Seed multi-lead</strong> è addestrato sul seed di 81 giorni (65 in training, 16 di validazione tenuti fuori) e aggiornato in warm-start con i lotti live; il <strong>Real 3A</strong> è addestrato su REAL_RADAR (53 gg train, 12 gg validation, 16 gg test: il periodo «val» è il test indipendente, «all81» include 53 gg di training). Le mappe e le tabelle mostrano il modello e il periodo scelti. Dove il ML non batte la persistenza o la produzione il valore è negativo ed è mostrato così com\'è. Il confronto con v2 avviene su domini diversi (terra italiana vs dominio nowcast) e solo su CSI/POD/FAR (la serie v2 non pubblica MSE).</div>\n')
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
    parts.append('<p class="sub">Student 2D (logistic L2 + MLP) su 12 feature di celle ≥35 dBZ, etichette proxy da eventi mesociclone DWD (livello L0); valutazione leave-one-event-out (LOEO) contro la baseline obbligatoria <code>max_dbz</code>. Le uscite sono classificazioni binarie sperimentali: <strong>nessuna conferma di supercella</strong> e nessuna delle 9 classi dell\'ontologia viene dichiarata.</p>\n')
    parts.append('<div id="b-conclusive-warning" class="note warn-note" role="alert" hidden></div>\n')
    parts.append('<div class="card">\n<h3>Dataset: dati reali e seed separati · esperimenti · metriche</h3>\n')
    parts.append('<div id="b-dataset-cards" class="cards cards-2"></div>\n')
    parts.append('<div id="b-metrics-table" class="table-wrap"></div>\n')
    parts.append('<p class="small muted">Metriche out-of-fold LOEO pubblicate in <code>metrics/structure_ml/latest.json</code>. Intervalli di confidenza (CI) e Brier: mostrati solo se pubblicati nei JSON; altrimenti «n.d.». La baseline obbligatoria è la singola feature <code>max_dbz</code>.</p>\n')
    parts.append('<div class="charts">\n<div class="chart-card"><div class="card-head"><h4>Esperimenti: fold per evento (LOEO)</h4></div><div id="b-folds-table" class="table-wrap"></div></div>\n')
    parts.append('<div class="chart-card"><div class="card-head"><h4>Ontologia a 9 classi — stato di validazione</h4></div><div id="b-classes-table" class="table-wrap"></div><p class="small muted">Classi multilabel dell\'ontologia <code>engines/structure_ml/schemas/ontology_v1.json</code> (con astensione UNKNOWN / UNCERTAIN / NOT_PRESENT). Le etichette attuali sono un proxy binario L0; per le classi non ci sono esempi pubblicati: restano visibili come «n.d.» e marcate NON CONCLUSIVO — CAMPIONI INSUFFICIENTI.</p></div>\n')
    parts.append('</div>\n</div>\n')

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

    # --- Parametri + Experiment Lab (6.4, 6.5) — avanzata
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-lab" aria-labelledby="tab-lab" tabindex="0" hidden>\n')
    parts.append('<h2>Parametri e Experiment Lab</h2>\n')
    parts.append('<p class="sub">Inventario dei parametri realmente presenti nel codice, con categoria (visualizzazione, elaborazione, training, validazione, soglia scientifica) ed effetto dichiarato. Si modificano <strong>solo</strong> i parametri esposti in sicurezza: le modifiche valgono <strong>esclusivamente per le simulazioni locali nel browser</strong>, non vengono inviate a nessun server e non cambiano modelli, checkpoint, configurazioni operative o dati ufficiali. Tutto si ripristina con <strong>RESET</strong>.</p>\n')
    parts.append('<div class="note" role="note"><strong>Separazione netta</strong>: configurazione predefinita (dal codice) · configurazione sperimentale (salvata solo in <code>localStorage</code>) · parametri temporanei di sessione · annotazioni manuali · dati ufficiali (in sola lettura). Nessun pulsante di questa pagina modifica modelli o dati ufficiali. Salvataggio locale nel browser con export/import; se il browser non permette <code>localStorage</code> resta valido solo per la sessione.</div>\n')
    parts.append('<div id="lab-storage-banner" class="small muted" role="status"></div>\n')
    parts.append('<div class="card">\n<div class="card-head"><h3>Parametri Motore A (11)</h3><div class="controls"><button type="button" class="btn ghost" id="lab-reset-a">RESET Motore A</button></div></div>\n<div id="lab-params-a" class="params-grid"></div>\n<p class="small muted">Fonte: <code>engines/nowcast_ml/</code> (multilead.py, features.py, model.py, train.py, train_multilead.py, eval_italia.py, dpc.py). I parametri bloccati sono inventariati ma non modificabili perché legati all\'architettura del checkpoint.</p>\n</div>\n')
    parts.append('<div class="card">\n<div class="card-head"><h3>Parametri Motore B (7)</h3><div class="controls"><button type="button" class="btn ghost" id="lab-reset-b">RESET Motore B</button></div></div>\n<div id="lab-params-b" class="params-grid"></div>\n<p class="small muted">Fonte: <code>engines/structure_ml/</code> (recorder.py, events.py, schemas/doppler_params_v1.json, model.py, train.py) e <code>schemas/ontology_v1.json</code>. Le soglie Doppler sono un <strong>placeholder non calibrato</strong> dichiarato nel file di schema.</p>\n</div>\n')
    parts.append('<div class="card">\n<div class="controls"><button type="button" class="btn ghost" id="lab-params-export">Esporta parametri (JSON)</button><label class="btn ghost" for="lab-params-import-file">Importa parametri (JSON)</label><input type="file" id="lab-params-import-file" accept=".json,application/json" hidden></div>\n<p class="small muted" id="lab-params-msg" role="status"></p>\n</div>\n')

    parts.append('<div class="card" id="experiment-lab">\n<div class="card-head"><h3>EXPERIMENT LAB — 8 azioni + RESET</h3></div>\n')
    parts.append('<p class="small muted">Le simulazioni girano interamente nel browser sui JSON pubblicati e sono etichettate <strong>SIMULAZIONE</strong>: non modificano checkpoint, configurazioni operative né dati ufficiali.</p>\n')
    parts.append('<ol class="lab-steps">\n')
    parts.append('<li><label class="ctl">1. Seleziona modello <select id="lab-model" aria-label="Modello per la simulazione"><option value="">n.d.</option></select></label></li>\n')
    parts.append('<li><label class="ctl">2. Seleziona versione <select id="lab-version" aria-label="Versione per la simulazione"><option value="">n.d.</option></select></label></li>\n')
    parts.append('<li><button type="button" class="btn" id="lab-apply-params">3. Applica i parametri correnti alla simulazione</button> <span class="small muted" id="lab-applied"></span></li>\n')
    parts.append('<li><button type="button" class="btn primary" id="lab-run">4. Avvia simulazione (locale)</button> <span class="small muted" id="lab-run-note"></span></li>\n')
    parts.append('<li><button type="button" class="btn" id="lab-compare">5. Confronta con il risultato precedente</button></li>\n')
    parts.append('<li><button type="button" class="btn" id="lab-diff">6. Visualizza le differenze</button></li>\n')
    parts.append('<li><input type="text" id="lab-config-name" placeholder="nome configurazione" aria-label="Nome configurazione da salvare" maxlength="60"> <button type="button" class="btn" id="lab-save-config">7. Salva configurazione</button></li>\n')
    parts.append('<li><button type="button" class="btn" id="lab-export">8. Esporta risultati (JSON)</button> <button type="button" class="btn ghost" id="lab-export-csv">Esporta risultati (CSV)</button></li>\n')
    parts.append('<li class="lab-reset-row"><button type="button" class="btn danger" id="lab-reset">RESET — parametri originali + output simulazione</button> <span class="small muted">(non cancella configurazioni salvate né annotazioni)</span></li>\n')
    parts.append('</ol>\n')
    parts.append('<div id="lab-sim-status" role="status" aria-live="polite" class="sim-banner" hidden></div>\n')
    parts.append('<div id="lab-sim-output" class="sim-output"></div>\n')
    parts.append('<div id="lab-diff-output" class="table-wrap" hidden></div>\n')
    parts.append('<div class="card-head" style="margin-top:12px"><h4>Configurazioni salvate (localStorage)</h4></div><div id="lab-saved-configs"></div>\n')
    parts.append('</div>\n')
    parts.append('</section>\n')

    # --- Revisione manuale (6.6) — avanzata
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-revisione" aria-labelledby="tab-revisione" tabindex="0" hidden>\n')
    parts.append('<h2>Revisione manuale</h2>\n')
    parts.append('<p class="sub">Esamina una previsione del Motore A o una classificazione del Motore B, confrontala con il dato originale e registra una valutazione. Ogni salvataggio crea una <strong>nuova annotazione versionata</strong> (append-only): il dato originale non viene mai sovrascritto. Le annotazioni manuali <strong>non sono automaticamente conferme meteorologiche indipendenti L3</strong> (<code>is_independent_L3: false</code>) e non modificano dataset o modelli. Salvataggio locale nel browser + export/import JSON e CSV.</p>\n')
    parts.append('<div class="note" role="note"><strong>Nessun backend</strong>: le revisioni restano nel tuo browser (<code>localStorage</code>). Per conservarle o condividerle usa <button type="button" class="linkbtn" data-goto="archivio">Archivio revisioni → Esporta</button>. Nessuna credenziale o token GitHub è usato nel browser.</div>\n')
    parts.append('<div id="rev-storage-banner" class="small muted" role="status"></div>\n')

    parts.append('<div class="card" id="rev-a-card">\n<h3>Motore A — revisione di una previsione (+5 min)</h3>\n')
    parts.append('<div class="controls"><label class="ctl">Giorno <select id="rev-a-day" aria-label="Giorno revisione Motore A"></select></label><label class="ctl">Campione <select id="rev-a-sample" aria-label="Campione revisione Motore A"></select></label></div>\n')
    parts.append('<p class="small muted" id="rev-a-info"></p>\n')
    parts.append('<div class="panels panels-4" id="rev-a-panels"><figure class="panel"><figcaption>Input</figcaption><canvas class="grid-canvas" id="rev-a-input" width="256" height="256"></canvas><div class="panel-meta" id="rev-a-input-meta"></div></figure><figure class="panel"><figcaption>Predizione +5</figcaption><canvas class="grid-canvas" id="rev-a-pred" width="256" height="256"></canvas><div class="panel-meta" id="rev-a-pred-meta"></div></figure><figure class="panel"><figcaption>Osservato</figcaption><canvas class="grid-canvas" id="rev-a-obs" width="256" height="256"></canvas><div class="panel-meta" id="rev-a-obs-meta"></div></figure><figure class="panel"><figcaption>Persistenza</figcaption><canvas class="grid-canvas" id="rev-a-persist" width="256" height="256"></canvas><div class="panel-meta" id="rev-a-persist-meta"></div></figure></div>\n')
    parts.append('<div class="rev-form">\n<label class="ctl">Esito revisione (7 esiti Motore A) <select id="rev-a-outcome" aria-label="Esito revisione Motore A">')
    for o in ["Previsione corretta", "Intensità sovrastimata", "Intensità sottostimata", "Posizione errata", "Fenomeno non previsto", "Precipitazione prevista ma non osservata", "Osservazione insufficiente"]:
        parts.append('<option value="%s">%s</option>' % (esc(o), esc(o)))
    parts.append('</select></label>\n<label class="ctl">Note <textarea id="rev-a-note" rows="2" maxlength="500" placeholder="motivazione / note (facoltative)"></textarea></label>\n<button type="button" class="btn primary" id="rev-a-save">Salva revisione Motore A (nuova versione)</button><span class="small muted" id="rev-a-msg" role="status"></span>\n</div>\n</div>\n')

    parts.append('<div class="card" id="rev-b-card">\n<h3>Motore B — revisione di una cella etichettata</h3>\n')
    parts.append('<div class="controls"><label class="ctl">Evento <select id="rev-b-event" aria-label="Evento revisione Motore B"></select></label><label class="ctl">Cella <select id="rev-b-cell" aria-label="Cella revisione Motore B"></select></label></div>\n')
    parts.append('<div id="rev-b-detail"></div>\n')
    parts.append('<div class="rev-form">\n<label class="ctl">Esito revisione (7 esiti Motore B) <select id="rev-b-outcome" aria-label="Esito revisione Motore B">')
    for o in ["Classe proposta corretta", "Classe errata", "Classe aggiuntiva", "Classe mancante", "UNKNOWN", "UNCERTAIN", "NOT_PRESENT"]:
        parts.append('<option value="%s">%s</option>' % (esc(o), esc(o)))
    parts.append('</select></label>\n<label class="ctl">Correzione classe (facoltativa, ontologia 9 classi + stati) <select id="rev-b-class" aria-label="Correzione classe Motore B"><option value="">nessuna correzione</option>')
    for cid, lab in [("convective_cell", "1. Cella convettiva"), ("intense_convective_cell", "2. Cella intensa"), ("organized_convective_cell", "3. Cella organizzata"), ("supercell", "4. Supercella"), ("rotation_signature", "5. Rotazione"), ("squall_line", "6. Linea temporalesca"), ("bow_echo", "7. Bow echo"), ("hail_potential", "8. Grandine potenziale"), ("dissipation", "9. Dissipazione"), ("UNKNOWN", "UNKNOWN"), ("UNCERTAIN", "UNCERTAIN"), ("NOT_PRESENT", "NOT_PRESENT")]:
        parts.append('<option value="%s">%s</option>' % (esc(cid), esc(lab)))
    parts.append('</select></label>\n<label class="ctl">Note <textarea id="rev-b-note" rows="2" maxlength="500" placeholder="motivazione / note (facoltative)"></textarea></label>\n<button type="button" class="btn primary" id="rev-b-save">Salva revisione Motore B (nuova versione)</button><span class="small muted" id="rev-b-msg" role="status"></span>\n</div>\n</div>\n')
    parts.append('<div class="card"><h3>Ultime annotazioni salvate nel browser</h3><div id="rev-recent" class="table-wrap"></div></div>\n')
    parts.append('</section>\n')

    # --- Archivio revisioni (6.7) — avanzata
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-archivio" aria-labelledby="tab-archivio" tabindex="0" hidden>\n')
    parts.append('<h2>Archivio revisioni</h2>\n')
    parts.append('<p class="sub">Storico locale consultabile delle annotazioni versionate: revisioni effettuate e ancora aperte, modifiche alle classificazioni, correzioni per evento, risultati precedenti, differenze tra output del modello e revisione. Export <strong>JSON</strong> e <strong>CSV</strong>, import con validazione e versionamento del file esportato. I dati sono nel browser: nessun salvataggio permanente sul server.</p>\n')
    parts.append('<div id="arc-stats" class="cards cards-4"></div>\n')
    parts.append('<div class="controls"><button type="button" class="btn" id="arc-export-json">Esporta JSON</button><button type="button" class="btn" id="arc-export-csv">Esporta CSV</button><label class="btn ghost" for="arc-import-file">Importa JSON/CSV</label><input type="file" id="arc-import-file" accept=".json,.csv,application/json,text/csv" hidden><button type="button" class="btn ghost" id="arc-refresh">Aggiorna</button><label class="ctl">Filtro <select id="arc-filter"><option value="all">tutte</option><option value="open">ancora aperte</option><option value="resolved">risolte</option><option value="corrected">con correzione</option></select></label></div>\n')
    parts.append('<div id="arc-import-msg" role="status" aria-live="polite" class="small"></div>\n')
    parts.append('<div class="card"><h3>Elenco revisioni versionate</h3><div id="arc-list" class="table-wrap"></div></div>\n')
    parts.append('<div class="card"><h3>Modello vs revisione — sintesi descrittiva</h3><div id="arc-evolution"></div><p class="small muted">La «evoluzione» descrive solo l\'accordo tra output del modello e annotazioni manuali locali sul campione revisionato: non è una metrica di prestazione del modello e non modifica i dataset.</p></div>\n')
    parts.append('<div class="card"><h3>Risultati precedenti e versioni</h3><div id="arc-history" class="table-wrap"></div></div>\n')
    parts.append('</section>\n')

    # --- Machine Learning (6.8)
    parts.append('<section class="tabpanel" role="tabpanel" id="panel-ml" aria-labelledby="tab-ml" tabindex="0" hidden>\n')
    parts.append('<h2>Machine Learning — ciclo di apprendimento</h2>\n')
    parts.append('<div class="card"><h3>Che cos\'è un modello ML (in breve)</h3><p class="small muted">Un modello ML è un insieme di parametri numerici (pesi) che vengono <em>appresi</em> da esempi: qui una piccola rete neurale (MLP) o una regressione logistica addestrata su dati radar. Il modello impara a riprodurre un bersaglio (nel Motore A il frame radar successivo; nel Motore B un\'etichetta proxy di evento mesociclone) e viene valutato su dati <strong>non usati</strong> durante il training. <strong>Training completato ≠ modello valido</strong>: servono validazione indipendente, confronto con baseline e numerosità adeguata. I livelli sono <code>EXPERIMENTAL</code> (può produrre previsioni esplorative), <code>SHADOW VALIDATED</code> (valutato su dati successivi e migliore delle baseline, separato dalla produzione), <code>OPERATIONAL CANDIDATE</code> (validazione indipendente robusta, pronto per una decisione manuale). Nessun passaggio automatico tra livelli.</p><p class="small muted">Stato attuale: entrambi i motori sono <strong>sperimentali/shadow</strong> con <code>active: false</code>; nessuna promozione automatica. Se un dato non è pubblicato la tabella mostra «n.d.».</p></div>\n')
    parts.append('<div class="card" id="ml-real-exp-card" hidden><h3>Esperimenti su dati reali (REAL_RADAR / RECORDER) — livello EXPERIMENTAL</h3><div id="ml-real-exp" class="cards cards-2"></div><p class="small muted">Letti in modo tollerante da <code>metrics/*_real/latest.json</code>. Stato sperimentale: nessuna promozione automatica.</p></div>\n')
    parts.append('<div class="card"><h3>Modelli disponibili, versioni e ultimo training</h3><div id="ml-models" class="cards cards-2"></div></div>\n')
    parts.append('<div class="charts">\n<div class="chart-card"><h4>Loss training per epoca (pubblicata)</h4><div id="ml-loss-chart" class="chart-box" tabindex="0" role="img" aria-label="Grafico loss training per epoca"></div><p class="small muted" id="ml-loss-note"></p></div>\n<div class="chart-card"><h4>Evoluzione per versione — validazione</h4><div id="ml-evo-legend" class="legend"></div><div id="ml-evo-chart" class="chart-box" tabindex="0" role="img" aria-label="Evoluzione validazione per versione"></div></div>\n</div>\n')
    parts.append('<div class="card adv-only"><h3>Checkpoint e confronto (sola lettura)</h3><div id="ml-checkpoints" class="table-wrap"></div><p class="small muted">I checkpoint non vengono mai modificati dalla dashboard. Le promozioni seguono la regola di non-regressione registrata in <code>models/nowcast_ml/promotions.jsonl</code> (nessuna attivazione automatica).</p></div>\n')
    parts.append('<div class="card"><h3>Prestazioni per lead — Motore A multi-lead (+5…+60)</h3><div id="ml-leads" class="table-wrap"></div></div>\n')
    parts.append('<div class="card"><h3>Prestazioni per classe — Motore B (ontologia 9 classi)</h3><div id="ml-classes" class="table-wrap"></div></div>\n')
    parts.append('<div class="card adv-only"><h3>Dataset e provenienza</h3><div id="ml-datasets"></div></div>\n')
    parts.append('<div class="card adv-only"><h3>File dati letti (lettura tollerante)</h3><p class="small muted">Tutti i file delle famiglie <code>metrics/nowcast_ml*</code>, <code>metrics/structure_ml*</code>, <code>models/*/manifest*.json</code> e <code>predictions/*</code>. Se un file manca o è malformato la riga mostra «n.d.». Le metriche dei nuovi file compaiono anche se lo schema non è ancora previsto.</p><div id="ml-extra" class="table-wrap"></div></div>\n')
    parts.append('<div class="card"><h3>Glossario breve</h3><div id="ml-glossary" class="glossary"></div></div>\n')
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
                 '<li><strong>Modalità SEMPLICE / AVANZATA</strong>: il selettore in alto a destra cambia la vista. SEMPLICE mostra stato generale, previsioni e grafici essenziali; AVANZATA sblocca Parametri · Experiment Lab, Revisione manuale, Archivio revisioni e i blocchi diagnostici. La scelta resta nel browser.</li>'
                 '<li><strong>Stato generale</strong>: 13 indicatori con 4 colori e 6 stati; il training completato non rende verde un modello. Verde = operativo e verificato.</li>'
                 '<li><strong>Parametri · Experiment Lab</strong> (avanzata): 11 parametri Motore A + 7 Motore B inventariati dal codice; si modificano solo quelli sicuri e solo per simulazioni locali; RESET ripristina i valori originali; configurazioni salvate in localStorage ed esportabili.</li>'
                 '<li><strong>Revisione manuale / Archivio</strong> (avanzata): 7 esiti per Motore A e 7 per Motore B; ogni salvataggio crea un\'annotazione versionata nel browser senza sovrascrivere il dato originale e senza diventare L3; export/import JSON e CSV.</li>'
                 '<li><strong>Machine Learning</strong>: modelli, versioni, training, loss, evoluzione, checkpoint, dataset, file letti e glossario.</li>'
                 '</ul></div>\n')
    parts.append('<div class="card"><h3>Gate pre-registrati</h3><p class="small muted">Specifiche da <code>src/verify_gate.py</code>; nessun gate attiva automaticamente un modello.</p><div class="table-wrap"><table class="plain"><thead><tr><th scope="col">Chiave check</th><th scope="col">Significato</th></tr></thead><tbody>%s</tbody></table></div><div id="gate-method" class="gate-method"></div></div>\n' % gate_table)
    parts.append('<div class="card"><h3>Motore A e Motore B: cosa condividono e cosa no</h3><div class="two-col"><ul class="limits">'
                 '<li><strong>Possono condividere</strong>: stato del recorder, timestamp, qualità radar, archivio, metadati, tracking, strumenti di visualizzazione, gestione delle revisioni, infrastruttura di training.</li>'
                 '<li><strong>Condivisi qui</strong>: Stato generale (indicatori), recorder, archivio/QC radar, strumenti grafici, pannello revisioni e archivio annotazioni, sezione Machine Learning.</li>'
                 '</ul><ul class="limits">'
                 '<li><strong>Non condividono automaticamente</strong>: etichette, target, pesi, checkpoint, metriche, gate, validazioni.</li>'
                 '<li><strong>Separati in questa dashboard</strong>: i due motori hanno modelli, metriche, gate e sezioni distinte; le revisioni manuali indicano sempre il motore (engine_a / engine_b) e non vengono mai fuse. Nessun trasferimento di pesi o etichette tra A e B. Una futura sperimentazione congiunta A+B dovrà essere un modello separato.</li>'
                 '</ul></div></div>\n')
    parts.append('<div class="card"><h3>Sicurezza e architettura della dashboard</h3><ul class="limits">'
                 '<li><strong>Statica (GitHub Pages)</strong>: un solo HTML con CSS/JS inline e <code>data.json</code>; nessuna CDN, nessuna richiesta esterna, nessun backend.</li>'
                 '<li><strong>Nessuna credenziale/token GitHub nel browser</strong>; il sito non chiama l\'API GitHub e non può scrivere sul repository: nessun pulsante modifica modelli, checkpoint, configurazioni operative o dati ufficiali.</li>'
                 '<li><strong>Parametri</strong>: solo simulazioni locali; predefiniti dal codice, modifiche in <code>localStorage</code> con export/import e RESET; validazione dei limiti con messaggi di errore.</li>'
                 '<li><strong>Revisioni</strong>: annotazioni versionate append-only in <code>localStorage</code>, export/import JSON e CSV con validazione; il dato originale resta intatto; <code>is_independent_L3: false</code> sempre.</li>'
                 '<li><strong>Nessuna scrittura automatica</strong>: l\'acquisizione delle revisioni in futuro richiederà un workflow esplicito e autorizzato, non automatizzato da questa pagina.</li>'
                 '</ul></div>\n')
    parts.append('<div class="card"><h3>Dati e fonti</h3><ul class="limits">'
                 '<li><strong>Motore A</strong>: <code>metrics/nowcast_ml/</code> (metriche e gate), <code>models/nowcast_ml/</code> (checkpoint), <code>data/nowcast_ml/seed_patches.npz</code> (seed 1458 patch, 81 giorni), <code>data/nowcast_ml/live/*.jsonl</code> (lotti live), <code>predictions/nowcast_ml/samples.json</code> (campioni reali per il viewer), <code>predictions/nowcast_ml/latest.json</code> (inferenza shadow).</li>'
                 '<li><strong>Motore B</strong>: <code>metrics/structure_ml/</code>, <code>models/structure_ml/</code>, <code>data/structure_ml/seed_cells_108.json</code>, <code>data/structure_ml/events/*.jsonl</code> (celle registrate dal recorder DWD), <code>predictions/structure_ml/latest.json</code> (probabilità out-of-fold per cella).</li>'
                 '<li><strong>Recorder</strong>: <code>data/rainviewer/*.jsonl</code> (frame e echo), <code>data/structure_ml/recorder_state.json</code>, <code>metrics/latest.json</code> e <code>metrics/gate.json</code>.</li>'
                 '<li><strong>Italia (Motore A multi-lead)</strong>: <code>metrics/nowcast_ml_italia.json</code> + <code>predictions/nowcast_ml/italia_case.json</code> (modello seed multi-lead), <code>metrics/nowcast_ml_italia_real.json</code> + <code>predictions/nowcast_ml/italia_case_real.json</code> (modello sperimentale reale 3A su REAL_RADAR; stessi campi per periodo/lead/giorno, mappe di skill, confronto v2), <code>models/nowcast_ml/multilead.npz</code> + <code>multilead.json</code>, <code>models/nowcast_ml/experimental/real_radar/*/model.npz</code> + <code>metadata.json</code>, <code>data/nowcast_ml/seed_multilead.npz</code>, <code>data/nowcast_ml/italia_grid.npz</code> (griglia tile + orografia), <code>data/nowcast_ml/nwp/nwp_context.npz</code> (contesto NWP archivio), <code>data/nowcast_ml/live_multilead/*.jsonl</code> (lotti live, retention 30 gg).</li>'
                 '<li><strong>Stato, dataset e ML</strong>: <code>data/radar_archive/index.json</code> (freschezza e QC), <code>data/datasets/real_radar/manifest.json</code> (split REAL_RADAR, target mancanti), <code>data/datasets/LIVE_SHADOW/manifest.json</code>, <code>metrics/nowcast_ml_multilead/latest.json</code>, <code>models/nowcast_ml/multilead.json</code> + <code>models/nowcast_ml/checkpoints/**</code> + <code>promotions.jsonl</code>, <code>models/structure_ml/manifest.json</code> + <code>student_latest.json</code> + <code>teacher_latest.json</code>, <code>engines/structure_ml/schemas/ontology_v1.json</code>, <code>engines/structure_ml/schemas/doppler_params_v1.json</code>. Ogni altro file <code>metrics/nowcast_ml*</code>, <code>metrics/structure_ml*</code>, <code>models/*/manifest*.json</code>, <code>predictions/*</code> viene elencato in «File dati letti» in modo tollerante.</li>'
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
    parts.append('<li><a href="%s/blob/main/docs/DASHBOARD.md" rel="noopener">docs/DASHBOARD.md</a></li>\n' % REPO_URL)
    parts.append('<li><a href="%s/blob/main/.github/workflows/pages.yml" rel="noopener">workflow pages.yml</a></li>\n' % REPO_URL)
    parts.append('<li><a href="data.json">data.json</a></li>\n')
    parts.append('</ul>\n')
    parts.append('<p>Dati: <code>metrics/</code>, <code>models/</code>, <code>data/</code>, <code>predictions/</code>. Generato da <code>site/build.py</code> (Python stdlib, nessuna dipendenza, nessuna CDN esterna; CSS e JS inline).</p>\n')
    parts.append('<p>Weather data by RainViewer — <a href="%s" rel="noopener">https://www.rainviewer.com/</a> (uso di ricerca non commerciale).</p>\n' % RAINVIEWER_URL)
    parts.append('</footer>\n</div>\n')
    parts.append('<script type="application/json" id="site-data">%s</script>\n' % json_blob)
    parts.append('<script>\n' + js + '\n</script>\n')
    parts.append('<script>\n' + lab_logic_js + '\n</script>\n')
    parts.append('<script>\n' + lab_ui_js + '\n</script>\n')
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
