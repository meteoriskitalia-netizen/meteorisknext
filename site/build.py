#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Static generator for the meteorisknext results page (GitHub Pages).

Reads the repository results/metrics/models/data files and writes:
  - index.html  (self-contained: inline CSS + inline SVG, no external CDN, no JS)
  - data.json   (the same extracted data, machine readable)

Only the Python standard library is used. Missing, empty or malformed files are
tolerated: the page renders what is available and shows "n.d." elsewhere.

Usage:
  python site/build.py [--root <repo-root>] [--out <output-dir>]

Defaults: --root is the parent of this file's directory; --out is <root>/site.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import re
import sys
from pathlib import Path

SCHEMA = "meteorisknext-pages-v1"
REPO_SLUG = "meteoriskitalia-netizen/meteorisknext"
REPO_URL = "https://github.com/" + REPO_SLUG
V2_URL = "https://github.com/meteoriskitalia-netizen/MeteoRisk-Light-v2"
V2_SITE = "https://meteoriskitalia-netizen.github.io/MeteoRisk-Light-v2/"
RAINVIEWER_URL = "https://www.rainviewer.com/"
DEFAULT_ROOT = Path(__file__).resolve().parents[1]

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
    "Motore B (structure_ml): 6 eventi / 6 positivi = demo di pipeline, non evidenza statistica; "
    "logistic non batte la baseline max_dbz; Teacher Doppler non addestrato (cold); recorder ORD 24 h "
    "non implementato.",
    "Recorder RainViewer: l'API pubblica espone solo ~2 h di storico (accumulo dal 2026-12-30); uso di "
    "ricerca non commerciale con attribuzione obbligatoria. Il recorder DWD salva solo le celle estratte "
    "in data/structure_ml/events/YYYY-MM.jsonl, non i volumi HDF5.",
    "Nessun modello e' attivo in MeteoRisk-Light-v2: active e' sempre false; l'attivazione sarebbe un "
    "passo manuale, esplicito e reversibile con fallback.",
    "Pagina statica generata da site/build.py (solo Python stdlib) a partire da metrics/, models/ e "
    "data/; nessuna CDN esterna, nessun JavaScript.",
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


def fmt_pct(fraction, nd=2, sign=True):
    f = as_float(fraction)
    if f is None:
        return "n.d."
    return fmt_num(f * 100.0, nd, sign=sign) + "%"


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
    latest_run = runs[-1] if runs else None
    return {
        "rows": rows,
        "chart": chart,
        "summary": {
            "available": bool(runs),
            "fallback": bool(runs) and all(r.get("fallback") for r in runs),
            "latest": latest_run,
            "runs_total": len(runs),
            "days": len(rows),
            "live_batches_total": sum(v["batches"] for v in live_by_day.values()),
            "live_patches_total": sum(v["patches"] for v in live_by_day.values()),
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
        "gate_reasons": [str(r) for r in reasons if r is not None],
        "gate_checks": {str(k): (v if isinstance(v, bool) else None) for k, v in checks.items()},
        "teacher_state": doc.get("teacher_state") or teacher_fallback,
        "label": doc.get("label"),
        "fallback": bool(doc.get("_fallback")),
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
                "baseline": r.get("auc_baseline"),
            })
    latest_run = runs[-1] if runs else None
    return {
        "rows": rows,
        "chart": chart,
        "summary": {
            "available": bool(runs),
            "fallback": bool(runs) and all(r.get("fallback") for r in runs),
            "latest": latest_run,
            "runs_total": len(runs),
            "days": len(rows),
            "teacher_state": teacher_state or (latest_run or {}).get("teacher_state"),
        },
    }


# ---------------------------------------------------------------------------
# extraction: recorders (RainViewer + DWD)
# ---------------------------------------------------------------------------

def extract_recorder(root):
    rv = {}
    rv_dir = root / "data" / "rainviewer"
    if rv_dir.is_dir():
        for p in sorted(rv_dir.glob("*.jsonl")):
            try:
                file_bytes = p.stat().st_size
            except OSError:
                file_bytes = 0
            rows = read_jsonl(p)
            frames = len(rows)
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
            slot["frames"] += frames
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
    for r in seed_rows:
        if not isinstance(r, dict):
            continue
        if _is_positive_label(r.get("label")):
            seed_pos += 1
        if r.get("event") is not None:
            seed_events.add(str(r.get("event")))
        et = parse_iso(r.get("event_time"))
        if et is not None:
            seed_days.add(et.strftime("%Y-%m-%d"))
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

    days = sorted(set(rv.keys()) | set(dwd.keys()), reverse=True)
    rows = []
    for date in days:
        r = rv.get(date, {})
        d = dwd.get(date, {})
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
    }
    return {"rows": rows, "summary": summary}


# ---------------------------------------------------------------------------
# collect everything
# ---------------------------------------------------------------------------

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

    generated = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    cands = []
    for block in (nowcast, structure):
        latest = block["summary"].get("latest") or {}
        t = parse_iso(latest.get("created_at"))
        if t is not None:
            cands.append(t)
    t = parse_iso(recorder["summary"].get("rv_last"))
    if t is not None:
        cands.append(t)
    t = parse_iso(recorder["summary"]["state"].get("updated_at"))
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
        "nowcast_ml": {"rows": nowcast["rows"], "chart": nowcast["chart"]},
        "structure_ml": {"rows": structure["rows"], "chart": structure["chart"]},
        "recorder": recorder,
        "limits": LIMITS,
    }


# ---------------------------------------------------------------------------
# HTML rendering helpers
# ---------------------------------------------------------------------------

def badge(text, kind="neutral"):
    return '<span class="badge %s">%s</span>' % (kind, esc(text))


def gate_badge_html(passed, reasons=None, checks=None):
    if passed is True:
        extra = ""
        if isinstance(checks, dict) and checks:
            ok = sum(1 for v in checks.values() if v is True)
            extra = ' <span class="small muted">%d/%d check</span>' % (ok, len(checks))
        return '<span class="badge ok">Gate superato</span>' + extra
    if passed is False:
        rr = reasons or [k for k, v in (checks or {}).items() if v is False]
        labels = ", ".join(GATE_LABELS.get(str(r), str(r)) for r in rr[:4])
        out = '<span class="badge bad">Gate non superato</span>'
        if labels:
            out += '<span class="stack small muted">%s</span>' % esc(labels)
        return out
    return '<span class="badge neutral">Gate n.d.</span>'


def status_badge_html(status, active):
    st = str(status or "n.d.")
    if active is True:
        cls = "warn"
    elif "shadow" in st:
        cls = "shadow"
    else:
        cls = "neutral"
    out = badge(st, cls)
    out += " " + badge("active: true" if active is True else "active: false", "warn" if active is True else "neutral")
    return out


def nd_span():
    return '<span class="muted">n.d.</span>'


def skill_cell(skill):
    if skill is None:
        return nd_span()
    cls = "good" if skill >= 0 else "bad"
    return '<strong class="%s">%s</strong>' % (cls, esc(fmt_pct(skill)))


def _checks_summary(checks):
    if isinstance(checks, dict) and checks:
        ok = sum(1 for v in checks.values() if v is True)
        return "%d/%d check" % (ok, len(checks))
    return ""


def _gate_text(passed, reasons=None, checks=None):
    if passed is True:
        extra = _checks_summary(checks)
        return "superato" + (" (%s)" % extra if extra else "")
    if passed is False:
        return "non superato"
    return "n.d."


# ---------------------------------------------------------------------------
# inline SVG charts
# ---------------------------------------------------------------------------

def _ticks(lo, hi, target=4):
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return 0.0, 1.0, [0.0, 1.0]
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    raw = span / max(1, target)
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    step = 10 * mag
    for m in (1, 2, 2.5, 5, 10):
        if span / (m * mag) <= target + 0.5:
            step = m * mag
            break
    lo_t = math.floor(lo / step) * step
    hi_t = math.ceil(hi / step) * step
    ticks = []
    count = int(round((hi_t - lo_t) / step))
    for i in range(count + 1):
        ticks.append(round(lo_t + i * step, 10))
    return lo_t, hi_t, ticks


def _svg_desc_points(points):
    return "; ".join("%s %s%%" % (d, fmt_num(v, 2, True)) for d, v in points)


def svg_skill_chart(points, chart_id="chart-skill"):
    """Inline SVG: daily skill (% vs persistence) for Engine A."""
    W, H = 660, 250
    L, R, T, B = 60, 28, 30, 48
    pw, ph = W - L - R, H - T - B
    vals = [float(v) for _, v in points]
    a = min(min(vals), 0.0)
    b = max(max(vals), 0.0)
    pad = max(0.6, (b - a) * 0.14)
    lo, hi, ticks = _ticks(a - pad, b + pad, 4)
    if lo > 0:
        lo = 0.0
    if hi < 0:
        hi = 0.0

    def y(v):
        return T + ph * (hi - v) / (hi - lo)

    n = len(points)

    def x(i):
        return L + pw * (0.5 if n == 1 else i / (n - 1))

    parts = [
        '<svg viewBox="0 0 %d %d" role="img" aria-labelledby="%s-title %s-desc" xmlns="http://www.w3.org/2000/svg">' % (W, H, chart_id, chart_id),
        '<title id="%s-title">Motore A: skill vs persistenza per giorno</title>' % chart_id,
        '<desc id="%s-desc">%s</desc>' % (chart_id, esc("Skill percentuale del modello rispetto alla persistenza, per giorno UTC: " + _svg_desc_points(points))),
    ]
    for tv in ticks:
        yy = y(tv)
        parts.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#24314d" stroke-width="1"/>' % (L, yy, W - R, yy))
        parts.append('<text x="%d" y="%.1f" text-anchor="end" font-size="11" fill="#9fb0cc">%s</text>' % (L - 8, yy + 4, esc(fmt_num(tv, 1, False) + "%")))
    y0 = y(0.0)
    parts.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#64748b" stroke-width="1.3" stroke-dasharray="4 4"/>' % (L, y0, W - R, y0))
    if n == 1:
        d, v = points[0]
        v = float(v)
        cx = x(0)
        bw = 46.0
        yy = y(v)
        color = "#34d399" if v >= 0 else "#fb7185"
        top_y = min(y0, yy)
        h = max(2.0, abs(yy - y0))
        parts.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="4" fill="%s"/>' % (cx - bw / 2, top_y, bw, h, color))
        ly = yy - 9 if v >= 0 else yy + 17
        parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="12" font-weight="700" fill="%s">%s</text>' % (cx, ly, color, esc(fmt_num(v, 2, True) + "%")))
        parts.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="11" fill="#9fb0cc">%s</text>' % (cx, H - 18, esc(_short_date(d))))
    else:
        pts = " ".join("%.1f,%.1f" % (x(i), y(float(v))) for i, (_, v) in enumerate(points))
        parts.append('<polyline points="%s" fill="none" stroke="#5eead4" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>' % pts)
        for i, (d, v) in enumerate(points):
            v = float(v)
            color = "#34d399" if v >= 0 else "#fb7185"
            cx, cy = x(i), y(v)
            parts.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="#0b1020" stroke-width="1.5"/>' % (cx, cy, color))
            if n <= 8:
                ly = cy - 10 if v >= 0 else cy + 17
                parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="11" font-weight="600" fill="%s">%s</text>' % (cx, ly, color, esc(fmt_num(v, 1, True) + "%")))
        step = max(1, int(math.ceil(n / 8.0)))
        for i, (d, _) in enumerate(points):
            if i % step == 0 or i == n - 1:
                parts.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="11" fill="#9fb0cc">%s</text>' % (x(i), H - 18, esc(_short_date(d))))
    parts.append("</svg>")
    return "".join(parts)


def svg_auc_chart(points, chart_id="chart-auc"):
    """Inline SVG: daily LOEO ROC-AUC (logistic vs baseline max_dbz) for Engine B."""
    W, H = 660, 250
    L, R_, T, B = 56, 68, 32, 48
    pw, ph = W - L - R_, H - T - B
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]

    def y(v):
        return T + ph * (1.0 - v)

    n = len(points)

    def x(i):
        return L + pw * (0.5 if n == 1 else i / (n - 1))

    desc_bits = []
    for p in points:
        desc_bits.append("%s logistic %s, baseline max_dbz %s" % (p["date"], fmt_num(p.get("logistic"), 4), fmt_num(p.get("baseline"), 4)))
    parts = [
        '<svg viewBox="0 0 %d %d" role="img" aria-labelledby="%s-title %s-desc" xmlns="http://www.w3.org/2000/svg">' % (W, H, chart_id, chart_id),
        '<title id="%s-title">Motore B: ROC-AUC LOEO per giorno (logistic vs baseline max_dbz)</title>' % chart_id,
        '<desc id="%s-desc">%s</desc>' % (chart_id, esc("ROC-AUC leave-one-event-out per giorno UTC: " + "; ".join(desc_bits))),
    ]
    for tv in ticks:
        yy = y(tv)
        parts.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#24314d" stroke-width="1"/>' % (L, yy, W - R_, yy))
        parts.append('<text x="%d" y="%.1f" text-anchor="end" font-size="11" fill="#9fb0cc">%s</text>' % (L - 8, yy + 4, esc(fmt_num(tv, 2, False))))
    if n == 1:
        p = points[0]
        cx = x(0)
        for k, (key, color) in enumerate((("logistic", "#5eead4"), ("baseline", "#fbbf24"))):
            v = as_float(p.get(key))
            bx = cx - 44 + k * 46
            if v is None:
                parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="11" fill="#7f90ad">n.d.</text>' % (bx + 20, H - 18))
                continue
            yy = y(v)
            h = max(2.0, y(0.0) - yy)
            parts.append('<rect x="%.1f" y="%.1f" width="40" height="%.1f" rx="4" fill="%s"/>' % (bx, yy, h, color))
            parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="12" font-weight="700" fill="%s">%s</text>' % (bx + 20, yy - 8, color, esc(fmt_num(v, 4))))
        parts.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="11" fill="#9fb0cc">%s</text>' % (cx, H - 18, esc(_short_date(p["date"]))))
    else:
        for key, color, dashed in (("baseline", "#fbbf24", True), ("logistic", "#5eead4", False)):
            segs = []
            cur = []
            for i, p in enumerate(points):
                v = as_float(p.get(key))
                if v is None:
                    if len(cur) >= 2:
                        segs.append(cur)
                    cur = []
                else:
                    cur.append((x(i), y(v)))
            if len(cur) >= 2:
                segs.append(cur)
            for seg in segs:
                pts = " ".join("%.1f,%.1f" % (px, py) for px, py in seg)
                dash = ' stroke-dasharray="6 5"' if dashed else ""
                parts.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2.2"%s stroke-linejoin="round" stroke-linecap="round"/>' % (pts, color, dash))
        last_for_label = {}
        for i, p in enumerate(points):
            for key, color in (("logistic", "#5eead4"), ("baseline", "#fbbf24")):
                v = as_float(p.get(key))
                if v is None:
                    continue
                cx, cy = x(i), y(v)
                r = 4.6 if key == "logistic" else 4.0
                parts.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" stroke="#0b1020" stroke-width="1.5"/>' % (cx, cy, r, color))
                last_for_label[key] = (i, cx, cy, v)
        for key, color in (("logistic", "#5eead4"), ("baseline", "#fbbf24")):
            item = last_for_label.get(key)
            if not item:
                continue
            i, cx, cy, v = item
            if i == n - 1:
                tx, anchor = cx + 9, "start"
                ty = cy + 15 if key == "logistic" else cy - 7
            else:
                tx, anchor = cx, "middle"
                ty = cy + 16 if key == "logistic" else cy - 9
            parts.append('<text x="%.1f" y="%.1f" text-anchor="%s" font-size="11" font-weight="600" fill="%s">%s</text>' % (tx, ty, anchor, color, esc(fmt_num(v, 4))))
        step = max(1, int(math.ceil(n / 8.0)))
        for i, p in enumerate(points):
            if i % step == 0 or i == n - 1:
                parts.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="11" fill="#9fb0cc">%s</text>' % (x(i), H - 18, esc(_short_date(p["date"]))))
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# HTML page
# ---------------------------------------------------------------------------

CSS = """
:root{
  color-scheme:dark;
  --bg:#0b1020;--panel:#121a2e;--panel-2:#0f1729;--line:#24314d;--line-2:#1a243b;
  --text:#e7eefc;--muted:#9fb0cc;--faint:#7f90ad;
  --accent:#5eead4;--accent-2:#8ab4ff;--good:#34d399;--bad:#fb7185;--warn:#fbbf24;
  --chip:#1a2642;--radius:12px
}
*,*::before,*::after{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;background-color:#0b1020;background-image:linear-gradient(180deg,#0b1020 0%,#0b1020 45%,#0e1426 100%);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
a{color:var(--accent-2);text-underline-offset:2px}
a:hover{color:#c7dcff}
code{font-family:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;font-size:.84em;overflow-wrap:anywhere;word-break:break-word}
.skip{position:absolute;left:-999px;top:0;background:var(--accent);color:#04211c;padding:8px 12px;border-radius:0 0 8px 0;font-weight:700;z-index:10}
.skip:focus{left:0}
.wrap{max-width:1080px;margin:0 auto;padding:22px 16px 36px}
.eyebrow{margin:0 0 4px;color:var(--accent);font-size:.8rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase}
h1{margin:0 0 8px;font-size:clamp(1.35rem,2.6vw,1.95rem);line-height:1.2;letter-spacing:-.01em}
h2{margin:0 0 4px;font-size:1.18rem;line-height:1.3}
h3{margin:0 0 6px;font-size:1.02rem;line-height:1.3}
.lead{margin:0 0 8px;color:#c8d4ea;max-width:78ch}
.meta{margin:0 0 10px;color:var(--muted);font-size:.86rem;overflow-wrap:anywhere}
.meta strong{color:var(--text)}
.note{margin:12px 0 0;padding:10px 12px;border:1px solid #6b5314;background:#221b0c;color:#fde68a;border-radius:10px;font-size:.9rem}
.note strong{color:#fef3c7}
section{margin-top:28px}
.sub{margin:0 0 10px;color:var(--muted);font-size:.88rem;max-width:88ch}
.cards{display:grid;grid-template-columns:1fr;gap:12px}
.card{min-width:0;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:14px}
.card .kv{margin-top:8px}
.badges{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 8px}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;border:1px solid var(--line);background:var(--chip);color:var(--text);font-size:.76rem;font-weight:650;line-height:1.45;white-space:nowrap}
.badge.ok{color:#a7f3d0;border-color:#1f6f57;background:#0d2b24}
.badge.bad{color:#fecdd3;border-color:#8a3141;background:#2c121a}
.badge.warn{color:#fde68a;border-color:#6b5314;background:#241c0c}
.badge.shadow{color:#c7d2fe;border-color:#3b4a86;background:#182246}
.badge.neutral{color:var(--muted)}
.kv{display:grid;grid-template-columns:minmax(74px,auto) minmax(0,1fr);gap:2px 10px;margin:0;font-size:.86rem}
.kv dt{color:var(--muted)}
.kv dd{margin:0;overflow-wrap:anywhere}
.kv .big{font-size:1.02rem;font-weight:700}
.table-wrap{max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius)}
table{width:100%;border-collapse:collapse;min-width:860px;font-size:.86rem}
caption{caption-side:top;text-align:left;padding:10px 12px;color:var(--muted);font-size:.82rem}
th,td{padding:8px 10px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line-2);white-space:nowrap}
thead th{background:var(--panel-2);color:var(--muted);font-size:.72rem;letter-spacing:.04em;text-transform:uppercase;font-weight:700;white-space:normal;min-width:64px}
tbody th{font-weight:700}
tbody tr:last-child td,tbody tr:last-child th{border-bottom:0}
.wrapcell{white-space:normal;min-width:150px}
.small{font-size:.78rem}
.muted{color:var(--muted)}
.good{color:var(--good)}
.bad{color:var(--bad)}
.warn{color:var(--warn)}
.stack{display:block}
.chart-card{min-width:0;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:14px}
.chart-wrap{max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;margin-top:6px}
.chart-wrap svg{display:block;width:100%;min-width:480px;height:auto}
.charts{display:grid;grid-template-columns:1fr;gap:12px}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;list-style:none;margin:8px 0 0;padding:0;font-size:.8rem;color:var(--muted)}
.legend li{display:flex;align-items:center;gap:6px}
.swatch{display:inline-block;width:11px;height:11px;border-radius:3px;flex:none}
.empty{margin:8px 0 0;padding:12px;border:1px dashed var(--line);border-radius:10px;color:var(--muted);font-size:.86rem}
ul.limits{margin:0;padding-left:20px;color:#c8d4ea;font-size:.9rem;overflow-wrap:anywhere}
ul.limits li{margin-bottom:7px;max-width:92ch}
.foot{margin-top:30px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:.82rem;overflow-wrap:anywhere}
.foot p{margin:0 0 6px}
.links{display:flex;flex-wrap:wrap;gap:6px 14px;margin:0 0 8px;padding:0;list-style:none}
@media (min-width:760px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (min-width:900px){.charts{grid-template-columns:1fr 1fr}}
@media (max-width:600px){.wrap{padding:16px 10px 28px}.card,.chart-card{padding:12px}table{font-size:.82rem}}
""".strip()


def _card_open(title):
    return '<article class="card">' + "<h3>%s</h3>" % title


def _kv(rows):
    out = ['<dl class="kv">']
    for k, v in rows:
        out.append("<dt>%s</dt><dd>%s</dd>" % (esc(k), v))
    out.append("</dl>")
    return "".join(out)


def _render_summary_cards(data):
    a_sum = data["summary"]["nowcast_ml"]
    b_sum = data["summary"]["structure_ml"]
    rec = data["summary"]["recorder"]
    a = a_sum.get("latest") or {}
    b = b_sum.get("latest") or {}
    seed = rec.get("seed") or {}
    state = rec.get("state") or {}

    cards = []

    # --- Engine A card
    if a_sum.get("available") and a:
        status_html = status_badge_html(a.get("status"), a.get("active"))
        gate_kind = "ok" if a.get("gate_passed") is True else ("bad" if a.get("gate_passed") is False else "neutral")
        gate_label = "Gate superato" if a.get("gate_passed") is True else ("Gate non superato" if a.get("gate_passed") is False else "Gate n.d.")
        gate_badges = badge(gate_label, gate_kind)
        val_txt = "%s patch · %s giorni" % (fmt_int(a.get("val_n")), fmt_int(a.get("val_days")))
        mse_html = '<span class="big">%s</span> <span class="muted">vs persistenza</span> %s <span class="muted">(q²)</span>' % (
            esc(fmt_num(a.get("mse_model"), 2)), esc(fmt_num(a.get("mse_persist"), 2)))
        if a.get("delta_ci90_low") is not None or a.get("delta_ci90_high") is not None:
            mse_html += '<span class="stack small muted">ΔMSE IC90 [%s; %s]</span>' % (
                esc(fmt_num(a.get("delta_ci90_low"), 2)), esc(fmt_num(a.get("delta_ci90_high"), 2)))
        live_txt = "n.d."
        if a.get("live_n") is not None:
            live_txt = "%s campioni" % fmt_int(a.get("live_n"))
            if a.get("live_days") is not None:
                live_txt += " · %s g" % fmt_int(a.get("live_days"))
            if a.get("live_skill") is not None:
                live_txt += " · skill %s dopo update" % fmt_pct(a.get("live_skill"))
        gate_txt = esc(_gate_text(a.get("gate_passed"), a.get("gate_reasons"), a.get("gate_checks")))
        if a.get("gate_passed") is True:
            gate_txt += " <span class=\"muted\">— candidato revisionabile, non attivo</span>"
        elif a.get("gate_passed") is False and a.get("gate_reasons"):
            gate_txt += '<span class="stack small muted">%s</span>' % esc(", ".join(GATE_LABELS.get(r, r) for r in a["gate_reasons"]))
        cards.append(_card_open("Motore A · nowcast_ml") +
                     '<div class="badges">%s %s</div>' % (status_html, gate_badges) +
                     _kv([
                         ("Modello", "<code>%s</code>" % esc(a.get("model_version"))),
                         ("Validazione seed", esc(val_txt)),
                         ("MSE", mse_html),
                         ("Skill", '%s <span class="muted">vs persistenza</span>' % skill_cell(a.get("skill"))),
                         ("Live (ultima run)", esc(live_txt)),
                         ("Gate", gate_txt),
                     ]) + "</article>")
    else:
        cards.append(_card_open("Motore A · nowcast_ml") + '<div class="badges">%s</div>' % badge("nessun dato", "neutral") +
                     '<p class="empty">Nessuna metrica di nowcast_ml trovata in metrics/ o models/.</p></article>')

    # --- Engine B card
    if b_sum.get("available") and b:
        status_html = status_badge_html(b.get("state"), b.get("active"))
        gate_kind = "ok" if b.get("gate_passed") is True else ("bad" if b.get("gate_passed") is False else "neutral")
        gate_label = "Gate superato" if b.get("gate_passed") is True else ("Gate non superato" if b.get("gate_passed") is False else "Gate n.d.")
        gate_badges = badge(gate_label, gate_kind)
        data_txt = "%s celle · %s positivi · %s eventi" % (
            fmt_int(b.get("n_cells")), fmt_int(b.get("n_positives")), fmt_int(b.get("n_events")))
        auc_html = '<span class="big">%s</span> <span class="muted">logistic vs</span> %s <span class="muted">baseline max_dbz</span>' % (
            esc(fmt_num(b.get("auc_logistic"), 4)), esc(fmt_num(b.get("auc_baseline"), 4)))
        auc_html += '<span class="stack small muted">PR-AUC %s vs %s · MLP ROC-AUC %s</span>' % (
            esc(fmt_num(b.get("pr_auc_logistic"), 4)), esc(fmt_num(b.get("pr_auc_baseline"), 4)), esc(fmt_num(b.get("auc_mlp"), 4)))
        gate_txt = esc(_gate_text(b.get("gate_passed"), b.get("gate_reasons"), b.get("gate_checks")))
        if b.get("gate_passed") is False and b.get("gate_reasons"):
            gate_txt += '<span class="stack small muted">mancano: %s</span>' % esc(", ".join(GATE_LABELS.get(r, r) for r in b["gate_reasons"]))
        cards.append(_card_open("Motore B · structure_ml") +
                     '<div class="badges">%s %s</div>' % (status_html, gate_badges) +
                     _kv([
                         ("Modello", "<code>%s</code>" % esc(b.get("model_version"))),
                         ("Dati (seed+recorder)", esc(data_txt)),
                         ("LOEO ROC-AUC", auc_html),
                         ("Gate", gate_txt),
                         ("Teacher", "<code>%s</code>" % esc(b.get("teacher_state") or "n.d.")),
                     ]) + "</article>")
    else:
        cards.append(_card_open("Motore B · structure_ml") + '<div class="badges">%s</div>' % badge("nessun dato", "neutral") +
                     '<p class="empty">Nessuna metrica di structure_ml trovata in metrics/ o models/.</p></article>')

    # --- RainViewer card
    rv_txt = "%s frame · %s file · %s giorni" % (
        fmt_int(rec.get("rv_frames_total")), fmt_int(rec.get("rv_files_total")), fmt_int(rec.get("rv_days")))
    rv_range = "n.d."
    if rec.get("rv_first") or rec.get("rv_last"):
        rv_range = "%s → %s" % (fmt_dt(rec.get("rv_first")), fmt_dt(rec.get("rv_last")))
    cards.append(_card_open("Recorder · RainViewer") +
                 '<div class="badges">%s %s</div>' % (badge("contesto di ricerca", "neutral"), badge("non commerciale", "neutral")) +
                 _kv([
                     ("Archivio", esc(rv_txt)),
                     ("Primo → ultimo frame", esc(rv_range)),
                     ("Ultimo aggiornamento", esc(fmt_dt(rec.get("rv_last")))),
                     ("Attribuzione", '<a href="%s" rel="noopener">Weather data by RainViewer</a>' % RAINVIEWER_URL),
                 ]) + "</article>")

    # --- DWD recorder card
    seed_txt = "n.d."
    if seed.get("n_cells"):
        days = seed.get("days") or []
        days_txt = ""
        if days:
            if len(days) >= 2:
                days_txt = " (%s–%s)" % (_short_date(days[0]), _short_date(days[-1]))
            else:
                days_txt = " (%s)" % _short_date(days[0])
        seed_txt = "%s celle · %s positivi · %s eventi%s" % (
            fmt_int(seed.get("n_cells")), fmt_int(seed.get("n_positives")), fmt_int(seed.get("n_events")), days_txt)
    last_meso = state.get("last_meso_file") or "n.d."
    state_upd = fmt_dt(state.get("updated_at"))
    cards.append(_card_open("Recorder · DWD") +
                 '<div class="badges">%s %s</div>' % (badge("recorder DWD", "neutral"), badge("ORD 24 h: non implementato", "warn")) +
                 _kv([
                     ("Ultimo XML meso", "<code>%s</code> · %s" % (esc(last_meso), esc(state_upd))),
                     ("Celle da recorder", "%s celle · %s positivi · %s file events" % (
                         fmt_int(rec.get("dwd_recorded_cells")), fmt_int(rec.get("dwd_recorded_positives")),
                         fmt_int(len(rec.get("dwd_event_files") or [])))),
                     ("Seed statico", esc(seed_txt)),
                     ("Teacher", "<code>%s</code>" % esc(b_sum.get("teacher_state") or "n.d.")),
                 ]) + "</article>")

    return '<div class="cards">' + "".join(cards) + "</div>"


def _render_charts(data):
    a_chart = data["nowcast_ml"]["chart"]
    b_chart = data["structure_ml"]["chart"]
    out = []

    # Chart A
    if a_chart:
        pts = [(p["date"], p["skill_pct"]) for p in a_chart]
        svg = svg_skill_chart(pts, "chart-skill")
        note = "Skill % = 1 − MSE_modello / MSE_persistenza (validazione seed, giorni tenuti fuori dal training)."
        if len(pts) == 1:
            note += " Un solo giorno disponibile: valore mostrato come barra; l'andamento comparirà con i prossimi giorni."
        out.append('<article class="chart-card"><h3 id="chart-skill-h">Motore A · skill vs persistenza (%% per giorno)</h3>'
                   '<div class="chart-wrap" role="group" aria-labelledby="chart-skill-h">%s</div>'
                   '<p class="small muted">%s</p></article>' % (svg, esc(note)))
    else:
        out.append('<article class="chart-card"><h3>Motore A · skill vs persistenza (%% per giorno)</h3>'
                   '<p class="empty">Nessun dato di skill disponibile.</p></article>')

    # Chart B
    if b_chart:
        svg = svg_auc_chart(b_chart, "chart-auc")
        legend = ('<ul class="legend" aria-label="Legenda grafico Motore B">'
                  '<li><span class="swatch" style="background:#5eead4"></span> logistic (candidato)</li>'
                  '<li><span class="swatch" style="background:#fbbf24"></span> baseline max_dbz</li></ul>')
        note = "ROC-AUC leave-one-event-out (LOEO), 108 celle / 6 positivi: demo di pipeline, non evidenza statistica."
        if len(b_chart) == 1:
            note += " Un solo giorno disponibile: valori mostrati come barre."
        out.append('<article class="chart-card"><h3 id="chart-auc-h">Motore B · ROC-AUC LOEO (logistic vs max_dbz)</h3>'
                   '<div class="chart-wrap" role="group" aria-labelledby="chart-auc-h">%s</div>%s'
                   '<p class="small muted">%s</p></article>' % (svg, legend, esc(note)))
    else:
        out.append('<article class="chart-card"><h3>Motore B · ROC-AUC LOEO (logistic vs max_dbz)</h3>'
                   '<p class="empty">Nessun dato di ROC-AUC disponibile.</p></article>')

    return '<div class="charts">' + "".join(out) + "</div>"


def _render_nowcast_table(data):
    rows = data["nowcast_ml"]["rows"]
    a_sum = data["summary"]["nowcast_ml"]
    cap = ("Motore A — nowcast_ml: una riga per giorno UTC (ultima run del giorno; %s run in totale, %s giorni). "
           "Fonte: metrics/nowcast_ml/history/. Righe più recenti in alto." % (
               fmt_int(a_sum.get("runs_total")), fmt_int(a_sum.get("days"))))
    head = ("<thead><tr>"
            '<th scope="col">Data (UTC)</th>'
            '<th scope="col">Ultima run</th>'
            '<th scope="col">Patch val. (n · giorni)</th>'
            '<th scope="col">Lotto live (lotti · patch)</th>'
            '<th scope="col">MSE modello / persistenza (q²)</th>'
            '<th scope="col">Skill vs persistenza</th>'
            '<th scope="col">Gate</th>'
            '<th scope="col">Stato</th>'
            "</tr></thead>")
    body = []
    for r in rows:
        runs_txt = "%s UTC" % esc(r.get("time_hm") or "n.d.")
        if r.get("runs_that_day"):
            runs_txt += ' <span class="small muted">· %s run</span>' % fmt_int(r.get("runs_that_day"))
        runs_txt += '<span class="stack small muted"><code>%s</code></span>' % esc(r.get("model_version"))
        val_txt = "n.d."
        if r.get("val_n") is not None or r.get("val_days") is not None:
            val_txt = "%s · %s gg" % (fmt_int(r.get("val_n")), fmt_int(r.get("val_days")))
        if r.get("live_batches_day") is not None:
            live_txt = "%s · %s" % (fmt_int(r.get("live_batches_day")), fmt_int(r.get("live_patches_day")))
            if r.get("live_skill") is not None:
                live_txt += '<span class="stack small muted">skill live %s</span>' % esc(fmt_pct(r.get("live_skill")))
        else:
            live_txt = nd_span()
        mse_txt = "%s / %s" % (fmt_num(r.get("mse_model"), 2), fmt_num(r.get("mse_persist"), 2))
        skill_txt = skill_cell(r.get("skill"))
        if r.get("delta_ci90_low") is not None or r.get("delta_ci90_high") is not None:
            skill_txt += '<span class="stack small muted">ΔMSE IC90 [%s; %s]</span>' % (
                esc(fmt_num(r.get("delta_ci90_low"), 2)), esc(fmt_num(r.get("delta_ci90_high"), 2)))
        gate_txt = gate_badge_html(r.get("gate_passed"), r.get("gate_reasons"), r.get("gate_checks"))
        state_txt = status_badge_html(r.get("status"), r.get("active"))
        body.append(
            "<tr>"
            '<th scope="row">%s</th>'
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            '<td class="wrapcell">%s</td>'
            '<td class="wrapcell">%s</td>'
            "</tr>" % (
                esc(r.get("date")), runs_txt, esc(val_txt), live_txt, esc(mse_txt), skill_txt, gate_txt, state_txt))
    if not body:
        body.append('<tr><td colspan="8" class="muted">Nessun dato di nowcast_ml disponibile.</td></tr>')
    return ('<div class="table-wrap" role="region" aria-label="Tabella Motore A nowcast_ml" tabindex="0">'
            "<table><caption>%s</caption>%s<tbody>%s</tbody></table></div>" % (esc(cap), head, "".join(body)))


def _render_structure_table(data):
    rows = data["structure_ml"]["rows"]
    b_sum = data["summary"]["structure_ml"]
    cap = ("Motore B — structure_ml: una riga per giorno UTC (ultima run del giorno; %s run in totale, %s giorni). "
           "Valutazione leave-one-event-out (LOEO); baseline obbligatorio max_dbz. Fonte: metrics/structure_ml/history/." % (
               fmt_int(b_sum.get("runs_total")), fmt_int(b_sum.get("days"))))
    head = ("<thead><tr>"
            '<th scope="col">Data (UTC)</th>'
            '<th scope="col">Ultima run</th>'
            '<th scope="col">Celle</th>'
            '<th scope="col">Positivi (eventi)</th>'
            '<th scope="col">ROC-AUC logistic / max_dbz</th>'
            '<th scope="col">PR-AUC logistic / max_dbz</th>'
            '<th scope="col">MLP ROC-AUC</th>'
            '<th scope="col">Gate</th>'
            '<th scope="col">Stato</th>'
            "</tr></thead>")
    body = []
    for r in rows:
        runs_txt = "%s UTC" % esc(r.get("time_hm") or "n.d.")
        if r.get("runs_that_day"):
            runs_txt += ' <span class="small muted">· %s run</span>' % fmt_int(r.get("runs_that_day"))
        runs_txt += '<span class="stack small muted"><code>%s</code></span>' % esc(r.get("model_version"))
        pos_txt = fmt_int(r.get("n_positives"))
        if r.get("n_events") is not None:
            pos_txt += " (%s eventi)" % fmt_int(r.get("n_events"))
        auc_txt = "%s / %s" % (fmt_num(r.get("auc_logistic"), 4), fmt_num(r.get("auc_baseline"), 4))
        if r.get("delta_vs_max_dbz") is not None:
            auc_txt += '<span class="stack small muted">Δ %s</span>' % esc(fmt_num(r.get("delta_vs_max_dbz"), 4, True))
        pr_txt = "%s / %s" % (fmt_num(r.get("pr_auc_logistic"), 4), fmt_num(r.get("pr_auc_baseline"), 4))
        mlp_txt = fmt_num(r.get("auc_mlp"), 4)
        gate_txt = gate_badge_html(r.get("gate_passed"), r.get("gate_reasons"), r.get("gate_checks"))
        state_txt = status_badge_html(r.get("state"), r.get("active"))
        if r.get("teacher_state"):
            state_txt += '<span class="stack small muted">teacher: <code>%s</code></span>' % esc(r.get("teacher_state"))
        body.append(
            "<tr>"
            '<th scope="row">%s</th>'
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            '<td class="wrapcell">%s</td>'
            '<td class="wrapcell">%s</td>'
            "</tr>" % (
                esc(r.get("date")), runs_txt, esc(fmt_int(r.get("n_cells"))), esc(pos_txt),
                auc_txt, esc(pr_txt), esc(mlp_txt), gate_txt, state_txt))
    if not body:
        body.append('<tr><td colspan="9" class="muted">Nessun dato di structure_ml disponibile.</td></tr>')
    return ('<div class="table-wrap" role="region" aria-label="Tabella Motore B structure_ml" tabindex="0">'
            "<table><caption>%s</caption>%s<tbody>%s</tbody></table></div>" % (esc(cap), head, "".join(body)))


def _render_recorder_table(data):
    rows = data["recorder"]["rows"]
    rec = data["summary"]["recorder"]
    seed = rec.get("seed") or {}
    state = rec.get("state") or {}
    cap = ("Recorder: una riga per giorno UTC con dati registrati. RainViewer = frame JSONL in data/rainviewer/; "
           "DWD = celle etichettate in data/structure_ml/events/*.jsonl (i volumi HDF5 non sono committati).")
    head = ("<thead><tr>"
            '<th scope="col">Data (UTC)</th>'
            '<th scope="col">RainViewer frame (file)</th>'
            '<th scope="col">Primo → ultimo frame</th>'
            '<th scope="col">Echo medio</th>'
            '<th scope="col">DWD celle (positive)</th>'
            '<th scope="col">DWD eventi</th>'
            '<th scope="col">File DWD (events/*.jsonl)</th>'
            "</tr></thead>")
    body = []
    for r in rows:
        rv_files = r.get("rv_files") or []
        rv_txt = fmt_int(r.get("rv_frames")) if r.get("rv_frames") is not None else "n.d."
        if rv_files or r.get("rv_bytes") is not None:
            rv_txt += '<span class="stack small muted">%s · %s</span>' % (esc(", ".join(rv_files) or "n.d."), esc(fmt_bytes(r.get("rv_bytes"))))
        if r.get("rv_first") and r.get("rv_last"):
            f = parse_iso(r.get("rv_first"))
            l = parse_iso(r.get("rv_last"))
            if f and l:
                if f.strftime("%Y-%m-%d") == l.strftime("%Y-%m-%d"):
                    rng = "%s–%s UTC" % (f.strftime("%H:%M"), l.strftime("%H:%M"))
                else:
                    rng = "%s → %s" % (f.strftime("%Y-%m-%d %H:%M"), l.strftime("%Y-%m-%d %H:%M"))
            else:
                rng = "n.d."
        else:
            rng = "n.d."
        echo = fmt_pct(as_float(r.get("rv_echo_pct")) / 100.0, 1, sign=False) if r.get("rv_echo_pct") is not None else "n.d."
        dwd_cells = "%s (%s)" % (fmt_int(r.get("dwd_cells")), fmt_int(r.get("dwd_positives")))
        dwd_events = fmt_int(r.get("dwd_events"))
        dwd_files = ", ".join(r.get("dwd_files") or []) or "—"
        body.append(
            "<tr>"
            '<th scope="row">%s</th>'
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "<td>%s</td>"
            "</tr>" % (
                esc(r.get("date")), rv_txt, esc(rng), esc(echo), esc(dwd_cells), esc(dwd_events), esc(dwd_files)))
    if not body:
        body.append('<tr><td colspan="7" class="muted">Nessun dato di recorder disponibile.</td></tr>')
    notes = []
    seed_txt = "n.d."
    if seed.get("n_cells"):
        seed_txt = "%s celle, %s positivi, %s eventi" % (
            fmt_int(seed.get("n_cells")), fmt_int(seed.get("n_positives")), fmt_int(seed.get("n_events")))
    notes.append("Recorder DWD: ultimo XML mesociclone controllato <code>%s</code> (stato aggiornato %s); celle registrate dal recorder: %s (positive %s) in %s file <code>events/*.jsonl</code>. Seed statico separato: %s in <code>data/structure_ml/seed_cells_108.json</code>. ORD 24 h non implementato." % (
        esc(state.get("last_meso_file") or "n.d."), esc(fmt_dt(state.get("updated_at"))),
        fmt_int(rec.get("dwd_recorded_cells")), fmt_int(rec.get("dwd_recorded_positives")),
        fmt_int(len(rec.get("dwd_event_files") or [])), esc(seed_txt)))
    notes.append("RainViewer: %s frame totali in %s file (%s); primo frame %s, ultimo %s. Dati usati solo come contesto di ricerca non commerciale." % (
        fmt_int(rec.get("rv_frames_total")), fmt_int(rec.get("rv_files_total")), esc(fmt_bytes(rec.get("rv_bytes_total"))),
        esc(fmt_dt(rec.get("rv_first"))), esc(fmt_dt(rec.get("rv_last")))))
    note_html = "".join('<p class="small muted">%s</p>' % n for n in notes)
    return ('<div class="table-wrap" role="region" aria-label="Tabella recorder RainViewer e DWD" tabindex="0">'
            "<table><caption>%s</caption>%s<tbody>%s</tbody></table></div>" % (esc(cap), head, "".join(body)) +
            '<div style="margin-top:8px">%s</div>' % note_html)


def render_page(data):
    gen = data.get("generated_at")
    upd = data.get("data_updated_at")
    updated_txt = fmt_dt(upd)
    gen_txt = fmt_dt(gen)
    notes = data.get("summary", {}).get("note")

    parts = []
    parts.append("<!doctype html>\n")
    parts.append('<html lang="it">\n<head>\n<meta charset="utf-8">\n')
    parts.append('<meta name="viewport" content="width=device-width, initial-scale=1">\n')
    parts.append('<meta name="color-scheme" content="dark">\n')
    parts.append("<title>MeteoRisk Next — risultati giornalieri motori ML (shadow)</title>\n")
    parts.append('<meta name="description" content="Risultati giorno per giorno dei motori ML nowcast_ml e structure_ml e dei recorder RainViewer e DWD. Nessun modello è attivo in produzione.">\n')
    parts.append('<link rel="icon" href="data:,">\n')
    parts.append("<style>\n" + CSS + "\n</style>\n</head>\n<body>\n")
    parts.append('<a class="skip" href="#contenuto">Salta al contenuto</a>\n')
    parts.append('<div class="wrap">\n')

    # header
    parts.append('<header class="hero">\n')
    parts.append('<p class="eyebrow">MeteoRisk Next · laboratorio ML</p>\n')
    parts.append("<h1>Motori ML in shadow — risultati giorno per giorno</h1>\n")
    parts.append('<p class="lead">Due motori di apprendimento (<strong>nowcast_ml</strong> e <strong>structure_ml</strong>) e i loro recorder (RainViewer, DWD): metriche, gate pre-registrati e stato giorno per giorno. Entrambi i motori restano in <strong>shadow</strong>.</p>\n')
    parts.append('<p class="meta">Ultimo dato: <strong>%s</strong> · Pagina generata: <time datetime="%s">%s</time> · <a href="data.json">data.json</a> · <a href="%s" rel="noopener">repo GitHub</a> · <a href="%s" rel="noopener">MeteoRisk-Light-v2</a></p>\n' % (
        esc(updated_txt), esc(gen or ""), esc(gen_txt), REPO_URL, V2_SITE))
    parts.append('<p class="note" role="note"><strong>Nessun modello è attivo in produzione</strong> (MeteoRisk-Light-v2): <code>active: false</code> per entrambi i motori. Gate superato = candidato revisionabile, non attivazione automatica; l\'attivazione sarebbe un passo manuale, esplicito e reversibile.</p>\n')
    parts.append("</header>\n")

    parts.append('<main id="contenuto">\n')

    parts.append('<section aria-labelledby="stato-h">\n<h2 id="stato-h">Stato attuale</h2>\n')
    parts.append('<p class="sub">Riepilogo dell\'ultima run di ciascun motore e dello stato dei recorder. Tutti gli orari sono UTC.</p>\n')
    parts.append(_render_summary_cards(data))
    parts.append("\n</section>\n")

    parts.append('<section aria-labelledby="andamento-h">\n<h2 id="andamento-h">Andamento giornaliero</h2>\n')
    parts.append('<p class="sub">Grafici inline (SVG) costruiti dai dati del repo; i valori esatti sono nelle tabelle qui sotto.</p>\n')
    parts.append(_render_charts(data))
    parts.append("\n</section>\n")

    parts.append('<section aria-labelledby="motore-a-h">\n<h2 id="motore-a-h">Motore A — nowcast_ml (giorno per giorno)</h2>\n')
    parts.append('<p class="sub">MLP residuale numpy auto-supervisionato (3 patch DPC 1 km + 18 feature RainViewer → frame successivo, +5 min). Validazione su 16 giorni del seed tenuti fuori dal training; il gate si riferisce a quella validazione. Tutte le run restano <code>active: false</code>.</p>\n')
    parts.append(_render_nowcast_table(data))
    parts.append("\n</section>\n")

    parts.append('<section aria-labelledby="motore-b-h">\n<h2 id="motore-b-h">Motore B — structure_ml (giorno per giorno)</h2>\n')
    parts.append('<p class="sub">Student 2D (logistic L2 + MLP) su 12 feature di celle ≥35 dBZ, etichette da eventi mesociclone DWD; valutazione leave-one-event-out (LOEO) contro la baseline obbligatoria <code>max_dbz</code>. Con 6 positivi è una demo di pipeline, non evidenza statistica.</p>\n')
    parts.append(_render_structure_table(data))
    parts.append("\n</section>\n")

    parts.append('<section aria-labelledby="recorder-h">\n<h2 id="recorder-h">Recorder — RainViewer e DWD (giorno per giorno)</h2>\n')
    parts.append('<p class="sub">Frame RainViewer archiviati per giorno e celle DWD registrate dal recorder. Il file JSONL DWD è mensile (<code>events/YYYY-MM.jsonl</code>); i volumi HDF5 scaricati in directory temporanea non vengono committati.</p>\n')
    parts.append(_render_recorder_table(data))
    parts.append("\n</section>\n")

    parts.append('<section aria-labelledby="limiti-h">\n<h2 id="limiti-h">Limiti e note</h2>\n<ul class="limits">\n')
    for lim in data.get("limits") or LIMITS:
        parts.append("<li>%s</li>\n" % esc(lim))
    parts.append("</ul>\n</section>\n")

    parts.append("</main>\n")

    # footer
    parts.append('<footer class="foot">\n<ul class="links">\n')
    parts.append('<li><a href="%s" rel="noopener">GitHub · %s</a></li>\n' % (REPO_URL, REPO_SLUG))
    parts.append('<li><a href="%s" rel="noopener">MeteoRisk-Light-v2 (sito)</a></li>\n' % V2_SITE)
    parts.append('<li><a href="%s" rel="noopener">MeteoRisk-Light-v2 (repo)</a></li>\n' % V2_URL)
    parts.append('<li><a href="%s/blob/main/docs/LEARNING_ENGINE.md" rel="noopener">docs/LEARNING_ENGINE.md</a></li>\n' % REPO_URL)
    parts.append('<li><a href="%s/blob/main/.github/workflows/pages.yml" rel="noopener">workflow pages.yml</a></li>\n' % REPO_URL)
    parts.append('<li><a href="data.json">data.json</a></li>\n')
    parts.append("</ul>\n")
    parts.append('<p>Dati: <code>metrics/</code>, <code>models/</code>, <code>data/</code>. Generato da <code>site/build.py</code> (Python stdlib, nessuna dipendenza, nessuna CDN esterna, nessun JavaScript).</p>\n')
    parts.append('<p>Weather data by RainViewer — <a href="%s" rel="noopener">https://www.rainviewer.com/</a> (uso di ricerca non commerciale). DWD Open Data: celle derivate dai volumi <code>sweep_vol_z</code>/<code>sweep_vol_v</code> e XML <code>mesocyclones</code>.</p>\n' % RAINVIEWER_URL)
    if notes:
        parts.append("<p>%s</p>\n" % esc(notes))
    parts.append("</footer>\n")
    parts.append("</div>\n</body>\n</html>\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the meteorisknext static GitHub Pages site")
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
        print("[build_pages] nowcast_ml: %s giorni (%s run) | structure_ml: %s giorni (%s run) | recorder: %s giorni (RainViewer %s frame, DWD %s celle) | data_updated=%s" % (
            a.get("days"), a.get("runs_total"), b.get("days"), b.get("runs_total"),
            len(data["recorder"]["rows"]), rec.get("rv_frames_total"), rec.get("dwd_recorded_cells"),
            data.get("data_updated_at")))
        print("[build_pages] wrote %s (%d bytes) and %s (%d bytes)" % (
            out / "index.html", (out / "index.html").stat().st_size,
            out / "data.json", (out / "data.json").stat().st_size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
