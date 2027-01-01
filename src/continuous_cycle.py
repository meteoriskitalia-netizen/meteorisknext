# -*- coding: utf-8 -*-
"""Ciclo di apprendimento continuo MeteoRisk Next (Fase 3C).

Implementa il ciclo periodico controllato per i due motori:

  Motore A (nowcast_ml): rileva nuovi frame nell'archivio radar (branch
  radar-archive / indice su main), esegue QC, costruisce un dataset recente
  riusando pipelines/build_real_radar_datasets.py, mescola un campione di
  replay di interi giorni dal SOLO REAL_RADAR_TRAIN congelato, addestra in
  warm start il champion sperimentale (stessa architettura/loss di Fase 3A),
  valuta su VALIDATION congelata, confronta con il champion corrente,
  archivia un checkpoint immutabile versionato (EXPERIMENTAL livello 1) e
  produce report/metriche. Il TEST congelato e' solo diagnostico e non entra
  mai nella decisione.

  Motore B (structure_ml): rileva nuovi eventi/celle registrati; se non ce ne
  sono NON addestra. Se ce ne sono esegue l'esperimento LOEO riusando
  engines/structure_ml/experiments.py (seed e reale mai mescolati) e applica
  il verdetto pre-dichiarato (>=5 eventi indipendenti e >=10 positivi).

Nessuna promozione automatica: tutti i checkpoint sono EXPERIMENTAL,
active=false, promoted=false; i modelli seed/legacy non vengono toccati.
Il ciclo puo' solo aggiornare un puntatore interno di champion sperimentale
(warm start del ciclo successivo). La promozione a SHADOW VALIDATED /
OPERATIONAL CANDIDATE resta manuale (vedi docs/CONTINUOUS_LEARNING.md).

Il modulo usa solo stdlib al top-level: il controllo di frequenza
(--due-check, usato da recorder.yml) non richiede numpy.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
CONFIG_REL = "config/continuous_learning.json"
STATE_REL = "metrics/continuous/state.json"
LATEST_REL = "metrics/continuous/latest.json"
REPORT_REL = "metrics/continuous/REPORT.md"
HISTORY_REL = "metrics/continuous/history"
REGISTRY_REL = "models/continuous/registry.json"
ROLLBACK_LOG_REL = "models/continuous/rollback_log.jsonl"
NOWCAST_MODELS_REL = "models/continuous/nowcast"
STRUCTURE_MODELS_REL = "models/continuous/structure"
WORK_REL = "_continuous_work"

STATE_SCHEMA = "meteorisk-continuous-state-v1"
REPORT_SCHEMA = "meteorisk-continuous-cycle-report-v1"
REGISTRY_SCHEMA = "meteorisk-continuous-registry-v1"
CHECKPOINT_SCHEMA = "meteorisk-continuous-nowcast-checkpoint-v1"
STRUCTURE_CKPT_SCHEMA = "meteorisk-continuous-structure-candidate-v1"

EXPERIMENTAL = "EXPERIMENTAL"
LEVEL = 1

ACTIVITY_ORDER = (
    "data_qc", "train_nowcast", "train_structure", "shadow_eval", "report",
    "cleanup_retention",
)

LIMITATIONS = [
    "Dataset recente Motore A: finestra configurabile (default 24h) dell'archivio SRI con 1 tile per issue e cap 96 campioni; al primo ciclo l'archivio copre ~2 giorni UTC (294 frame).",
    "VALIDATION congelata (12 giorni, 288 campioni) e TEST congelato (16 giorni, 384 campioni, 1 blocco evento) sono piccoli e stagionalmente sbilanciati; il TEST resta diagnostico e non e' usato per la decisione.",
    "Nessuna soglia di gate pre-registrata esiste per il modello multi-lead: il confronto e' dichiarato DIAGNOSTICO; nessun modello diventa SHADOW VALIDATED o OPERATIONAL CANDIDATE nel ciclo.",
    "La decisione del ciclo elegge solo un 'champion sperimentale' interno per il warm start; tutti i checkpoint restano EXPERIMENTAL livello 1, active=false, promoted=false.",
    "Motore B: 19 celle reali, 2 rilevazioni, 1 evento indipendente, 2 positivi (proxy L0) -> NON CONCLUSIVO - CAMPIONI INSUFFICIENTI; con nessun nuovo evento il training B non parte.",
    "Replay storico: campione deterministico di interi giorni dal REAL_RADAR_TRAIN congelato (quota configurabile); riduce ma non elimina il rischio di catastrophic forgetting.",
    "LIVE_SHADOW e' riassunto in sola lettura; i record verificati non entrano automaticamente nel training.",
    "Il monitoraggio drift e' descrittivo (rapporti fra statistiche recenti e congelate) e non modifica la decisione.",
]


# ---------------------------------------------------------------------------
# Utility base (stdlib)
# ---------------------------------------------------------------------------
def _utcnow():
    return dt.datetime.now(dt.timezone.utc)


def now_iso(moment=None):
    m = moment or _utcnow()
    if isinstance(m, str):
        return m
    return m.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text):
    s = str(text).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return dt.datetime.fromisoformat(s).astimezone(dt.timezone.utc)


def iso_to_ms(text):
    return int(round(parse_iso(text).timestamp() * 1000))


def ms_to_iso(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_default(obj):
    try:
        import numpy as np  # local import: solo per la serializzazione
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError("not JSON serializable: %r" % (type(obj),))


def _jsonable(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=_json_default))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path, obj, compact=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = _jsonable(obj)
    if compact:
        text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), default=_json_default) + "\n"
    else:
        text = json.dumps(doc, ensure_ascii=False, indent=1, default=_json_default) + "\n"
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, p)


def append_jsonl(path, rec):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(_jsonable(rec), ensure_ascii=False, separators=(",", ":")) + "\n")


def relpath(root, path):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except Exception:
        return str(path).replace("\\", "/")


# ---------------------------------------------------------------------------
# Configurazione e stato
# ---------------------------------------------------------------------------
def load_config(root, config_path=None):
    p = Path(config_path) if config_path else (Path(root) / CONFIG_REL)
    if not p.is_absolute():
        p = Path(root) / p
    if not p.exists():
        raise FileNotFoundError("config continua mancante: %s" % p)
    cfg = read_json(p)
    validate_config(cfg)
    cfg["_meta"] = {"path": relpath(root, p), "sha256": sha256_file(p)}
    return cfg


def validate_config(cfg):
    if not isinstance(cfg, dict) or cfg.get("schema") != "meteorisk-continuous-config-v1":
        raise ValueError("schema configurazione continua inatteso")
    acts = cfg.get("activities") or {}
    if set(acts.keys()) != set(ACTIVITY_ORDER):
        raise ValueError("attivita' configurate %r != %r" % (sorted(acts.keys()), sorted(ACTIVITY_ORDER)))
    for name, ac in acts.items():
        if "interval_minutes" not in ac or "enabled" not in ac:
            raise ValueError("attivita' %s senza enabled/interval_minutes" % name)
        if not isinstance(ac["interval_minutes"], (int, float)) or ac["interval_minutes"] < 0:
            raise ValueError("interval_minutes non valido per %s" % name)
    pol = cfg.get("status_policy") or {}
    if pol.get("automatic_promotion") is not False:
        raise ValueError("status_policy.automatic_promotion deve essere false")
    for section in ("decision", "evaluation"):
        sec = (cfg.get("nowcast") or {}).get(section) or {}
        if "selection_uses_test" in sec and sec.get("selection_uses_test") is not False:
            raise ValueError("nowcast.%s.selection_uses_test deve essere false" % section)
    if (cfg.get("nowcast") or {}).get("evaluation", {}).get("selection_uses_test") is not False:
        raise ValueError("nowcast.evaluation.selection_uses_test deve essere false")
    return True


def default_state(created_iso=None):
    t = created_iso or now_iso()
    return {
        "schema": STATE_SCHEMA,
        "created_at": t,
        "updated_at": t,
        "activities": {},
        "archive": {"last_processed_slot_ms": None, "last_processed_slot_iso": None,
                    "last_processed_counts": None},
        "structure": {"last_processed_fingerprint": None, "last_processed_n_cells": None,
                      "last_processed_n_positives": None, "last_processed_events": None,
                      "baseline_initialized": False, "baseline_source": None},
        "champions": {"nowcast": None, "structure": None},
        "shadow": {},
        "last_qc": None,
        "last_decision": None,
        "last_run_id": None,
        "runs": {"count": 0, "last_status": None},
    }


def load_state(root):
    p = Path(root) / STATE_REL
    if not p.exists():
        return None
    st = read_json(p)
    base = default_state(st.get("created_at"))
    for k, v in base.items():
        if k not in st:
            st[k] = v
        elif isinstance(v, dict) and isinstance(st.get(k), dict):
            for kk, vv in v.items():
                st[k].setdefault(kk, vv)
    return st


def save_state(root, state, moment=None):
    state["updated_at"] = now_iso(moment)
    write_json(Path(root) / STATE_REL, state)


def activity_last_run(state, name):
    if not state:
        return None
    a = (state.get("activities") or {}).get(name) or {}
    return a.get("last_run_at")


def activity_due(ac, state, name, now, force=False):
    if not ac.get("enabled", False):
        return False, "disabled"
    if force:
        return True, "forced"
    last = activity_last_run(state, name)
    if not last:
        return True, "never_run"
    interval = float(ac.get("interval_minutes", 0) or 0)
    if interval <= 0:
        return True, "interval_zero_always_when_cycle_runs"
    elapsed = (now - parse_iso(last)).total_seconds()
    if elapsed >= interval * 60.0:
        return True, "interval_elapsed (%ds >= %ds)" % (int(elapsed), int(interval * 60))
    return False, "cooldown (%ds < %ds)" % (int(elapsed), int(interval * 60))


def mark_activity(state, name, status, moment, extra=None):
    # L'entry descrive SOLO l'ultima esecuzione: azzerare i campi precedenti evita
    # che un vecchio "error" (o una vecchia decision/versione) resti visibile
    # dopo un'esecuzione riuscita.
    a = state.setdefault("activities", {}).setdefault(name, {})
    a.clear()
    a["last_run_at"] = now_iso(moment)
    a["last_status"] = status
    if extra:
        a.update(extra)


# ---------------------------------------------------------------------------
# Rilevamento dati, integralita' dataset congelati, QC rapido
# ---------------------------------------------------------------------------
def frozen_paths(root):
    base = Path(root) / "data" / "datasets" / "real_radar"
    return {
        "manifest": base / "manifest.json",
        "TRAIN": base / "REAL_RADAR_TRAIN.npz",
        "VALIDATION": base / "REAL_RADAR_VALIDATION.npz",
        "TEST": base / "REAL_RADAR_TEST.npz",
    }


def verify_frozen_datasets(root):
    """Verifica byte/sha256 dei dataset congelati rispetto al manifest Fase 2."""
    checks = {"manifest_exists": False, "files_exist": {}, "sha256_match": {},
              "no_days_shared_manifest": None}
    reasons = []
    paths = frozen_paths(root)
    if not paths["manifest"].exists():
        reasons.append("frozen_manifest_missing")
        return {"ok": False, "checks": checks, "reasons": reasons, "sha256": {}}
    checks["manifest_exists"] = True
    manifest = read_json(paths["manifest"])
    files_info = ((manifest.get("split") or {}).get("files") or {})
    sha_now = {}
    for name in ("REAL_RADAR_TRAIN", "REAL_RADAR_VALIDATION", "REAL_RADAR_TEST"):
        key = {"REAL_RADAR_TRAIN": "TRAIN", "REAL_RADAR_VALIDATION": "VALIDATION",
               "REAL_RADAR_TEST": "TEST"}[name]
        p = paths[key]
        exp = (files_info.get(name) or {}).get("sha256")
        checks["files_exist"][key] = p.exists()
        if not p.exists():
            reasons.append("frozen_%s_missing" % key)
            checks["sha256_match"][key] = False
            continue
        got = sha256_file(p)
        sha_now[key] = got
        match = bool(exp and got == exp)
        checks["sha256_match"][key] = match
        if not match:
            reasons.append("frozen_%s_sha256_mismatch" % key)
    lc = manifest.get("leakage_check") or {}
    checks["no_days_shared_manifest"] = (lc.get("n_days_shared") == 0)
    if lc.get("n_days_shared") != 0:
        reasons.append("frozen_manifest_days_shared_nonzero")
    return {"ok": len(reasons) == 0, "checks": checks, "reasons": reasons, "sha256": sha_now,
            "manifest_created_at": manifest.get("created_at")}


def archive_index_info(root):
    p = Path(root) / "data" / "radar_archive" / "index.json"
    if not p.exists():
        return {"exists": False, "error": "archive_index_missing"}
    try:
        idx = read_json(p)
    except Exception as exc:  # noqa: BLE001
        return {"exists": True, "error": "archive_index_unreadable: %r" % (exc,)}
    counts = idx.get("counts") or {}
    last = idx.get("last_valid_slot_utc")
    last_ms = iso_to_ms(last) if last else None
    return {
        "exists": True,
        "schema": idx.get("schema"),
        "last_valid_slot_utc": last,
        "last_valid_slot_ms": last_ms,
        "counts": {k: counts.get(k) for k in ("ok", "qc_failed", "slot_mismatch", "error", "days")},
        "freshness": (idx.get("freshness") or {}).get("state"),
        "updated_at": idx.get("updated_at"),
        "storage_last_push": ((idx.get("storage") or {}).get("last_push") or {}),
    }


def detect_archive_new(root, state):
    info = archive_index_info(root)
    prev_ms = (state or {}).get("archive", {}).get("last_processed_slot_ms")
    last_ms = info.get("last_valid_slot_ms")
    if not info.get("exists") or last_ms is None:
        return False, {"new": False, "reason": info.get("error") or "no_valid_slot",
                       "archive": info, "previous_processed_slot_ms": prev_ms}
    new = prev_ms is None or int(last_ms) > int(prev_ms)
    if prev_ms is None:
        est = int((info.get("counts") or {}).get("ok") or 0)
        reason = "no_previous_processed_slot (first cycle: %d frame ok in archivio)" % est
    else:
        est = max(0, int((int(last_ms) - int(prev_ms)) // 300000))
        reason = "new_slots_since_last_processed" if new else "no_new_slots_since_last_processed"
    return new, {"new": bool(new), "reason": reason, "archive": info,
                 "previous_processed_slot_ms": prev_ms,
                 "previous_processed_slot_iso": ((state or {}).get("archive", {}) or {}).get("last_processed_slot_iso"),
                 "estimated_new_slots": est}


def structure_fingerprint(root):
    """Impronta dei dati reali Motore B (file events/*.jsonl + conteggi)."""
    root = Path(root)
    events_dir = root / "data" / "structure_ml" / "events"
    file_hashes = {}
    if events_dir.exists():
        for p in sorted(events_dir.glob("*.jsonl")):
            file_hashes[relpath(root, p)] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    info = {"files": file_hashes, "n_cells": 0, "n_positives": 0, "n_event_observations": 0,
            "n_independent_events": 0, "events": [], "parse_ok": True, "error": None}
    try:
        from engines.structure_ml import experiments as SE
        split = SE.load_split(root)
        real_rows = split["real_rows"]
        real_map, _rep = SE.real_independent_event_map(root, real_rows)
        events = sorted(set(str(r["event"]) for r in real_rows))
        info.update({
            "n_cells": len(real_rows),
            "n_positives": int(sum(int(r.get("label", 0)) for r in real_rows)),
            "n_event_observations": len(events),
            "n_independent_events": len(set(real_map.get(e, e) for e in events)),
            "events": events,
            "n_seed_rows": len(split["seed_rows"]),
        })
    except Exception as exc:  # noqa: BLE001
        info["parse_ok"] = False
        info["error"] = repr(exc)
    payload = json.dumps({"files": file_hashes, "n_cells": info["n_cells"],
                          "n_positives": info["n_positives"],
                          "events": info["events"]}, sort_keys=True, separators=(",", ":"))
    info["fingerprint"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return info


def phase3b_baseline(root):
    p = Path(root) / "metrics" / "structure_ml" / "experiments_f3b.json"
    if not p.exists():
        return None
    try:
        doc = read_json(p)
        real = (doc.get("datasets") or {}).get("real") or {}
        return {"source": "metrics/structure_ml/experiments_f3b.json",
                "generated_at": doc.get("generated_at_utc"),
                "n_cells": int(real.get("n_cells") or 0),
                "n_positives": int(real.get("n_positives") or 0),
                "n_event_observations": int(real.get("n_event_observations") or 0),
                "n_independent_events": int(real.get("n_independent_events") or 0),
                "events": sorted((real.get("event_to_independent") or {}).keys())}
    except Exception:
        return None


def detect_structure_new(root, state, cfg=None):
    cur = structure_fingerprint(root)
    prev_fp = ((state or {}).get("structure") or {}).get("last_processed_fingerprint")
    baseline = phase3b_baseline(root)
    matches_baseline = False
    if baseline is not None:
        matches_baseline = (cur["n_cells"] == baseline["n_cells"] and
                            cur["n_positives"] == baseline["n_positives"] and
                            cur["events"] == baseline["events"])
    if prev_fp:
        new = cur["fingerprint"] != prev_fp
        reason = "new_structure_data" if new else "no_new_structure_data_since_last_cycle"
    elif matches_baseline:
        new = False
        reason = "no_new_structure_data_since_phase3b"
    else:
        new = cur["n_cells"] > 0
        reason = "new_structure_data_not_matching_phase3b_baseline" if new else "no_structure_data"
    return new, {"new": bool(new), "reason": reason, "current": cur,
                 "previous_fingerprint": prev_fp,
                 "phase3b_baseline": baseline, "matches_phase3b_baseline": matches_baseline}


def quick_qc(root, cfg):
    """QC rapido (senza numpy): hash dataset congelati, indice archivio, eventi B."""
    checks, reasons = {}, []
    q = cfg.get("qc") or {}
    fr = verify_frozen_datasets(root)
    if q.get("require_frozen_dataset_hashes", True):
        checks["frozen_datasets_sha256"] = fr["ok"]
        if not fr["ok"]:
            reasons.extend(fr["reasons"])
    else:
        checks["frozen_datasets_sha256"] = True
    idx = archive_index_info(root)
    c = idx.get("counts") or {}
    checks["archive_index_exists"] = bool(idx.get("exists"))
    if not idx.get("exists"):
        reasons.append(idx.get("error") or "archive_index_missing")
    else:
        checks["archive_qc_failed_ok"] = int(c.get("qc_failed") or 0) <= int(q.get("max_archive_qc_failed", 0))
        checks["archive_slot_mismatch_ok"] = int(c.get("slot_mismatch") or 0) <= int(q.get("max_archive_slot_mismatch", 0))
        checks["archive_errors_ok"] = int(c.get("error") or 0) <= int(q.get("max_archive_errors", 0))
        checks["archive_has_frames"] = int(c.get("ok") or 0) > 0
        if not checks["archive_qc_failed_ok"]:
            reasons.append("archive_qc_failed_gt_max")
        if not checks["archive_slot_mismatch_ok"]:
            reasons.append("archive_slot_mismatch_gt_max")
        if not checks["archive_errors_ok"]:
            reasons.append("archive_errors_gt_max")
        if not checks["archive_has_frames"]:
            reasons.append("archive_no_frames")
    sf = structure_fingerprint(root)
    checks["structure_events_parse_ok"] = bool(sf.get("parse_ok"))
    if not sf.get("parse_ok"):
        reasons.append("structure_events_parse_error")
    # integrita' LIVE_SHADOW (solo lettura)
    store = Path(root) / "data" / "datasets" / "LIVE_SHADOW"
    checks["live_shadow_manifest_readable"] = True
    if (store / "manifest.json").exists():
        try:
            read_json(store / "manifest.json")
        except Exception:
            checks["live_shadow_manifest_readable"] = False
            reasons.append("live_shadow_manifest_unreadable")
    return {"ok": len(reasons) == 0, "checks": checks, "reasons": reasons,
            "frozen": {"ok": fr["ok"], "sha256": fr["sha256"], "checks": fr["checks"]},
            "archive": idx, "structure_fingerprint": sf["fingerprint"]}


def compute_due(root, cfg, state, now, force=False):
    """Quali attivita' con triggers_dispatch sono dovute adesso (per recorder/due-check)."""
    out = {}
    any_due = False
    if not cfg.get("enabled", True):
        return {"due": False, "reason": "continuous_disabled_in_config", "activities": out}
    idx = archive_index_info(root)
    qc_quick = None
    for name in ACTIVITY_ORDER:
        ac = cfg["activities"][name]
        if not ac.get("triggers_dispatch", False):
            out[name] = {"due": False, "reason": "not_a_dispatch_trigger"}
            continue
        due, reason = activity_due(ac, state, name, now, force=force)
        detail = {"due": due, "reason": reason}
        if due and ac.get("requires_new_data"):
            if name == "train_nowcast":
                is_new, info = detect_archive_new(root, state)
                detail["new_data"] = is_new
                detail["new_data_reason"] = info["reason"]
                if not is_new:
                    due, reason = False, "no_new_data: " + info["reason"]
            elif name == "train_structure":
                is_new, info = detect_structure_new(root, state, cfg)
                detail["new_data"] = is_new
                detail["new_data_reason"] = info["reason"]
                if not is_new:
                    due, reason = False, "no_new_data: " + info["reason"]
            else:
                is_new = True
            detail["due"] = due
            detail["reason"] = reason
        if due and ac.get("requires_qc"):
            if qc_quick is None:
                qc_quick = quick_qc(root, cfg)
            detail["qc_ok"] = qc_quick["ok"]
            detail["qc_reasons"] = qc_quick["reasons"]
            if not qc_quick["ok"]:
                due, reason = False, "qc_failed: " + ",".join(qc_quick["reasons"])
                detail["due"] = False
                detail["reason"] = reason
        if due:
            any_due = True
        out[name] = detail
    return {"due": bool(any_due), "activities": out,
            "archive_counts": (idx.get("counts") or {}) if idx.get("exists") else None}


# ---------------------------------------------------------------------------
# Dataset recente (riuso pipelines builder) e replay storico
# ---------------------------------------------------------------------------
_SLOT_RE = re.compile(r"sri_(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z\.npz$")


def parse_slot_filename_ms(name):
    m = _SLOT_RE.search(str(name))
    if not m:
        return None
    y, mo, d, h, mi, s = (int(x) for x in m.groups())
    return int(dt.datetime(y, mo, d, h, mi, s, tzinfo=dt.timezone.utc).timestamp() * 1000)


def list_archive_frame_files(frames_dir):
    root = Path(frames_dir)
    base = root / "frames" if (root / "frames").exists() else root
    out = []
    if not base.exists():
        return out
    for p in sorted(base.glob("*/*.npz")):
        ms = parse_slot_filename_ms(p.name)
        if ms is not None:
            out.append((ms, p))
    out.sort(key=lambda t: t[0])
    return out


def load_npz_dataset(path):
    import numpy as np
    z = np.load(path, allow_pickle=False)
    ds = {k: z[k] for k in z.files}
    if "day" in ds:
        ds["day"] = np.asarray([str(d) for d in ds["day"]])
    return ds


def cap_deterministic(ds, max_samples):
    """Sottocampiona in modo deterministico (equispaziato per tempo) se oltre il cap."""
    import numpy as np
    n = len(ds["X"])
    if max_samples is None or n <= int(max_samples):
        return ds, None
    k = int(max_samples)
    order = np.argsort(ds["time_ms"], kind="stable")
    pick_pos = np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))
    idx = np.sort(order[pick_pos])
    out = {key: ds[key][idx] for key in ds}
    return out, {"n_before_cap": int(n), "max_samples": k, "n_after_cap": int(len(idx)),
                 "rule": "evenly spaced over time-sorted samples (deterministic)"}


def subset_ds(ds, mask):
    return {k: v[mask] for k, v in ds.items()}


def concat_ds(parts):
    import numpy as np
    keys = set()
    for d in parts:
        keys.update(d.keys())
    out = {}
    for k in sorted(keys):
        vals = [d[k] for d in parts if k in d]
        if k == "day":
            out[k] = np.concatenate([np.asarray(v, dtype="<U10") for v in vals])
        else:
            out[k] = np.concatenate([np.asarray(v) for v in vals])
    return out


def dataset_fingerprint(ds, extra):
    import numpy as np
    h = hashlib.sha256()
    for k in ("X", "Y", "VALID", "LEAD_OBSERVED", "day", "time_ms", "tile_id"):
        if k in ds:
            h.update(k.encode())
            arr = np.ascontiguousarray(ds[k])
            h.update(str(arr.dtype).encode())
            h.update(str(arr.shape).encode())
            h.update(arr.tobytes())
    h.update(json.dumps(_jsonable(extra), sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def dataset_stats(ds):
    """Statistiche descrittive (drift) su un dataset multi-lead."""
    import numpy as np
    from engines.nowcast_ml import multilead as ML
    x = np.asarray(ds["X"])
    valid_in = ds["VALID"][:, :3].astype(bool)
    lo = ds["LEAD_OBSERVED"].astype(bool)
    y = ds["Y"].astype(np.float32)
    vt = ds["VALID"][:, 3:].astype(bool) & lo[:, :, None, None]
    n_vt = int(vt.sum())
    q_wet = float(ML.q_from_mmh(0.5))
    wet = int(((y >= q_wet) & vt).sum()) if n_vt else 0
    q_vals = x[valid_in].astype(np.float64) if valid_in.any() else np.asarray([], dtype=np.float64)
    return {
        "n_samples": int(len(x)),
        "n_days": int(len(set(str(d) for d in ds["day"].tolist()))),
        "input_valid_fraction": round(float(valid_in.mean()), 6) if valid_in.size else None,
        "observed_target_pixels_valid": n_vt,
        "wet_fraction_observed_targets": round(wet / n_vt, 6) if n_vt else None,
        "mean_q_valid_input": round(float(q_vals.mean()), 4) if q_vals.size else None,
        "mean_q_valid_input_std": round(float(q_vals.std()), 4) if q_vals.size else None,
    }


def drift_check(stats_recent, stats_train, stats_val, cfg):
    dcfg = cfg.get("drift") or {}
    warns = []
    ratios = {}

    def _ratio(name, a, b):
        if a is None or b is None or b == 0:
            return None
        return round(float(a) / float(b), 4)

    for ref_name, ref in (("frozen_train", stats_train), ("frozen_validation", stats_val)):
        r_wet = _ratio("wet_fraction", stats_recent.get("wet_fraction_observed_targets"),
                       ref.get("wet_fraction_observed_targets"))
        r_mean = _ratio("mean_q", stats_recent.get("mean_q_valid_input"), ref.get("mean_q_valid_input"))
        r_val = _ratio("input_valid_fraction", stats_recent.get("input_valid_fraction"),
                       ref.get("input_valid_fraction"))
        ratios[ref_name] = {"wet_fraction_ratio": r_wet, "mean_q_ratio": r_mean,
                            "input_valid_fraction_ratio": r_val}
        for label, ratio, key in (
                ("wet_fraction", r_wet, "warn_wet_fraction_ratio_outside"),
                ("mean_q", r_mean, "warn_mean_q_ratio_outside"),
                ("input_valid_fraction", r_val, "warn_valid_fraction_ratio_outside")):
            bounds = dcfg.get(key) or [0.25, 4.0]
            if ratio is not None and (ratio < float(bounds[0]) or ratio > float(bounds[1])):
                warns.append({"vs": ref_name, "metric": label, "ratio": ratio,
                              "bounds": bounds})
    return {"recent": stats_recent, "frozen_train": stats_train,
            "frozen_validation": stats_val, "ratios": ratios,
            "warnings": warns, "status": "warning" if warns else "ok",
            "note": "monitoraggio descrittivo; non modifica la decisione"}


def stage_archive_window(frames_dir, stage_dir, lookback_hours):
    """Copia/collega nella stage solo i frame della finestra recente (lookback ore)."""
    files = list_archive_frame_files(frames_dir)
    if not files:
        raise RuntimeError("nessun frame radar trovato in %s" % frames_dir)
    newest_ms = files[-1][0]
    cutoff_ms = newest_ms - int(float(lookback_hours) * 3600 * 1000)
    selected = [(ms, p) for ms, p in files if ms >= cutoff_ms]
    stage_dir = Path(stage_dir)
    for ms, p in selected:
        day = dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        dst = stage_dir / "frames" / day / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(str(p), str(dst))
        except Exception:
            shutil.copy2(str(p), str(dst))
    return {"frames_dir": str(frames_dir), "n_frames_total_archive": len(files),
            "n_frames_selected": len(selected), "lookback_hours": float(lookback_hours),
            "newest_slot_ms": int(newest_ms), "newest_slot_iso": ms_to_iso(newest_ms),
            "cutoff_slot_ms": int(cutoff_ms), "cutoff_slot_iso": ms_to_iso(cutoff_ms),
            "oldest_selected_slot_ms": int(selected[0][0]),
            "oldest_selected_slot_iso": ms_to_iso(selected[0][0])}


def build_recent_dataset(root, frames_dir, cfg, run_id):
    """Costruisce il dataset recente riusando build_real_radar_datasets.build."""
    root = Path(root)
    ncfg = cfg["nowcast"]["recent"]
    work = root / WORK_REL / ("recent_" + run_id)
    stage = work / "stage"
    out = work / "out"
    try:
        win = stage_archive_window(frames_dir, stage, ncfg["lookback_hours"])
        from pipelines import build_real_radar_datasets as BRD
        manifest, _seed_m, _shadow_m = BRD.build(
            str(stage), str(root / "data" / "nowcast_ml" / "italia_grid.npz"), str(out),
            tiles_per_issue=int(ncfg["tiles_per_issue"]),
            base_seed=int(ncfg["tile_seed_base"]),
            val_frac=0.0, test_frac=0.0, embargo_days=0, event_gap_days=1,
            pair_dedupe="report", log=None)
        ds = load_npz_dataset(out / "real_radar" / "REAL_RADAR_TRAIN.npz")
        n_before = int(len(ds["X"]))
        ds, cap_info = cap_deterministic(ds, int(ncfg["max_samples"]))
        info = {
            "builder": "pipelines/build_real_radar_datasets.py (build, riuso)",
            "window": win,
            "tiles_per_issue": int(ncfg["tiles_per_issue"]),
            "tile_seed_base": int(ncfg["tile_seed_base"]),
            "n_samples_built": n_before,
            "cap": cap_info,
            "n_samples_used": int(len(ds["X"])),
            "days": sorted(set(str(d) for d in ds["day"].tolist())),
            "issues_total": (manifest.get("issues") or {}).get("total"),
            "issues_skipped_missing_inputs": (manifest.get("issues") or {}).get("skipped_missing_inputs"),
            "observed_per_lead_after_dedupe": manifest.get("observed_per_lead_after_dedupe"),
            "missing_target_policy": manifest.get("sequences", {}).get("missing_target_never_zero"),
            "stats": dataset_stats(ds),
        }
        info["dataset_fingerprint"] = dataset_fingerprint(ds, info)
        return ds, info
    finally:
        if (cfg.get("retention") or {}).get("delete_temp_staging", True):
            shutil.rmtree(work, ignore_errors=True)


def build_replay(frozen_train, frozen_val, frozen_test, cfg):
    import numpy as np
    rcfg = cfg["nowcast"]["replay"]
    val_days = set(str(d) for d in frozen_val["day"].tolist())
    test_days = set(str(d) for d in frozen_test["day"].tolist())
    if not rcfg.get("enabled", True):
        empty = subset_ds(frozen_train, np.zeros(len(frozen_train["X"]), dtype=bool))
        return empty, {"enabled": False, "n_samples": 0, "days": []}
    days = sorted(set(str(d) for d in frozen_train["day"].tolist()))
    frac = float(rcfg["fraction_of_frozen_train_days"])
    n_days = max(1, int(round(frac * len(days)))) if frac > 0 else 0
    n_days = min(n_days, len(days))
    rng = np.random.default_rng(int(rcfg["seed"]))
    chosen = sorted(rng.choice(days, size=n_days, replace=False).tolist()) if n_days > 0 else []
    overlap = sorted(set(chosen) & (val_days | test_days))
    if overlap:
        raise RuntimeError("replay sceglie giorni di validation/test: %r" % overlap)
    mask = np.isin(frozen_train["day"], chosen)
    ds = subset_ds(frozen_train, mask)
    ds, cap_info = cap_deterministic(ds, int(rcfg.get("max_samples", 320)))
    info = {
        "enabled": True, "source_split": "REAL_RADAR_TRAIN (congelato)",
        "fraction_of_frozen_train_days": frac, "n_train_days_available": len(days),
        "n_days_selected": len(chosen), "days_selected": chosen,
        "seed": int(rcfg["seed"]), "n_samples": int(len(ds["X"])),
        "cap": cap_info, "never_use_splits": list(rcfg.get("never_use_splits") or []),
        "overlap_with_validation_or_test_days": overlap,
        "note": "interi giorni selezionati in modo deterministico dal solo TRAIN congelato",
    }
    return ds, info


# ---------------------------------------------------------------------------
# Registry / checkpoint immutabili
# ---------------------------------------------------------------------------
def load_registry(root):
    p = Path(root) / REGISTRY_REL
    if not p.exists():
        return {"schema": REGISTRY_SCHEMA,
                "note": "registro append-only dei checkpoint sperimentali del ciclo continuo; nessuna promozione automatica",
                "entries": []}
    doc = read_json(p)
    if doc.get("schema") != REGISTRY_SCHEMA:
        raise RuntimeError("schema registry inatteso")
    return doc


def append_registry_entry(root, entry):
    doc = load_registry(root)
    if any(e.get("model_version") == entry.get("model_version") for e in doc["entries"]):
        raise RuntimeError("versione gia' presente nel registry: %s" % entry.get("model_version"))
    doc["entries"].append(entry)
    write_json(Path(root) / REGISTRY_REL, doc)
    return doc


def _phase3a_latest(root):
    idx_p = Path(root) / "models" / "nowcast_ml" / "experimental" / "real_radar" / "index.json"
    if not idx_p.exists():
        return None
    idx = read_json(idx_p)
    for entry in reversed(idx.get("versions") or []):
        ck = entry.get("checkpoint")
        if not ck:
            continue
        p = Path(root) / ck
        if not p.exists():
            p = idx_p.parent / Path(ck).name
        if p.exists():
            return {"version": entry.get("model_version"), "checkpoint": relpath(root, p),
                    "sha256": entry.get("checkpoint_sha256") or sha256_file(p),
                    "source": "phase3a_experimental"}
    return None


def resolve_nowcast_champion(root, state):
    ch = ((state or {}).get("champions") or {}).get("nowcast")
    if ch and ch.get("checkpoint") and (Path(root) / ch["checkpoint"]).exists():
        return dict(ch)
    return _phase3a_latest(root)


def save_nowcast_candidate(root, version, created, model, metadata):
    """Salva checkpoint versionato immutabile + metadata; mai sovrascrive."""
    from engines.nowcast_ml import multilead as ML
    root = Path(root)
    base = root / NOWCAST_MODELS_REL
    vdir = base / version
    if vdir.exists():
        raise RuntimeError("versione checkpoint continua gia' esistente: %s" % vdir)
    if (load_registry(root)["entries"] and
            any(e.get("model_version") == version for e in load_registry(root)["entries"])):
        raise RuntimeError("versione gia' registrata: %s" % version)
    vdir.mkdir(parents=True, exist_ok=False)
    model_path = vdir / "model.npz"
    ML.save_weights(model_path, model, metadata={
        "model_version": version, "engine": "nowcast_ml",
        "status": EXPERIMENTAL, "level": LEVEL, "active": False, "promoted": False,
        "created_at": created,
    })
    reloaded, _wmeta = ML.load_weights(model_path)
    if reloaded.n_params != model.n_params:
        raise RuntimeError("checkpoint salvato non ricaricabile/coerente")
    sha = sha256_file(model_path)
    meta = dict(metadata)
    meta.update({
        "schema": CHECKPOINT_SCHEMA,
        "engine": "nowcast_ml", "engine_id": "A",
        "model_version": version, "created_at": created,
        "status": EXPERIMENTAL, "level": LEVEL, "level_label": "EXPERIMENTAL",
        "active": False, "promoted": False, "production_ready": False,
        "automatic_promotion": False,
        "checkpoint": relpath(root, model_path),
        "checkpoint_sha256": sha, "checkpoint_bytes": model_path.stat().st_size,
        "architecture": {"hidden": list(model.hidden), "n_params": int(model.n_params),
                         "in_dim": int(ML.IN_DIM), "out_dim": int(ML.OUT_DIM),
                         "direct_multilead": True, "recursive": False},
        "rollback": {"how": "python -m src.continuous_cycle --root . --rollback %s" % version,
                     "immutable": True},
    })
    write_json(vdir / "metadata.json", meta)
    entry = {
        "model_version": version, "engine": "nowcast_ml", "created_at": created,
        "status": EXPERIMENTAL, "level": LEVEL, "active": False, "promoted": False,
        "checkpoint": meta["checkpoint"], "checkpoint_sha256": sha,
        "checkpoint_bytes": meta["checkpoint_bytes"],
        "parent_version": metadata.get("parent_version"),
        "decision": (metadata.get("decision") or {}).get("decision"),
        "selected_as_experimental_champion": bool(
            (metadata.get("decision") or {}).get("select_candidate_as_experimental_champion")),
        "metadata_file": relpath(root, vdir / "metadata.json"),
        "test_used_for_selection": False,
    }
    append_registry_entry(root, entry)
    return meta


# ---------------------------------------------------------------------------
# Valutazione Motore A e decisione (diagnostica, nessuna promozione)
# ---------------------------------------------------------------------------
def compact_eval(ev):
    out = {
        "split": ev.get("split"), "n": ev.get("n"), "n_days": ev.get("n_days"),
        "n_events_block_gap1": ev.get("n_events_block_gap1"),
        "aggregate": ev.get("aggregate"),
        "leads": [],
    }
    for l in ev.get("leads") or []:
        if l.get("status") != "ok":
            out["leads"].append({"lead_min": l.get("lead_min"), "status": l.get("status")})
            continue
        row = {"lead_min": l.get("lead_min"), "status": "ok",
               "n_observed_samples": l.get("n_observed_samples"),
               "n_pixels_valid": l.get("n_pixels_valid"),
               "mse_model_q": l.get("mse_model_q"),
               "mse_persistence_q": l.get("mse_persistence_q"),
               "skill_vs_persistence": l.get("skill_vs_persistence"),
               "mae_model_q": l.get("mae_model_q"),
               "mae_persistence_q": l.get("mae_persistence_q"),
               "bias_model_q": l.get("bias_model_q"),
               "corr_model": l.get("corr_model")}
        thr = l.get("thresholds") or {}
        for t in ("0.5", "2.0", "5.0"):
            td = thr.get(t) or {}
            row["csi_%s" % t] = (td.get("model") or {}).get("csi")
            row["pod_%s" % t] = (td.get("model") or {}).get("pod")
            row["far_%s" % t] = (td.get("model") or {}).get("far")
        boot = ((l.get("bootstrap_vs_persistence") or {}).get("day") or {})
        row["bootstrap_vs_persistence_ci90"] = boot.get("ci90")
        row["bootstrap_vs_persistence_ci95"] = boot.get("ci95")
        out["leads"].append(row)
    return out


def per_sample_meanlead_mse(pred, ds, usable_idx):
    """MSE per campione mediata sui lead utilizzabili (pixel validi osservati)."""
    import numpy as np
    from engines.nowcast_ml import real_experiments as RE
    valid4 = RE.valid_mask_4d(ds, usable_idx)
    obs = ds["Y"].astype(np.float32)
    pred = np.asarray(pred, np.float32)
    n = len(obs)
    out = np.full(n, np.nan, dtype=np.float64)
    usable = list(usable_idx)
    for i in range(n):
        vals = []
        for li in usable:
            v = valid4[i, li]
            c = int(v.sum())
            if c <= 0:
                continue
            diff = (pred[i, li] - obs[i, li]) * v
            vals.append(float((diff * diff).sum()) / float(c))
        if vals:
            out[i] = float(np.mean(vals))
    return out


def paired_day_bootstrap(cand_pred, cur_pred, ds, usable_idx, seed, n_boot):
    """Bootstrap appaiato per giorno: delta = MSE_corrente - MSE_candidato (>0 = candidato migliore)."""
    import numpy as np
    from engines.nowcast_ml import multilead as ML
    e_cand = per_sample_meanlead_mse(cand_pred, ds, usable_idx)
    e_cur = per_sample_meanlead_mse(cur_pred, ds, usable_idx)
    days = np.asarray(ds["day"])
    ok = np.isfinite(e_cand) & np.isfinite(e_cur)
    if not np.any(ok):
        return {"n_days": 0, "delta_mse_q": None, "ci90": None, "ci95": None,
                "method": "paired_day_bootstrap", "unit": "q^2",
                "note": "nessun campione valido"}
    res = ML.bootstrap_delta_by_day(e_cand[ok], e_cur[ok], days[ok], seed=int(seed), n_boot=int(n_boot))
    res["delta_definition"] = "MSE_current - MSE_candidate (day-equal-weight, mean over usable leads); >0 = candidate better"
    res["n_samples_used"] = int(ok.sum())
    return res


def decide_nowcast(ev_cand, ev_cur, paired, cfg, test_diag_summary=None):
    """Regola pre-registrata (solo diagnostica, nessuna promozione)."""
    dcfg = cfg["nowcast"]["decision"]
    agg_c = ev_cand.get("aggregate") or {}
    agg_u = ev_cur.get("aggregate") or {}
    cand_mse = agg_c.get("mse_model_q_mean_leads")
    cur_mse = agg_u.get("mse_model_q_mean_leads")
    checks = {
        "n_val_samples_ge_min": int(ev_cand.get("n") or 0) >= int(dcfg["min_val_samples"]),
        "n_val_days_ge_min": int(ev_cand.get("n_days") or 0) >= int(dcfg["min_val_days"]),
        "n_val_leads_ge_min": int(agg_c.get("n_leads_usable") or 0) >= int(dcfg["min_val_leads"]),
        "comparable_samples": (ev_cand.get("n") == ev_cur.get("n") and
                               ev_cand.get("n_days") == ev_cur.get("n_days") and
                               agg_c.get("n_leads_usable") == agg_u.get("n_leads_usable")),
        "paired_ci95_available": bool(paired.get("ci95") and paired.get("ci95")[0] is not None),
    }
    guard_passed = all(bool(v) for v in checks.values())
    reasons = [k for k, v in checks.items() if not v]
    delta = None
    rel = None
    beats_margin = False
    ci_ok = False
    margin_rel = float(dcfg["margin_rel"])
    if cand_mse is not None and cur_mse is not None and float(cur_mse) > 0:
        delta = float(cand_mse) - float(cur_mse)
        rel = delta / float(cur_mse)
        beats_margin = bool(delta <= -margin_rel * float(cur_mse))
    ci95 = paired.get("ci95")
    if ci95 and ci95[0] is not None:
        ci_ok = bool(float(ci95[0]) > 0.0)
    if not guard_passed:
        decision = "keep_current_experimental"
        primary_reason = "validation_guard_failed"
    elif beats_margin and (not dcfg.get("require_ci95_upper_lt_zero", True) or ci_ok):
        decision = "select_candidate_experimental"
        primary_reason = "beats_current_with_margin_and_paired_ci95_positive"
    else:
        decision = "keep_current_experimental"
        if cand_mse is None or cur_mse is None:
            primary_reason = "metrics_unavailable"
        elif not beats_margin:
            primary_reason = "candidate_does_not_beat_current_with_margin"
            reasons.append("margin_not_met")
        elif not ci_ok:
            primary_reason = "paired_day_bootstrap_ci95_not_positive"
            reasons.append("ci95_not_positive")
        else:
            primary_reason = "not_selected"
    return {
        "rule": dcfg.get("rule", "diagnostic_non_regression_guard"),
        "diagnostic_only": True,
        "gate_evaluated": False,
        "multi_lead_pre_registered_gate_exists": False,
        "pre_registered_rule_in_config": True,
        "checks": checks,
        "validation_guard_passed": bool(guard_passed),
        "margin_rel": margin_rel,
        "candidate_val_mse_mean_leads": cand_mse,
        "current_val_mse_mean_leads": cur_mse,
        "delta_mse_candidate_minus_current": round(delta, 6) if delta is not None else None,
        "relative_delta": round(rel, 6) if rel is not None else None,
        "beats_current_with_margin": bool(beats_margin),
        "paired_day_bootstrap_current_minus_candidate": paired,
        "ci95_current_minus_candidate_positive": bool(ci_ok),
        "require_ci95_upper_lt_zero": bool(dcfg.get("require_ci95_upper_lt_zero", True)),
        "decision": decision,
        "select_candidate_as_experimental_champion": bool(decision == "select_candidate_experimental"),
        "reason": primary_reason,
        "reasons": reasons,
        "automatic_promotion": False,
        "promoted": False,
        "status_after": EXPERIMENTAL,
        "test_used_for_decision": False,
        "test_diagnostic_available": bool(test_diag_summary),
        "note": ("Confronto DIAGNOSTICO: nessuna soglia gate multi-lead pre-registrata esiste; "
                 "la decisione elegge solo il champion sperimentale interno per il warm start. "
                 "Nessuna promozione a SHADOW VALIDATED/OPERATIONAL CANDIDATE."),
    }


def load_nowcast_model(root, ref):
    from engines.nowcast_ml import multilead as ML
    p = Path(root) / ref["checkpoint"]
    if not p.exists():
        raise FileNotFoundError("checkpoint champion non trovato: %s" % p)
    model, meta = ML.load_weights(p)
    return model, meta, p


def run_nowcast_training(root, cfg, frozen, recent_ds, recent_info, replay_ds, replay_info,
                         current_ref, log=print):
    """Training warm-start + validazione congelata + confronto + decisione diagnostica."""
    import numpy as np
    from engines.nowcast_ml import real_experiments as RE
    from engines.nowcast_ml import multilead as ML
    ncfg = cfg["nowcast"]
    variant = ncfg["variant"]
    if variant not in RE.VARIANTS:
        raise ValueError("variante sconosciuta: %s" % variant)
    val = frozen["VALIDATION"]
    test = frozen["TEST"]

    combined = concat_ds([replay_ds, recent_ds])
    usable_idx, excluded = RE.usable_leads(combined, val)
    if not usable_idx:
        raise RuntimeError("nessun lead utilizzabile (target osservati in train combinato e validation)")
    usable_min = [int(RE.LEADS[i]) for i in usable_idx]

    ctx_tr = RE.build_context(root, combined["time_ms"], combined["tile_id"])
    ctx_val = RE.build_context(root, val["time_ms"], val["tile_id"])

    log("  warm start da champion %s (%s)" % (current_ref.get("version"), current_ref.get("checkpoint")))
    cur_model, cur_meta, cur_path = load_nowcast_model(root, current_ref)
    want_hidden = tuple(RE.VARIANTS[variant].get("hidden", ML.DEFAULT_HIDDEN))
    if tuple(cur_model.hidden) != want_hidden:
        raise RuntimeError("hidden champion %r != variante %r" % (cur_model.hidden, want_hidden))
    parent_sha = sha256_file(cur_path)
    # copia profonda: il champion corrente non va mai mutato in memoria (resta il riferimento di confronto)
    import copy
    model = copy.deepcopy(cur_model)

    log("  training %s su %d campioni (replay %d + recenti %d), epochs=%d" % (
        variant, len(combined["X"]), len(replay_ds["X"]), len(recent_ds["X"]), int(ncfg["epochs"])))
    model, losses = RE.train_variant(
        combined, ctx_tr, usable_idx, variant,
        epochs=int(ncfg["epochs"]), lr=float(ncfg["lr"]),
        batch_size=int(ncfg["batch_size"]), seed=int(ncfg["seed"]),
        weight_decay=float(ncfg.get("weight_decay", 1e-5)), log=None, model=model)

    pred_cand_val = RE.model_predict_q(model, val, ctx_val)
    pred_cur_val = RE.model_predict_q(cur_model, val, ctx_val)
    ev_cand = RE.evaluate_real(pred_cand_val, val, usable_idx, split_name="validation",
                               bootstrap=True, detailed=False, seed=int(ncfg["evaluation"]["bootstrap_seed"]),
                               n_boot=int(ncfg["evaluation"]["n_boot"]))
    ev_cur = RE.evaluate_real(pred_cur_val, val, usable_idx, split_name="validation",
                              bootstrap=False, detailed=False, seed=int(ncfg["evaluation"]["bootstrap_seed"]))
    paired = paired_day_bootstrap(pred_cand_val, pred_cur_val, val, usable_idx,
                                  seed=int(ncfg["evaluation"]["bootstrap_seed"]),
                                  n_boot=int(ncfg["evaluation"]["n_boot"]))
    decision = decide_nowcast(ev_cand, ev_cur, paired, cfg, None)

    # TEST: solo diagnostico, solo se il guard di validation e' rappresentativo; mai usato nella decisione
    test_diag = {"evaluated": False, "used_for_decision": False, "test_used_for_selection": False,
                 "note": "TEST congelato indipendente: valutato solo come diagnostica, mai usato per la decisione"}
    if decision["validation_guard_passed"]:
        ctx_test = RE.build_context(root, test["time_ms"], test["tile_id"])
        ev_cand_test = RE.evaluate_real(RE.model_predict_q(model, test, ctx_test), test, usable_idx,
                                        split_name="test", bootstrap=False, detailed=False,
                                        seed=int(ncfg["evaluation"]["bootstrap_seed"]))
        ev_cur_test = RE.evaluate_real(RE.model_predict_q(cur_model, test, ctx_test), test, usable_idx,
                                       split_name="test", bootstrap=False, detailed=False,
                                       seed=int(ncfg["evaluation"]["bootstrap_seed"]))
        test_diag = {
            "evaluated": True, "used_for_decision": False, "test_used_for_selection": False,
            "candidate": compact_eval(ev_cand_test), "current": compact_eval(ev_cur_test),
            "delta_mse_candidate_minus_current": round(
                float(ev_cand_test["aggregate"]["mse_model_q_mean_leads"]) -
                float(ev_cur_test["aggregate"]["mse_model_q_mean_leads"]), 6),
            "note": "TEST congelato indipendente (16 giorni, 1 blocco evento): diagnostica, mai usato per selezionare",
        }
        decision["test_diagnostic_available"] = True
    return {
        "model": model, "losses": losses, "usable_idx": usable_idx, "usable_min": usable_min,
        "excluded": excluded, "combined": combined, "ev_cand": ev_cand, "ev_cur": ev_cur,
        "paired": paired, "decision": decision, "test_diag": test_diag,
        "parent_version": current_ref.get("version"), "parent_checkpoint": current_ref.get("checkpoint"),
        "parent_sha256": parent_sha, "parent_source": current_ref.get("source"),
        "validation_compact_candidate": compact_eval(ev_cand),
        "validation_compact_current": compact_eval(ev_cur),
        "stats_combined": dataset_stats(combined),
    }


# ---------------------------------------------------------------------------
# Motore B (structure_ml): solo su nuovi dati reali, nessun mixing col seed
# ---------------------------------------------------------------------------
def run_structure_candidate(root, cfg, run_id, created, log=print):
    from engines.structure_ml import experiments as SE
    scfg = cfg["structure"]
    root = Path(root)
    split = SE.load_split(root)
    real_rows = split["real_rows"]
    seed_rows = split["seed_rows"]
    if not real_rows:
        return {"executed": False, "status": "skipped_no_real_rows",
                "reason": "nessuna cella reale registrata"}
    real_map, real_rep = SE.real_independent_event_map(root, real_rows)
    groups = [str(r["event"]) for r in real_rows]
    ind_groups = [real_map.get(g, g) for g in groups]
    n_obs_events = len(set(groups))
    n_ind_events = len(set(ind_groups))
    X, y, oof, ev = SE.run_dataset_experiment(real_rows, groups, dataset_name="real_recorded_continuous",
                                              n_boot=int(scfg["n_boot"]))
    verdict = SE.verdict_block(len(real_rows), int(y.sum()), n_obs_events, n_ind_events)
    decision = {"decision": "keep_current_experimental", "status": EXPERIMENTAL,
                "active": False, "promoted": False, "automatic_promotion": False,
                "test_independent": "non esiste un test indipendente per B: LOEO per evento/osservazione"}
    if not verdict["conclusive"]:
        decision["reason"] = "non_conclusive_insufficient_samples"
        decision["reasons"] = list(verdict["reasons"]) + ["verdict:" + str(verdict["verdict"])]
    else:
        best_name, best_auc, best_pr = None, None, None
        for name, met in (ev.get("models") or {}).items():
            auc = (met or {}).get("roc_auc")
            pr = (met or {}).get("pr_auc")
            if auc is not None and (best_auc is None or auc > best_auc):
                best_name, best_auc, best_pr = name, auc, pr
        base = ((ev.get("baselines") or {}).get("baseline_max_dbz") or {})
        base_auc, base_pr = base.get("roc_auc"), base.get("pr_auc")
        if best_auc is not None and base_auc is not None and best_pr is not None and base_pr is not None \
                and best_auc > base_auc and best_pr > base_pr:
            decision.update({"decision": "select_candidate_experimental",
                             "reason": "beats_baseline_max_dbz_auc_and_pr_auc",
                             "selected_model": best_name,
                             "candidate_auc": best_auc, "baseline_auc": base_auc,
                             "candidate_pr_auc": best_pr, "baseline_pr_auc": base_pr})
        else:
            decision.update({"decision": "keep_current_experimental",
                             "reason": "candidate_does_not_beat_baseline_max_dbz",
                             "best_model": best_name, "candidate_auc": best_auc,
                             "baseline_auc": base_auc, "candidate_pr_auc": best_pr,
                             "baseline_pr_auc": base_pr})
    version = "structure_cont-%s" % run_id.split("-", 1)[-1]
    vdir = root / STRUCTURE_MODELS_REL / version
    if vdir.exists():
        raise RuntimeError("versione struttura gia' esistente: %s" % vdir)
    vdir.mkdir(parents=True, exist_ok=False)
    ckpt = SE.fit_final(X, y, lam=float(scfg["lambda"]), hidden=int(scfg["hidden"]),
                        epochs=int(scfg["mlp_epochs"]), lr=float(scfg["mlp_lr"]),
                        seed=int(scfg["model_seed"]))
    ck = SE.save_checkpoint(vdir / "checkpoint.json", version=version, created_at=created,
                            dataset_name="real_recorded_continuous", origin="recorded_dwd_event",
                            rows=real_rows, X=X, y=y, groups=groups,
                            feature_names=SE.F.FEATURE_NAMES, ckpt=ckpt,
                            extra={"seed_and_real_never_mixed": True,
                                   "seed_rows_not_used": len(seed_rows),
                                   "decision": decision,
                                   "status": EXPERIMENTAL, "active": False, "promoted": False})
    meta = {
        "schema": STRUCTURE_CKPT_SCHEMA, "engine": "structure_ml", "engine_id": "B",
        "model_version": version, "created_at": created,
        "status": EXPERIMENTAL, "level": LEVEL, "active": False, "promoted": False,
        "dataset": {"name": "real_recorded_continuous", "n_cells": len(real_rows),
                    "n_positives": int(y.sum()), "n_event_observations": n_obs_events,
                    "n_independent_events": n_ind_events, "groups": sorted(set(groups)),
                    "independent_groups": sorted(set(ind_groups)),
                    "seed_rows": len(seed_rows), "seed_and_real_mixed": False},
        "evaluation": ev, "verdict": verdict, "decision": decision,
        "checkpoint": relpath(root, vdir / "checkpoint.json"), "checkpoint_sha256": ck["sha256"],
        "checkpoint_bytes": ck["bytes"], "hyperparameters": {
            "lambda": scfg["lambda"], "hidden": scfg["hidden"],
            "mlp_epochs": scfg["mlp_epochs"], "mlp_lr": scfg["mlp_lr"],
            "seed": scfg["model_seed"]},
        "rollback": {"how": "python -m src.continuous_cycle --root . --rollback %s" % version,
                     "immutable": True},
    }
    write_json(vdir / "metadata.json", meta)
    append_registry_entry(root, {
        "model_version": version, "engine": "structure_ml", "created_at": created,
        "status": EXPERIMENTAL, "level": LEVEL, "active": False, "promoted": False,
        "checkpoint": meta["checkpoint"], "checkpoint_sha256": ck["sha256"],
        "checkpoint_bytes": ck["bytes"], "decision": decision.get("decision"),
        "selected_as_experimental_champion": bool(decision.get("decision") == "select_candidate_experimental"),
        "metadata_file": relpath(root, vdir / "metadata.json"),
        "test_used_for_selection": False,
    })
    log("  struttura: %d celle / %d indipendenti / %d positivi -> %s (%s)" % (
        len(real_rows), n_ind_events, int(y.sum()), decision["decision"], decision["reason"]))
    return {"executed": True, "version": version, "checkpoint": meta["checkpoint"],
            "checkpoint_sha256": ck["sha256"], "decision": decision, "verdict": verdict,
            "evaluation": ev, "n_cells": len(real_rows), "n_positives": int(y.sum()),
            "n_independent_events": n_ind_events, "n_event_observations": n_obs_events}


# ---------------------------------------------------------------------------
# LIVE_SHADOW (sola lettura) e pulizia
# ---------------------------------------------------------------------------
def summarize_shadow(root):
    root = Path(root)
    store = root / "data" / "datasets" / "LIVE_SHADOW"
    out = {"read_only": True, "not_used_for_training": True, "store_exists": store.exists(),
           "counts": {"predictions_total": 0, "verified_total": 0, "pending_total": None},
           "metrics": None, "manifest_counts": None, "malformed_lines": 0}
    if not store.exists():
        return out
    mp = store / "manifest.json"
    if mp.exists():
        try:
            man = read_json(mp)
            out["manifest_counts"] = man.get("counts")
            out["manifest_status"] = man.get("status")
            out["model_versions"] = man.get("model_versions")
            out["leads_recorded"] = man.get("leads_recorded")
        except Exception as exc:  # noqa: BLE001
            out["manifest_error"] = repr(exc)
    verified = []
    n_pred = 0
    for line in (store / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if (store / "predictions.jsonl").exists() else []:
        if line.strip():
            n_pred += 1
    vp = store / "verified.jsonl"
    if vp.exists():
        for line in vp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                verified.append(json.loads(line))
            except Exception:
                out["malformed_lines"] += 1
    out["counts"] = {"predictions_total": n_pred, "verified_total": len(verified),
                     "pending_total": max(0, n_pred - len(verified))}
    if verified:
        mse = [float(r["mse_q2"]) for r in verified if r.get("mse_q2") is not None]
        pms = [float(r["persistence_mse_q2"]) for r in verified if r.get("persistence_mse_q2") is not None]
        maes = [float(r["mae_q"]) for r in verified if r.get("mae_q") is not None]
        issues = sorted(set(int(r["issue_ms"]) for r in verified if r.get("issue_ms") is not None))
        by_lead = {}
        for r in verified:
            if r.get("lead_min") is None or r.get("mse_q2") is None:
                continue
            lm = str(r["lead_min"])
            b = by_lead.setdefault(lm, {"n": 0, "mse": [], "pers_mse": []})
            b["n"] += 1
            b["mse"].append(float(r["mse_q2"]))
            if r.get("persistence_mse_q2") is not None:
                b["pers_mse"].append(float(r["persistence_mse_q2"]))
        by_lead_out = {}
        for lm, b in sorted(by_lead.items(), key=lambda kv: int(kv[0])):
            mm = sum(b["mse"]) / len(b["mse"]) if b["mse"] else None
            pp = sum(b["pers_mse"]) / len(b["pers_mse"]) if b["pers_mse"] else None
            by_lead_out[lm] = {"n": b["n"], "mse_mean_q2": round(mm, 4) if mm is not None else None,
                               "persistence_mse_mean_q2": round(pp, 4) if pp is not None else None,
                               "skill_vs_persistence": round(1.0 - mm / pp, 6) if (mm is not None and pp) else None}
        mm_all = sum(mse) / len(mse) if mse else None
        pp_all = sum(pms) / len(pms) if pms else None
        out["metrics"] = {
            "n_verified": len(verified),
            "n_distinct_issues": len(issues),
            "distinct_issues_iso": [ms_to_iso(x) for x in issues],
            "mse_model_mean_q2": round(mm_all, 4) if mm_all is not None else None,
            "mse_persistence_mean_q2": round(pp_all, 4) if pp_all is not None else None,
            "delta_mean_q2": round(mm_all - pp_all, 4) if (mm_all is not None and pp_all is not None) else None,
            "skill_vs_persistence": round(1.0 - mm_all / pp_all, 6) if (mm_all is not None and pp_all) else None,
            "mae_model_mean_q": round(sum(maes) / len(maes), 4) if maes else None,
            "by_lead": by_lead_out,
            "note": "campione piccolo, NON conclusivo; nessun record entra nel training automatico",
        }
    return out


def cleanup_retention(root, cfg, run_id=None):
    root = Path(root)
    rcfg = cfg.get("retention") or {}
    deleted = []
    kept_history = 0
    work = root / WORK_REL
    if rcfg.get("delete_temp_staging", True) and work.exists():
        for child in sorted(work.iterdir()):
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except Exception:
                    pass
            deleted.append(relpath(root, child))
        try:
            work.rmdir()
        except Exception:
            pass
    hist_dir = root / HISTORY_REL
    keep = int(rcfg.get("keep_history_files", 200))
    if hist_dir.exists():
        files = sorted(hist_dir.glob("*.json"))
        kept_history = len(files)
        if len(files) > keep:
            for p in files[:len(files) - keep]:
                try:
                    p.unlink()
                    deleted.append(relpath(root, p))
                except Exception:
                    pass
            kept_history = len(list(hist_dir.glob("*.json")))
    return {"executed": True, "deleted": deleted, "history_files_kept": kept_history,
            "keep_history_files": keep,
            "checkpoints_deleted": 0, "frozen_datasets_touched": False,
            "note": "pulizia limitata a staging temporaneo e storico report; checkpoint e dataset congelati mai toccati"}


# ---------------------------------------------------------------------------
# Report markdown
# ---------------------------------------------------------------------------
def render_report_md(report):
    r = report
    lines = []
    lines.append("# MeteoRisk Next — Continuous Learning — Report ciclo")
    lines.append("")
    lines.append("**Run:** `%s` · **Generato:** %s · **Stato:** `%s` · **Durata:** %.1fs" % (
        r.get("run_id"), r.get("generated_at"), r.get("status"), float(r.get("elapsed_s") or 0)))
    lines.append("")
    lines.append("> Tutti i modelli prodotti restano **EXPERIMENTAL (livello 1)**: `active=false`, `promoted=false`. Nessuna promozione automatica; il test congelato non e' usato per la decisione.")
    lines.append("")
    lines.append("## Attivita' (6, configurabili in `config/continuous_learning.json`)")
    lines.append("")
    lines.append("| Attivita' | Due | Eseguita | Stato | Motivo |")
    lines.append("|---|---|---|---|---|")
    for name in ACTIVITY_ORDER:
        a = (r.get("activities") or {}).get(name) or {}
        lines.append("| `%s` | %s | %s | %s | %s |" % (
            name, a.get("due"), a.get("executed"), a.get("status"), str(a.get("reason") or "").replace("|", "/")))
    lines.append("")
    dd = r.get("data_detection") or {}
    lines.append("## Rilevamento dati")
    lines.append("")
    arch = ((dd.get("archive") or {}).get("archive") or {})
    lines.append("- Archivio radar: ultimo slot valido `%s`, frame ok %s, nuovo rispetto all'ultimo processato: **%s** (%s)" % (
        arch.get("last_valid_slot_utc"), (arch.get("counts") or {}).get("ok"),
        (dd.get("archive") or {}).get("new"), (dd.get("archive") or {}).get("reason")))
    st = dd.get("structure") or {}
    lines.append("- Motore B struttura: nuovo: **%s** (%s), celle reali %s, eventi %s" % (
        st.get("new"), st.get("reason"), (st.get("current") or {}).get("n_cells"),
        (st.get("current") or {}).get("n_event_observations")))
    lines.append("")
    qc = r.get("qc") or {}
    lines.append("## QC")
    lines.append("")
    lines.append("- QC rapido: **%s** (checks: %s)" % (qc.get("quick_ok"), qc.get("quick_checks")))
    lines.append("- QC dataset recente: %s" % (qc.get("recent") if qc.get("recent") else "non eseguito"))
    lines.append("")
    nc = r.get("nowcast")
    if nc and nc.get("executed"):
        lines.append("## Motore A — candidato `%s`" % nc.get("model_version"))
        lines.append("")
        lines.append("- Checkpoint: `%s` (sha256 `%s`, %s B), parent `%s`" % (
            nc.get("checkpoint"), nc.get("checkpoint_sha256"), nc.get("checkpoint_bytes"), nc.get("parent_version")))
        lines.append("- Dataset: recenti %s campioni (%s) + replay %s campioni (%s giorni); combinato %s (%s giorni)" % (
            nc.get("n_recent_samples"), nc.get("recent_days"), nc.get("n_replay_samples"),
            nc.get("replay_days"), nc.get("n_train_combined"), nc.get("n_train_days")))
        lines.append("- Lead utilizzabili: %s" % nc.get("usable_leads_min"))
        vc = nc.get("validation") or {}
        lines.append("- VALIDATION (congelata): candidato MSE %s vs corrente %s (q², media lead); skill candidato %s" % (
            (vc.get("candidate_aggregate") or {}).get("mse_model_q_mean_leads"),
            (vc.get("current_aggregate") or {}).get("mse_model_q_mean_leads"),
            (vc.get("candidate_aggregate") or {}).get("skill_mean_leads")))
        dec = nc.get("decision") or {}
        lines.append("- Decisione: **%s** — %s (guard=%s, margine=%s, CI95 delta corrente−candidato=%s)" % (
            dec.get("decision"), dec.get("reason"), dec.get("validation_guard_passed"),
            dec.get("margin_rel"), (dec.get("paired_day_bootstrap_current_minus_candidate") or {}).get("ci95")))
        lines.append("- `promoted=false`, `active=false`, `status=EXPERIMENTAL`; `test_used_for_decision=false`")
        td = nc.get("test_diagnostic") or {}
        if td.get("evaluated"):
            lines.append("- TEST (diagnostico, mai usato per la decisione): MSE candidato %s vs corrente %s (Δ %s q²)" % (
                (td.get("candidate") or {}).get("aggregate", {}).get("mse_model_q_mean_leads"),
                (td.get("current") or {}).get("aggregate", {}).get("mse_model_q_mean_leads"),
                td.get("delta_mse_candidate_minus_current")))
        else:
            lines.append("- TEST: non valutato (%s)" % (td.get("note") or td.get("reason")))
        lines.append("")
    elif nc:
        lines.append("## Motore A — nessun training")
        lines.append("")
        lines.append("- %s" % (nc.get("reason") or nc.get("status")))
        lines.append("")
    sb = r.get("structure")
    if sb:
        lines.append("## Motore B — struttura")
        lines.append("")
        if sb.get("executed"):
            lines.append("- Candidato `%s`: %s celle / %s eventi indipendenti / %s positivi; decisione **%s** (%s)" % (
                sb.get("version"), sb.get("n_cells"), sb.get("n_independent_events"),
                sb.get("n_positives"), (sb.get("decision") or {}).get("decision"),
                (sb.get("decision") or {}).get("reason")))
        else:
            lines.append("- Non eseguito: %s (%s)" % (sb.get("status"), sb.get("reason")))
        lines.append("")
    sh = r.get("shadow") or {}
    if sh:
        lines.append("## LIVE_SHADOW (sola lettura)")
        lines.append("")
        cnt = sh.get("counts") or {}
        lines.append("- Previsioni %s · verificate %s · pending %s" % (
            cnt.get("predictions_total"), cnt.get("verified_total"), cnt.get("pending_total")))
        met = sh.get("metrics") or {}
        if met:
            lines.append("- Verificati: MSE modello %s vs persistenza %s (Δ %s q²), skill %s; issue distinte %s" % (
                met.get("mse_model_mean_q2"), met.get("mse_persistence_mean_q2"),
                met.get("delta_mean_q2"), met.get("skill_vs_persistence"), met.get("n_distinct_issues")))
        lines.append("- I record verificati non entrano nel training automatico.")
        lines.append("")
    dr = r.get("drift") or {}
    if dr:
        lines.append("## Drift / limiti")
        lines.append("")
        lines.append("- Stato drift: **%s**, warning: %s" % (dr.get("status"), dr.get("warnings")))
        lines.append("- Statistiche recenti: %s" % (dr.get("recent")))
        lines.append("")
    cl = r.get("cleanup")
    if cl:
        lines.append("## Pulizia / retention")
        lines.append("")
        lines.append("- Cancellati: %s; storico tenuto: %s; checkpoint cancellati: %s" % (
            cl.get("deleted"), cl.get("history_files_kept"), cl.get("checkpoints_deleted")))
        lines.append("")
    lines.append("## 8 protezioni da regressione")
    lines.append("")
    for name, val in (r.get("protections") or {}).items():
        lines.append("- `%s`: %s" % (name, val))
    lines.append("")
    lines.append("## Limiti dichiarati")
    lines.append("")
    for lim in r.get("limitations") or []:
        lines.append("- %s" % lim)
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Ciclo completo
# ---------------------------------------------------------------------------
def _activity_result(due, reason):
    return {"due": bool(due), "reason": reason, "executed": False, "status": "not_due"}


def run_cycle(root, frames_dir=None, force=False, dry_run=False, config_path=None,
              now=None, log=print, recent_provider=None):
    """Esegue un ciclo completo (o no-op se nessuna attivita' e' dovuta)."""
    from pathlib import Path as _P
    root = _P(root).resolve()
    t0 = time.time()
    moment = parse_iso(now) if isinstance(now, str) else (now or _utcnow())
    iso = now_iso(moment)
    cfg = load_config(root, config_path)
    state = load_state(root)
    fresh_state = state is None
    if state is None:
        state = default_state(iso)
    if not cfg.get("enabled", True):
        return {"schema": REPORT_SCHEMA, "status": "disabled", "run_id": None,
                "generated_at": iso, "elapsed_s": round(time.time() - t0, 2),
                "activities": {k: {"due": False, "reason": "disabled", "executed": False,
                                   "status": "disabled"} for k in ACTIVITY_ORDER},
                "written": False}
    run_id = "cont-%s" % moment.strftime("%Y%m%dT%H%M%SZ")

    # 1) attivita' dovute per intervallo
    due_info = {}
    for name in ACTIVITY_ORDER:
        ac = cfg["activities"][name]
        due, reason = activity_due(ac, state, name, moment, force=force)
        due_info[name] = _activity_result(due, reason)
    dispatch_due = [n for n in ACTIVITY_ORDER
                    if cfg["activities"][n].get("triggers_dispatch") and due_info[n]["due"]]
    if not dispatch_due and not force:
        # nessuna attivita' dovuta: no-op senza scritture
        return {"schema": REPORT_SCHEMA, "run_id": run_id, "generated_at": iso,
                "status": "noop_no_activity_due", "written": False,
                "activities": due_info, "elapsed_s": round(time.time() - t0, 2),
                "note": "nessuna attivita' con triggers_dispatch e' dovuta; nessuna scrittura"}

    # 2) data_qc (primo passo) + rilevamento dati
    log("[continuous] run %s: attivita' dispatch due: %s" % (run_id, dispatch_due))
    arch_new, arch_info = detect_archive_new(root, state)
    struct_new, struct_info = detect_structure_new(root, state, cfg)
    quick = quick_qc(root, cfg)
    data_detection = {"archive": arch_info, "structure": struct_info,
                      "shadow_manifest_counts": None}
    shadow_pre = summarize_shadow(root)
    data_detection["shadow_manifest_counts"] = shadow_pre.get("manifest_counts")

    qc = {"quick_ok": quick["ok"], "quick_checks": quick["checks"],
          "quick_reasons": quick["reasons"], "frozen_checks": quick["frozen"]["checks"],
          "frozen_sha256": quick["frozen"]["sha256"], "recent": None, "passed": quick["ok"],
          "reasons": list(quick["reasons"])}
    qc["checks"] = dict(quick["checks"])

    frozen = None
    if quick["frozen"]["ok"]:
        from engines.nowcast_ml import real_experiments as RE
        frozen = {"TRAIN": RE.load_split(root, "TRAIN"),
                  "VALIDATION": RE.load_split(root, "VALIDATION"),
                  "TEST": RE.load_split(root, "TEST")}

    data_qc_executed = True
    activities = due_info
    any_executed = False
    nowcast_result = None
    structure_result = None
    shadow_result = None
    cleanup_result = None
    qc_blocked = False

    # 3) Motore A: train_nowcast
    name_a = "train_nowcast"
    ac_a = cfg["activities"][name_a]
    if not due_info[name_a]["due"]:
        activities[name_a]["status"] = "skipped_not_due"
    elif not ac_a.get("enabled", True):
        activities[name_a]["status"] = "disabled"
    elif not arch_new:
        activities[name_a].update({"status": "skipped_no_new_data",
                                   "reason": arch_info["reason"]})
        nowcast_result = {"executed": False, "status": "skipped_no_new_data",
                          "reason": arch_info["reason"]}
    elif not quick["ok"]:
        qc_blocked = True
        activities[name_a].update({"status": "blocked_qc_failed",
                                   "reason": ",".join(quick["reasons"]), "executed": False})
        mark_activity(state, name_a, "blocked_qc_failed", moment,
                      {"reasons": quick["reasons"]})
        nowcast_result = {"executed": False, "status": "blocked_qc_failed",
                          "reason": ",".join(quick["reasons"])}
    elif dry_run:
        activities[name_a].update({"status": "dry_run_would_execute", "reason": "dry_run"})
        nowcast_result = {"executed": False, "status": "dry_run_would_execute"}
    else:
        try:
            # 4) dataset recente + QC recente
            if recent_provider is not None:
                recent_ds, recent_info = recent_provider(root, cfg, run_id)
            else:
                if not frames_dir:
                    raise RuntimeError("frames_dir mancante: impossibile costruire il dataset recente")
                recent_ds, recent_info = build_recent_dataset(root, frames_dir, cfg, run_id)
            recent_check_reasons = []
            recent_n = int(len(recent_ds["X"]))
            min_recent = max(int(cfg["qc"].get("min_recent_samples", 0)),
                             int(cfg["nowcast"]["recent"].get("min_samples", 0)))
            if recent_n < min_recent:
                recent_check_reasons.append("recent_samples_%d_lt_%d" % (recent_n, min_recent))
            obs_total = int(recent_ds["LEAD_OBSERVED"].sum())
            if obs_total < int(cfg["qc"].get("min_observed_targets", 1)):
                recent_check_reasons.append("no_observed_targets_in_recent")
            in_valid = float(recent_ds["VALID"][:, :3].astype(bool).mean()) if recent_n else 0.0
            if in_valid < float(cfg["qc"].get("min_input_valid_frac", 0.2)):
                recent_check_reasons.append("recent_input_valid_frac_below_min")
            val_days = set(str(d) for d in frozen["VALIDATION"]["day"].tolist())
            test_days = set(str(d) for d in frozen["TEST"]["day"].tolist())
            recent_days = sorted(set(str(d) for d in recent_ds["day"].tolist()))
            overlap_days = sorted(set(recent_days) & (val_days | test_days))
            if overlap_days:
                recent_check_reasons.append("recent_days_overlap_frozen_validation_or_test")
            # replay storico
            replay_ds, replay_info = build_replay(frozen["TRAIN"], frozen["VALIDATION"],
                                                  frozen["TEST"], cfg)
            replay_overlap = sorted(set(replay_info.get("days_selected") or []) & (val_days | test_days))
            if replay_overlap:
                recent_check_reasons.append("replay_days_overlap_validation_or_test")
            recent_qc = {
                "passed": len(recent_check_reasons) == 0,
                "checks": {"n_recent_ge_min": recent_n >= min_recent,
                           "observed_targets_ge_min": obs_total >= int(cfg["qc"].get("min_observed_targets", 1)),
                           "input_valid_fraction_ge_min": in_valid >= float(cfg["qc"].get("min_input_valid_frac", 0.2)),
                           "recent_days_disjoint_from_frozen_eval": not overlap_days},
                "reasons": recent_check_reasons,
                "n_recent_samples": recent_n,
                "n_observed_lead_targets": obs_total,
                "input_valid_fraction": round(in_valid, 6),
                "recent_days": recent_days,
                "overlap_days_with_frozen_eval": overlap_days,
            }
            qc["recent"] = recent_qc
            qc["passed"] = bool(quick["ok"] and recent_qc["passed"])
            qc["reasons"] = list(quick["reasons"]) + list(recent_check_reasons)
            qc["checks"] = dict(qc["checks"])
            qc["checks"]["recent_dataset_qc"] = recent_qc["passed"]
            if not recent_qc["passed"]:
                qc_blocked = True
                activities[name_a].update({"status": "blocked_qc_failed_recent",
                                           "reason": ",".join(recent_check_reasons),
                                           "executed": False})
                mark_activity(state, name_a, "blocked_qc_failed_recent", moment,
                              {"reasons": recent_check_reasons})
                nowcast_result = {"executed": False, "status": "blocked_qc_failed",
                                  "reason": ",".join(recent_check_reasons),
                                  "recent_info": recent_info}
            else:
                current_ref = resolve_nowcast_champion(root, state)
                if current_ref is None:
                    raise RuntimeError("nessun champion sperimentale disponibile per il warm start")
                if ((state.get("champions") or {}).get("nowcast") is None):
                    state.setdefault("champions", {})["nowcast"] = dict(current_ref)
                log("  [A] dataset recente %d campioni, replay %d campioni; champion %s" % (
                    recent_n, len(replay_ds["X"]), current_ref.get("version")))
                tr = run_nowcast_training(root, cfg, frozen, recent_ds, recent_info,
                                          replay_ds, replay_info, current_ref, log=log)
                # drift
                drift = drift_check(recent_info["stats"],
                                    dataset_stats(frozen["TRAIN"]),
                                    dataset_stats(frozen["VALIDATION"]), cfg)
                # salvataggio checkpoint immutabile
                version = "nowcast_cont-%s" % moment.strftime("%Y%m%dT%H%M%SZ")
                metadata = {
                    "parent_version": tr["parent_version"],
                    "parent_checkpoint": tr["parent_checkpoint"],
                    "parent_sha256": tr["parent_sha256"],
                    "parent_source": tr["parent_source"],
                    "variant": cfg["nowcast"]["variant"],
                    "training_config": {
                        "variant": cfg["nowcast"]["variant"],
                        "epochs": int(cfg["nowcast"]["epochs"]),
                        "lr": float(cfg["nowcast"]["lr"]),
                        "batch_size": int(cfg["nowcast"]["batch_size"]),
                        "seed": int(cfg["nowcast"]["seed"]),
                        "weight_decay": float(cfg["nowcast"].get("weight_decay", 1e-5)),
                        "n_params": int(tr["model"].n_params),
                        "losses_q2_per_epoch": tr["losses"],
                    },
                    "dataset": {
                        "recent": recent_info, "replay": replay_info,
                        "frozen_datasets_sha256": quick["frozen"]["sha256"],
                        "frozen_validation_used_for_evaluation": True,
                        "frozen_test_used_for_diagnostic_only": True,
                        "n_train_combined": int(len(tr["combined"]["X"])),
                        "n_days_train_combined": int(len(set(tr["combined"]["day"].tolist()))),
                        "n_validation": int(len(frozen["VALIDATION"]["X"])),
                        "usable_leads_min": tr["usable_min"],
                        "excluded_leads": tr["excluded"],
                        "stats_combined": tr["stats_combined"],
                        "test_used_for_training_or_selection": False,
                        "seed_used": False,
                    },
                    "validation": {
                        "split": "frozen REAL_RADAR_VALIDATION (mai usata per il training)",
                        "candidate_aggregate": tr["ev_cand"]["aggregate"],
                        "current_aggregate": tr["ev_cur"]["aggregate"],
                        "candidate": tr["validation_compact_candidate"],
                        "current": tr["validation_compact_current"],
                        "paired_day_bootstrap": tr["paired"],
                    },
                    "decision": tr["decision"],
                    "test_diagnostic": tr["test_diag"],
                    "drift": drift,
                    "qc": qc,
                    "config": {k: cfg[k] for k in ("schema", "nowcast", "qc", "drift", "status_policy")},
                    "config_file": cfg.get("_meta"),
                    "limitations": LIMITATIONS,
                    "cycle_run_id": run_id,
                }
                meta = save_nowcast_candidate(root, version, iso, tr["model"], metadata)
                selected = bool(tr["decision"].get("select_candidate_as_experimental_champion"))
                if selected:
                    state.setdefault("champions", {})["nowcast"] = {
                        "version": version, "checkpoint": meta["checkpoint"],
                        "sha256": meta["checkpoint_sha256"],
                        "source": "continuous_cycle", "selected_at": iso,
                        "status": EXPERIMENTAL, "active": False, "promoted": False,
                        "decision_reason": tr["decision"]["reason"],
                    }
                # avanza lo stato SOLO dopo checkpoint archiviato con successo
                state.setdefault("archive", {}).update({
                    "last_processed_slot_ms": arch_info["archive"]["last_valid_slot_ms"],
                    "last_processed_slot_iso": arch_info["archive"]["last_valid_slot_utc"],
                    "last_processed_counts": arch_info["archive"]["counts"],
                    "last_processed_version": version,
                    "last_processed_at": iso,
                })
                state["last_decision"] = {
                    "at": iso, "engine": "nowcast_ml", "model_version": version,
                    "decision": tr["decision"]["decision"], "reason": tr["decision"]["reason"],
                    "selected_as_experimental_champion": selected,
                    "promoted": False, "active": False, "status": EXPERIMENTAL,
                    "validation_guard_passed": tr["decision"]["validation_guard_passed"],
                }
                any_executed = True
                mark_activity(state, name_a, "executed", moment, {
                    "version": version, "decision": tr["decision"]["decision"],
                    "selected_as_experimental_champion": selected})
                activities[name_a].update({
                    "executed": True, "status": "executed",
                    "version": version,
                    "checkpoint": meta["checkpoint"],
                    "checkpoint_sha256": meta["checkpoint_sha256"],
                    "checkpoint_bytes": meta["checkpoint_bytes"],
                    "decision": tr["decision"],
                    "validation": metadata["validation"],
                    "test_diagnostic": tr["test_diag"],
                    "recent_info": recent_info, "replay_info": replay_info,
                    "training": metadata["training_config"],
                    "drift": drift,
                    "elapsed_s": round(time.time() - t0, 2),
                })
                nowcast_result = {
                    "executed": True, "model_version": version,
                    "checkpoint": meta["checkpoint"], "checkpoint_sha256": meta["checkpoint_sha256"],
                    "checkpoint_bytes": meta["checkpoint_bytes"],
                    "parent_version": tr["parent_version"],
                    "selected_variant": cfg["nowcast"]["variant"],
                    "n_recent_samples": recent_n, "recent_days": len(recent_info["days"]),
                    "n_replay_samples": int(len(replay_ds["X"])),
                    "replay_days": int(replay_info.get("n_days_selected") or 0),
                    "n_train_combined": int(len(tr["combined"]["X"])),
                    "n_train_days": int(len(set(tr["combined"]["day"].tolist()))),
                    "usable_leads_min": tr["usable_min"], "excluded_leads": tr["excluded"],
                    "validation": {
                        "candidate_aggregate": tr["ev_cand"]["aggregate"],
                        "current_aggregate": tr["ev_cur"]["aggregate"],
                        "n": tr["ev_cand"]["n"], "n_days": tr["ev_cand"]["n_days"],
                    },
                    "decision": tr["decision"], "test_diagnostic": tr["test_diag"],
                    "drift": drift,
                    "recent_info": recent_info, "replay_info": replay_info,
                    "training_config": metadata["training_config"],
                }
                log("  [A] checkpoint %s -> %s | decision=%s (%s)" % (
                    version, meta["checkpoint"], tr["decision"]["decision"], tr["decision"]["reason"]))
        except Exception as exc:  # noqa: BLE001
            qc_blocked = True
            nowcast_result = {"executed": False, "status": "error", "reason": repr(exc)}
            activities[name_a].update({"executed": False, "status": "error", "reason": repr(exc)})
            mark_activity(state, name_a, "error", moment, {"error": repr(exc)})
            log("  [A] ERRORE: %r" % (exc,))

    # 4) Motore B: train_structure
    name_b = "train_structure"
    ac_b = cfg["activities"][name_b]
    if not due_info[name_b]["due"]:
        activities[name_b]["status"] = "skipped_not_due"
        structure_result = {"executed": False, "status": "skipped_not_due"}
    elif not ac_b.get("enabled", True):
        activities[name_b]["status"] = "disabled"
    elif not struct_new:
        activities[name_b].update({"status": "skipped_no_new_data", "reason": struct_info["reason"]})
        structure_result = {"executed": False, "status": "skipped_no_new_data",
                            "reason": struct_info["reason"]}
    elif not quick["ok"]:
        activities[name_b].update({"status": "blocked_qc_failed",
                                   "reason": ",".join(quick["reasons"]), "executed": False})
        mark_activity(state, name_b, "blocked_qc_failed", moment, {"reasons": quick["reasons"]})
        structure_result = {"executed": False, "status": "blocked_qc_failed",
                            "reason": ",".join(quick["reasons"])}
    elif dry_run:
        activities[name_b].update({"status": "dry_run_would_execute", "reason": "dry_run"})
        structure_result = {"executed": False, "status": "dry_run_would_execute"}
    else:
        try:
            sr = run_structure_candidate(root, cfg, run_id, iso, log=log)
            structure_result = sr
            if sr.get("executed"):
                state.setdefault("structure", {}).update({
                    "last_processed_fingerprint": struct_info["current"]["fingerprint"],
                    "last_processed_n_cells": struct_info["current"]["n_cells"],
                    "last_processed_n_positives": struct_info["current"]["n_positives"],
                    "last_processed_events": struct_info["current"]["events"],
                    "last_processed_at": iso,
                })
                if sr["decision"].get("decision") == "select_candidate_experimental":
                    state.setdefault("champions", {})["structure"] = {
                        "version": sr["version"], "checkpoint": sr["checkpoint"],
                        "sha256": sr["checkpoint_sha256"],
                        "source": "continuous_cycle", "selected_at": iso,
                        "status": EXPERIMENTAL, "active": False, "promoted": False,
                    }
                mark_activity(state, name_b, "executed", moment, {
                    "version": sr["version"], "decision": sr["decision"]["decision"]})
                activities[name_b].update({"executed": True, "status": "executed",
                                           "version": sr["version"],
                                           "checkpoint": sr["checkpoint"],
                                           "decision": sr["decision"]})
                any_executed = True
            else:
                activities[name_b].update({"status": sr.get("status"), "reason": sr.get("reason")})
        except Exception as exc:  # noqa: BLE001
            structure_result = {"executed": False, "status": "error", "reason": repr(exc)}
            activities[name_b].update({"executed": False, "status": "error", "reason": repr(exc)})
            mark_activity(state, name_b, "error", moment, {"error": repr(exc)})
            log("  [B] ERRORE: %r" % (exc,))

    # 5) shadow_eval (sola lettura)
    name_s = "shadow_eval"
    if due_info[name_s]["due"]:
        shadow_result = summarize_shadow(root)
        shadow_result["executed"] = True
        state["shadow"] = {
            "at": iso, "counts": shadow_result.get("counts"),
            "metrics": shadow_result.get("metrics"),
            "read_only": True, "not_used_for_training": True,
        }
        mark_activity(state, name_s, "executed", moment, {"counts": shadow_result.get("counts")})
        activities[name_s].update({"executed": True, "status": "executed",
                                   "counts": shadow_result.get("counts"),
                                   "metrics": shadow_result.get("metrics")})
        any_executed = True
    else:
        shadow_result = shadow_pre
        activities[name_s]["status"] = "skipped_not_due"
        activities[name_s]["counts"] = shadow_pre.get("counts")

    # 6) cleanup_retention
    name_c = "cleanup_retention"
    if due_info[name_c]["due"] and dry_run:
        cleanup_result = {"executed": False, "status": "dry_run_skipped"}
        activities[name_c].update({"executed": False, "status": "dry_run_skipped"})
    elif due_info[name_c]["due"]:
        cleanup_result = cleanup_retention(root, cfg, run_id)
        activities[name_c].update({"executed": True, "status": "executed",
                                   "result": cleanup_result})
        mark_activity(state, name_c, "executed", moment, {"deleted": len(cleanup_result["deleted"])})
        any_executed = True
    else:
        activities[name_c]["status"] = "skipped_not_due"

    # 7) data_qc activity + report
    state["activities"].setdefault("data_qc", {})
    state["last_qc"] = {"at": iso, "passed": qc["passed"], "quick_ok": qc["quick_ok"],
                        "recent": (qc.get("recent") or {}).get("passed") if qc.get("recent") else None,
                        "reasons": qc.get("reasons")}
    if any_executed or activities.get("report", {}).get("due"):
        mark_activity(state, "data_qc", "ok" if qc["passed"] else "qc_failed", moment)
        activities["data_qc"].update({"executed": True, "status": "ok" if qc["passed"] else "qc_failed",
                                      "passed": qc["passed"], "reasons": qc.get("reasons")})
    else:
        activities["data_qc"].update({"executed": True, "status": "no_activity_executed",
                                      "passed": qc["passed"], "reasons": qc.get("reasons")})

    # inizializza il riferimento struttura quando non ci sono nuovi dati
    # (baseline Fase 3B oppure nessun dato struttura presente)
    if state["structure"].get("last_processed_fingerprint") is None and not struct_new:
        state["structure"].update({
            "last_processed_fingerprint": struct_info["current"]["fingerprint"],
            "last_processed_n_cells": struct_info["current"]["n_cells"],
            "last_processed_n_positives": struct_info["current"]["n_positives"],
            "last_processed_events": struct_info["current"]["events"],
            "baseline_initialized": True,
            "baseline_source": ("metrics/structure_ml/experiments_f3b.json"
                                if struct_info.get("matches_phase3b_baseline")
                                else "none:" + str(struct_info.get("reason"))),
        })

    # stato (persistito solo se non dry_run)
    state["last_run_id"] = run_id
    state.setdefault("runs", {})
    state["runs"]["count"] = int(state["runs"].get("count") or 0) + 1
    report_due = bool(due_info.get("report", {}).get("due"))
    wrote_report = bool(any_executed or report_due)
    if wrote_report:
        mark_activity(state, "report", "executed", moment, {"run_id": run_id})
        activities["report"].update({"executed": True, "status": "executed",
                                     "written": [LATEST_REL, REPORT_REL,
                                                 relpath(root, root / HISTORY_REL / (run_id + ".json"))]})
        any_executed = True
    any_training = bool(nowcast_result and nowcast_result.get("executed")) or \
        bool(structure_result and structure_result.get("executed"))
    if dry_run:
        overall = "dry_run"
    elif qc_blocked and not any_training:
        overall = "qc_blocked"
    elif any_executed:
        overall = "completed"
    else:
        overall = "noop_nothing_executed"
    state["runs"]["last_status"] = overall

    protections = {
        "1_validation_test_congelati": {
            "status": "ok" if quick["frozen"]["ok"] else "failed",
            "detail": "sha256 REAL_RADAR_TRAIN/VALIDATION/TEST verificati; validation/test mai usati in training; giorni recenti disgiunti da val/test",
            "checks": qc.get("checks"),
        },
        "2_replay_storico": {
            "status": "ok" if (nowcast_result and nowcast_result.get("executed")) else "idle",
            "detail": "replay interi giorni dal solo REAL_RADAR_TRAIN congelato, quota %.2f, max %s campioni" % (
                float(cfg["nowcast"]["replay"]["fraction_of_frozen_train_days"]),
                cfg["nowcast"]["replay"].get("max_samples")),
        },
        "3_guardia_non_regressione": {
            "status": "ok" if not (nowcast_result and nowcast_result.get("executed")) or
            bool((nowcast_result.get("decision") or {}).get("validation_guard_passed")) else "guard_failed_keep_current",
            "detail": "guard rappresentativita' validation + margine %.2f%% + CI95 bootstrap appaiato > 0; altrimenti tiene il corrente" % (
                float(cfg["nowcast"]["decision"]["margin_rel"]) * 100.0),
            "decision": (nowcast_result or {}).get("decision"),
        },
        "4_checkpoint_immutabili": {
            "status": "ok",
            "detail": "versioni nuove in models/continuous/<engine>/<version>/; se la versione esiste il salvataggio solleva errore; registry append-only con sha256",
            "registry_entries": len(load_registry(root)["entries"]),
        },
        "5_test_indipendente_intatto": {
            "status": "ok" if quick["frozen"]["ok"] else "failed",
            "detail": "TEST congelato non usato per training/selezione (test_used_for_selection=false); valutato solo se il guard di validation passa, come diagnostica",
            "test_used_for_decision": False,
        },
        "6_nessuna_promozione_automatica": {
            "status": "ok",
            "detail": "status=EXPERIMENTAL, level=1, active=false, promoted=false, production_ready=false; file seed/legacy/produzione non modificati",
            "automatic_promotion": False,
        },
        "7_rollback": {
            "status": "ok",
            "detail": "python -m src.continuous_cycle --root . --rollback <version> [--set-champion]; ripristino via checkpoint_guard.rollback_checkpoint con verifica sha256 e log",
        },
        "8_monitoraggio_drift_limiti": {
            "status": (nowcast_result or {}).get("drift", {}).get("status") if (nowcast_result and nowcast_result.get("executed")) else "idle",
            "detail": "statistiche recenti vs congelate (validita' input, frazione bagnata, q media) + limiti campioni/epoch; solo segnalazione",
            "drift": (nowcast_result or {}).get("drift"),
        },
    }

    report = {
        "schema": REPORT_SCHEMA,
        "run_id": run_id,
        "generated_at": iso,
        "status": overall,
        "engine": "continuous_cycle",
        "status_policy": cfg.get("status_policy"),
        "config_file": cfg.get("_meta"),
        "activities": activities,
        "data_detection": data_detection,
        "qc": qc,
        "nowcast": nowcast_result,
        "structure": structure_result,
        "shadow": shadow_result,
        "drift": (nowcast_result or {}).get("drift") if nowcast_result else None,
        "cleanup": cleanup_result,
        "decision": (nowcast_result or {}).get("decision"),
        "state_summary": {
            "archive_last_processed_slot_iso": state["archive"].get("last_processed_slot_iso"),
            "archive_last_processed_slot_ms": state["archive"].get("last_processed_slot_ms"),
            "structure_last_processed_fingerprint": state["structure"].get("last_processed_fingerprint"),
            "champions": state.get("champions"),
            "registry_entries": len(load_registry(root)["entries"]),
        },
        "protections": protections,
        "cycle_steps": [
            {"step": 1, "name": "acquisizione continua / rilevamento nuovi dati",
             "status": "new_archive" if arch_new else "no_new_archive",
             "detail": arch_info.get("reason")},
            {"step": 2, "name": "controllo qualita'", "status": "passed" if qc["passed"] else "failed",
             "detail": qc.get("reasons")},
            {"step": 3, "name": "aggiornamento dataset / sequenze",
             "status": "built" if nowcast_result and nowcast_result.get("executed") else "skipped",
             "detail": "recenti+replay" if nowcast_result and nowcast_result.get("executed") else None},
            {"step": 4, "name": "preparazione sequenze multi-lead",
             "status": "ok" if nowcast_result and nowcast_result.get("executed") else "skipped"},
            {"step": 5, "name": "training sperimentale (warm start)",
             "status": "ok" if nowcast_result and nowcast_result.get("executed") else "skipped"},
            {"step": 6, "name": "validazione (congelata)",
             "status": "ok" if nowcast_result and nowcast_result.get("executed") else "skipped"},
            {"step": 7, "name": "confronto con modello precedente (diagnostico)",
             "status": ((nowcast_result or {}).get("decision") or {}).get("decision", "skipped")},
            {"step": 8, "name": "archiviazione checkpoint immutabile",
             "status": "archived" if nowcast_result and nowcast_result.get("checkpoint") else "none"},
            {"step": 9, "name": "shadow mode (LIVE_SHADOW sola lettura)",
             "status": "ok" if shadow_result else "skipped",
             "detail": (shadow_result or {}).get("counts")},
            {"step": 10, "name": "valutazione miglioramento e report",
             "status": overall},
        ],
        "limitations": LIMITATIONS,
        "elapsed_s": round(time.time() - t0, 2),
    }

    if not wrote_report and not dry_run:
        report["status"] = "noop_no_activity_due"
        report["written"] = False
        report["note"] = "nessuna attivita' eseguita e report non dovuto: nessuna scrittura"
        return report
    if dry_run:
        report["written"] = False
        return report

    write_json(root / LATEST_REL, report)
    hist = root / HISTORY_REL / (run_id + ".json")
    write_json(hist, report)
    (root / REPORT_REL).write_text(render_report_md(report), encoding="utf-8", newline="\n")
    # cleanup_retention if not due but history exceeds keep: leave to scheduled cleanup
    save_state(root, state, moment)
    report["written"] = True
    return report


# ---------------------------------------------------------------------------
# Rollback
# ---------------------------------------------------------------------------
def _resolve_rollback_source(root, version):
    root = Path(root)
    reg = load_registry(root)
    for e in reg["entries"]:
        if e.get("model_version") == version:
            p = root / e["checkpoint"]
            if not p.exists():
                raise FileNotFoundError("checkpoint registrato non trovato: %s" % p)
            return p, e.get("checkpoint_sha256"), e.get("engine"), e
    idx_p = root / "models" / "nowcast_ml" / "experimental" / "real_radar" / "index.json"
    if idx_p.exists():
        idx = read_json(idx_p)
        for e in idx.get("versions") or []:
            if e.get("model_version") == version:
                ck = e.get("checkpoint")
                p = root / ck if ck else None
                if p is None or not p.exists():
                    p = idx_p.parent / Path(ck).name if ck else None
                if p is not None and p.exists():
                    return p, e.get("checkpoint_sha256"), "nowcast_ml", e
    if version in ("seed_multilead", "nowcast_ml_multilead_seed"):
        p = root / "models" / "nowcast_ml" / "multilead.npz"
        if p.exists():
            return p, sha256_file(p), "nowcast_ml", {"model_version": version, "seed": True}
    raise KeyError("versione non trovata per rollback: %s" % version)


def rollback(root, version, target=None, set_champion=False):
    """Ripristina un checkpoint versionato in un path di ripristino verificato (non sovrascrive l'originale)."""
    from engines.nowcast_ml import checkpoint_guard as CG
    root = Path(root).resolve()
    src, exp_sha, engine, entry = _resolve_rollback_source(root, version)
    got = sha256_file(src)
    if exp_sha and got != exp_sha:
        raise RuntimeError("sha256 sorgente rollback non corrisponde al registro")
    if target:
        dst = Path(target)
        if not dst.is_absolute():
            dst = root / dst
    else:
        sub = "nowcast" if engine == "nowcast_ml" else "structure"
        suffix = src.suffix
        dst = root / "models" / "continuous" / sub / "rollback" / (version + suffix)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if sha256_file(dst) != got:
            raise RuntimeError("destinazione rollback esistente con contenuto diverso: %s" % dst)
    else:
        if dst.suffix.lower() == ".npz":
            CG.rollback_checkpoint(dst, src)
        else:
            shutil.copyfile(src, dst)
    restored_sha = sha256_file(dst)
    if restored_sha != got:
        raise RuntimeError("hash rollback mismatch")
    rec = {"at": now_iso(), "action": "rollback", "version": version, "engine": engine,
           "source": relpath(root, src), "source_sha256": got,
           "restored_to": relpath(root, dst), "restored_sha256": restored_sha,
           "set_champion": bool(set_champion), "status": "ok"}
    append_jsonl(root / ROLLBACK_LOG_REL, rec)
    if set_champion and engine == "nowcast_ml":
        st = load_state(root) or default_state()
        st.setdefault("champions", {})["nowcast"] = {
            "version": version, "checkpoint": relpath(root, dst), "sha256": restored_sha,
            "source": "rollback", "selected_at": rec["at"], "status": EXPERIMENTAL,
            "active": False, "promoted": False,
        }
        save_state(root, st)
    elif set_champion and engine == "structure_ml":
        st = load_state(root) or default_state()
        st.setdefault("champions", {})["structure"] = {
            "version": version, "checkpoint": relpath(root, dst), "sha256": restored_sha,
            "source": "rollback", "selected_at": rec["at"], "status": EXPERIMENTAL,
            "active": False, "promoted": False,
        }
        save_state(root, st)
    return rec


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Ciclo apprendimento continuo MeteoRisk Next (Fase 3C)")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--config", default=None, help="path configurazione (default config/continuous_learning.json)")
    ap.add_argument("--frames-dir", default=None, help="radice archivio radar (branch radar-archive, con frames/)")
    ap.add_argument("--force", action="store_true", help="bypassa SOLO la guardia di frequenza (mai dati/QC)")
    ap.add_argument("--dry-run", action="store_true", help="calcola e stampa senza scrivere checkpoint/stato")
    ap.add_argument("--now", default=None, help="istante UTC ISO (per test/simulazioni)")
    ap.add_argument("--due-check", action="store_true",
                    help="exit 0 se almeno un'attivita' con trigger e' dovuta (per recorder), 1 altrimenti; nessuna scrittura")
    ap.add_argument("--rollback", default=None, metavar="VERSION", help="ripristina un checkpoint versionato")
    ap.add_argument("--rollback-target", default=None)
    ap.add_argument("--set-champion", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    if args.due_check:
        moment = parse_iso(args.now) if args.now else _utcnow()
        try:
            cfg = load_config(root, args.config)
            state = load_state(root)
            res = compute_due(root, cfg, state, moment, force=args.force)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"due": False, "error": repr(exc)}, ensure_ascii=False))
            raise SystemExit(2)
        print(json.dumps(_jsonable(res), ensure_ascii=False))
        raise SystemExit(0 if res.get("due") else 1)
    if args.rollback:
        rec = rollback(root, args.rollback, target=args.rollback_target,
                       set_champion=args.set_champion)
        print(json.dumps(_jsonable(rec), ensure_ascii=False, indent=1))
        return 0
    report = run_cycle(root, frames_dir=args.frames_dir, force=args.force,
                       dry_run=args.dry_run, config_path=args.config,
                       now=args.now, log=lambda m: print(m, flush=True))
    summary = {
        "run_id": report.get("run_id"), "status": report.get("status"),
        "written": report.get("written"), "elapsed_s": report.get("elapsed_s"),
        "activities": {k: {"due": v.get("due"), "executed": v.get("executed"),
                           "status": v.get("status")}
                       for k, v in (report.get("activities") or {}).items()},
        "nowcast": ({"executed": report["nowcast"].get("executed"),
                     "version": report["nowcast"].get("model_version"),
                     "checkpoint": report["nowcast"].get("checkpoint"),
                     "checkpoint_sha256": report["nowcast"].get("checkpoint_sha256"),
                     "decision": (report["nowcast"].get("decision") or {}).get("decision"),
                     "reason": (report["nowcast"].get("decision") or {}).get("reason")}
                    if report.get("nowcast") else None),
        "structure": ({"executed": report["structure"].get("executed"),
                       "status": report["structure"].get("status"),
                       "reason": report["structure"].get("reason")}
                      if report.get("structure") else None),
        "shadow_counts": (report.get("shadow") or {}).get("counts"),
    }
    print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
