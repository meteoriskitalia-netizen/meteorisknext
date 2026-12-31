# -*- coding: utf-8 -*-
"""Fase 3A — LIVE_SHADOW per Motore A (popolamento e verifica differita).

Flusso (nessun training, nessuna promozione):
  1. carica il modello EXPERIMENTAL selezionato da
     models/nowcast_ml/experimental/real_radar/index.json (ultima versione con
     checkpoint presente) e i suoi lead utilizzabili;
  2. trova l'ultimo slot radar completo (T-10, T-5, T) nell'indice degli archivi
     (manifest su main dell'archivio `radar-archive`);
  3. scarica i 3 frame SRI 1 km dal branch dati `radar-archive` (via raw URL),
     costruisce i patch 16x16 su tile uniformi deterministici (seed da giorno e
     slot, indipendente dal futuro) e il contesto causale (orografia statica +
     tempo ciclico; RainViewer/NWP assenti -> maschera 0, come nel training);
  4. REGISTRA le previsioni per i soli lead utilizzabili PRIMA che il target sia
     disponibile: un lead viene registrato solo se (a) recorded_at < target_ms e
     (b) il frame target non e' ancora nell'archivio in questo momento;
  5. verifica le previsioni pending contro i frame target osservati
     (valid mask radar: i pixel invalidi sono esclusi, mai zero) e scrive
     errore/qualita' target in verified.jsonl;
  6. aggiorna data/datasets/LIVE_SHADOW/manifest.json (conteggi reali).

Store: data/datasets/LIVE_SHADOW/{predictions,verified}.jsonl (schema in
src/shadow_eval.py; pred_q compatto zlib+base64). Retention 30 giorni.
"""
import argparse
import datetime as dt
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from engines.nowcast_ml import features as F  # noqa: E402
from engines.nowcast_ml import multilead as ML  # noqa: E402
from engines.nowcast_ml import real_experiments as RE  # noqa: E402
from src import radar_archive as RA  # noqa: E402
from src import shadow_eval as SE  # noqa: E402

RAW_BASE = "https://raw.githubusercontent.com/meteoriskitalia-netizen/meteorisknext/radar-archive/"
UA = {"User-Agent": "MeteoRisk-Next/3A LIVE_SHADOW (non-commercial research)"}
SLOT_MS = 5 * 60 * 1000
SHADOW_TILES = 4
SHADOW_TILE_SEED_BASE = 20261231
RETENTION_DAYS = 30


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_ms(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000.0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_selected_model(root):
    """Carica l'ultimo modello EXPERIMENTAL con checkpoint presente (active:false)."""
    root = Path(root)
    base = root / "models" / "nowcast_ml" / "experimental" / "real_radar"
    idx_path = base / "index.json"
    if not idx_path.exists():
        return None
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    for entry in reversed(idx.get("versions", [])):
        ckpt = root / str(entry.get("checkpoint") or "")
        if not ckpt.exists():
            continue
        model, wmeta = ML.load_weights(ckpt)
        meta_path = ckpt.parent / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        usable = meta.get("usable_leads_min") or []
        usable_idx = [RE.LEADS.index(int(l)) for l in usable if int(l) in RE.LEADS]
        if not usable_idx:
            continue
        return {
            "model": model, "model_version": str(entry.get("model_version") or wmeta.get("model_version")),
            "checkpoint": str(ckpt), "usable_leads_min": [int(RE.LEADS[i]) for i in usable_idx],
            "usable_lead_idx": usable_idx, "status": meta.get("status", "EXPERIMENTAL"),
            "metadata": meta,
        }
    return None


class ManifestIndex:
    """Indice degli slot radar realmente osservati dai manifest locali su main."""

    def __init__(self, root):
        self.root = Path(root)
        self.slots = {}
        mdir = self.root / "data" / "radar_archive" / "manifests"
        for p in sorted(mdir.glob("*.json")) if mdir.exists() else []:
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            for slot_iso, info in (doc.get("slots") or {}).items():
                if not isinstance(info, dict) or info.get("status") != "ok":
                    continue
                try:
                    ms = RA.parse_iso_ms(slot_iso)
                except Exception:  # noqa: BLE001
                    continue
                self.slots[int(ms)] = str(info.get("frame_path") or RA.frame_relpath(ms))

    def latest_issue_slot(self):
        """Ultimo slot T con T-10, T-5, T tutti osservati (ok)."""
        ok = set(self.slots)
        for t in sorted(ok, reverse=True):
            if (t - 2 * SLOT_MS) in ok and (t - SLOT_MS) in ok:
                return int(t)
        return None


class ArchiveFrameLookup:
    """frame_lookup(target_ms): frame dal branch radar-archive se osservato, altrimenti None.

    Se `known_slots` e' fornito (manifest locali), scarica solo gli slot noti;
    altrimenti prova il raw URL e tratta 404 come non osservato.
    """

    def __init__(self, slots=None, base_url=RAW_BASE, timeout=30, log=None, opener=None):
        self.slots = {int(k): str(v) for k, v in (slots or {}).items()} if slots is not None else None
        self.base_url = base_url if base_url.endswith("/") else base_url + "/"
        self.timeout = timeout
        self.log = log or (lambda m: None)
        self.cache = {}
        self.errors = 0
        self.fetches = 0
        self._opener = opener or urllib.request.urlopen

    def has_slot(self, slot_ms):
        if self.slots is not None:
            return int(slot_ms) in self.slots
        return None

    def __call__(self, slot_ms):
        slot_ms = int(slot_ms)
        if slot_ms in self.cache:
            return self.cache[slot_ms]
        if self.slots is not None and slot_ms not in self.slots:
            self.cache[slot_ms] = None
            return None
        relpath = self.slots.get(slot_ms) if self.slots is not None else RA.frame_relpath(slot_ms)
        url = self.base_url + str(relpath)
        try:
            req = urllib.request.Request(url, headers=UA)
            with self._opener(req, timeout=self.timeout) as r:
                data = r.read()
            self.fetches += 1
            fr = RA.decode_frame_bytes(data)
            out = {"q": fr["q"], "valid": fr["valid"]}
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                out = None
            else:
                self.errors += 1
                self.log("WARN frame %s HTTP %s" % (iso_ms(slot_ms), exc.code))
                return None  # non in cache: si riprova al prossimo run
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.log("WARN frame %s errore %r" % (iso_ms(slot_ms), exc))
            return None
        self.cache[slot_ms] = out
        return out


def select_shadow_tiles(n_tiles, k, slot_ms, base_seed=SHADOW_TILE_SEED_BASE):
    """Tile uniformi deterministici da (giorno, indice slot 5'); indipendenti dal futuro."""
    d = dt.datetime.fromtimestamp(int(slot_ms) / 1000.0, dt.timezone.utc)
    day_num = int(d.strftime("%Y%m%d"))
    slot_idx = (d.hour * 60 + d.minute) // 5
    seed = int(base_seed) + day_num * 10 + int(slot_idx) * 17
    rng = np.random.default_rng(seed)
    return [int(t) for t in rng.choice(int(n_tiles), size=min(int(k), int(n_tiles)), replace=False)]


def build_issue_inputs(root, slot_ms, frame_lookup, k_tiles=SHADOW_TILES, tiles=None):
    """Costruisce X (k,3,16,16), valid_in (k,3,16,16), ctx (k,69) per lo slot T."""
    times = [int(slot_ms) - 2 * SLOT_MS, int(slot_ms) - SLOT_MS, int(slot_ms)]
    frames = [frame_lookup(t) for t in times]
    if any(fr is None for fr in frames):
        return None
    grid = np.load(Path(root) / "data" / "nowcast_ml" / "italia_grid.npz", allow_pickle=False)
    r0s, c0s = grid["tile_r0"].astype(np.int32), grid["tile_c0"].astype(np.int32)
    if tiles is None:
        tiles = select_shadow_tiles(len(r0s), k_tiles, slot_ms)
    X = np.zeros((len(tiles), 3, RE.PATCH, RE.PATCH), np.uint8)
    Vin = np.zeros((len(tiles), 3, RE.PATCH, RE.PATCH), np.uint8)
    for ti, tid in enumerate(tiles):
        r0, c0 = int(r0s[tid]), int(c0s[tid])
        sl = (slice(r0, r0 + RE.PATCH), slice(c0, c0 + RE.PATCH))
        for fi, fr in enumerate(frames):
            X[ti, fi] = np.asarray(fr["q"])[sl].astype(np.uint8)
            Vin[ti, fi] = np.asarray(fr["valid"], dtype=bool)[sl].astype(np.uint8)
    ctx = RE.build_context(root, np.full(len(tiles), int(slot_ms), np.int64), np.asarray(tiles, np.int64))
    return {"X": X, "valid_in": Vin, "ctx": ctx, "tiles": [int(t) for t in tiles],
            "times": times, "r0": np.asarray([int(r0s[t]) for t in tiles], np.int64),
            "c0": np.asarray([int(c0s[t]) for t in tiles], np.int64)}


def predict_issue(selected, inputs):
    """Predizione multi-lead (k,12,16,16) uint8 q dai soli 3 frame di input."""
    n = len(inputs["tiles"])
    x = F.make_x(inputs["X"], inputs["ctx"])
    out = selected["model"].predict(x)
    q = np.clip(np.rint(out.reshape(n, RE.N_LEADS, RE.PATCH, RE.PATCH) * 255.0), 0, 255).astype(np.uint8)
    return q


def record_issue(root, store_dir, selected, slot_ms, frame_lookup, now_ms,
                 k_tiles=SHADOW_TILES, tiles=None):
    """Registra le previsioni dello slot `slot_ms` SOLO se il target non e' ancora disponibile."""
    slot_ms = int(slot_ms)
    now_ms = int(now_ms)
    summary = {"slot_ms": slot_ms, "slot_iso": iso_ms(slot_ms), "recorded_at_ms": now_ms,
               "status": "ok", "added": 0, "duplicates": 0, "skipped_target_observed": 0,
               "leads_target_after_record_time": 0,
               "leads_target_time_passed_but_frame_not_observed": 0,
               "leads_recorded": [], "tiles": []}
    if now_ms - slot_ms > 3600 * 1000:
        summary["status"] = "slot_too_old_for_shadow"
        return summary
    inputs = build_issue_inputs(root, slot_ms, frame_lookup, k_tiles=k_tiles, tiles=tiles)
    if inputs is None:
        summary["status"] = "missing_input_frames"
        return summary
    pred = predict_issue(selected, inputs)
    leads_ok = selected["usable_leads_min"]
    recs = []
    for lead in leads_ok:
        li = RE.LEADS.index(int(lead))
        target_ms = slot_ms + int(lead) * 60 * 1000
        # guardia Fase 3A: si registra SOLO se il frame target non e' ancora
        # osservato nell'archivio a questo istante (previsione prima del dato).
        if frame_lookup(target_ms) is not None:
            summary["skipped_target_observed"] += 1
            continue
        after = bool(target_ms > now_ms)
        if after:
            summary["leads_target_after_record_time"] += 1
        else:
            summary["leads_target_time_passed_but_frame_not_observed"] += 1
        summary["leads_recorded"].append(int(lead))
        for ti, tid in enumerate(inputs["tiles"]):
            recs.append({
                "issue_ms": slot_ms, "issue_iso": iso_ms(slot_ms), "lead_min": int(lead),
                "target_ms": int(target_ms), "tile_id": int(tid),
                "r0": int(inputs["r0"][ti]), "c0": int(inputs["c0"][ti]),
                "model_version": selected["model_version"],
                "pred_q_zlib_b64": SE.encode_q_grid(pred[ti, li]),
                "persist_q_zlib_b64": SE.encode_q_grid(inputs["X"][ti, -1]),
                "input_frame_ms": inputs["times"],
                "recorded_at_ms": now_ms,
                "target_after_record": after,
                "source": "dpc_sri_1km radar-archive",
                "tile_selection": "uniform_slot_seed_%d" % SHADOW_TILE_SEED_BASE,
            })
    res = SE.record_predictions_batch(store_dir, recs, compact=True) if recs else {"added": 0, "duplicates": 0, "records_total": 0}
    summary["added"] = int(res["added"])
    summary["duplicates"] = int(res["duplicates"])
    summary["tiles"] = list(inputs["tiles"])
    return summary


def update_manifest(store_dir, manifest_path, record_summary=None, verify_summary=None,
                    model_version=None, now_ms=None):
    store_dir, manifest_path = Path(store_dir), Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        try:
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            doc = {}
    else:
        doc = {}
    doc.setdefault("schema", "meteorisk-live-shadow-manifest-v1")
    doc["set"] = "LIVE_SHADOW"
    doc.setdefault("role", "previsioni prodotte in tempo reale e verificate quando le osservazioni future diventano disponibili; NON usate automaticamente per aggiornare il modello attivo")
    doc.setdefault("store", {
        "predictions": "data/datasets/LIVE_SHADOW/predictions.jsonl",
        "verified": "data/datasets/LIVE_SHADOW/verified.jsonl",
        "rules": [
            "una previsione resta pending finche' il frame target non e' osservato e valido nell'archivio",
            "target mancante non diventa zero: nessuna metrica finche' il frame non esiste",
            "i record verificati non entrano nel training automatico",
        ],
    })
    c = SE.store_counts(store_dir)
    doc["status"] = "active_shadow_predictions" if c["predictions_total"] > 0 else "infrastructure_ready_no_predictions"
    if c["predictions_total"] > 0:
        doc.pop("phase2_note", None)  # nota storica Fase 2, non piu' valida dopo il primo run Fase 3A
    doc["phase3a_note"] = "Popolato in Fase 3A: previsioni registrate prima che il target fosse disponibile; verifica differita sui frame target osservati."
    doc["counts"] = {
        "predictions_total": c["predictions_total"], "verified_total": c["verified_total"],
        "pending_total": c["pending_total"], "distinct_issues": c["distinct_issues"],
        "verified_distinct_issues": c["verified_distinct_issues"],
    }
    doc["leads_recorded"] = c["leads_recorded"]
    doc["model_versions"] = c["model_versions"]
    doc["retention_days"] = RETENTION_DAYS
    ts = iso_ms(now_ms) if now_ms is not None else now_iso()
    doc["updated_at"] = ts
    if record_summary is not None or verify_summary is not None:
        doc["last_run"] = {"at": ts, "model_version": model_version,
                           "record": record_summary, "verify": verify_summary}
    write_json_compact(manifest_path, doc)
    return doc


def write_json_compact(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def run_shadow(root, store_dir=None, manifest_path=None, record=True, verify=True,
               now_ms=None, k_tiles=SHADOW_TILES, retention_days=RETENTION_DAYS,
               log=None, slots_index=None, frame_lookup=None, selected=None,
               issue_slot_ms=None):
    """Esegue record + verifica + aggiornamento manifest. Ritorna un summary JSON-abile."""
    root = Path(root).resolve()
    log = log or (lambda m: print(m, flush=True))
    store_dir = Path(store_dir) if store_dir else root / "data" / "datasets" / "LIVE_SHADOW"
    manifest_path = Path(manifest_path) if manifest_path else store_dir / "manifest.json"
    now_ms = int(now_ms) if now_ms is not None else int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    if selected is None:
        selected = load_selected_model(root)
    if selected is None:
        out = {"status": "no_experimental_model", "recorded": None, "verified": None,
               "counts": SE.store_counts(store_dir)}
        log(json.dumps(out, ensure_ascii=False))
        return out
    if slots_index is None:
        try:
            idx = ManifestIndex(root)
            slots = idx.slots
        except Exception:  # noqa: BLE001
            slots = {}
    elif isinstance(slots_index, dict):
        slots = {int(k): str(v) for k, v in slots_index.items()}
    else:
        slots = slots_index.slots
    if frame_lookup is None:
        frame_lookup = ArchiveFrameLookup(slots=slots, log=log)

    rec_summary = None
    if record:
        if issue_slot_ms is None:
            ok = set(slots)
            issue_slot_ms = None
            for t in sorted(ok, reverse=True):
                if (t - 2 * SLOT_MS) in ok and (t - SLOT_MS) in ok:
                    issue_slot_ms = int(t)
                    break
        if issue_slot_ms is None:
            rec_summary = {"status": "no_complete_slot_T-10_T-5_T"}
        else:
            rec_summary = record_issue(root, store_dir, selected, issue_slot_ms, frame_lookup,
                                       now_ms, k_tiles=k_tiles)
        if rec_summary.get("status") == "ok":
            pruned = SE.prune_store(store_dir, retention_days=retention_days, now_ms=now_ms)
            rec_summary["pruned_rows"] = int(pruned)
        log("record: %s" % json.dumps(rec_summary, ensure_ascii=False))

    ver_summary = None
    if verify:
        ver_summary = SE.verify_pending(store_dir, frame_lookup)
        log("verify: %s" % json.dumps(ver_summary, ensure_ascii=False))

    doc = update_manifest(store_dir, manifest_path, record_summary=rec_summary,
                          verify_summary=ver_summary, model_version=selected["model_version"],
                          now_ms=now_ms)
    out = {"status": "ok", "model_version": selected["model_version"],
           "now_ms": now_ms, "now_iso": iso_ms(now_ms),
           "recorded": rec_summary, "verified": ver_summary,
           "counts": doc["counts"], "manifest_updated": True}
    log("shadow summary: %s" % json.dumps(out["counts"], ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="LIVE_SHADOW Motore A: registra previsioni e verifica i target osservati")
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--store-dir", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--k-tiles", type=int, default=SHADOW_TILES)
    ap.add_argument("--retention-days", type=int, default=RETENTION_DAYS)
    ap.add_argument("--now-ms", type=int, default=None)
    ap.add_argument("--issue-slot-ms", type=int, default=None)
    args = ap.parse_args(argv)
    out = run_shadow(args.root, store_dir=args.store_dir, manifest_path=args.manifest,
                     record=not args.no_record, verify=not args.no_verify,
                     now_ms=args.now_ms, k_tiles=args.k_tiles, retention_days=args.retention_days,
                     issue_slot_ms=args.issue_slot_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
