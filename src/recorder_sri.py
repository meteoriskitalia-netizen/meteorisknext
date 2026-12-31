# -*- coding: utf-8 -*-
"""Fase 2A/2B — recorder continuo dei frame radar DPC SRI 1 km.

Cosa fa ad ogni run:
  1. chiede alla fonte l'ultimo slot SRI disponibile (PT5M);
  2. costruisce la lista di slot da tentare: finestra recente (piu' recenti
     prima) + recupero dei buchi piu' vecchi dopo un'interruzione (fino a
     --max-backfill-slots), saltando gli slot gia' `ok`;
  3. per ogni slot richiede ESATTAMENTE quello slot: se la key restituita
     dalla fonte ha un timestamp diverso lo slot viene marcato `slot_mismatch`
     e non accettato (nessuna sostituzione silenziosa);
  4. decodifica il TIFF, calcola maschera validita' e q, esegue QC (shape,
     timestamp, copertura, sentinelle, contenuto duplicato);
  5. salva i frame validi in area di staging (immutabili) e li pubblica sul
     branch orphan `radar-archive` (opzionale, via push_fn / --push-branch);
  6. aggiorna i manifest giornalieri e l'indice (main: solo JSON piccolo) con
     stato per slot, errori, latenze, gap e freschezza.

Nessun frame viene sovrascritto; nessun dato mancante diventa zero (i pixel
non validi restano q=0 con valid=False e il frame non valido non entra nei
dataset). Uso tipico (workflow recorder.yml):
  python src/recorder_sri.py --root . --stage-dir _radar_stage \
      --push-branch radar-archive --retention-days 45 --soft-fail
"""
import argparse
import datetime as dt
import json
import shutil
import sys
import time
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

from src import radar_archive as RA  # noqa: E402
from src import radar_archive_branch as RB  # noqa: E402

RETRYABLE_PREFIXES = ("branch_push_failed",)


def _now_iso(now_ms):
    return RA.iso_ms(now_ms)


def _load_existing(root):
    """slot_ms -> (day, slot_key, entry) da tutti i manifest giornalieri."""
    out = {}
    for day, doc in RA.load_all_manifests(root).items():
        for key, entry in (doc.get("slots") or {}).items():
            out[int(entry["slot_ms"])] = (day, key, entry)
    return out


def _should_attempt(slot_ms, slot_key, existing, now_ms, retry_window_s, force_retry=False):
    rec = existing.get(int(slot_ms))
    if rec is None:
        return True
    entry = rec[2]
    if entry.get("status") == "ok":
        return False
    err = str(entry.get("error") or "")
    for pref in RETRYABLE_PREFIXES:
        if err.startswith(pref):
            return True
    if force_retry:
        return True
    age_s = (int(now_ms) - int(slot_ms)) / 1000.0
    return age_s <= float(retry_window_s)


def _prev_ok_content(day_slots, slot_ms):
    """(content_sha256, frame_id) dello slot ok immediatamente precedente nello stesso giorno."""
    best = None
    for key, e in day_slots.items():
        if e.get("status") != "ok":
            continue
        sm = int(e["slot_ms"])
        if sm < int(slot_ms) and (best is None or sm > best[0]):
            csha = ((e.get("qc") or {}).get("metrics") or {}).get("content_sha256")
            if csha:
                best = (sm, csha, e.get("frame_id"))
    return (best[1], best[2]) if best else (None, None)


def _slot_key(slot_ms):
    return RA.iso_ms(slot_ms)


def record_once(root, stage_dir, api=None, push_fn=None, now_ms=None,
                scan_slots=288, max_new=24, retry_window_s=3600,
                max_backfill_slots=7 * 288, retention_days=45,
                push_branch=None, repo_dir=None, start_slot_ms=None,
                end_slot_ms=None, git_bin="git",
                force_retry=False, log=None, storage_meta=None):
    """Esegue un ciclo di acquisizione. Ritorna un summary dict."""
    root = Path(root)
    stage_dir = Path(stage_dir)
    now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    now_s = _now_iso(now_ms)
    log = log or (lambda *a: None)
    api = api or RA.DpcSriClient()

    if stage_dir.exists():
        # staging effimero: eventuali residui di run precedenti non pubblicati
        shutil.rmtree(stage_dir, ignore_errors=True)
    (stage_dir / "frames").mkdir(parents=True, exist_ok=True)

    existing = _load_existing(root)
    day_docs = {}

    def day_doc(day):
        if day not in day_docs:
            day_docs[day] = RA.load_day_manifest(root, day)
            day_docs[day].setdefault("slots", {})
        return day_docs[day]

    candidates = []
    source_error = None
    if start_slot_ms is not None or end_slot_ms is not None:
        if end_slot_ms is None or start_slot_ms is None:
            raise RA.ArchiveError("--start-slot e --end-slot vanno usati insieme")
        s0, s1 = RA.floor_slot_ms(start_slot_ms), RA.floor_slot_ms(end_slot_ms)
        if s1 < s0:
            raise RA.ArchiveError("end-slot < start-slot")
        for sm in range(s0, s1 + RA.SLOT_MS, RA.SLOT_MS):
            if _should_attempt(sm, _slot_key(sm), existing, now_ms, retry_window_s, force_retry=True):
                candidates.append(sm)
        latest = s1
    else:
        try:
            latest = int(api.find_latest_slot_ms())
        except Exception as exc:  # noqa: BLE001
            source_error = "find_latest_failed: %r" % (exc,)
            log("ERROR", source_error)
            latest = None
        if latest is not None:
            window_start = latest - (int(scan_slots) - 1) * RA.SLOT_MS
            for sm in range(latest, window_start - RA.SLOT_MS, -RA.SLOT_MS):
                if _should_attempt(sm, _slot_key(sm), existing, now_ms, retry_window_s):
                    candidates.append(sm)
            # recupero dopo interruzioni: buchi prima della finestra recente
            if existing:
                last_att = max(existing)
                if last_att + RA.SLOT_MS < window_start:
                    rec_start = max(last_att + RA.SLOT_MS, latest - (int(max_backfill_slots) - 1) * RA.SLOT_MS)
                    for sm in range(rec_start, window_start, RA.SLOT_MS):
                        if _should_attempt(sm, _slot_key(sm), existing, now_ms, retry_window_s):
                            candidates.append(sm)
    # dedup preservando l'ordine
    seen = set()
    uniq = []
    for sm in candidates:
        if sm not in seen:
            seen.add(sm)
            uniq.append(sm)
    candidates = uniq[:max(0, int(max_new))]

    processed = []
    new_ok = {}
    counts = {"attempted": 0, "ok_new": 0, "missing": 0, "error": 0, "qc_failed": 0,
              "slot_mismatch": 0, "staged": 0, "stored": 0}
    last_attempt_status = None
    last_attempt_slot = None

    for sm in candidates:
        if latest is not None and sm > latest and not (start_slot_ms is not None):
            continue
        if sm > now_ms + RA.SLOT_MS:
            continue
        day = RA.utc_day(sm)
        key = _slot_key(sm)
        doc = day_doc(day)
        prev = (doc.get("slots") or {}).get(key)
        prev_att = int(prev.get("attempts") or 0) if prev else 0
        first_att = (prev or {}).get("first_attempt_at") or now_s
        counts["attempted"] += 1
        last_attempt_slot = sm
        res = api.fetch_slot(sm)
        status = res.get("status")
        entry = {
            "slot_ms": int(sm),
            "slot_utc": key,
            "attempts": prev_att + 1,
            "first_attempt_at": first_att,
            "last_attempt_at": now_s,
            "http_status": res.get("http_status"),
            "key": res.get("key"),
            "error": res.get("error"),
            "latency_s": round((now_ms - int(sm)) / 1000.0, 1),
            "mode": "backfill" if (start_slot_ms is not None or (now_ms - int(sm)) > 30 * 60 * 1000) else "live",
        }
        if status == "ok":
            try:
                q, valid = RA.decode_tiff(res["tiff"])
                prev_csha, prev_fid = _prev_ok_content(doc.get("slots") or {}, sm)
                qc = RA.qc_frame(q, valid, sm, key_slot_ms=res.get("key_slot_ms"),
                                 prev_content_sha=prev_csha, prev_frame_id=prev_fid)
            except RA.ArchiveError as exc:
                status = "error"
                entry["error"] = "decode_failed: %s" % (exc,)
            else:
                entry["tiff_bytes"] = len(res["tiff"])
                entry["qc"] = qc
                if not qc.get("ok"):
                    status = "qc_failed"
                    entry["error"] = ";".join(qc.get("errors") or [])
                else:
                    status = "ok"
                    entry["frame_id"] = RA.frame_id(sm)
                    entry["frame_path"] = RA.frame_relpath(sm)
                    entry["storage"] = "pending"
                    entry["pushed_commit"] = None
                    dest = stage_dir / entry["frame_path"]
                    try:
                        saved = RA.save_frame_file(dest, q, valid, sm)
                    except RA.ArchiveError as exc:
                        status = "error"
                        entry["error"] = "stage_save_failed: %s" % (exc,)
                    else:
                        entry["bytes"] = saved["bytes"]
                        entry["sha256"] = saved["sha256"]
                        new_ok[sm] = entry
                        counts["staged"] += 1
        entry["status"] = status
        last_attempt_status = status
        if status != "ok":
            entry.pop("frame_id", None)
        (doc["slots"])[key] = entry
        processed.append((day, key, entry))

    # push dei frame validi sul branch orphan (se richiesto)
    push_summary = None
    if new_ok:
        do_push = push_fn is not None or bool(push_branch)
        if do_push:
            try:
                if push_fn is not None:
                    push_summary = push_fn(stage_dir)
                else:
                    push_summary = RB.push_frames(
                        repo_dir or root, stage_dir, branch=push_branch,
                        retention_days=retention_days, now_ms=now_ms,
                        git_bin=git_bin, log=log)
                ok_push = bool(push_summary.get("pushed")) or push_summary.get("reason") in ("up_to_date",)
            except Exception as exc:  # noqa: BLE001
                ok_push = False
                push_summary = {"pushed": False, "error": repr(exc)[:300]}
            if ok_push:
                commit = push_summary.get("commit") or push_summary.get("parent")
                for e in new_ok.values():
                    e["storage"] = "branch"
                    e["pushed_commit"] = commit
                    counts["stored"] += 1
            else:
                errmsg = "branch_push_failed: %s" % (push_summary.get("error") or push_summary.get("reason") or "unknown")
                for e in new_ok.values():
                    e["status"] = "error"
                    e["error"] = errmsg
                    e["storage"] = "none"
                    e.pop("frame_id", None)
                last_attempt_status = "error"
                log("ERROR", errmsg)
        else:
            for e in new_ok.values():
                e["storage"] = "staged_only"

    # salva manifest giornalieri toccati e ricostruisce indice
    touched_days = sorted({d for d, k, e in processed})
    for d in touched_days:
        doc = day_doc(d)
        doc["updated_at"] = now_s
        RA.save_day_manifest(root, d, doc)
    counts["ok_new"] = sum(1 for d, k, e in processed if e.get("status") == "ok")
    counts["qc_failed"] = sum(1 for d, k, e in processed if e.get("status") == "qc_failed")
    counts["error"] = sum(1 for d, k, e in processed if e.get("status") == "error")
    counts["missing"] = sum(1 for d, k, e in processed if e.get("status") == "missing")
    counts["slot_mismatch"] = sum(1 for d, k, e in processed if e.get("status") == "slot_mismatch")

    prev_idx = RA.load_index(root) or {}
    storage = dict(prev_idx.get("storage") or {})
    if storage_meta:
        storage.update(storage_meta)
    if push_branch:
        storage["frames_branch"] = push_branch
        storage["retention_days"] = int(retention_days)
    if push_summary and push_summary.get("pushed"):
        storage["last_push"] = {
            "commit": push_summary.get("commit"),
            "at_utc": push_summary.get("pushed_at_utc"),
            "n_added": push_summary.get("n_added"),
            "n_pruned": push_summary.get("n_pruned"),
            "n_total": push_summary.get("n_total"),
        }
    storage.setdefault("frame_format", "npz compresso: q uint8 + valid_packed (packbits) + slot_ms + source")
    storage.setdefault("immutability", "i frame non vengono mai sovrascritti (confronto sha256)")

    idx = RA.rebuild_index(root, now_ms, storage=storage)

    if source_error:
        # registra l'errore di acquisizione a livello di indice
        idx["last_source_error"] = {"at_utc": now_s, "error": source_error}
        RA._atomic_write_json(root / RA.DEFAULT_INDEX_REL, idx)

    summary = {
        "schema": "meteorisk-radar-recorder-run-v1",
        "at_utc": now_s,
        "latest_source_slot_utc": RA.iso_ms(latest) if latest is not None else None,
        "candidates": len(candidates),
        "counts": counts,
        "source_error": source_error,
        "push": push_summary,
        "freshness": idx.get("freshness"),
        "last_valid_slot_utc": idx.get("last_valid_slot_utc"),
        "touched_days": touched_days,
    }
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Recorder radar DPC SRI 1 km (5 min) con QC e manifest")
    ap.add_argument("--root", default=".")
    ap.add_argument("--stage-dir", default="_radar_stage")
    ap.add_argument("--scan-slots", type=int, default=288)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--retry-window-s", type=int, default=3600)
    ap.add_argument("--max-backfill-slots", type=int, default=7 * 288)
    ap.add_argument("--push-branch", default=None)
    ap.add_argument("--retention-days", type=int, default=45)
    ap.add_argument("--repo-dir", default=None)
    ap.add_argument("--git-bin", default="git")
    ap.add_argument("--start-slot", default=None, help="ISO UTC per backfill esplicito")
    ap.add_argument("--end-slot", default=None, help="ISO UTC per backfill esplicito")
    ap.add_argument("--now-ms", type=int, default=None)
    ap.add_argument("--soft-fail", action="store_true")
    args = ap.parse_args(argv)
    start_ms = RA.parse_iso_ms(args.start_slot) if args.start_slot else None
    end_ms = RA.parse_iso_ms(args.end_slot) if args.end_slot else None
    try:
        summary = record_once(
            args.root, Path(args.stage_dir) if Path(args.stage_dir).is_absolute() else Path(args.root) / args.stage_dir,
            now_ms=args.now_ms, scan_slots=args.scan_slots, max_new=args.max_new,
            retry_window_s=args.retry_window_s, max_backfill_slots=args.max_backfill_slots,
            retention_days=args.retention_days, push_branch=args.push_branch,
            repo_dir=args.repo_dir or args.root, start_slot_ms=start_ms, end_slot_ms=end_ms,
            git_bin=args.git_bin, log=lambda *a: print(*a, flush=True))
    except Exception as exc:  # noqa: BLE001
        print("ERROR recorder_sri:", repr(exc)[:400], flush=True)
        return 0 if args.soft_fail else 2
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if summary.get("source_error"):
        return 0 if args.soft_fail else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
