# -*- coding: utf-8 -*-
"""Fase 2C/2D — dataset multi-lead da osservazioni radar reali (DPC SRI 1 km).

Costruisce sequenze input T-10, T-5, T -> target T+5..T+60 (12 lead) SOLO da
frame realmente osservati:
  - una issue esiste solo se T-10, T-5 e T esistenti (altrimenti saltata e
    dichiarata);
  - per ogni lead il target esiste solo se il frame a T+lead e' presente;
    altrimenti `LEAD_OBSERVED[:, lead] = 0` e `VALID[:, 3+lead] = 0` (il
    target mancante NON e' zero pioggia: Y=0 e' mascherato e va escluso);
  - i tile sono scelti in modo uniforme e deterministico da (giorno, issue,
    seed), SENZA guardare frame target/futuri;
  - maschera di validita' radar per pixel conservata (mai missing->zero).

Provenienza (Fase 2, primo set reale):
  cache locale reale DPC SRI 1 km `work_enscal/cache/sri1km_*.npz`
  (810 frame, 81 giorni 2026-05-21..2026-12-16, 10 slot/giorno; la cache ha
  buchi reali: 11:05-11:10, 11:20-11:25, 11:35-11:55, 12:05-12:25 ecc.).
  In alternativa --frames-dir accetta l'archivio del recorder (frames/YYYY-MM-DD).

Uscita default: data/datasets/
  real_radar/REAL_RADAR_TRAIN.npz, REAL_RADAR_VALIDATION.npz, REAL_RADAR_TEST.npz
  real_radar/manifest.json
  SEED_DATASET/manifest.json   (puntatore ai seed esistenti, MAI mescolati)
  LIVE_SHADOW/manifest.json    (infrastruttura shadow, 0 previsioni in Fase 2)
  README.md

I cinque insiemi sono separati: SEED_DATASET (seed storico), REAL_RADAR_TRAIN,
REAL_RADAR_VALIDATION, REAL_RADAR_TEST (split cronologico per giorno/evento
con embargo, nessuna immagine condivisa) e LIVE_SHADOW (previsioni real-time
verificate a posteriori, mai usate automaticamente per il training).
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.nowcast_ml import dataset_splits as DS, dpc, sri_fetch  # noqa: E402
from src import radar_archive as RA  # noqa: E402

LEADS_MIN = list(range(5, 61, 5))
N_LEADS = len(LEADS_MIN)
PATCH = dpc.PATCH
SCHEMA = "meteorisk-real-radar-dataset-v1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def day_slot_from_name(name):
    base = os.path.basename(name)
    if base.startswith("sri1km_") and base.endswith(".npz"):
        s = base[len("sri1km_"):-4]
        return dt.datetime.strptime(s, "%Y%m%d_%H%M").replace(tzinfo=dt.timezone.utc)
    if base.startswith("sri_") and base.endswith(".npz"):
        s = base[len("sri_"):-4]
        if "T" in s:
            for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%dT%H%MZ"):
                try:
                    return dt.datetime.strptime(s, fmt).replace(tzinfo=dt.timezone.utc)
                except ValueError:
                    continue
            raise SystemExit("nome frame non riconosciuto: %s" % base)
        return dt.datetime.strptime(s, "%Y%m%d_%H%M").replace(tzinfo=dt.timezone.utc)
    return None


class FrameSource:
    """Indice leggero slot_ms -> path e caricamento on demand (q uint8, valid bool)."""

    def __init__(self, frames_dir):
        self.dir = Path(frames_dir)
        self.paths = {}
        self.kind = None
        arch = self.dir / "frames"
        if arch.exists() and any(arch.rglob("*.npz")):
            self.kind = "archive"
            for p in sorted(arch.rglob("*.npz")):
                d = day_slot_from_name(p.name)
                if d is None:
                    raise SystemExit("nome frame archivio non riconosciuto: %s" % p)
                self.paths[int(d.timestamp() * 1000)] = p
        else:
            self.kind = "cache"
            files = sorted(glob.glob(str(self.dir / "sri1km_*.npz"))) + sorted(glob.glob(str(self.dir / "sri_*.npz")))
            for fp in files:
                d = day_slot_from_name(fp)
                if d is None:
                    continue
                self.paths[int(d.timestamp() * 1000)] = Path(fp)
        if not self.paths:
            raise SystemExit("nessun frame SRI in %s" % frames_dir)
        self.slots = sorted(self.paths)

    def load(self, slot_ms):
        p = self.paths[int(slot_ms)]
        if self.kind == "archive":
            fr = RA.load_frame_file(p)
            return fr["q"], fr["valid"]
        fr = sri_fetch.load_frame(p)
        return fr["q"], fr["valid"]


def tile_bounds(grid_path):
    g = np.load(grid_path, allow_pickle=False)
    return g["tile_r0"].astype(np.int32), g["tile_c0"].astype(np.int32)


def select_tiles(n_tiles, k, day, issue_idx, base_seed):
    """Selezione uniforme deterministica, indipendente dai dati/target."""
    day_num = int(str(day).replace("-", ""))
    seed = int(base_seed) + day_num * 10 + int(issue_idx) * 17
    rng = np.random.default_rng(seed)
    kk = min(int(k), int(n_tiles))
    return [int(t) for t in rng.choice(int(n_tiles), size=kk, replace=False)]


def build_sequences(src, r0s, c0s, tiles_per_issue=6, base_seed=20261231,
                    log=None):
    """Ritorna (arrays dict, report). Solo frame realmente osservati."""
    log = log or (lambda *a: None)
    days = sorted({RA.utc_day(s) for s in src.slots})
    all_slots = set(int(s) for s in src.slots)
    Xs, Ys, VALIDs, OBSs, DAYs, TMs, TILEs, ISSUEs = [], [], [], [], [], [], [], []
    report = {
        "issues_total": 0, "issues_skipped_missing_inputs": 0,
        "issues_skipped_no_target": 0, "leads_observed_total": 0,
        "leads_missing_total": 0, "observed_per_lead_total": {str(l): 0 for l in LEADS_MIN},
        "days": {}, "day_slots": {}, "skipped_issue_examples": [],
    }
    n_tiles = len(r0s)
    for day in days:
        day_slots = sorted(s for s in src.slots if RA.utc_day(s) == day)
        report["day_slots"][day] = [RA.iso_ms(s)[11:16] for s in day_slots]
        loaded = {}

        def get(slot):
            if slot not in loaded:
                loaded[slot] = src.load(slot)
            return loaded[slot]

        day_issues = 0
        issue_idx = 0
        for T in day_slots:
            t_in = [T - 10 * 60 * 1000, T - 5 * 60 * 1000, T]
            if any(t not in all_slots for t in t_in):
                report["issues_skipped_missing_inputs"] += 1
                if len(report["skipped_issue_examples"]) < 10:
                    report["skipped_issue_examples"].append({"slot": RA.iso_ms(T), "reason": "missing_input"})
                continue
            tgt = [T + l * 60 * 1000 for l in LEADS_MIN]
            present = [t in all_slots for t in tgt]
            if not any(present):
                report["issues_skipped_no_target"] += 1
                if len(report["skipped_issue_examples"]) < 10:
                    report["skipped_issue_examples"].append({"slot": RA.iso_ms(T), "reason": "no_target"})
                continue
            chosen = select_tiles(n_tiles, tiles_per_issue, day, issue_idx, base_seed)
            issue_idx += 1
            day_issues += 1
            report["issues_total"] += 1
            for l, ok in enumerate(present):
                if ok:
                    report["observed_per_lead_total"][str(LEADS_MIN[l])] += 1
            # estrazione tile per questa issue
            in_qv = [get(t) for t in t_in]
            tgt_qv = [get(t) if ok else None for t, ok in zip(tgt, present)]
            del loaded  # libera i frame del giorno dopo l'uso
            loaded = {}
            for ti in chosen:
                r0, c0 = int(r0s[ti]), int(c0s[ti])
                sl = (slice(r0, r0 + PATCH), slice(c0, c0 + PATCH))
                x = np.stack([qv[0][sl] for qv in in_qv]).astype(np.uint8)
                vin = np.stack([qv[1][sl] for qv in in_qv]).astype(np.uint8)
                y = np.zeros((N_LEADS, PATCH, PATCH), np.uint8)
                vt = np.zeros((N_LEADS, PATCH, PATCH), np.uint8)
                lead_obs = np.zeros((N_LEADS,), np.uint8)
                for l, qv in enumerate(tgt_qv):
                    if qv is None:
                        continue
                    lead_obs[l] = 1
                    y[l] = qv[0][sl]
                    vt[l] = qv[1][sl].astype(np.uint8)
                valid = np.concatenate([vin, vt], axis=0).astype(np.uint8)
                Xs.append(x)
                Ys.append(y)
                VALIDs.append(valid)
                OBSs.append(lead_obs)
                DAYs.append(day)
                TMs.append(int(T))
                TILEs.append(int(ti))
                ISSUEs.append(int(issue_idx - 1))
        report["days"][day] = {"slots": len(day_slots), "issues": day_issues}
        for slot in list(loaded):
            loaded.pop(slot, None)
        log("day %s: slots=%d issues=%d samples=%d" % (day, len(day_slots), day_issues, len(Xs)))
    if not Xs:
        raise SystemExit("nessuna sequenza multi-lead costruita")
    arrs = {
        "X": np.stack(Xs).astype(np.uint8),
        "Y": np.stack(Ys).astype(np.uint8),
        "VALID": np.stack(VALIDs).astype(np.uint8),
        "LEAD_OBSERVED": np.stack(OBSs).astype(np.uint8),
        "day": np.asarray(DAYs, dtype="<U10"),
        "time_ms": np.asarray(TMs, dtype=np.int64),
        "tile_id": np.asarray(TILEs, dtype=np.int16),
        # Indice dell'issue nel giorno UTC: un giorno pieno ha fino a 288 slot da 5
        # minuti, quindi l'indice puo' superare 255 (il 257esimo issue vale 256).
        # uint8 andava in OverflowError con NumPy 2.x; int16 copre 0..32767.
        "issue_idx": np.asarray(ISSUEs, dtype=np.int16),
    }
    n = len(Xs)
    report["leads_observed_total"] = int(arrs["LEAD_OBSERVED"].sum())
    report["leads_missing_total"] = int(n * N_LEADS - arrs["LEAD_OBSERVED"].sum())
    report["observed_per_lead_total"] = {
        str(lead): int(arrs["LEAD_OBSERVED"][:, l].sum()) for l, lead in enumerate(LEADS_MIN)
    }
    return arrs, report


def observed_counts(arrs):
    out = {}
    for l, lead in enumerate(LEADS_MIN):
        col = arrs["LEAD_OBSERVED"][:, l].astype(bool)
        out[str(lead)] = {
            "observed_samples": int(col.sum()),
            "missing_samples": int(len(col) - col.sum()),
            "valid_px_observed": int(arrs["VALID"][:, 3 + l][col].sum()) if col.any() else 0,
            "valid_px_total_observed": int(arrs["VALID"][:, 3 + l][col].size),
        }
    return out


def write_seed_and_shadow_manifests(root, out_dir):
    root = Path(root)
    out_dir = Path(out_dir)
    seed_dir = out_dir / "SEED_DATASET"
    seed_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for rel in ("data/nowcast_ml/seed_multilead.npz", "data/nowcast_ml/seed_patches.npz",
                "data/nowcast_ml/seed_multilead_meta.json", "data/nowcast_ml/seed_meta.json"):
        p = root / rel
        if p.exists():
            info = {"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            if p.suffix == ".npz":
                z = np.load(p, allow_pickle=False)
                info["arrays"] = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files}
                if "X" in z.files:
                    info["n_samples"] = int(len(z["X"]))
                if "day" in z.files:
                    info["n_days"] = int(len(set(str(d) for d in z["day"].tolist())))
                if "VALID" in z.files:
                    info["has_valid_mask"] = True
                else:
                    info["has_valid_mask"] = False
            files[rel] = info
    seed_manifest = {
        "schema": "meteorisk-seed-dataset-manifest-v1",
        "set": "SEED_DATASET",
        "role": "dati iniziali (seed) per esperimenti; MAI mescolati con REAL_RADAR_*",
        "provenance": "seed storico del repo: patch SRI 1 km reali (81 giorni 2026-05-21..2026-12-16, 3 issue/giorno), costruito prima della Fase 2 con selezione tile dipendente dal target e senza maschera VALID (vedi audit P1/P4) — resta congelato e non e' ripartito ne' riscritto",
        "frozen": True,
        "mixed_with_real_radar": False,
        "files": files,
        "note": "REAL_RADAR_* e' costruito dai frame SRI reali completi (cache), con maschera VALID e split per evento/giorno; questo seed non entra in nessun set REAL_RADAR ne' viceversa.",
    }
    (seed_dir / "manifest.json").write_text(json.dumps(seed_manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    shadow_dir = out_dir / "LIVE_SHADOW"
    shadow_dir.mkdir(parents=True, exist_ok=True)
    shadow_manifest = {
        "schema": "meteorisk-live-shadow-manifest-v1",
        "set": "LIVE_SHADOW",
        "role": "previsioni prodotte in tempo reale e verificate quando le osservazioni future diventano disponibili; NON usate automaticamente per aggiornare il modello attivo",
        "status": "infrastructure_ready_no_predictions_phase2",
        "phase2_note": "Fase 2 non esegue training ne' inferenza: 0 previsioni registrate, 0 verificate. La logica di abbinamento previsione->target osservato e' in src/shadow_eval.py ed e' coperta dai test.",
        "store": {
            "predictions": "data/datasets/LIVE_SHADOW/predictions.jsonl",
            "verified": "data/datasets/LIVE_SHADOW/verified.jsonl",
            "rules": [
                "una previsione resta pending finche' il frame target non e' osservato e valido nell'archivio",
                "target mancante non diventa zero: nessuna metrica finche' il frame non esiste",
                "i record verificati non entrano nel training automatico",
            ],
        },
        "counts": {"predictions_total": 0, "verified_total": 0, "pending_total": 0},
    }
    (shadow_dir / "manifest.json").write_text(json.dumps(shadow_manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    readme = shadow_dir / "README.md"
    if not readme.exists():
        readme.write_text("# LIVE_SHADOW\n\nPrevisioni real-time verificate a posteriori; vedi `manifest.json` e `src/shadow_eval.py`.\nIn Fase 2: 0 previsioni (nessun training/inferenza eseguito).\n", encoding="utf-8", newline="\n")
    return seed_manifest, shadow_manifest


def pair_duplicate_stats(X, Y):
    """Statistiche duplicati esatti di coppia (X,Y): non altera i dati."""
    seen = {}
    dup = 0
    dup_all_zero = 0
    zero_pairs = 0
    for i in range(len(X)):
        h = DS._pair_hash(X[i], Y[i])
        is_zero = (not np.any(X[i])) and (not np.any(Y[i]))
        if h in seen:
            dup += 1
            if is_zero:
                dup_all_zero += 1
        else:
            seen[h] = i
            if is_zero:
                zero_pairs += 1
    return {
        "n_samples": int(len(X)),
        "unique_pairs": int(len(seen)),
        "duplicate_occurrences": int(dup),
        "duplicate_occurrences_all_zero": int(dup_all_zero),
        "unique_all_zero_pairs": int(zero_pairs),
        "unique_nonzero_pairs": int(len(seen) - zero_pairs),
    }


def cross_split_pair_stats(X, Y, day, split):
    """Coppie identiche condivise tra split, distinte tra tutte-zero e non-zero."""
    m = {}
    for i in range(len(X)):
        h = DS._pair_hash(X[i], Y[i])
        is_zero = (not np.any(X[i])) and (not np.any(Y[i]))
        e = m.setdefault(h, {"splits": set(), "all_zero": is_zero})
        e["splits"].add(int(split[i]))
    cross = [e for e in m.values() if len(e["splits"]) > 1]
    return {
        "n_identical_pairs_cross_split": len(cross),
        "n_identical_pairs_cross_split_all_zero": sum(1 for e in cross if e["all_zero"]),
        "n_identical_pairs_cross_split_nonzero": sum(1 for e in cross if not e["all_zero"]),
    }


def build(frames_dir, grid_path, out_dir, tiles_per_issue=6, base_seed=20261231,
          val_frac=0.15, test_frac=0.15, embargo_days=2, event_gap_days=1,
          pair_dedupe="report", log=None):
    """pair_dedupe: 'report' (default: nessuno scarto, solo statistiche),
    'global' (scarta duplicati esatti come dedupe_indices Fase 1), 'off'."""
    root = ROOT
    out_dir = Path(out_dir)
    real_dir = out_dir / "real_radar"
    real_dir.mkdir(parents=True, exist_ok=True)
    src = FrameSource(frames_dir)
    r0s, c0s = tile_bounds(grid_path)
    arrs, report = build_sequences(src, r0s, c0s, tiles_per_issue=tiles_per_issue,
                                   base_seed=base_seed, log=log)
    obs_before = observed_counts(arrs)
    n_before = int(len(arrs["X"]))
    keys = set()
    key_dups = 0
    for i in range(n_before):
        k = (str(arrs["day"][i]), int(arrs["tile_id"][i]), int(arrs["issue_idx"][i]))
        if k in keys:
            key_dups += 1
        keys.add(k)
    dup_stats_before = pair_duplicate_stats(arrs["X"], arrs["Y"])
    dedupe_report = {"mode": pair_dedupe, "key_duplicates": int(key_dups),
                     "n_in": n_before, "removed_total": 0, "n_out": n_before,
                     "pair_duplicates_before": dup_stats_before}
    if pair_dedupe == "global":
        keep, rep = DS.dedupe_indices(arrs["X"], arrs["Y"], arrs["day"], arrs["tile_id"], arrs["issue_idx"])
        for k in ("X", "Y", "VALID", "LEAD_OBSERVED", "day", "time_ms", "tile_id", "issue_idx"):
            arrs[k] = arrs[k][keep]
        dedupe_report.update({"removed_total": int(n_before - len(keep)), "n_out": int(len(keep)),
                              "phase1_dedupe_report": rep})
    obs_after = observed_counts(arrs)
    days = sorted(set(str(d) for d in arrs["day"].tolist()))
    split = DS.chronological_event_split(days, val_frac=val_frac, test_frac=test_frac,
                                         embargo_days=embargo_days, event_gap_days=event_gap_days)
    split_arr = DS.split_codes_for_days(arrs["day"], split["day_split"])
    leakage = DS.find_cross_split_leakage(arrs["X"], arrs["Y"], arrs["day"], arrs["tile_id"], split_arr)
    leakage.update(cross_split_pair_stats(arrs["X"], arrs["Y"], arrs["day"], split_arr))
    leakage["leakage"] = bool(leakage["n_days_shared"] or leakage["n_identical_pairs_cross_split_nonzero"])

    names = {0: "REAL_RADAR_TRAIN", 1: "REAL_RADAR_VALIDATION", 2: "REAL_RADAR_TEST"}
    files_info = {}
    split_counts = {}
    for code, name in names.items():
        m = split_arr == code
        split_counts[name] = {"n_samples": int(m.sum()),
                              "n_days": int(len(set(arrs["day"][m].tolist()))),
                              "days": sorted(set(str(d) for d in arrs["day"][m].tolist()))}
        fp = real_dir / (name + ".npz")
        np.savez_compressed(
            fp,
            X=arrs["X"][m], Y=arrs["Y"][m], VALID=arrs["VALID"][m],
            LEAD_OBSERVED=arrs["LEAD_OBSERVED"][m], day=arrs["day"][m],
            time_ms=arrs["time_ms"][m], tile_id=arrs["tile_id"][m],
            issue_idx=arrs["issue_idx"][m], split=split_arr[m].astype(np.uint8),
        )
        files_info[name] = {"file": fp.name, "bytes": fp.stat().st_size,
                            "sha256": sha256_file(fp), "n_samples": int(m.sum()),
                            "n_days": split_counts[name]["n_days"]}
    purged_mask = split_arr == 3
    split_counts["PURGED"] = {"n_samples": int(purged_mask.sum()),
                              "n_days": int(len(set(arrs["day"][purged_mask].tolist()))),
                              "days": sorted(set(str(d) for d in arrs["day"][purged_mask].tolist()))}

    # conteggi osservati per lead e split (dopo dedupe)
    per_lead = {}
    for l, lead in enumerate(LEADS_MIN):
        col = arrs["LEAD_OBSERVED"][:, l].astype(bool)
        per_lead[str(lead)] = {
            "observed_total": int(col.sum()),
            "train": int(col[split_arr == 0].sum()),
            "validation": int(col[split_arr == 1].sum()),
            "test": int(col[split_arr == 2].sum()),
            "purged": int(col[split_arr == 3].sum()),
        }
    manifest = {
        "schema": SCHEMA,
        "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phase": "2C/2D",
        "source": {
            "provider": "DPC Radar API pubblica (radar-api.protezionecivile.it), prodotto SRI 1 km mm/h, griglia 1400x1200",
            "frames_dir_kind": src.kind,
            "n_frames": len(src.slots),
            "n_days": len(days),
            "first_slot_utc": RA.iso_ms(src.slots[0]),
            "last_slot_utc": RA.iso_ms(src.slots[-1]),
            "frames_manifest_sha256": hashlib.sha256("".join(
                "%s:%d" % (src.paths[s].name, src.paths[s].stat().st_size) for s in src.slots).encode()).hexdigest(),
            "day_slots_utc": report["day_slots"],
        },
        "sequences": {
            "inputs_min": [-10, -5, 0],
            "leads_min": LEADS_MIN,
            "frame_step_min": 5,
            "only_observed_pairs": True,
            "issue_requires_all_3_inputs": True,
            "missing_target_never_zero": "Y=0 dove manca il target ma LEAD_OBSERVED=0 e VALID=0: va escluso, non e' pioggia zero",
            "tile_selection": "uniforme deterministica da (giorno, issue, seed), indipendente da target/futuri",
            "tiles_per_issue": int(tiles_per_issue),
            "tile_seed_base": int(base_seed),
            "patch_px": PATCH,
            "grid": "data/nowcast_ml/italia_grid.npz (2610 tile su terra, passo 12 km)",
        },
        "arrays": {
            "X": "N,3,16,16 uint8 q (T-10,T-5,T)",
            "Y": "N,12,16,16 uint8 q (T+5..T+60); 0 dove il frame target non e' osservato",
            "VALID": "N,15,16,16 uint8 (3 input + 12 target); 1=pixel radar valido; per lead non osservati tutti 0",
            "LEAD_OBSERVED": "N,12 uint8; 1=frame target realmente osservato",
            "day": "N U10 YYYY-MM-DD UTC",
            "time_ms": "N int64 issue time UTC ms",
            "tile_id": "N int16",
            "issue_idx": "N int16 indice issue nel giorno (0..287: max 288 slot/giorno)",
            "split": "0 train, 1 validation, 2 test, 3 purged (escluso dai file)",
        },
        "issues": {
            "total": report["issues_total"],
            "skipped_missing_inputs": report["issues_skipped_missing_inputs"],
            "skipped_no_target": report["issues_skipped_no_target"],
            "leads_observed_total": report["leads_observed_total"],
            "leads_missing_total": report["leads_missing_total"],
            "skipped_examples": report["skipped_issue_examples"],
        },
        "sample_counts": {
            "before_dedupe": n_before,
            "after_dedupe": int(len(arrs["X"])),
            "dedupe": dedupe_report,
        },
        "observed_per_lead_before_dedupe": obs_before,
        "observed_per_lead_after_dedupe": obs_after,
        "observed_per_lead_per_split": per_lead,
        "split": {
            "method": "dataset_splits.chronological_event_split (blocchi giorno/evento interi, embargo)",
            "params": split["params"],
            "day_split": split["day_split"],
            "n_events": len(split["events"]),
            "counts": split_counts,
            "files": files_info,
            "note": "nessun giorno/evento condiviso tra train, validation e test; i giorni purged (embargo) sono esclusi dai file",
        },
        "leakage_check": leakage,
        "leakage_note": "days shared = 0 -> nessun giorno/evento condiviso tra train/validation/test. I duplicati esatti di coppia (X,Y) tutte-zero tra split sono osservazioni asciutte indistinguibili su giorni diversi e sono riportati separatamente (n_identical_pairs_cross_split_all_zero); nessuna coppia bagnata/non-zero e' condivisa tra split se n_identical_pairs_cross_split_nonzero=0.",
        "sets": {
            "SEED_DATASET": "separato, vedi ../SEED_DATASET/manifest.json (mai mescolato)",
            "REAL_RADAR_TRAIN": "REAL_RADAR_TRAIN.npz",
            "REAL_RADAR_VALIDATION": "REAL_RADAR_VALIDATION.npz",
            "REAL_RADAR_TEST": "REAL_RADAR_TEST.npz",
            "LIVE_SHADOW": "separato, vedi ../LIVE_SHADOW/manifest.json",
        },
        "notes": [
            "Nessun training eseguito in Fase 2: questi file sono dati, non modelli.",
            "I target mancanti (buchi reali della cache: lead oltre i buchi orari) sono dichiarati in observed_per_lead_*.",
            "Il dataset non include il seed storico ne' dati RainViewer/NWP; solo osservazioni SRI reali.",
        ],
    }
    (real_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    seed_m, shadow_m = write_seed_and_shadow_manifests(root, out_dir)
    readme = out_dir / "README.md"
    readme.write_text(
        "# data/datasets — cinque insiemi separati (Fase 2)\n\n"
        "| Insieme | Contenuto | File |\n| :--- | :--- | :--- |\n"
        "| `SEED_DATASET` | seed storico congelato (SRI reale, pre-Fase 2, senza VALID; solo esperimenti) | `SEED_DATASET/manifest.json` (puntatore ai file seed esistenti, non copiati) |\n"
        "| `REAL_RADAR_TRAIN` | osservazioni SRI reali, split evento/giorno | `real_radar/REAL_RADAR_TRAIN.npz` |\n"
        "| `REAL_RADAR_VALIDATION` | eventi/giorni reali separati dal training | `real_radar/REAL_RADAR_VALIDATION.npz` |\n"
        "| `REAL_RADAR_TEST` | eventi/giorni reali indipendenti | `real_radar/REAL_RADAR_TEST.npz` |\n"
        "| `LIVE_SHADOW` | previsioni real-time verificate a posteriori (0 in Fase 2) | `LIVE_SHADOW/manifest.json` |\n\n"
        "Dettagli, provenienza, conteggi per lead, giorni e leakage check: `real_radar/manifest.json`.\n"
        "Nessun training eseguito in Fase 2. Rigenerabile con:\n"
        "`python pipelines/build_real_radar_datasets.py --frames-dir <cache_o_archivio>`\n",
        encoding="utf-8", newline="\n")
    return manifest, seed_m, shadow_m


def main(argv=None):
    ap = argparse.ArgumentParser(description="Costruisce i dataset REAL_RADAR_* (multi-lead) da frame SRI reali")
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--grid", default=str(ROOT / "data" / "nowcast_ml" / "italia_grid.npz"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "datasets"))
    ap.add_argument("--tiles-per-issue", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--embargo-days", type=int, default=2)
    ap.add_argument("--event-gap-days", type=int, default=1)
    ap.add_argument("--pair-dedupe", choices=("report", "global", "off"), default="report")
    args = ap.parse_args(argv)
    manifest, _, _ = build(args.frames_dir, args.grid, args.out_dir,
                           tiles_per_issue=args.tiles_per_issue, base_seed=args.seed,
                           val_frac=args.val_frac, test_frac=args.test_frac,
                           embargo_days=args.embargo_days, event_gap_days=args.event_gap_days,
                           pair_dedupe=args.pair_dedupe, log=lambda s: print(s, flush=True))
    print(json.dumps({
        "samples": manifest["sample_counts"]["after_dedupe"],
        "split": manifest["split"]["counts"],
        "files": {k: v["bytes"] for k, v in manifest["split"]["files"].items()},
        "leakage": manifest["leakage_check"]["leakage"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
