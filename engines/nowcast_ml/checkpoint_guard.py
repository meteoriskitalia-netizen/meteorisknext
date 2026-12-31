# -*- coding: utf-8 -*-
"""Checkpoint immutability and non-regression promotion guard for Engine A.

Phase 1 correctness fix (audit P5/P16/P17). No pre-registered gate threshold is
changed: this module adds a *separate* promotion guard on top of the existing
training flows.

Declared non-regression rule (pre-registered here, not tuned on results):
  A candidate checkpoint is promoted to the live checkpoint path only if its
  validation MSE on the SAME held-out validation samples is <= the current
  checkpoint's validation MSE (lower is better; equal promotes because the
  candidate is not worse). For the multi-lead model the aggregate is the mean
  of the 12 per-lead MSE values (q^2); for the legacy +5 model it is the single
  validation MSE (q^2). If validation sample sets are not comparable (different
  n or n_days) or the current checkpoint cannot be evaluated, the candidate is
  NOT promoted.

Immutability:
  - every candidate checkpoint is first archived under
    `models/nowcast_ml/checkpoints/<family>/<version>.npz` (never overwritten:
    an existing archive file with a different content raises);
  - before replacing the live checkpoint, the current checkpoint is archived
    under the same directory (using its version, else its sha256 prefix);
  - if the candidate is rejected, the live checkpoint file is not touched and
    the candidate remains available in the archive (and optionally in
    `models/nowcast_ml/candidates/`);
  - `rollback_checkpoint()` restores an archived checkpoint atomically.

This guard never activates a model (`active` stays false).
"""
import datetime as dt
import hashlib
import json
import os
import shutil
from pathlib import Path


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_copy(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def archive_checkpoint(src, archive_dir, version):
    """Copy a checkpoint into the immutable archive (never overwrite different content)."""
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError("checkpoint not found: %s" % src)
    safe = str(version or ("sha_" + sha256_file(src)[:16])).replace("/", "_").replace("\\", "_")
    dst = Path(archive_dir) / (safe + ".npz")
    src_sha = sha256_file(src)
    if dst.exists():
        if sha256_file(dst) == src_sha:
            return {"path": str(dst), "sha256": src_sha, "created": False}
        raise RuntimeError("immutable checkpoint archive already exists with different content: %s" % dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _atomic_copy(src, dst)
    if sha256_file(dst) != src_sha:
        raise RuntimeError("checkpoint archive hash mismatch: %s" % dst)
    return {"path": str(dst), "sha256": src_sha, "created": True}


def aggregate_validation(metrics):
    """Normalise validation metrics to {n, n_days, mse_model_q, mse_persistence_q, skill}.

    Accepts either the multi-lead evaluation dict ({"leads": [...], "n": ...})
    or the legacy flat dict ({"n": ..., "mse_model_q": ...}).
    Returns None when no usable validation metric is present.
    """
    if not isinstance(metrics, dict):
        return None
    if "leads" in metrics and isinstance(metrics["leads"], list) and metrics["leads"]:
        mm = [l.get("mse_model_q") for l in metrics["leads"] if isinstance(l, dict)]
        pp = [l.get("mse_persistence_q") for l in metrics["leads"] if isinstance(l, dict)]
        if not mm or any(v is None for v in mm) or any(v is None for v in pp):
            return None
        m = float(sum(mm) / len(mm))
        p = float(sum(pp) / len(pp))
        return {
            "n": int(metrics.get("n") or 0),
            "n_days": int(metrics.get("n_days") or 0),
            "n_leads": len(mm),
            "mse_model_q": m,
            "mse_persistence_q": p,
            "skill_vs_persistence": (1.0 - m / p) if p > 0 else None,
        }
    m = metrics.get("mse_model_q")
    p = metrics.get("mse_persistence_q")
    if m is None or p is None:
        return None
    try:
        m, p = float(m), float(p)
    except (TypeError, ValueError):
        return None
    return {
        "n": int(metrics.get("n") or 0),
        "n_days": int(metrics.get("n_days") or 0),
        "n_leads": 1,
        "mse_model_q": m,
        "mse_persistence_q": p,
        "skill_vs_persistence": (1.0 - m / p) if p > 0 else None,
    }


def non_regression_decision(candidate_metrics, current_metrics):
    """Declared non-regression rule: promote iff candidate MSE <= current MSE on same val samples.

    current_metrics=None means there is no current checkpoint (first run) -> promote.
    """
    cand = aggregate_validation(candidate_metrics)
    if current_metrics is None:
        return {
            "rule": "non_regression: candidate_val_mse_q <= current_val_mse_q on identical validation samples",
            "promote": True,
            "reason": "no_current_checkpoint" if cand is not None else "no_validation_metrics",
            "candidate": cand,
            "current": None,
            "delta_mse_model_q": None,
        }
    cur = aggregate_validation(current_metrics)
    if cand is None or cur is None:
        return {"rule": "non_regression", "promote": False, "reason": "validation_metrics_unavailable",
                "candidate": cand, "current": cur, "delta_mse_model_q": None}
    if cand["n"] != cur["n"] or cand["n_days"] != cur["n_days"] or cand["n_leads"] != cur["n_leads"]:
        return {"rule": "non_regression", "promote": False, "reason": "validation_samples_not_comparable",
                "candidate": cand, "current": cur, "delta_mse_model_q": None}
    if cand["n"] <= 0:
        return {"rule": "non_regression", "promote": False, "reason": "no_validation_samples",
                "candidate": cand, "current": cur, "delta_mse_model_q": None}
    delta = cand["mse_model_q"] - cur["mse_model_q"]
    promote = bool(delta <= 0.0)
    return {
        "rule": "non_regression: candidate_val_mse_q <= current_val_mse_q on identical validation samples",
        "promote": promote,
        "reason": "candidate_not_worse" if promote else "candidate_worse",
        "candidate": cand,
        "current": cur,
        "delta_mse_model_q": round(float(delta), 6),
    }


def guard_and_promote(candidate_ckpt, candidate_metrics, current_ckpt, current_metrics, archive_dir,
                      version, current_version=None, candidates_dir=None, log=None):
    """Archive candidate, decide promotion vs current, atomically replace only if promoted.

    Returns a dict with the decision, archive paths and sha256 before/after.
    The current checkpoint file is NEVER touched when the decision is reject.
    """
    candidate_ckpt = Path(candidate_ckpt)
    current_ckpt = Path(current_ckpt)
    cand_archive = archive_checkpoint(candidate_ckpt, archive_dir, version)
    decision = non_regression_decision(candidate_metrics, current_metrics if current_ckpt.exists() else None)
    out = {
        "generated_at": now_iso(),
        "version": version,
        "candidate_archive": cand_archive,
        "decision": decision,
        "promoted": False,
        "current_path": str(current_ckpt),
        "current_sha256_before": sha256_file(current_ckpt) if current_ckpt.exists() else None,
        "current_sha256_after": sha256_file(current_ckpt) if current_ckpt.exists() else None,
        "current_archived": None,
    }
    if current_ckpt.exists():
        cur_label = current_version or ("sha_" + out["current_sha256_before"][:16])
        out["current_archived"] = archive_checkpoint(current_ckpt, archive_dir, cur_label)
    if decision["promote"]:
        _atomic_copy(candidate_ckpt, current_ckpt)
        out["promoted"] = True
        out["current_sha256_after"] = sha256_file(current_ckpt)
        if out["current_sha256_after"] != cand_archive["sha256"]:
            raise RuntimeError("promoted checkpoint hash mismatch")
    else:
        if candidates_dir is not None:
            dst = Path(candidates_dir) / (str(version) + ".npz")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                _atomic_copy(candidate_ckpt, dst)
        if log:
            log("checkpoint candidate %s NOT promoted: %s" % (version, decision.get("reason")))
    return out


def append_promotion_log(path, entry):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")


def rollback_checkpoint(current_ckpt, archive_ckpt):
    """Restore an archived checkpoint to the live path atomically; returns sha256."""
    archive_ckpt = Path(archive_ckpt)
    if not archive_ckpt.exists():
        raise FileNotFoundError("archive checkpoint not found: %s" % archive_ckpt)
    _atomic_copy(archive_ckpt, Path(current_ckpt))
    return sha256_file(current_ckpt)
