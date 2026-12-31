# -*- coding: utf-8 -*-
"""Phase 1 correction 4: immutable/versioned checkpoints, non-regression guard, rollback."""
import json
from pathlib import Path

import numpy as np
import pytest

from engines.nowcast_ml import checkpoint_guard as CG, multilead as ML


def test_non_regression_decision_promotes_when_not_worse():
    cur = {"n": 480, "n_days": 16, "leads": [{"mse_model_q": 200.0, "mse_persistence_q": 250.0}] * 12}
    cand = {"n": 480, "n_days": 16, "leads": [{"mse_model_q": 190.0, "mse_persistence_q": 250.0}] * 12}
    dec = CG.non_regression_decision(cand, cur)
    assert dec["promote"] is True and dec["reason"] == "candidate_not_worse"
    assert dec["delta_mse_model_q"] == -10.0
    # tie is non-regression -> promotes
    dec_tie = CG.non_regression_decision(cur, cur)
    assert dec_tie["promote"] is True
    # worse -> rejected
    dec_bad = CG.non_regression_decision(cur, cand)
    assert dec_bad["promote"] is False and dec_bad["reason"] == "candidate_worse"
    # different validation samples -> not comparable -> rejected
    cand2 = dict(cand, n=100)
    dec_inc = CG.non_regression_decision(cand2, cur)
    assert dec_inc["promote"] is False and dec_inc["reason"] == "validation_samples_not_comparable"
    # legacy flat metrics supported
    dec_flat = CG.non_regression_decision(
        {"n": 288, "n_days": 16, "mse_model_q": 248.0, "mse_persistence_q": 290.0},
        {"n": 288, "n_days": 16, "mse_model_q": 250.0, "mse_persistence_q": 290.0})
    assert dec_flat["promote"] is True


def test_guard_promote_and_reject_preserve_current_and_archive(tmp_path):
    cur = tmp_path / "current.npz"
    cand = tmp_path / "cand.npz"
    cur.write_bytes(b"CURRENT_WEIGHTS_V1")
    cand.write_bytes(b"CANDIDATE_WEIGHTS_V2")
    arch = tmp_path / "archive"
    cur_metrics = {"n": 480, "n_days": 16, "mse_model_q": 100.0, "mse_persistence_q": 200.0}
    good_metrics = {"n": 480, "n_days": 16, "mse_model_q": 90.0, "mse_persistence_q": 200.0}
    bad_metrics = {"n": 480, "n_days": 16, "mse_model_q": 110.0, "mse_persistence_q": 200.0}
    old_sha = CG.sha256_file(cur)

    # rejected: current untouched, candidate archived
    res_bad = CG.guard_and_promote(cand, bad_metrics, cur, cur_metrics, arch, "v2",
                                   current_version="v1", candidates_dir=tmp_path / "cands")
    assert res_bad["promoted"] is False
    assert CG.sha256_file(cur) == old_sha
    assert cur.read_bytes() == b"CURRENT_WEIGHTS_V1"
    assert Path(res_bad["candidate_archive"]["path"]).exists()
    assert (tmp_path / "cands" / "v2.npz").read_bytes() == b"CANDIDATE_WEIGHTS_V2"
    assert Path(res_bad["current_archived"]["path"]).exists()

    # promoted: current becomes candidate, previous archived immutably
    res_good = CG.guard_and_promote(cand, good_metrics, cur, cur_metrics, arch, "v3",
                                    current_version="v1")
    assert res_good["promoted"] is True
    assert cur.read_bytes() == b"CANDIDATE_WEIGHTS_V2"
    assert res_good["current_sha256_after"] == CG.sha256_file(cand)
    archived_v1 = Path(res_good["current_archived"]["path"])
    assert archived_v1.exists()

    # archive is immutable: different content under the same version raises
    other = tmp_path / "other.npz"
    other.write_bytes(b"DIFFERENT")
    with pytest.raises(RuntimeError):
        CG.archive_checkpoint(other, arch, "v3")
    # same content is idempotent
    assert CG.archive_checkpoint(cand, arch, "v3")["created"] is False

    # rollback restores the previous checkpoint byte-for-byte
    sha_restored = CG.rollback_checkpoint(cur, archived_v1)
    assert cur.read_bytes() == b"CURRENT_WEIGHTS_V1"
    assert sha_restored == old_sha

    # promotion log appends JSONL entries
    logp = tmp_path / "promotions.jsonl"
    CG.append_promotion_log(logp, {"version": "v2", "promoted": False})
    CG.append_promotion_log(logp, {"version": "v3", "promoted": True})
    lines = [json.loads(l) for l in logp.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [l["version"] for l in lines] == ["v2", "v3"]


def test_guard_first_run_promotes(tmp_path):
    cand = tmp_path / "cand.npz"
    cand.write_bytes(b"FIRST")
    cur = tmp_path / "current.npz"
    res = CG.guard_and_promote(cand, {"n": 10, "n_days": 2, "mse_model_q": 5.0, "mse_persistence_q": 6.0},
                               cur, None, tmp_path / "arch", "v1")
    assert res["promoted"] is True
    assert res["decision"]["reason"] == "no_current_checkpoint"
    assert cur.read_bytes() == b"FIRST"


def _write_tiny_multilead_seed(root):
    d = root / "data" / "nowcast_ml"
    d.mkdir(parents=True, exist_ok=True)
    n = 4
    np.savez_compressed(
        d / "seed_multilead.npz",
        X=np.zeros((n, 3, 16, 16), np.uint8),
        Y=np.zeros((n, 12, 16, 16), np.uint8),
        CTX=np.zeros((n, 69), np.float16),
        day=np.array(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"]),
        time_ms=np.arange(n, dtype=np.int64) * 300000,
        split=np.array([0, 0, 1, 1], np.uint8),
        tile_id=np.array([0, 0, 0, 0], np.int16),
        issue_idx=np.array([0, 0, 0, 0], np.uint8),
    )


def test_train_multilead_rejects_worse_candidate_and_keeps_current(tmp_path, monkeypatch):
    from engines.nowcast_ml import train_multilead as TM
    _write_tiny_multilead_seed(tmp_path)
    # current checkpoint: zero residual -> perfect on all-zero val (MSE 0)
    cur = tmp_path / "models" / "nowcast_ml" / "multilead.npz"
    cur.parent.mkdir(parents=True, exist_ok=True)
    zero = ML.MultiLeadMLP()
    for k in zero.weights:
        zero.weights[k] = np.zeros_like(zero.weights[k])
    ML.save_weights(cur, zero, metadata={"model_version": "cur_v1", "created_at": "2026-01-01T00:00:00Z"})
    (cur.parent / "multilead.json").write_text(json.dumps({"model_version": "cur_v1",
                                                           "checkpoint_sha256": CG.sha256_file(cur)}), encoding="utf-8")
    cur_sha = CG.sha256_file(cur)
    cur_bytes = cur.read_bytes()

    def fake_train(model, patches_q, y_q, ctx, **kw):
        model.weights["b3"][:] = 0.2  # makes candidate worse than the perfect current checkpoint
        return [0.1]

    monkeypatch.setattr(TM.ML, "train_epochs", fake_train)
    rc = TM.main(["--root", str(tmp_path), "--epochs", "1", "--live", "0", "--pixel-alpha", "0"])
    assert rc == 0
    assert cur.read_bytes() == cur_bytes and CG.sha256_file(cur) == cur_sha
    cand_meta = json.loads((tmp_path / "models" / "nowcast_ml" / "multilead_candidate.json").read_text(encoding="utf-8"))
    assert cand_meta["promoted"] is False
    assert cand_meta["promotion"]["decision"]["promote"] is False
    assert (tmp_path / "metrics" / "nowcast_ml_multilead" / "candidate.json").exists()
    assert not (tmp_path / "metrics" / "nowcast_ml_multilead" / "latest.json").exists()
    log = [json.loads(l) for l in (tmp_path / "models" / "nowcast_ml" / "promotions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log[-1]["promoted"] is False


def test_train_multilead_promotes_and_archives(tmp_path, monkeypatch):
    from engines.nowcast_ml import train_multilead as TM
    _write_tiny_multilead_seed(tmp_path)
    monkeypatch.setattr(TM.ML, "train_epochs", lambda model, patches_q, y_q, ctx, **kw: [0.0])
    rc = TM.main(["--root", str(tmp_path), "--epochs", "1", "--live", "0", "--pixel-alpha", "0"])
    assert rc == 0
    cur = tmp_path / "models" / "nowcast_ml" / "multilead.npz"
    assert cur.exists()
    meta = json.loads((tmp_path / "models" / "nowcast_ml" / "multilead.json").read_text(encoding="utf-8"))
    assert meta["promoted"] is True
    assert meta["promotion"]["decision"]["reason"] == "no_current_checkpoint"
    assert Path(meta["promotion"]["candidate_archive"]["path"]).exists()
    assert (tmp_path / "metrics" / "nowcast_ml_multilead" / "latest.json").exists()
    # second run with same weights is a tie -> non-regression promotes and archives previous immutably
    meta2 = None
    rc2 = TM.main(["--root", str(tmp_path), "--epochs", "1", "--live", "0", "--pixel-alpha", "0"])
    assert rc2 == 0
    meta2 = json.loads((tmp_path / "models" / "nowcast_ml" / "multilead.json").read_text(encoding="utf-8"))
    assert meta2["promoted"] is True and meta2["promotion"]["current_archived"] is not None
    assert Path(meta2["promotion"]["current_archived"]["path"]).exists()
