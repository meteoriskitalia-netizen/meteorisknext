# -*- coding: utf-8 -*-
"""Phase 1 correction 4 (legacy trainer): non-regression guard, immutability, rejection keeps current."""
import json
from pathlib import Path

import numpy as np

from engines.nowcast_ml import checkpoint_guard as CG
from engines.nowcast_ml import train as TR
from engines.nowcast_ml.model import NowcastMLP, save_weights


def _write_tiny_legacy_seed(root):
    d = root / "data" / "nowcast_ml"
    d.mkdir(parents=True, exist_ok=True)
    n = 4
    np.savez_compressed(
        d / "seed_patches.npz",
        X=np.zeros((n, 3, 16, 16), np.uint8),
        Y=np.zeros((n, 16, 16), np.uint8),
        RV=np.zeros((n, 18), np.float32),
        day=np.array(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"]),
        time_ms=np.arange(n, dtype=np.int64) * 300000,
        split=np.array([0, 0, 1, 1], np.uint8),
    )


def test_legacy_trainer_rejects_worse_candidate_and_preserves_current(tmp_path, monkeypatch):
    _write_tiny_legacy_seed(tmp_path)
    ckpt = tmp_path / "models" / "nowcast_ml" / "latest.npz"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    zero = NowcastMLP(seed=1)
    for k in zero.weights:
        zero.weights[k] = np.zeros_like(zero.weights[k])
    save_weights(ckpt, zero, metadata={"model_version": "cur_legacy_v1", "created_at": "2026-01-01T00:00:00Z"})
    cur_bytes = ckpt.read_bytes()
    cur_sha = CG.sha256_file(ckpt)

    def fake_train(model, patches_q, y_q, rv, epochs, lr, batch_size, seed, log=None):
        model.weights["b3"][:] = 0.25  # candidate predicts non-zero rain on all-zero targets -> worse than current (MSE 0)
        return [0.1]

    monkeypatch.setattr(TR, "train_epochs", fake_train)
    rc = TR.main(["--root", str(tmp_path), "--offline", "--no-live",
                  "--epochs-seed", "1", "--epochs-incremental", "1"])
    assert rc == 0
    # current checkpoint and latest.json are untouched
    assert ckpt.read_bytes() == cur_bytes and CG.sha256_file(ckpt) == cur_sha
    assert not (tmp_path / "models" / "nowcast_ml" / "latest.json").exists()
    cand = json.loads((tmp_path / "models" / "nowcast_ml" / "candidate.json").read_text(encoding="utf-8"))
    assert cand["promoted"] is False
    assert cand["promotion"]["promote"] is False
    assert cand["promotion"]["reason"] == "candidate_worse"
    assert (tmp_path / "metrics" / "nowcast_ml" / "candidate.json").exists()
    assert not (tmp_path / "metrics" / "nowcast_ml" / "latest.json").exists()
    log = [json.loads(l) for l in (tmp_path / "models" / "nowcast_ml" / "promotions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log[-1]["promoted"] is False
    assert Path(log[-1]["candidate_archive"]["path"]).exists()


def test_legacy_trainer_first_run_promotes_and_archives(tmp_path, monkeypatch):
    _write_tiny_legacy_seed(tmp_path)
    monkeypatch.setattr(TR, "train_epochs", lambda model, patches_q, y_q, rv, epochs, lr, batch_size, seed, log=None: [0.0])
    rc = TR.main(["--root", str(tmp_path), "--offline", "--no-live",
                  "--epochs-seed", "1", "--epochs-incremental", "1"])
    assert rc == 0
    ckpt = tmp_path / "models" / "nowcast_ml" / "latest.npz"
    assert ckpt.exists()
    meta = json.loads((tmp_path / "models" / "nowcast_ml" / "latest.json").read_text(encoding="utf-8"))
    assert meta["promoted"] is True
    assert meta["promotion"]["decision"]["reason"] == "no_current_checkpoint"
    assert Path(meta["promotion"]["candidate_archive"]["path"]).exists()
    assert (tmp_path / "metrics" / "nowcast_ml" / "latest.json").exists()
    # candidate file is also archived immutably under models/nowcast_ml/checkpoints/legacy
    arch = list((tmp_path / "models" / "nowcast_ml" / "checkpoints" / "legacy").glob("*.npz"))
    assert len(arch) == 1
    assert CG.sha256_file(arch[0]) == CG.sha256_file(ckpt)
