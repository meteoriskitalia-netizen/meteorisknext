# -*- coding: utf-8 -*-
"""Units q<->mm/h, feature/checkpoint compatibility, docs alignment, idempotence, dashboard n.d."""
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from engines.nowcast_ml import dpc, features as F, live_store, multilead as ML, nwp
from engines.nowcast_ml.infer import dequantize_rain

ROOT = Path(__file__).resolve().parents[1]


def test_units_quantisation_and_inverse_roundtrip():
    r = np.array([0.0, 0.05, 0.1, 0.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0])
    q = dpc.quantize_rain(r)
    assert int(q[0]) == 0
    assert int(q[-1]) == 255
    # monotonic non-decreasing
    assert np.all(np.diff(q.astype(int)) >= 0)
    # 0.5 mm/h -> q=22 after rounding (float q_from_mmh ~22.40)
    assert abs(float(ML.q_from_mmh(0.5)) - 22.4032) < 0.01
    assert int(dpc.quantize_rain(0.5)) == 22
    # inverse q -> mm/h recovers the original within quantisation rounding (~2% relative + tiny floor)
    inv = dequantize_rain(q.astype(np.float32))
    for orig, rec in zip(r[1:], inv[1:]):
        if orig >= 0.5:
            rel = abs(rec - orig) / orig
            assert rel < 0.03, (orig, rec, rel)
        else:
            # low end of the log quantisation is coarse: absolute error < 0.01 mm/h
            assert abs(rec - orig) < 0.01, (orig, rec)
    # clipping above 100 mm/h and negative values -> 0
    assert int(dpc.quantize_rain(-3.0)) == 0
    assert int(dpc.quantize_rain(250.0)) == 255
    # ML.q_from_mmh matches dpc.quantize_rain (float vs rounded)
    for v in (0.5, 2.0, 5.0):
        assert abs(float(dpc.quantize_rain(v)) - float(ML.q_from_mmh(v))) <= 0.5


def test_feature_dimensions_and_checkpoint_compatibility():
    assert F.IN_DIM == 843
    assert ML.IN_DIM == 843
    man = F.manifest()
    assert man["in_dim"] == 843
    assert sum(b["dim"] for b in man["blocks"]) == 843
    assert F.NWP_DIM == 20 and len(F.NWP_FIELDS) == 20
    assert F.CTX_DIM == 69
    assert len(nwp.POINTS) == 6
    # old checkpoints still load with the unchanged architecture/dim (no architecture change in Phase 1)
    z = np.load(ROOT / "models" / "nowcast_ml" / "multilead.npz", allow_pickle=False)
    assert z["W1"].shape == (843, 48) and z["W3"].shape == (32, 3072)
    model, meta = ML.load_weights(ROOT / "models" / "nowcast_ml" / "multilead.npz")
    assert model.n_params == 143456
    assert meta.get("model_version")
    from engines.nowcast_ml import model as legacy_model
    lz = np.load(ROOT / "models" / "nowcast_ml" / "latest.npz", allow_pickle=False)
    assert lz["W1"].shape == (786, 48) and legacy_model.IN_DIM == 786


def test_docs_aligned_with_measured_values():
    docs = {
        "README.md": ROOT / "README.md",
        "LEARNING_ENGINE.md": ROOT / "docs" / "LEARNING_ENGINE.md",
        "MODEL_CARD_NOWCAST_ML.md": ROOT / "docs" / "MODEL_CARD_NOWCAST_ML.md",
        "engine_readme.md": ROOT / "engines" / "nowcast_ml" / "README.md",
        "data_readme.md": ROOT / "data" / "nowcast_ml" / "README.md",
    }
    texts = {name: p.read_text(encoding="utf-8") for name, p in docs.items()}
    for name in ("README.md", "LEARNING_ENGINE.md", "MODEL_CARD_NOWCAST_ML.md", "engine_readme.md"):
        assert "843" in texts[name], name
    for name, t in texts.items():
        assert "837 dims" not in t and "Total = 837" not in t, name
        assert "12 punti IDW" not in t and "12 coarse points" not in t, name
        assert "6 punti" in t or "6 coarse" in t, name
    # code files aligned: 6 NWP points and 843 dims everywhere
    for p in list(docs.values()) + [ROOT / "engines" / "nowcast_ml" / "nwp.py", ROOT / "engines" / "nowcast_ml" / "multilead.py",
                              ROOT / "engines" / "nowcast_ml" / "features.py", ROOT / "engines" / "nowcast_ml" / "eval_italia.py",
                              ROOT / "pipelines" / "build_nowcast_multilead_seed.py"]:
        t = p.read_text(encoding="utf-8")
        for bad in ("12 punti IDW", "12 coarse points", "12 archive points", "837 dims", "Total = 837"):
            assert bad not in t, (p.name, bad)
    assert "pixel-alpha 0" in texts["LEARNING_ENGINE.md"]
    assert "pixel_alpha" in texts["MODEL_CARD_NOWCAST_ML.md"] and "0 nel workflow" in texts["MODEL_CARD_NOWCAST_ML.md"]
    assert "143.456" in texts["MODEL_CARD_NOWCAST_ML.md"] or "143.456" in texts["LEARNING_ENGINE.md"]
    # code docstrings aligned
    assert "Total = 843 dims" in (ROOT / "engines" / "nowcast_ml" / "features.py").read_text(encoding="utf-8")
    assert "843 dims" in (ROOT / "engines" / "nowcast_ml" / "multilead.py").read_text(encoding="utf-8")
    assert "# 843" in (ROOT / "engines" / "nowcast_ml" / "multilead.py").read_text(encoding="utf-8")


def test_live_store_idempotence_roundtrip_and_valid_mask(tmp_path):
    X = np.zeros((2, 3, 16, 16), np.uint8)
    Y = np.zeros((2, 12, 16, 16), np.uint8)
    C = np.zeros((2, 69), np.float16)
    V = np.ones((2, 15, 16, 16), np.uint8)
    rec = live_store.make_record(1798700000000, [1, 2], X, Y, C, model_version="v1", valid=V,
                                 selection="uniform_no_target")
    assert rec["tile_selection"] == "uniform_no_target"
    assert rec["shape_valid"] == [2, 15, 16, 16]
    assert live_store.append_record(tmp_path, rec) is True
    assert live_store.append_record(tmp_path, rec) is False  # idempotent by time_ms
    loaded = live_store.load_records(tmp_path)
    assert loaded["X"].shape == (2, 3, 16, 16)
    assert loaded["VALID"].shape == (2, 15, 16, 16) and bool(loaded["VALID"].all())
    # prune_old keeps/drops by time_ms
    old = live_store.make_record(1, [1], X[:1], Y[:1], C[:1], model_version="v1")
    # append directly bypassing dedupe check not needed: write old line manually
    p = tmp_path / "data" / "nowcast_ml" / "live_multilead" / "2020-01.jsonl"
    p.write_text(json.dumps(old) + "\n", encoding="utf-8")
    removed = live_store.prune_old(tmp_path, now_ms=1798700000000, retention_days=30)
    assert removed == 1


def test_dpc_append_live_batch_idempotent(tmp_path):
    batch = {"target_time_ms": 1798700000000, "frame_times_ms": [1, 2, 3, 4],
             "blocks": [[0, 0]], "X": np.zeros((1, 3, 16, 16), np.uint8),
             "Y": np.zeros((1, 16, 16), np.uint8), "rv": np.zeros((1, 18), np.float32),
             "rv_meta": {"matched": False}, "source": "test"}
    assert dpc.append_live_batch(tmp_path, batch) is True
    assert dpc.append_live_batch(tmp_path, batch) is False
    batches = dpc.load_live_batches(tmp_path)
    assert len(batches) == 1 and batches[0]["target_time_ms"] == 1798700000000


def test_summarize_missing_files_no_crash(tmp_path):
    from src import summarize
    doc = summarize.build_summary(tmp_path)
    assert doc["nowcast_ml"]["active"] is False
    assert doc["activated"] is False
    assert doc["any_gate_passed"] is False
    assert doc["rainviewer"]["frames"] == 0


def test_dashboard_build_handles_missing_and_malformed_as_nd(tmp_path):
    # empty root: build must succeed and show n.d. instead of zeros/crash
    out_empty = tmp_path / "out_empty"
    r = subprocess.run([sys.executable, str(ROOT / "site" / "build.py"), "--root", str(tmp_path),
                        "--out", str(out_empty), "--quiet"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    html = (out_empty / "index.html").read_text(encoding="utf-8")
    assert "n.d." in html
    # malformed metric files: still no crash and n.d. present
    (tmp_path / "metrics" / "nowcast_ml").mkdir(parents=True)
    (tmp_path / "metrics" / "nowcast_ml" / "latest.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "metrics" / "latest.json").write_text("", encoding="utf-8")
    out_bad = tmp_path / "out_bad"
    r2 = subprocess.run([sys.executable, str(ROOT / "site" / "build.py"), "--root", str(tmp_path),
                         "--out", str(out_bad), "--quiet"], capture_output=True, text=True, timeout=120)
    assert r2.returncode == 0, r2.stderr[-500:]
    assert "n.d." in (out_bad / "index.html").read_text(encoding="utf-8")


def test_all_python_modules_import_smoke():
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    mods = [
        "engines.nowcast_ml.dpc", "engines.nowcast_ml.features", "engines.nowcast_ml.model",
        "engines.nowcast_ml.multilead", "engines.nowcast_ml.nwp", "engines.nowcast_ml.sri_fetch",
        "engines.nowcast_ml.live_store", "engines.nowcast_ml.eval_italia", "engines.nowcast_ml.train",
        "engines.nowcast_ml.train_multilead", "engines.nowcast_ml.checkpoint_guard",
        "engines.nowcast_ml.dataset_splits", "engines.nowcast_ml.infer",
        "engines.structure_ml.dataset", "engines.structure_ml.features", "engines.structure_ml.model",
        "engines.structure_ml.train", "engines.structure_ml.infer", "engines.structure_ml.odim",
        "engines.structure_ml.recorder", "pipelines.build_nowcast_seed",
        "pipelines.build_nowcast_multilead_seed",
        # pipelines.build_italia_grid: optional offline builder requiring pyproj (not in requirements.txt)
        "src.rainviewer_lib", "src.recorder_rainviewer", "src.verify_gate", "src.summarize",
        "src.radar_archive", "src.radar_archive_branch", "src.recorder_sri", "src.shadow_eval",
        "pipelines.build_real_radar_datasets",
    ]
    for m in mods:
        importlib.import_module(m)
