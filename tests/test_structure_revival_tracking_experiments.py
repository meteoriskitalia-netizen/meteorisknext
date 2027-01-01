# -*- coding: utf-8 -*-
"""Revival tests: orphan archive branch, base tracking, dataset/experiments, workflow guard."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from engines.structure_ml import archive_branch as AB
from engines.structure_ml import revival_experiments as RE
from engines.structure_ml import tracking as TR


def test_archive_branch_orphan_push_and_retention(tmp_path):
    git = AB._run(["git", "--version"], cwd=tmp_path, check=False)
    if git.returncode != 0:
        pytest.skip("git not available on PATH")
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(origin), str(work)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "config", "user.name", "test"], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.email", "t@t"], check=True)
    (work / "README").write_text("x")
    subprocess.run(["git", "-C", str(work), "add", "README"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "push", "origin", "HEAD:main"], check=True, capture_output=True)

    stage = tmp_path / "stage"
    vdir = stage / "volumes" / "2026" / "12" / "31" / "ev1"
    vdir.mkdir(parents=True)
    (vdir / "a.hdf5").write_bytes(b"raw-volume-1")
    mdir = stage / "manifests" / "2026" / "12" / "31"
    mdir.mkdir(parents=True)
    (mdir / "ev1.json").write_text('{"ok":true}')
    now_ms = 1798761600000  # 2026-12-31T... arbitrary fixed UTC day
    res = AB.push_stage(work, stage, branch="structure-archive", retention_days=7,
                        now_ms=now_ms)
    assert res["pushed"] is True and res["added"] == 2
    # orphan: commit has no parent
    parent_line = subprocess.run(
        ["git", "-C", str(work), "rev-list", "--parents", "-n", "1", res["commit"]],
        capture_output=True, text=True, check=True).stdout.strip().split()
    assert len(parent_line) == 1
    # files present on remote branch
    out = subprocess.run(["git", "-C", str(work), "ls-tree", "-r", "--name-only",
                          res["commit"]], capture_output=True, text=True, check=True).stdout
    assert "volumes/2026/12/31/ev1/a.hdf5" in out
    assert "manifests/2026/12/31/ev1.json" in out
    # second push much later: old paths pruned, new added, still orphan
    vdir2 = stage / "volumes" / "2027" / "01" / "10" / "ev2"
    vdir2.mkdir(parents=True)
    (vdir2 / "b.hdf5").write_bytes(b"raw-volume-2")
    now_ms2 = now_ms + 10 * 86400 * 1000
    res2 = AB.push_stage(work, stage, branch="structure-archive", retention_days=7,
                         now_ms=now_ms2)
    assert res2["pushed"] is True and res2["pruned"] == 2
    out2 = subprocess.run(["git", "-C", str(work), "ls-tree", "-r", "--name-only",
                           res2["commit"]], capture_output=True, text=True, check=True).stdout
    assert "volumes/2027/01/10/ev2/b.hdf5" in out2
    assert "volumes/2026/12/31/ev1/a.hdf5" not in out2


def test_tracking_persistent_ids_and_gates():
    rows = [
        {"event": "e1", "event_time": "2026-12-31T12:00:00", "site": "mem",
         "lat": 48.0, "lon": 10.0, "max_dbz": 40, "area_km2": 10},
        {"event": "e2", "event_time": "2026-12-31T12:05:00", "site": "mem",
         "lat": 48.02, "lon": 10.0, "max_dbz": 42, "area_km2": 12},
        {"event": "e3", "event_time": "2026-12-31T13:00:00", "site": "mem",
         "lat": 48.02, "lon": 10.0, "max_dbz": 42, "area_km2": 12},
        {"event": "e1", "event_time": "2026-12-31T12:00:00", "site": "mem",
         "lat": 48.5, "lon": 10.5, "max_dbz": 38, "area_km2": 8},
    ]
    doc = TR.build_tracks(rows, {"max_dt_min": 15, "max_dist_km": 15})
    assert doc["n_cells"] == 4
    by_key = {}
    for tr in doc["tracks"]:
        for d in tr["detections"]:
            by_key[(d["event"], d["lat"])] = tr["track_id"]
    assert by_key[("e1", 48.0)] == by_key[("e2", 48.02)]
    assert by_key[("e3", 48.02)] != by_key[("e1", 48.0)]  # beyond max_dt
    assert by_key[("e1", 48.5)] != by_key[("e1", 48.0)]    # distinct cell
    assert doc["n_tracks_multi_detection"] == 1
    # tighter gate breaks the link
    doc2 = TR.build_tracks(rows, {"max_dt_min": 2, "max_dist_km": 15})
    assert doc2["n_tracks_multi_detection"] == 0


def _write_jsonl(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def test_revival_dataset_and_insufficient_verdict(tmp_path):
    # two synthetic cells / two independent events, target rotation_signature
    base_row = {"area_km2": 12.0, "max_dbz": 45.0, "mean_dbz": 38.0, "p95_dbz": 42.0,
                "area45_km2": 0.0, "frac45": 0.0, "n_core45": 0,
                "grad95_dbz_km": 5.0, "texture_dbz": 3.0, "compactness": 0.5,
                "eccentricity": 0.7, "major_km": 7.0, "minor_km": 3.0,
                "range_km": 30.0, "dmin_km": 2.0, "centdist_km": 3.0, "label": 1,
                "site": "mem", "lat": 48.0, "lon": 10.0, "event_time": "2026-12-31T12:00:00"}
    ev_rows = []
    labels = []
    feats = []
    for i, (ev, ind, state) in enumerate([("e1", "ind1", "PRESENT"), ("e2", "ind2", "NOT_PRESENT")]):
        r = dict(base_row, event=ev, independent_event_id=ind,
                 lat=48.0 + 0.1 * i, lon=10.0)
        ev_rows.append(r)
        labels.append({"observation_key": ev, "cell_index": 0, "event_id": ind,
                       "labels": {"rotation_signature": state},
                       "class_evidence": {}, "evidence": []})
        feats.append({"event": ev, "cell_index": 0, "low": {},
                      "parameters": {}})
    _write_jsonl(tmp_path / "data/structure_ml/events/2026-12.jsonl", ev_rows)
    _write_jsonl(tmp_path / "data/structure_ml/labels/2026-12.jsonl", labels)
    _write_jsonl(tmp_path / "data/structure_ml/features/doppler_cells_2026-12.jsonl", feats)
    doc = RE.build_dataset(tmp_path, version="test")
    assert doc["sources"]["n_cells"] == 2
    assert doc["sources"]["n_labels"] == 2
    assert doc["sources"]["n_doppler"] == 2
    assert doc["rows"][0]["target"] == 1 and doc["rows"][1]["target"] == 0
    met = RE.run_experiments(doc, n_boot=5)
    assert met["verdict"]["conclusive"] is False
    assert "CAMPIONI INSUFFICIENTI" in met["verdict"]["verdict"]
    # DBZH-only was still evaluated (2 independent events, 1 positive)
    assert "evaluation" in met["datasets"]["dbzh_only"]
    assert met["active"] is False and met["promoted"] is False


def test_recorder_workflow_has_engine_b_step_and_keeps_sri():
    wf = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "recorder.yml"
    txt = wf.read_text(encoding="utf-8")
    assert "engines.structure_ml.recorder" in txt
    assert "engines.structure_ml.archive_branch" in txt
    assert "structure-archive" in txt
    assert "retention-days 7" in txt
    assert "MNEXT_STRUCTURE_RECORDER" in txt
    assert "structure_max_events" in txt
    assert "src/recorder_sri.py" in txt  # parallel Engine A recorder preserved
    assert "src/recorder_rainviewer.py" in txt
    assert "git add data/structure_ml" in txt
    assert "_structure_stage" in Path(Path(__file__).resolve().parents[1] / ".gitignore").read_text(encoding="utf-8")
    # valid YAML if PyYAML is available (not a project dependency)
    try:
        import yaml
    except Exception:
        pytest.skip("PyYAML not installed (YAML parse skip)")
    doc = yaml.safe_load(txt)
    assert doc["jobs"]["record"]["steps"]
