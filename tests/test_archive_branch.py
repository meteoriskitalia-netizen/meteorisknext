# -*- coding: utf-8 -*-
"""Fase 2A — test del branch orphan radar-archive: commit singolo senza parent,
retention, immutabilita', force-with-lease (test di integrazione con git locale)."""
import datetime as dt
import os
import shutil
import subprocess

import pytest

from src import radar_archive_branch as RB


def _git_bin():
    return os.environ.get("MNEXT_GIT_BIN") or shutil.which("git")


def _run(args, cwd=None):
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, (args, r.stderr, r.stdout)
    return r.stdout


def test_filter_expired_entries():
    entries = [("100644", "a", "frames/2026-12-01/sri_1.npz"),
               ("100644", "b", "frames/2026-12-31/sri_2.npz"),
               ("100644", "c", "README.md")]
    kept, pruned = RB.filter_expired_entries(entries, dt.date(2026, 12, 15))
    assert [p for _, _, p in kept] == ["frames/2026-12-31/sri_2.npz", "README.md"]
    assert pruned == ["frames/2026-12-01/sri_1.npz"]


def test_push_pull_orphan_retention_conflict(tmp_path):
    git = _git_bin()
    if not git:
        pytest.skip("git non disponibile")
    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    _run([git, "init", "--bare", str(remote)])
    _run([git, "--git-dir", str(remote), "config", "uploadpack.allowFilter", "true"])
    _run([git, "init", str(work)])
    _run([git, "-C", str(work), "remote", "add", "origin", str(remote)])

    stage1 = tmp_path / "stage1"
    f1 = stage1 / "frames" / "2026-12-31" / "sri_20261231T134500Z.npz"
    f1.parent.mkdir(parents=True)
    f1.write_bytes(b"frame-one")

    now1 = int(dt.datetime(2026, 12, 31, 14, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    r1 = RB.push_frames(work, stage1, branch="radar-archive", retention_days=45, now_ms=now1, git_bin=git)
    assert r1["pushed"] is True and r1["parent"] is None and r1["n_added"] == 1
    assert r1["n_total"] == 1 and r1["n_pruned"] == 0
    commit1 = r1["commit"]
    assert _run([git, "--git-dir", str(remote), "rev-parse", "refs/heads/radar-archive"]).strip() == commit1
    body1 = _run([git, "--git-dir", str(remote), "cat-file", "-p", commit1])
    assert "\nparent " not in "\n" + body1  # commit orphan: nessun parent
    tree1 = _run([git, "--git-dir", str(remote), "ls-tree", "-r", "--name-only", "refs/heads/radar-archive"]).split()
    assert tree1 == ["frames/2026-12-31/sri_20261231T134500Z.npz"]

    # secondo push: aggiunge un frame, il branch resta a un solo commit (root)
    stage2 = tmp_path / "stage2"
    f2 = stage2 / "frames" / "2026-12-31" / "sri_20261231T135000Z.npz"
    f2.parent.mkdir(parents=True)
    f2.write_bytes(b"frame-two")
    now2 = now1 + 5 * 60 * 1000
    r2 = RB.push_frames(work, stage2, branch="radar-archive", retention_days=45, now_ms=now2, git_bin=git)
    assert r2["pushed"] is True and r2["parent"] == commit1 and r2["n_added"] == 1
    commit2 = r2["commit"]
    body2 = _run([git, "--git-dir", str(remote), "cat-file", "-p", commit2])
    assert "\nparent " not in "\n" + body2
    tree2 = sorted(_run([git, "--git-dir", str(remote), "ls-tree", "-r", "--name-only", "refs/heads/radar-archive"]).split())
    assert tree2 == ["frames/2026-12-31/sri_20261231T134500Z.npz", "frames/2026-12-31/sri_20261231T135000Z.npz"]

    # immutabilita': stesso path con contenuto diverso -> errore, branch intatto
    stage_bad = tmp_path / "stage_bad"
    fb = stage_bad / "frames" / "2026-12-31" / "sri_20261231T134500Z.npz"
    fb.parent.mkdir(parents=True)
    fb.write_bytes(b"DIFFERENT")
    with pytest.raises(RB.BranchPushError):
        RB.push_frames(work, stage_bad, branch="radar-archive", retention_days=45, now_ms=now2, git_bin=git)
    assert _run([git, "--git-dir", str(remote), "rev-parse", "refs/heads/radar-archive"]).strip() == commit2

    # stesso contenuto -> up_to_date, nessun nuovo commit
    r_same = RB.push_frames(work, stage1, branch="radar-archive", retention_days=45, now_ms=now2, git_bin=git)
    assert r_same["pushed"] is False and r_same["reason"] == "up_to_date"
    assert _run([git, "--git-dir", str(remote), "rev-parse", "refs/heads/radar-archive"]).strip() == commit2

    # retention: 50 giorni dopo il frame del 2026-12-31 cut-off 2027-01-06 -> i 2 frame vecchi spariscono
    stage3 = tmp_path / "stage3"
    f3 = stage3 / "frames" / "2027-02-20" / "sri_20270220T100000Z.npz"
    f3.parent.mkdir(parents=True)
    f3.write_bytes(b"frame-three")
    now3 = int(dt.datetime(2027, 2, 20, 10, 5, tzinfo=dt.timezone.utc).timestamp() * 1000)
    r3 = RB.push_frames(work, stage3, branch="radar-archive", retention_days=45, now_ms=now3, git_bin=git)
    assert r3["pushed"] is True and r3["n_added"] == 1 and r3["n_pruned"] == 2 and r3["n_total"] == 1
    tree3 = _run([git, "--git-dir", str(remote), "ls-tree", "-r", "--name-only", "refs/heads/radar-archive"]).split()
    assert tree3 == ["frames/2027-02-20/sri_20270220T100000Z.npz"]
    assert r3["cutoff_day"] == "2027-01-06"

    # stage senza frame -> no_frames
    empty = tmp_path / "empty"
    empty.mkdir()
    r0 = RB.push_frames(work, empty, branch="radar-archive", retention_days=45, now_ms=now3, git_bin=git)
    assert r0["pushed"] is False and r0["reason"] == "no_frames"
