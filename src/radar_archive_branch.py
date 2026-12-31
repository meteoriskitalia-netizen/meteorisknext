# -*- coding: utf-8 -*-
"""Fase 2A — pubblicazione frame radar sul branch orphan `radar-archive`.

Il branch dati e' un orphan a commit singolo (senza parent): ogni push crea un
nuovo root commit che contiene i frame correnti (entro `retention_days`) piu'
i nuovi; i frame piu' vecchi della retention vengono rimossi dal tree. I blob
non referenziati vengono recuperati dalla gc di GitHub. Il push usa
`--force-with-lease` sul commit padre letto poco prima: una scrittura
concorrente fallisce invece di essere sovrascritta.

Requisiti: git disponibile; il repo in `repo_dir` ha il remote `origin`
configurato con credenziali (in Actions: checkout con token; in locale:
GIT_CONFIG_COUNT/extraHeader impostati dal chiamante, mai su disco).

Uso:
  python src/radar_archive_branch.py --repo-dir . --stage-dir _radar_stage \
      --branch radar-archive --retention-days 45 --message "radar-archive: ..."
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA_PUSH = "meteorisk-radar-archive-push-v1"


class BranchPushError(RuntimeError):
    pass


def _run(args, cwd, env=None, input_text=None, check=True):
    # input in BYTES: evita la traduzione \n -> \r\n di subprocess text mode su Windows
    # (un '\r' finale nel path farebbe scartare la entry da update-index).
    inp = input_text.encode("utf-8") if input_text is not None else None
    r = subprocess.run(args, cwd=str(cwd), env=env, input=inp, capture_output=True)
    stdout = r.stdout.decode("utf-8", "replace")
    stderr = r.stderr.decode("utf-8", "replace")
    if check and r.returncode != 0:
        raise BranchPushError("cmd failed (%d): %s\n%s" % (r.returncode, " ".join(args[:6]),
                                                           (stderr or stdout)[-800:]))
    return subprocess.CompletedProcess(args, r.returncode, stdout, stderr)


def _frame_date_from_path(path):
    parts = str(path).split("/")
    if len(parts) >= 3 and parts[0] == "frames":
        try:
            return dt.datetime.strptime(parts[1], "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def filter_expired_entries(entries, cutoff_date):
    """entries: list of (mode, sha, path). Ritorna (kept, pruned_paths)."""
    kept, pruned = [], []
    for mode, sha, path in entries:
        d = _frame_date_from_path(path)
        if d is not None and d < cutoff_date:
            pruned.append(path)
        else:
            kept.append((mode, sha, path))
    return kept, pruned


def push_frames(repo_dir, stage_dir, branch="radar-archive", retention_days=45,
                message=None, now_ms=None, git_bin="git", log=None):
    repo_dir = Path(repo_dir).resolve()
    stage_dir = Path(stage_dir).resolve()
    frames_root = stage_dir / "frames"
    new_files = sorted(frames_root.rglob("*.npz")) if frames_root.exists() else []
    if not new_files:
        return {"schema": SCHEMA_PUSH, "pushed": False, "reason": "no_frames"}

    now_ms = int(now_ms if now_ms is not None else 1_000 * dt.datetime.now(dt.timezone.utc).timestamp())
    now_dt = dt.datetime.fromtimestamp(now_ms / 1000.0, dt.timezone.utc)
    cutoff_date = (now_dt.date() - dt.timedelta(days=int(retention_days)))
    msg = message or ("radar-archive: %s" % now_dt.strftime("%Y-%m-%dT%H:%MZ"))
    git = [git_bin, "-C", str(repo_dir)]

    def _log(s):
        if log:
            log(s)

    tmp_ref = "refs/radar-branch-tmp/%s" % branch
    r = _run(git + ["ls-remote", "--heads", "origin", branch], cwd=repo_dir, check=False)
    if r.returncode != 0:
        raise BranchPushError("ls-remote failed: %s" % (r.stderr or r.stdout)[-400:])
    branch_exists = bool(r.stdout.strip())
    parent = None
    entries = []
    if branch_exists:
        _run(git + ["fetch", "--no-tags", "--filter=blob:none", "origin",
                    "refs/heads/%s:%s" % (branch, tmp_ref)], cwd=repo_dir)
        parent = _run(git + ["rev-parse", tmp_ref], cwd=repo_dir).stdout.strip()
        raw = subprocess.run(git + ["ls-tree", "-r", "-z", parent], cwd=str(repo_dir),
                             capture_output=True).stdout
        for item in raw.split(b"\0"):
            if not item:
                continue
            meta, path = item.split(b"\t", 1)
            mode, typ, sha = meta.decode("ascii").split(" ")
            if typ != "blob":
                continue
            entries.append((mode, sha, path.decode("utf-8")))
        _run(git + ["update-ref", "-d", tmp_ref], cwd=repo_dir, check=False)

    kept, pruned = filter_expired_entries(entries, cutoff_date)
    kept_map = {p: (s, m) for m, s, p in kept}

    added = []
    skipped = []
    new_entries = []
    bytes_new = 0
    for f in new_files:
        rel = f.relative_to(stage_dir).as_posix()
        if not rel.startswith("frames/"):
            raise BranchPushError("frame fuori da frames/: %s" % rel)
        sha = _run(git + ["hash-object", "-w", str(f)], cwd=repo_dir).stdout.strip()
        if rel in kept_map:
            old_sha = kept_map[rel][0]
            if old_sha == sha:
                skipped.append(rel)
                continue
            raise BranchPushError("immutable_frame_conflict sul branch: %s (sha %s != %s)" % (rel, old_sha, sha))
        new_entries.append(("100644", sha, rel))
        added.append(rel)
        bytes_new += f.stat().st_size

    if not added and not pruned:
        return {"schema": SCHEMA_PUSH, "pushed": False, "reason": "up_to_date",
                "branch": branch, "parent": parent, "skipped_existing": len(skipped)}

    all_entries = kept + new_entries
    with tempfile.TemporaryDirectory(prefix="radar-branch-idx-") as td:
        idx_file = os.path.join(td, "index")
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = idx_file
        lines = "".join("%s %s\t%s\n" % (m, s, p) for m, s, p in all_entries)
        _run(git + ["update-index", "--add", "--index-info"], cwd=repo_dir, env=env, input_text=lines)
        tree = _run(git + ["write-tree", "--missing-ok"], cwd=repo_dir, env=env).stdout.strip()
    os.environ.setdefault("GIT_AUTHOR_NAME", "github-actions[bot]")
    os.environ.setdefault("GIT_AUTHOR_EMAIL", "actions@users.noreply.github.com")
    os.environ.setdefault("GIT_COMMITTER_NAME", os.environ["GIT_AUTHOR_NAME"])
    os.environ.setdefault("GIT_COMMITTER_EMAIL", os.environ["GIT_AUTHOR_EMAIL"])
    date_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cenv = dict(os.environ)
    cenv["GIT_AUTHOR_DATE"] = date_iso
    cenv["GIT_COMMITTER_DATE"] = date_iso
    commit = _run(git + ["commit-tree", tree, "-m", msg], cwd=repo_dir, env=cenv).stdout.strip()

    if parent:
        push_args = git + ["push", "--no-progress",
                           "--force-with-lease=refs/heads/%s:%s" % (branch, parent),
                           "origin", "%s:refs/heads/%s" % (commit, branch)]
    else:
        push_args = git + ["push", "--no-progress", "origin", "%s:refs/heads/%s" % (commit, branch)]
    _run(push_args, cwd=repo_dir)
    _log("radar-archive: pushed %s (+%d frames, -%d pruned, total %d)" % (
        commit[:10], len(added), len(pruned), len(all_entries)))
    return {
        "schema": SCHEMA_PUSH,
        "pushed": True,
        "branch": branch,
        "commit": commit,
        "parent": parent,
        "tree": tree,
        "retention_days": int(retention_days),
        "cutoff_day": cutoff_date.isoformat(),
        "n_added": len(added),
        "n_skipped_existing": len(skipped),
        "n_pruned": len(pruned),
        "n_total": len(all_entries),
        "bytes_added": int(bytes_new),
        "pushed_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Push frame radar su branch orphan con retention")
    ap.add_argument("--repo-dir", default=".")
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--branch", default="radar-archive")
    ap.add_argument("--retention-days", type=int, default=45)
    ap.add_argument("--message", default=None)
    ap.add_argument("--git-bin", default="git")
    ap.add_argument("--now-ms", type=int, default=None)
    args = ap.parse_args(argv)
    try:
        res = push_frames(args.repo_dir, args.stage_dir, branch=args.branch,
                          retention_days=args.retention_days, message=args.message,
                          now_ms=args.now_ms, git_bin=args.git_bin,
                          log=lambda s: print(s, file=sys.stderr))
    except BranchPushError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
