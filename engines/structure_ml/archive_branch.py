# -*- coding: utf-8 -*-
"""Orphan data branch `structure-archive` for Motore B raw DWD volumes.

Mirrors the repository pattern already used for radar frames
(src/radar_archive_branch.py) but for the Motore B archive stage:
  * every push is a NEW ROOT COMMIT (no parent) containing the files inside
    the retention window plus the new ones;
  * files older than `retention_days` are pruned from the tree;
  * push uses `--force-with-lease` on the parent read just before: a
    concurrent write fails instead of being overwritten (never plain --force);
  * main stays light: raw ODIM HDF5 and full archive manifests live ONLY here.

Stage layout (produced by engines.structure_ml.recorder):
  volumes/YYYY/MM/DD/<event_key>/<file>.hdf5
  manifests/YYYY/MM/DD/<event_key>.json

Usage:
  python -m engines.structure_ml.archive_branch --repo-dir . \
      --stage-dir _structure_stage --branch structure-archive \
      --retention-days 7
"""
import argparse
import datetime as dt
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA = "meteorisk-structure-archive-push-v1"
ALLOWED_ROOTS = ("volumes", "manifests")


class BranchPushError(RuntimeError):
    pass


def _run(args, cwd, env=None, input_text=None, check=True):
    inp = input_text.encode("utf-8") if input_text is not None else None
    r = subprocess.run(args, cwd=str(cwd), env=env, input=inp, capture_output=True)
    stdout = r.stdout.decode("utf-8", "replace")
    stderr = r.stderr.decode("utf-8", "replace")
    if check and r.returncode != 0:
        raise BranchPushError("cmd failed (%d): %s\n%s" % (
            r.returncode, " ".join(args[:6]), (stderr or stdout)[-800:]))
    return subprocess.CompletedProcess(args, r.returncode, stdout, stderr)


def _path_date(rel):
    parts = rel.split("/")
    if len(parts) >= 5 and parts[0] in ALLOWED_ROOTS:
        try:
            return dt.date(int(parts[1]), int(parts[2]), int(parts[3]))
        except ValueError:
            return None
    return None


def filter_expired(entries, cutoff_date):
    kept, pruned = [], []
    for mode, sha, path in entries:
        d = _path_date(path)
        if d is not None and d < cutoff_date:
            pruned.append(path)
        else:
            kept.append((mode, sha, path))
    return kept, pruned


def _stage_files(stage_dir):
    out = []
    for root in ALLOWED_ROOTS:
        base = stage_dir / root
        if base.exists():
            out.extend(sorted(p for p in base.rglob("*") if p.is_file()))
    return out


def push_stage(repo_dir, stage_dir, branch="structure-archive", retention_days=7,
               message=None, now_ms=None, git_bin="git", dry_run=False):
    repo_dir = Path(repo_dir).resolve()
    stage_dir = Path(stage_dir).resolve()
    new_files = _stage_files(stage_dir)
    if not new_files:
        return {"schema": SCHEMA, "pushed": False, "reason": "no_files",
                "branch": branch}
    now_ms = int(now_ms if now_ms is not None else
                 1000 * dt.datetime.now(dt.timezone.utc).timestamp())
    now_dt = dt.datetime.fromtimestamp(now_ms / 1000.0, dt.timezone.utc)
    # retention counts completed calendar days: keep today and the previous
    # retention_days-1 days
    cutoff_date = now_dt.date() - dt.timedelta(days=max(0, int(retention_days) - 1))
    msg = message or ("structure-archive: %s (retention %d d)" % (
        now_dt.strftime("%Y-%m-%dT%H:%MZ"), int(retention_days)))
    git = [git_bin, "-C", str(repo_dir)]

    tmp_ref = "refs/structure-branch-tmp/%s" % branch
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

    kept, pruned = filter_expired(entries, cutoff_date)
    kept_map = {p: (s, m) for m, s, p in kept}
    added = []
    skipped = []
    new_entries = []
    bytes_new = 0
    for f in new_files:
        rel = f.relative_to(stage_dir).as_posix()
        if rel.split("/")[0] not in ALLOWED_ROOTS:
            raise BranchPushError("file fuori dalle directory ammesse: %s" % rel)
        d = _path_date(rel)
        if d is not None and d < cutoff_date:
            # staged file already beyond retention: never re-add it
            continue
        sha = _run(git + ["hash-object", "-w", str(f)], cwd=repo_dir).stdout.strip()
        if rel in kept_map:
            old_sha = kept_map[rel][0]
            if old_sha == sha:
                skipped.append(rel)
                continue
            raise BranchPushError("immutable_path_conflict: %s (sha %s != %s)"
                                  % (rel, old_sha, sha))
        new_entries.append(("100644", sha, rel))
        added.append(rel)
        bytes_new += f.stat().st_size

    if not added and not pruned:
        return {"schema": SCHEMA, "pushed": False, "reason": "up_to_date",
                "branch": branch, "parent": parent,
                "skipped_existing": len(skipped), "added": 0}

    all_entries = kept + new_entries
    with tempfile.TemporaryDirectory(prefix="structure-branch-idx-") as td:
        idx_file = os.path.join(td, "index")
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = idx_file
        lines = "".join("%s %s\t%s\n" % (m, s, p) for m, s, p in all_entries)
        _run(git + ["update-index", "--add", "--index-info"], cwd=repo_dir,
             env=env, input_text=lines)
        tree = _run(git + ["write-tree", "--missing-ok"], cwd=repo_dir,
                    env=env).stdout.strip()
    cenv = dict(os.environ)
    cenv.setdefault("GIT_AUTHOR_NAME", "github-actions[bot]")
    cenv.setdefault("GIT_AUTHOR_EMAIL", "actions@users.noreply.github.com")
    cenv.setdefault("GIT_COMMITTER_NAME", cenv["GIT_AUTHOR_NAME"])
    cenv.setdefault("GIT_COMMITTER_EMAIL", cenv["GIT_AUTHOR_EMAIL"])
    date_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cenv["GIT_AUTHOR_DATE"] = date_iso
    cenv["GIT_COMMITTER_DATE"] = date_iso
    commit = _run(git + ["commit-tree", tree, "-m", msg], cwd=repo_dir,
                  env=cenv).stdout.strip()
    result = {
        "schema": SCHEMA, "pushed": False, "branch": branch,
        "parent": parent, "commit": commit, "tree": tree,
        "n_files_after": len(all_entries), "added": len(added),
        "pruned": len(pruned), "skipped_existing": len(skipped),
        "bytes_new": bytes_new, "retention_days": int(retention_days),
        "cutoff_date": cutoff_date.isoformat(),
    }
    if dry_run:
        result["reason"] = "dry_run"
        return result
    if parent:
        push_args = git + ["push", "--no-progress",
                           "--force-with-lease=refs/heads/%s:%s" % (branch, parent),
                           "origin", "%s:refs/heads/%s" % (commit, branch)]
    else:
        push_args = git + ["push", "--no-progress", "origin",
                           "%s:refs/heads/%s" % (commit, branch)]
    pr = _run(push_args, cwd=repo_dir, check=False)
    if pr.returncode != 0:
        raise BranchPushError("push failed: %s" % (pr.stderr or pr.stdout)[-600:])
    result["pushed"] = True
    result["reason"] = "pushed"
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Push Motore B archive stage to orphan branch")
    ap.add_argument("--repo-dir", default=".")
    ap.add_argument("--stage-dir", default="_structure_stage")
    ap.add_argument("--branch", default="structure-archive")
    ap.add_argument("--retention-days", type=int, default=7)
    ap.add_argument("--message", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--soft-fail", action="store_true")
    args = ap.parse_args(argv)
    try:
        res = push_stage(args.repo_dir, args.stage_dir, branch=args.branch,
                         retention_days=args.retention_days, message=args.message,
                         dry_run=args.dry_run)
        print(res)
        return 0
    except Exception as exc:
        print("ERROR structure archive branch push:", repr(exc), file=sys.stderr)
        return 0 if args.soft_fail else 2


if __name__ == "__main__":
    sys.exit(main())
