# -*- coding: utf-8 -*-
"""Dataset split, deduplication and block-bootstrap helpers for Engine A.

Phase 1 correctness helpers for NEW datasets (the existing seed datasets are
frozen and are NOT rewritten; see docs/LEARNING_ENGINE.md).

Declared rules (heuristic, configurable; a scientific event definition is a
separate decision and can be passed explicitly where supported):
  - event = union of calendar days separated by a gap > `max_gap_days`
    calendar days (default max_gap_days=0: each distinct day is its own block
    unless the caller passes explicit event labels or asks to merge contiguous
    days with max_gap_days=1). This is a declared proxy, not a synoptic
    event label.
  - chronological_event_split: chronological split by day, aligned on whole
    event blocks, with an optional purge embargo of N days between splits.
    Split codes: 0 = train, 1 = validation, 2 = test, 3 = purged (excluded).
  - dedupe_indices: removes duplicate (day, tile, issue) keys and exact
    duplicate (X, Y) pairs, reporting counts including all-zero duplicate
    pairs.
  - find_cross_split_leakage: reports shared days, shared tiles and identical
    (X, Y) pairs across splits.
  - bootstrap_delta_by_event: block bootstrap resampling whole events (all
    their days together), errors in q^2; no i.i.d. resampling across days.
"""
import datetime as dt
import hashlib

import numpy as np


def _parse_day(d):
    s = str(d).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError("unrecognised day format: %r" % (d,))


def derive_events(days, max_gap_days=0):
    """Map each day to an event id (calendar days separated by gap > max_gap_days).

    Default max_gap_days=0 -> each distinct day is its own event/block (safe
    default). max_gap_days=1 merges contiguous calendar days into one block.
    If labels are not calendar dates (e.g. 'train', 'd1'), each distinct label
    is treated as its own block.
    """
    gap = int(max_gap_days)
    if gap < 0:
        gap = 0
    try:
        uniq = sorted({_parse_day(d) for d in days})
    except ValueError:
        labels = sorted({str(d) for d in days})
        lab_event = {lab: i for i, lab in enumerate(labels)}
        return np.asarray([lab_event[str(d)] for d in days], dtype=np.int32), {lab: i for lab, i in lab_event.items()}
    day_event = {}
    ev = -1
    prev = None
    for day in uniq:
        if prev is None or (day - prev).days > gap:
            ev += 1
        day_event[day.isoformat()] = ev
        prev = day
    out = []
    for d in days:
        out.append(day_event[_parse_day(d).isoformat()])
    return np.asarray(out, dtype=np.int32), day_event


def chronological_event_split(days, val_frac=0.2, test_frac=0.0, embargo_days=0,
                              event_gap_days=0, event_labels=None):
    """Chronological day split aligned on whole event blocks, with purge embargo.

    event_gap_days=0 (default): each day is its own block (split per day).
    event_gap_days=1: contiguous calendar days are merged into one block and
    cannot cross splits. event_labels: optional dict day->event label.
    Returns {"day_split": {iso_day: 0|1|2|3}, "days": {0: [...], 1: [...], 2: [...], 3: [...]},
             "events": [...], "params": {...}}.
    """
    uniq = sorted({_parse_day(d) for d in days})
    n = len(uniq)
    out = {"day_split": {}, "days": {0: [], 1: [], 2: [], 3: []}, "events": [],
           "params": {"val_frac": float(val_frac), "test_frac": float(test_frac),
                      "embargo_days": int(embargo_days), "event_gap_days": int(event_gap_days)}}
    if n == 0:
        return out
    # build events
    events = []
    if event_labels:
        groups = {}
        for day in uniq:
            lab = event_labels.get(day.isoformat(), day.isoformat())
            groups.setdefault(str(lab), []).append(day)
        events = [groups[k] for k in sorted(groups)]
    else:
        cur = []
        prev = None
        gap = int(event_gap_days)
        for day in uniq:
            if prev is None or (day - prev).days <= gap:
                cur.append(day)
            else:
                events.append(cur)
                cur = [day]
            prev = day
        if cur:
            events.append(cur)
    n_events = len(events)
    n_test_target = int(round(n * float(test_frac))) if test_frac and test_frac > 0 else 0
    n_val_target = int(round(n * float(val_frac))) if val_frac and val_frac > 0 else 0
    # keep at least one event for train when possible
    split_of_event = [0] * n_events
    # assign from the end: test first, then val
    idx = n_events - 1
    test_days = 0
    while idx >= 0 and n_test_target > 0 and test_days < n_test_target and (idx > 0 or n_events == 1):
        split_of_event[idx] = 2
        test_days += len(events[idx])
        idx -= 1
    val_days = 0
    while idx >= 0 and n_val_target > 0 and val_days < n_val_target and idx > 0:
        split_of_event[idx] = 1
        val_days += len(events[idx])
        idx -= 1
    # purge embargo: events whose day falls within `embargo_days` before the start of
    # the next held-out block (val or test) are excluded (split 3), whole event kept.
    emb = int(embargo_days or 0)
    if emb > 0:
        boundaries = []
        for target_split in (1, 2):
            starts = [events[i][0] for i in range(n_events) if split_of_event[i] == target_split]
            if starts:
                boundaries.append(min(starts))
        for i in range(n_events):
            if split_of_event[i] != 0:
                continue
            for b in boundaries:
                for day in events[i]:
                    if 0 < (b - day).days <= emb:
                        split_of_event[i] = 3
                        break
                if split_of_event[i] == 3:
                    break
    for i, ev in enumerate(events):
        code = split_of_event[i]
        for day in ev:
            iso = day.isoformat()
            out["day_split"][iso] = int(code)
            out["days"][code].append(iso)
        out["events"].append({"event_id": i, "days": [d.isoformat() for d in ev], "split": int(code)})
    return out


def split_codes_for_days(days, day_split):
    """Map a per-sample day array to split codes using a day_split dict (ISO or YYYYMMDD keys)."""
    norm = {}
    for k, v in day_split.items():
        norm[_parse_day(k).isoformat()] = int(v)
    return np.asarray([norm.get(_parse_day(d).isoformat(), 3) for d in days], dtype=np.uint8)


def _pair_hash(x, y):
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(x).tobytes())
    h.update(b"|")
    h.update(np.ascontiguousarray(y).tobytes())
    return h.digest()


def dedupe_indices(X, Y, day=None, tile_id=None, issue_idx=None):
    """Return (keep_idx, report): drop duplicate keys and exact duplicate (X,Y) pairs.

    Duplicates are removed globally (first occurrence kept), so an identical
    pair can never appear in two different splits.
    """
    n = len(X)
    report = {"n_in": int(n), "key_duplicates": 0, "pair_duplicates": 0,
              "removed_total": 0, "trivial_all_zero_pairs": 0, "trivial_all_zero_kept": 0}
    if n == 0:
        report["n_out"] = 0
        return np.zeros((0,), dtype=np.int64), report
    keep = []
    seen_keys = set()
    for i in range(n):
        if day is not None and tile_id is not None and issue_idx is not None:
            key = (str(day[i]), int(tile_id[i]), int(issue_idx[i]))
            if key in seen_keys:
                report["key_duplicates"] += 1
                continue
            seen_keys.add(key)
        keep.append(i)
    seen_pairs = set()
    keep2 = []
    for i in keep:
        ph = _pair_hash(X[i], Y[i])
        if ph in seen_pairs:
            report["pair_duplicates"] += 1
            continue
        seen_pairs.add(ph)
        keep2.append(i)
        if not np.any(X[i]) and not np.any(Y[i]):
            report["trivial_all_zero_pairs"] += 1
            report["trivial_all_zero_kept"] += 1
    report["removed_total"] = int(n - len(keep2))
    report["n_out"] = int(len(keep2))
    return np.asarray(keep2, dtype=np.int64), report


def find_cross_split_leakage(X, Y, day, tile_id, split):
    """Report shared days, shared tiles and identical (X,Y) pairs crossing splits."""
    day = np.asarray(day)
    tile_id = np.asarray(tile_id)
    split = np.asarray(split)
    uniq_splits = sorted(set(int(s) for s in split.tolist()))
    day_splits = {}
    for i in range(len(day)):
        day_splits.setdefault(str(day[i]), set()).add(int(split[i]))
    days_shared = sorted(d for d, ss in day_splits.items() if len(ss) > 1)
    tile_splits = {}
    for i in range(len(tile_id)):
        tile_splits.setdefault(int(tile_id[i]), set()).add(int(split[i]))
    tiles_shared = sum(1 for t, ss in tile_splits.items() if len(ss) > 1)
    pair_splits = {}
    for i in range(len(X)):
        ph = _pair_hash(X[i], Y[i]).hex()
        pair_splits.setdefault(ph, set()).add(int(split[i]))
    identical_cross = sum(1 for ph, ss in pair_splits.items() if len(ss) > 1)
    return {
        "n": int(len(X)),
        "splits": uniq_splits,
        "n_days_shared": len(days_shared),
        "days_shared": days_shared[:20],
        "n_tiles_shared": int(tiles_shared),
        "n_identical_pairs_cross_split": int(identical_cross),
        "leakage": bool(days_shared or identical_cross),
    }


def bootstrap_delta_by_event(m_err2, p_err2, days, events=None, seed=20261230, n_boot=5000,
                             max_gap_days=0):
    """Block bootstrap by event of delta = persistence MSE - model MSE (q^2).

    m_err2/p_err2: 1-D per-sample squared errors ALREADY in q^2.
    Whole events (all their days together) are resampled with replacement.
    Point estimate = mean over days of (day persistence MSE - day model MSE).
    """
    m_err2 = np.asarray(m_err2, np.float64)
    p_err2 = np.asarray(p_err2, np.float64)
    days = np.asarray([str(d) for d in days])
    if len(days) == 0:
        return {"n_days": 0, "n_events": 0, "delta_mse_q": None, "ci90": None, "ci95": None,
                "std_q": None, "method": "block_bootstrap_by_event", "unit": "q^2"}
    if events is None:
        ev_row, _ = derive_events(days, max_gap_days=max_gap_days)
    else:
        ev_row = np.asarray(events)
    uniq_days = sorted(set(days.tolist()))
    day_delta = []
    day_event = []
    for d in uniq_days:
        mask = days == d
        day_delta.append(float(p_err2[mask].mean() - m_err2[mask].mean()))
        # event of this day = any row of that day
        day_event.append(int(ev_row[np.argmax(mask)]))
    day_delta = np.asarray(day_delta, np.float64)
    day_event = np.asarray(day_event)
    event_ids = sorted(set(day_event.tolist()))
    n_ev = len(event_ids)
    point = float(day_delta.mean())
    if n_ev == 0:
        return {"n_days": len(uniq_days), "n_events": 0, "delta_mse_q": None, "ci90": None,
                "ci95": None, "std_q": None, "method": "block_bootstrap_by_event", "unit": "q^2"}
    ev_blocks = [day_delta[day_event == e] for e in event_ids]
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_ev, size=(int(n_boot), n_ev))
    boot = np.empty(int(n_boot), np.float64)
    for b in range(int(n_boot)):
        vals = np.concatenate([ev_blocks[j] for j in idx[b]])
        boot[b] = vals.mean()
    return {
        "n_days": int(len(uniq_days)),
        "n_events": int(n_ev),
        "delta_mse_q": round(point, 4),
        "ci90": [round(float(np.quantile(boot, 0.05)), 4), round(float(np.quantile(boot, 0.95)), 4)],
        "ci95": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "std_q": round(float(np.std(boot, ddof=1)), 4) if int(n_boot) > 1 else None,
        "method": "block_bootstrap_by_event",
        "unit": "q^2",
    }
