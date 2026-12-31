# -*- coding: utf-8 -*-
"""Phase 1 correction 2: NWP context must be causal and missing context must be mask 0."""
import datetime as dt

import numpy as np

from engines.nowcast_ml import features as F, nwp

ROOT = None


def _ts(s):
    return int(dt.datetime.strptime(s, "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def _arch(times, values, masks=None):
    n = len(times)
    vals = np.zeros((n, 1, F.NWP_DIM), np.float32)
    for i in range(n):
        vals[i, 0, :] = values[i]
    if masks is None:
        masks = np.ones((n, 1, F.NWP_DIM), np.float32)
    else:
        masks = np.asarray(masks, np.float32).reshape(n, 1, F.NWP_DIM)
    return {"times_ms": np.asarray([_ts(t) for t in times], np.int64), "values": vals, "mask": masks,
            "lat": np.zeros((1,), np.float32), "lon": np.zeros((1,), np.float32)}


W = np.array([[1.0]], np.float32)


def test_nwp_missing_before_first_archive_is_mask_zero():
    arch = _arch(["2026-11-17T11:00", "2026-11-19T11:00"], [1.0, 2.0])
    # 5 months before archive: never clamp to archive[0] (old bug: returned 1.0 with mask 1)
    v, m = nwp.features_at(arch, _ts("2026-06-15T10:45"), W)
    assert float(np.abs(v).sum()) == 0.0
    assert float(m.sum()) == 0.0
    v2, m2 = nwp.features_at(arch, _ts("2026-09-15T10:45"), W)
    assert float(np.abs(v2 - v).sum()) == 0.0 and float(m2.sum()) == 0.0


def test_nwp_never_uses_future_valid_time():
    arch = _arch(["2026-12-01T10:00", "2026-12-01T11:00"], [1.0, 2.0])
    # issue 10:45 -> must use 10:00 (past), not interpolate/use 11:00 future
    v, m = nwp.features_at(arch, _ts("2026-12-01T10:45"), W)
    assert abs(float(v[0, 0]) - 1.0) < 1e-6
    assert float(m[0, 0]) == 1.0
    # exactly at 11:00 -> 11:00 is available (valid_time <= ts)
    v2, m2 = nwp.features_at(arch, _ts("2026-12-01T11:00"), W)
    assert abs(float(v2[0, 0]) - 2.0) < 1e-6


def test_nwp_stale_context_beyond_tolerance_is_mask_zero():
    arch = _arch(["2026-12-01T10:00", "2026-12-05T10:00"], [1.0, 5.0])
    # 3h01m after 10:00, next row 4 days later -> missing, mask 0
    v, m = nwp.features_at(arch, _ts("2026-12-01T13:01"), W)
    assert float(m.sum()) == 0.0 and float(np.abs(v).sum()) == 0.0
    # within 3h -> allowed (same-day past hour)
    v2, m2 = nwp.features_at(arch, _ts("2026-12-01T13:00"), W)
    assert abs(float(v2[0, 0]) - 1.0) < 1e-6 and float(m2[0, 0]) == 1.0
    # after last row > 3h -> missing (old code clamped to last row)
    v3, m3 = nwp.features_at(arch, _ts("2026-12-05T14:00"), W)
    assert float(m3.sum()) == 0.0 and float(np.abs(v3).sum()) == 0.0
    # just before the first row by 15 min: no past row -> mask 0 (old code used first row)
    v4, m4 = nwp.features_at(arch, _ts("2026-12-01T09:45"), W)
    assert float(m4.sum()) == 0.0 and float(np.abs(v4).sum()) == 0.0


def test_nwp_row_mask_zero_propagates():
    arch = _arch(["2026-12-01T10:00"], [3.0], masks=[np.zeros((1, F.NWP_DIM), np.float32)])
    v, m = nwp.features_at(arch, _ts("2026-12-01T10:30"), W)
    assert float(m.sum()) == 0.0
    assert float(np.abs(v).sum()) == 0.0


def test_nwp_real_archive_no_clamp():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    arch = nwp.load_archive(root / "data" / "nowcast_ml" / "nwp" / "nwp_context.npz")
    W6 = nwp.idw_matrix(np.stack([arch["lat"], arch["lon"]], axis=1), np.array([[42.0, 12.5]]), k=4)
    v, m = nwp.features_at(arch, _ts("2026-06-15T10:45"), W6)
    assert float(m.sum()) == 0.0 and float(np.abs(v).sum()) == 0.0
    # 2026-11-17 10:45 is before the first archive row (11:00) -> missing, not archive[0] with mask 1
    v2, m2 = nwp.features_at(arch, _ts("2026-11-17T10:45"), W6)
    assert float(m2.sum()) == 0.0 and float(np.abs(v2).sum()) == 0.0
    # 2026-11-17 11:00 exactly matches archive[0] -> mask 1
    v3, m3 = nwp.features_at(arch, _ts("2026-11-17T11:00"), W6)
    assert float(m3.mean()) == 1.0


def test_v2_points_hour_is_floored_not_rounded():
    # day0 00:00 UTC, hourly cape values = hour index (0..23); issue 10:55 -> hour 10, not 11
    doc = {"day0": "2026-12-31", "timezone": "UTC",
           "points": [{"lat": 42.0, "lon": 12.5, "models": {"best_match": {"hourly": {
               "cape": list(range(24))}}}}]}
    ts = _ts("2026-12-31T10:55")
    pll, vals, masks = nwp.v2_points_to_matrix(doc, ts)
    cape_idx = [f[0] for f in F.NWP_FIELDS].index("cape")
    assert abs(float(vals[0, cape_idx]) - 10.0 / 2000.0) < 1e-5
    assert float(masks[0, cape_idx]) == 1.0
