# -*- coding: utf-8 -*-
"""Phase 1 correction 3: validity masks exclude invalid pixels (never missing->zero)."""
import numpy as np

from engines.nowcast_ml import dpc, eval_italia, multilead as ML, nwp, sri_fetch


def _zero_model(bias=None):
    m = ML.MultiLeadMLP()
    for k in m.weights:
        m.weights[k] = np.zeros_like(m.weights[k])
    if bias is not None:
        m.weights["b3"][:] = float(bias)
    return m


def test_evaluate_patches_excludes_invalid_pixels():
    rng = np.random.default_rng(11)
    n = 4
    X = rng.integers(10, 80, (n, 3, 16, 16)).astype(np.uint8)
    Y = rng.integers(0, 80, (n, 12, 16, 16)).astype(np.uint8)
    C = np.zeros((n, 69), np.float32)
    days = np.array(["2026-12-01"] * 2 + ["2026-12-02"] * 2)
    model = _zero_model(bias=0.02)
    yv = np.ones((n, 12, 16, 16), bool)
    yv[:, :, :10, :] = False
    # poison invalid target pixels: must have NO effect on metrics
    Y_bad = Y.copy()
    Y_bad[:, :, :10, :] = 255

    ev_clean = ML.evaluate_patches(model, X, Y, C, days, y_valid=yv)
    ev_bad = ML.evaluate_patches(model, X, Y_bad, C, days, y_valid=yv)
    ev_nomask = ML.evaluate_patches(model, X, Y_bad, C, days)

    l_clean = ev_clean["leads"][0]
    l_bad = ev_bad["leads"][0]
    l_nomask = ev_nomask["leads"][0]
    assert l_clean["n_pixels_valid"] == n * 6 * 16
    assert l_clean["mse_model_q"] == l_bad["mse_model_q"]
    assert l_clean["mae_model_q"] == l_bad["mae_model_q"]
    assert l_clean["thresholds"] == l_bad["thresholds"]
    assert l_nomask["mse_model_q"] != l_clean["mse_model_q"] or l_nomask["n_pixels_valid"] != l_clean["n_pixels_valid"]
    assert l_nomask["n_pixels_valid"] == n * 256

    # manual MSE on valid pixels only, in q units
    pred = model.predict(np.concatenate([
        X.reshape(n, -1).astype(np.float32) / 255.0,
        C,
        np.concatenate([X.reshape(n, 3, 256).astype(np.float32).mean(2), X.reshape(n, 3, 256).astype(np.float32).max(2)], 1) / 255.0,
    ], axis=1)).reshape(n, 12, 16, 16) * 255.0
    pers = np.repeat(X[:, -1:, :, :].astype(np.float32), 12, axis=1)
    obs = Y.astype(np.float32)
    v = yv[:, 0]
    exp_mse = float((((pred[:, 0] - obs[:, 0]) ** 2)[v]).mean())
    exp_mae = float((np.abs(pred[:, 0] - obs[:, 0])[v]).mean())
    assert abs(l_clean["mse_model_q"] - exp_mse) < 1e-3
    assert abs(l_clean["mae_model_q"] - exp_mae) < 1e-3
    assert l_clean["mse_persistence_q"] != l_clean["mse_model_q"]


def test_evaluate_patches_all_invalid_lead_is_none_not_zero():
    n = 2
    X = np.zeros((n, 3, 16, 16), np.uint8)
    Y = np.full((n, 12, 16, 16), 100, np.uint8)
    C = np.zeros((n, 69), np.float32)
    yv = np.zeros((n, 12, 16, 16), bool)
    yv[:, 0] = True  # only lead +5 has valid pixels
    ev = ML.evaluate_patches(_zero_model(), X, Y, C, np.array(["2026-12-01", "2026-12-01"]), y_valid=yv)
    l0 = ev["leads"][0]
    assert l0["n_pixels_valid"] == n * 256
    assert l0["mse_model_q"] is not None
    l1 = ev["leads"][1]
    assert l1["n_pixels_valid"] == 0
    assert l1["mse_model_q"] is None
    assert l1["skill_vs_persistence"] is None
    assert l1["delta_mse_q_bootstrap"]["delta_mse_q"] is None
    assert l1["delta_mse_q_bootstrap_event"]["delta_mse_q"] is None
    # thresholds with zero valid pixels must be None (n.d.), never 0
    assert l1["thresholds"]["0.5"]["model"]["csi"] is None


def test_train_epochs_valid_mask_excludes_invalid_target_pixels():
    rng = np.random.default_rng(3)
    n = 4
    X = rng.integers(0, 60, (n, 3, 16, 16)).astype(np.uint8)
    Y = rng.integers(0, 60, (n, 12, 16, 16)).astype(np.uint8)
    C = np.zeros((n, 69), np.float32)
    m_all_invalid = _zero_model()
    w_before = {k: v.copy() for k, v in m_all_invalid.weights.items()}
    valid_out = np.zeros((n, 12, 16, 16), np.uint8)
    ML.train_epochs(m_all_invalid, X, Y, C, epochs=1, batch_size=4, valid_out=valid_out)
    for k in w_before:
        assert np.array_equal(w_before[k], m_all_invalid.weights[k]), k
    # poisoned target on invalid pixels does not change the loss/gradients
    m_valid = _zero_model()
    valid_out2 = np.ones((n, 12, 16, 16), np.uint8)
    valid_out2[:, :, :8, :] = 0
    Y2 = Y.copy()
    Y2[:, :, :8, :] = 255
    l1 = ML.train_epochs(_zero_model(), X, Y, C, epochs=1, batch_size=4, valid_out=valid_out2)
    l2 = ML.train_epochs(_zero_model(), X, Y2, C, epochs=1, batch_size=4, valid_out=valid_out2)
    assert abs(l1[0] - l2[0]) < 1e-9


def test_sri_decode_tiff_nan_and_border_are_invalid_not_zero():
    import io
    from PIL import Image
    a = np.full((sri_fetch.ROWS, sri_fetch.COLS), 2.0, np.float32)
    a[0, :] = -9999.0  # border sentinel (outside coverage)
    a[10, 10] = np.nan
    a[20, 20] = -9998.0
    buf = io.BytesIO()
    Image.fromarray(a, mode="F").save(buf, format="TIFF")
    arr, valid = sri_fetch.decode_sri_tiff(buf.getvalue())
    assert valid.shape == (sri_fetch.ROWS, sri_fetch.COLS)
    assert not bool(valid[0].any())  # border row invalid
    assert not bool(valid[10, 10]) and not bool(valid[20, 20])
    assert bool(valid[100, 100])
    # storage sentinel is separate from validity: q is 0 where invalid, valid flag says invalid
    assert arr[0, 0] < -9000
    assert int(dpc.sri_mmh_to_q(arr[[100], [100]])[0]) == int(dpc.quantize_rain(np.float32(2.0)))


def test_sri_load_frame_keeps_valid_mask():
    import tempfile
    from pathlib import Path
    arr = np.array([[5.0, -10000.0], [0.0, -9999.0]], np.float16)
    valid = np.array([[True, False], [True, False]])
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sri_20260101_0000.npz"
        np.savez_compressed(p, arr=arr, valid=valid, time_ms=np.int64(123))
        fr = sri_fetch.load_frame(p)
        assert fr["valid"].dtype == bool
        assert np.array_equal(fr["valid"], valid)
        assert fr["q"].shape == (2, 2)
        assert int(fr["q"][0, 0]) == int(dpc.quantize_rain(5.0))
        assert int(fr["time_ms"]) == 123


def _tiny_grid(n_tiles=1):
    r0 = np.arange(n_tiles, dtype=np.int32) * 16
    c0 = np.zeros(n_tiles, dtype=np.int32)
    idx_r = r0[:, None] + np.arange(16, dtype=np.int32)[None, :]
    idx_c = c0[:, None] + np.arange(16, dtype=np.int32)[None, :]
    w = np.ones((n_tiles, 256), bool)
    return {"r0": r0, "c0": c0, "idx_r": idx_r, "idx_c": idx_c, "w_bits": w,
            "w_f32": w.astype(np.float32), "n_tile": np.full((n_tiles,), 256.0),
            "orog_norm": np.zeros((n_tiles, 6), np.float32), "lat": np.full((n_tiles,), 42.0, np.float32),
            "lon": np.full((n_tiles,), 12.5, np.float32)}


def test_eval_italia_run_issue_excludes_invalid_input_and_target():
    import tempfile
    from pathlib import Path
    n_t = 1
    grid = _tiny_grid(n_t)
    H = 16 * n_t
    in_offs = [-10, -5, 0]
    tgt_offs = [5 * (l + 1) for l in range(12)]
    q_by_off = {}
    for o in in_offs:
        q = np.full((H, 16), 50, np.uint8)
        v = np.ones((H, 16), bool)
        if o == -10:
            v[0, 0] = False  # invalid input pixel -> excluded for ALL leads
        q_by_off[o] = {"q": q, "valid": v}
    for li, o in enumerate(tgt_offs):
        q = np.full((H, 16), 60, np.uint8)
        v = np.ones((H, 16), bool)
        v[1, 1] = False  # invalid target pixel for every lead
        if li == 0:
            v[2, :] = False  # 16 more invalid target pixels at lead +5
            q[2, :] = 255  # poison: must be excluded
        q_by_off[o] = {"q": q, "valid": v}
    root = Path(tempfile.mkdtemp())
    model = _zero_model()
    res = eval_italia.run_issue(model, grid, nwp.empty_archive(), np.zeros((1, 0), np.float32), [], root,
                                0, q_by_off, in_offs, tgt_offs)
    # valid pixels per lead: 256 - 1 (invalid input) - 1 (invalid target) = 254; lead +5 loses 16 more -> 238
    assert res["n_valid_lead"][0] == 238
    assert res["n_valid_lead"][1] == 254
    assert res["n_valid_lead"][-1] == 254
    # model == persistence (zero residual) -> sse_ml == sse_pers; error 10 q on every valid pixel
    assert res["sse_ml"][0, 0] == res["sse_pers"][0, 0]
    assert abs(res["sse_pers"][0, 0] - (60 - 50) ** 2 * 238) < 1e-6
    assert abs(res["sse_pers"][0, 1] - (60 - 50) ** 2 * 254) < 1e-6
    # thresholds at 0.5 mm/h (q~22): both model and obs >= threshold on valid pixels -> hits == n_valid, misses=fa=0
    key = "5|0.5"
    assert res["thr"][key][0] == 238 and res["thr"][key][1] == 0 and res["thr"][key][2] == 0


def test_eval_italia_load_q_returns_valid():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        p = d / "sri_20260101_1000.npz"
        arr = np.array([[1.0, -10000.0], [2.0, 3.0]], np.float16)
        valid = np.array([[True, False], [True, True]])
        np.savez_compressed(p, arr=arr, valid=valid, time_ms=np.int64(1))
        ts = eval_italia.dt.datetime(2026, 1, 1, 10, 0, tzinfo=eval_italia.dt.timezone.utc)
        fr = eval_italia.load_q(int(ts.timestamp() * 1000), [d], d)
        assert "valid" in fr and fr["valid"].shape == (2, 2)
        assert bool(fr["valid"][0, 1]) is False
