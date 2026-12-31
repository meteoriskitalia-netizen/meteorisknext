# -*- coding: utf-8 -*-
"""Feature specification for multi-lead Engine A (nowcast_ml/features v2).

Input vector per 16x16 km patch (1 km pixels), fixed order:
  [ radar 3 frames x 16 x 16 q/255 = 768 ]
  [ RainViewer context 18 normalized features + 1 validity mask = 19 ]
  [ static orography 6 features ]
  [ cyclic time 4 features (sin/cos hour UTC, sin/cos day-of-year) ]
  [ NWP context 20 normalized features + 20 per-field validity masks = 40 ]
Total = 837 dims. Every extra block beyond radar has an explicit validity mask
or is static; missing NWP/RV fields are encoded as 0 with mask 0 (cold start).

The order keeps the legacy +5 model input (768 radar + 18 RainViewer) in the
first 786 positions so its weights can warm-start the multi-lead model.
"""
import datetime as dt

import numpy as np

PATCH = 16
N_IN = 3
RADAR_DIM = N_IN * PATCH * PATCH          # 768
RV_DIM = 18
RV_MASK_DIM = 1
OROG_DIM = 6
TIME_DIM = 4

# (name, unit, normalisation) - values are normalised to roughly [-2, 2].
NWP_FIELDS = [
    ("u10", "m/s", 20.0),
    ("v10", "m/s", 20.0),
    ("u925", "m/s", 25.0),
    ("v925", "m/s", 25.0),
    ("u850", "m/s", 30.0),
    ("v850", "m/s", 30.0),
    ("u700", "m/s", 30.0),
    ("v700", "m/s", 30.0),
    ("rh850", "%", 100.0),
    ("rh700", "%", 100.0),
    ("t850", "degC", 30.0),
    ("t500", "degC", 40.0),
    ("z850", "m", 200.0),      # (z - 1500) / 200
    ("z700", "m", 200.0),      # (z - 3000) / 200
    ("cape", "J/kg", 2000.0),
    ("cin", "J/kg", 300.0),
    ("lifted_index", "K", 15.0),
    ("freezing_level_height", "m", 4000.0),
    ("precipitation_probability", "%", 100.0),
    ("pwat", "kg/m2", 50.0),
]
NWP_DIM = len(NWP_FIELDS)                 # 20
NWP_BLOCK = NWP_DIM + NWP_DIM             # values + per-field masks = 40
ACTIVITY_DIM = 6                          # per input frame: mean and max q/255
OROG_DIM_TOTAL = OROG_DIM
CTX_DIM = RV_DIM + RV_MASK_DIM + OROG_DIM + TIME_DIM + NWP_BLOCK  # 69
IN_DIM = RADAR_DIM + CTX_DIM + ACTIVITY_DIM  # 843

# Raw Open-Meteo / v2 points field names -> our canonical names
RAW_ALIASES = {
    "windspeed_10m": "wind_speed_10m",
    "winddirection_10m": "wind_direction_10m",
    "relativehumidity_2m": "relative_humidity_2m",
    "wind_speed_10m": "wind_speed_10m",
    "wind_direction_10m": "wind_direction_10m",
    "wind_speed_925hPa": "wind_speed_925hPa",
    "wind_direction_925hPa": "wind_direction_925hPa",
    "wind_speed_850hPa": "wind_speed_850hPa",
    "wind_direction_850hPa": "wind_direction_850hPa",
    "wind_speed_700hPa": "wind_speed_700hPa",
    "wind_direction_700hPa": "wind_direction_700hPa",
    "relative_humidity_850hPa": "relative_humidity_850hPa",
    "relative_humidity_700hPa": "relative_humidity_700hPa",
    "temperature_850hPa": "temperature_850hPa",
    "temperature_500hPa": "temperature_500hPa",
    "geopotential_height_850hPa": "geopotential_height_850hPa",
    "geopotential_height_700hPa": "geopotential_height_700hPa",
    "cape": "cape",
    "convective_inhibition": "convective_inhibition",
    "lifted_index": "lifted_index",
    "freezing_level_height": "freezing_level_height",
    "precipitation_probability": "precipitation_probability",
    "total_column_integrated_water_vapour": "total_column_integrated_water_vapour",
}
# canonical raw fields needed from an Open-Meteo hourly payload
NWP_RAW_VARS = [
    "wind_speed_10m", "wind_direction_10m",
    "wind_speed_925hPa", "wind_direction_925hPa",
    "wind_speed_850hPa", "wind_direction_850hPa",
    "wind_speed_700hPa", "wind_direction_700hPa",
    "relative_humidity_850hPa", "relative_humidity_700hPa",
    "temperature_850hPa", "temperature_500hPa",
    "geopotential_height_850hPa", "geopotential_height_700hPa",
    "cape", "convective_inhibition", "lifted_index",
    "freezing_level_height", "precipitation_probability",
    "total_column_integrated_water_vapour",
]


def manifest():
    return {
        "schema": "meteorisk-nowcast-features/2",
        "in_dim": IN_DIM,
        "patch_px": PATCH,
        "n_in": N_IN,
        "leads_min": list(range(5, 61, 5)),
        "blocks": [
            {"name": "radar_q", "dim": RADAR_DIM, "note": "3 frame x 16x16 q/255 (q=round(255*log1p(clip(R,0,100))/log1p(100)))"},
            {"name": "rv_context", "dim": RV_DIM, "note": "18 RainViewer context features normalized; 0 when missing"},
            {"name": "rv_mask", "dim": RV_MASK_DIM, "note": "1 if RainViewer frame matched within 600 s else 0"},
            {"name": "orography", "dim": OROG_DIM, "note": "elev_mean/2000, elev_std/800, elev_max/2500, slope_e/300 m per km, slope_n/300, land_frac"},
            {"name": "time_cyclic", "dim": TIME_DIM, "note": "sin/cos hour UTC, sin/cos day-of-year"},
            {"name": "nwp_values", "dim": NWP_DIM, "fields": [f[0] for f in NWP_FIELDS],
             "note": "Open-Meteo historical-forecast / v2 points, IDW on tile centres; normalised by fixed scales"},
            {"name": "nwp_mask", "dim": NWP_DIM, "note": "per-field validity mask (1 present, 0 missing/not available); ECMWF partial coverage allowed"},
            {"name": "activity", "dim": ACTIVITY_DIM, "note": "per input frame (3): mean q/255 and max q/255 of the patch (learned baseline gating signal)"},
        ],
        "nwp_fields": [{"name": n, "unit": u, "scale": s} for n, u, s in NWP_FIELDS],
        "nwp_note": "PWAT = total_column_integrated_water_vapour (kg/m2); z850=(z-1500)/200, z700=(z-3000)/200; wind direction meteorological (from) converted to u,v.",
    }


def time_features(ts_ms):
    d = dt.datetime.fromtimestamp(int(ts_ms) / 1000.0, dt.timezone.utc)
    hour = d.hour + d.minute / 60.0 + d.second / 3600.0
    doy = d.timetuple().tm_yday + hour / 24.0
    return np.asarray([
        np.sin(2.0 * np.pi * hour / 24.0),
        np.cos(2.0 * np.pi * hour / 24.0),
        np.sin(2.0 * np.pi * doy / 365.25),
        np.cos(2.0 * np.pi * doy / 365.25),
    ], np.float32)


def rv_block(rv_vec=None, matched=False):
    v = np.zeros(RV_DIM, np.float32) if rv_vec is None else np.asarray(rv_vec, np.float32).reshape(RV_DIM)
    return np.concatenate([np.clip(v, -4.0, 4.0), np.asarray([1.0 if matched else 0.0], np.float32)])


def build_context(n_tiles, ts_ms, orog_norm, nwp_values=None, nwp_mask=None, rv_vec=None, rv_matched=False):
    """Return ctx (n_tiles, CTX_DIM) float32. orog_norm: (n_tiles, 6) normalized."""
    orog_norm = np.asarray(orog_norm, np.float32)
    if orog_norm.shape != (n_tiles, OROG_DIM):
        raise ValueError("orog_norm shape %r != (%d, %d)" % (orog_norm.shape, n_tiles, OROG_DIM))
    time_row = np.repeat(time_features(ts_ms)[None, :], n_tiles, axis=0)
    rv_row = np.repeat(rv_block(rv_vec, rv_matched)[None, :], n_tiles, axis=0)
    if nwp_values is None:
        nwp_values = np.zeros((n_tiles, NWP_DIM), np.float32)
        nwp_mask = np.zeros((n_tiles, NWP_DIM), np.float32)
    nwp_values = np.asarray(nwp_values, np.float32).reshape(n_tiles, NWP_DIM)
    nwp_mask = np.asarray(nwp_mask, np.float32).reshape(n_tiles, NWP_DIM)
    return np.concatenate([rv_row, orog_norm, time_row, nwp_values, nwp_mask], axis=1).astype(np.float32)


def make_x(patches_q, ctx):
    """patches_q (n, n_in, 16, 16) uint8 + ctx (n, CTX_DIM) -> (n, IN_DIM) float32."""
    p = np.asarray(patches_q)
    n = p.shape[0]
    flat = p.reshape(n, -1).astype(np.float32) / 255.0
    frames = p.reshape(n, N_IN, PATCH * PATCH).astype(np.float32) / 255.0
    act = np.concatenate([frames.mean(axis=2), frames.max(axis=2)], axis=1)  # (n, 6)
    return np.concatenate([flat, np.asarray(ctx, np.float32).reshape(n, CTX_DIM), act], axis=1)


def normalize_orog(raw):
    """raw (n, 6) = [mean_m, std_m, max_m, slope_e m/km, slope_n m/km, land_frac]."""
    r = np.asarray(raw, np.float32).copy()
    r[:, 0] = np.clip(r[:, 0] / 2000.0, 0.0, 3.0)
    r[:, 1] = np.clip(r[:, 1] / 800.0, 0.0, 3.0)
    r[:, 2] = np.clip(r[:, 2] / 2500.0, 0.0, 3.0)
    r[:, 3] = np.clip(r[:, 3] / 300.0, -3.0, 3.0)
    r[:, 4] = np.clip(r[:, 4] / 300.0, -3.0, 3.0)
    r[:, 5] = np.clip(r[:, 5], 0.0, 1.0)
    return r


def nwp_raw_to_canonical(raw):
    """Map a dict of raw hourly arrays/scalars (first element used) to canonical 20 raw fields."""
    out = {}
    for canonical in NWP_RAW_VARS:
        out[canonical] = raw.get(canonical)
    return out


def raw_values_to_features(vals):
    """vals: dict canonical raw name -> float or None. Returns (20 normalized, 20 mask)."""
    def g(name):
        v = vals.get(name)
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if np.isfinite(f) else None

    def wind(prefix):
        ws, wd = g("wind_speed_" + prefix), g("wind_direction_" + prefix)
        if ws is None or wd is None:
            return None, None
        rad = np.deg2rad(wd)
        return -ws * np.sin(rad), -ws * np.cos(rad)

    u10, v10 = wind("10m") if any(k.startswith("wind_speed_10m") for k in vals) else (None, None)
    # canonical raw names for 10 m are "wind_speed_10m"/"wind_direction_10m"
    if "wind_speed_10m" in vals:
        u10, v10 = wind("10m")
    u925, v925 = wind("925hPa")
    u850, v850 = wind("850hPa")
    u700, v700 = wind("700hPa")
    z850, z700 = g("geopotential_height_850hPa"), g("geopotential_height_700hPa")
    raw = {
        "u10": (u10, 20.0), "v10": (v10, 20.0),
        "u925": (u925, 25.0), "v925": (v925, 25.0),
        "u850": (u850, 30.0), "v850": (v850, 30.0),
        "u700": (u700, 30.0), "v700": (v700, 30.0),
        "rh850": (g("relative_humidity_850hPa"), 100.0),
        "rh700": (g("relative_humidity_700hPa"), 100.0),
        "t850": (g("temperature_850hPa"), 30.0),
        "t500": (g("temperature_500hPa"), 40.0),
        "z850": ((z850 - 1500.0) if z850 is not None else None, 200.0),
        "z700": ((z700 - 3000.0) if z700 is not None else None, 200.0),
        "cape": (g("cape"), 2000.0),
        "cin": (g("convective_inhibition"), 300.0),
        "lifted_index": (g("lifted_index"), 15.0),
        "freezing_level_height": (g("freezing_level_height"), 4000.0),
        "precipitation_probability": (g("precipitation_probability"), 100.0),
        "pwat": (g("total_column_integrated_water_vapour"), 50.0),
    }
    values, mask = [], []
    for name, _unit, scale in NWP_FIELDS:
        v, _s = raw[name]
        if v is None:
            values.append(0.0)
            mask.append(0.0)
        else:
            values.append(float(np.clip(v / scale, -4.0, 4.0)))
            mask.append(1.0)
    return np.asarray(values, np.float32), np.asarray(mask, np.float32)
