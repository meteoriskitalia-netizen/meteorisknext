# RainViewer context archive

**Weather data by RainViewer — https://www.rainviewer.com/**

- Source: `https://api.rainviewer.com/public/weather-maps.json`; tiles `https://tilecache.rainviewer.com/{path}/256/4/{x}/{y}/2/1_1.png` (z=4, 3×2 tiles, 256 px, color scheme 2, smooth/snow `1_1`).
- Terms (read 2026-12-30): free API for personal, educational and small-community / non-commercial use; no SLA; no API key; aggressive caching requested; visible attribution «Weather data by RainViewer» with link to rainviewer.com required. Underlying radar sources have their own terms (`rainviewer.com/sources.html`): re-verify before any public/commercial reuse. This repo uses RainViewer only as **non-production research context**; it is excluded from structure_ml production training by design.
- Public history: last ~2 hours only (13 frames at 10 min; observed nowcast = 0 frames). No public historical archive; accumulation starts when the recorder runs.
- Stored format: one JSON object per frame in `YYYY-MM-DD.jsonl`, schema `meteorisk-rainviewer-frame-v1`:
  - `frame_time` (epoch s), `frame_iso`, `kind` (`past`/`nowcast`), `api_generated`, `frame_path`, `tiles_bytes`, `n_tiles`, `echo_frac`;
  - 18 context features: `rv_{west_near,west_far,north_near,north_far,nw,sw}`, each with `_d60` (difference vs nearest frame ~60 min earlier), `rv_upstream_total`, `rv_approach`, `rv_upstream_centroid_lon`, `rv_upstream_centroid_lat`, `rv_upstream_mass`, `rv_echo_frac_domain`; plus `n_frames_window`.
- The value is the **fraction of pixels with echo (alpha>0)** on a 0.5° grid (lon −22.5..45, lat 22..56; 68×135). It is **not** a rainfall rate in mm/h and has no calibrated physical scale.
- The 14 frames of 2026-12-30 18:40–20:50 UTC are the seed converted from the pilot archive; the recorder skips timestamps already present (idempotent).
- Recorder: `python src/recorder_rainviewer.py --root . --soft-fail` (workflow `recorder.yml`, every 10 min).
