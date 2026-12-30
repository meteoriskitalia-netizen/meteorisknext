# data/structure_ml

- `seed_cells_108.json`: seed dal prototipo `work_euro_tracker/out/dwd_events_cells.json`
  (6 eventi mesociclone DWD 29–30/12/2026, 108 celle ≥35 dBZ, 6 positive; fonte DWD Open
  Data: `sweep_vol_z`, `sweep_vol_v`, `mesocyclones` XML). Demo di pipeline, non evidenza
  statistica.
- `events/YYYY-MM.jsonl`: celle etichettate aggiunte dal recorder DWD (stesso schema del seed:
  `event, site, event_time, label, dmin_km, centdist_km, area_km2, max_dbz, mean_dbz, p95_dbz,
  area45_km2, frac45, n_core45, grad95_dbz_km, texture_dbz, compactness, eccentricity, major_km,
  minor_km, lat, lon, range_km`).
- `recorder_state.json`: `last_meso_file` (ultimo XML `mesocyclones` controllato) e
  `processed_events` (chiavi `time|site`, ultime 500). Primo run del recorder: inizializza il
  baseline allo snapshot corrente senza riscaricare le 48 h già coperte dal seed.
- Il corpus DWD/ORD grezzo (volumi HDF5, GB/giorno) non viene committato: il recorder scarica
  in una directory temporanea, estrae solo celle compatte e le accoda qui.
