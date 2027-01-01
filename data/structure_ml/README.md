# data/structure_ml

- `seed_cells_108.json`: seed legacy dal prototipo `work_euro_tracker` (6 eventi mesociclone DWD
  29–30/12/2026 → 5 eventi indipendenti con gate 20 km/30 min, 108 celle ≥35 dBZ, 6 positive;
  fonte DWD Open Data: `sweep_vol_z`, `sweep_vol_v`, `mesocyclones` XML). Demo di pipeline, NON
  evidenza statistica; **non riscritto** in B2A.
- `events/YYYY-MM.jsonl`: celle etichettate aggiunte dal recorder DWD. Schema base del seed
  (event, site, event_time, label, dmin_km, centdist_km, area/max/mean/p95/area45/frac45/
  n_core45/grad95/texture/compactness/eccentricity/major/minor/lat/lon/range) + campi di
  provenienza B2A: `event_id`, `dwd_event_id`, `radar_site`, `label_source`, `label_level`
  (`L0`), `label_semantics` (proximity to DWD point, NOT rotation measured),
  `label_timestamp_utc`, `source`. Chiave evento `dwd-<site>-<UTC>-<loc6>`.
  B2A: 19 celle / 2 eventi / 2 positive (`dwd-isn-20261231T124500Z-e48338`,
  `dwd-eis-20261231T125000Z-d89a54`), 20 file ODIM scaricati per evento (poi scartati: solo
  celle/manifest restano in Git).
- `events/manifests/*.json`: manifest compatto per evento (file scaricati con sha256/byte,
  scan_summary DBZH/VRADH: elevazioni, NI, valid_fraction, range valori, geometria; regola
  etichetta; stato). I manifest per-osservazione completi sono in `archive.py` e stanno fuori Git.
- `recorder_state.json`: `last_meso_file`, `processed_events` (chiavi `dwd-...`), `failed_events`,
  `event_attempts`, `file_attempts`, `failed_files`, `last_run` (contatori e timestamp). Un
  errore transitorio non viene marcato risolto e non fa avanzare `last_meso_file`; dopo
  `--max-attempts` finisce in `failed_*` con log in `recorder_errors.jsonl`.
- `meso_xml/YYYY/MM/`: XML DWD originali non vuoti (e malformati) conservati byte-identici;
  gli XML vuoti validi (173 B) sono solo contati. Fonte: DWD Open Data, CC BY 4.0.
- `recorder_errors.jsonl` (se presente): log append-only degli errori di fetch/parse/process.
- I volumi HDF5 grezzi (DBZH/VRADH) NON vengono committati: vedi `docs/MOTORE_B_RADAR_ARCHIVE.md`.


## Revival (2027-01-01)

- \labels/YYYY-MM.jsonl\: weak label L0 per cella (ontologia v1, 9 classi, evidenze) da Doppler reale + DBZH; validate con \labels.validate_label_record\.
- \eatures/doppler_cells_YYYY-MM.jsonl\: misure Doppler per cella (bassa elevazione + elevazioni per coerenza verticale) e flag a quantile.
- \calibration/scans_YYYY-MM.jsonl\ + \calibration/doppler_calibration_v1.json\: distribuzioni osservate dei quantili (nessuna soglia universale fissa).
- \independent_events.json\: eventi indipendenti (regola provvisoria 20 km / 30 min) su tutti gli XML conservati.
- \	racks/tracks_latest.json\: tracking base delle celle DBZH (parametri operativi dichiarati).
- \datasets/\: nuovi dataset versionati (non sovrascrivono i precedenti).
- I volumi HDF5 grezzi non sono qui: branch orphan \structure-archive\ (retention 7 giorni) via \engines/structure_ml/archive_branch.py\.
