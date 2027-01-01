# REAL_RADAR_FULL — full territory (land + sea), all 5-min SRI frames

Nuovo dataset descritto da `manifest.json` (nessun frame su `main`; nessun
sovrascrittura di `REAL_RADAR_{TRAIN,VALIDATION,TEST}` né del seed).

- **Griglia**: `data/nowcast_ml/full_grid.npz` — 6.600 tile 16×16 km (88×75)
  sull'intera griglia SRI 1400×1200 (1.680.000 km²: 304.935 px terra +
  1.375.065 px mare). I pixel fuori copertura radar restano `valid=False`
  (mancante, mai zero).
- **Frame**: TUTTI gli slot SRI DPC da 5 minuti (fino a 288/giorno) per 83
  giorni: 81 giorni dello split `REAL_RADAR` (2026-05-21 → 2026-12-16:
  train 53 / val 12 / test 16, 0 giorni condivisi) + 2 giorni extra
  (2026-12-30/31, coperti da RainViewer). Totale **23.903 frame** su 23.904
  attesi (unico slot mancante: 2026-11-25 00:25Z non pubblicato dalla fonte,
  `missing`).
- **Issue**: ogni slot T con T−10, T−5, T presenti e almeno un target
  T+5..T+60 presente (stesso giorno UTC): **23.652 issue** (train 15.105,
  val 3.417, test 4.560, extra 570). `tile_samples` = 23.652 × 6.600 =
  **156.103.200**; target mancanti `LEAD_OBSERVED=0` (esclusi, mai zero).
- **Storage**: shard giornalieri `full/YYYY-MM-DD.npz` sul branch orphan
  `radar-archive` (q uint8 + valid packbits + slot_ms): **674.324.005 B**
  (~674 MB; 9,72 GB di TIFF sorgente). Materializzare i tile sarebbe
  ~1,24 TB: il training streamma dagli shard (mai su main).
- **Contesto esterno**: RainViewer attivo con i frame osservati archiviati
  (max 600 s, mai nowcast) su 348 issue: 2026-12-31 tutte le 285 issue
  (record 00:00–23:50Z), 2026-12-30 63 issue (dalle 18:40Z); maschera 0
  altrove (nessuno storico RainViewer per mag–dic). NWP maschera 0.
- **Nessun leakage**: feature solo da T−10/T−5/T (più contesto statico e RV
  osservato ≤ T); selezione tile uniforme casuale, indipendente dal target.

Costruzione: `pipelines/build_real_radar_full.py` (manifest) e
`pipelines/build_full_grid.py` (griglia). Training/valutazione:
`engines/nowcast_ml/full_territory.py`, `engines/nowcast_ml/full_store.py`,
`docs/FULL_TERRITORY.md`.
