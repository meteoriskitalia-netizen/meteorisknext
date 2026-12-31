# data/datasets — cinque insiemi separati (Fase 2)

| Insieme | Contenuto | File |
| :--- | :--- | :--- |
| `SEED_DATASET` | seed storico congelato (SRI reale, pre-Fase 2, senza VALID; solo esperimenti) | `SEED_DATASET/manifest.json` (puntatore ai file seed esistenti, non copiati) |
| `REAL_RADAR_TRAIN` | osservazioni SRI reali, split evento/giorno | `real_radar/REAL_RADAR_TRAIN.npz` |
| `REAL_RADAR_VALIDATION` | eventi/giorni reali separati dal training | `real_radar/REAL_RADAR_VALIDATION.npz` |
| `REAL_RADAR_TEST` | eventi/giorni reali indipendenti | `real_radar/REAL_RADAR_TEST.npz` |
| `LIVE_SHADOW` | previsioni real-time verificate a posteriori (0 in Fase 2) | `LIVE_SHADOW/manifest.json` |

Dettagli, provenienza, conteggi per lead, giorni e leakage check: `real_radar/manifest.json`.
Nessun training eseguito in Fase 2. Rigenerabile con:
`python pipelines/build_real_radar_datasets.py --frames-dir <cache_o_archivio>`
