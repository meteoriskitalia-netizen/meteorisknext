# Engine A — `nowcast_ml`

**Cosa è**: rete neurale auto-supervisionata che impara a prevedere il patch radar successivo
(+5 min) da 3 frame DPC 1 km + 18 feature di contesto RainViewer. È un modello appreso
(47.792 parametri, pesi float32 in `models/nowcast_ml/latest.npz`), non una regressione su
soglie né uno storico obbligatorio: cold start supportato, warm start dal seed/live preferito.

- **Input**: 3 patch 16×16 px a 1 km (16×16 km), passo 5 min, quantizzati uint8
  (`q = round(255·log1p(R)/log1p(100))`, R mm/h; VMI dBZ→mm/h con Marshall–Palmer
  `Z=200 R^1.6`, approssimazione dichiarata) + 18 feature RainViewer normalizzate in ~[0,1].
- **Modello**: MLP 786→48 ReLU→32 ReLU→256 lineare con **skip di persistenza** e clip [0,1];
  loss MSE; Adam (lr 1e-3, batch 64, weight decay 1e-5, grad clip 5). Pesi `.npz` (~180 KB).
- **Dati**: `data/nowcast_ml/seed_patches.npz` (1.458 patch da 81 giorni di cache SRI 1 km;
  1.170 train / 288 val su 16 giorni) + `data/nowcast_ml/live/YYYY-MM.jsonl` (lotti live DPC
  VMI, dedup per timestamp, ~3 KB per lotto). Rigenerazione seed:
  `python pipelines/build_nowcast_seed.py --sri-cache <dir>`.
- **Training** (`train.py`): se esiste `models/nowcast_ml/latest.npz` → warm start e update
  incrementale su tutti i lotti live + 512 patch di replay dal seed; altrimenti cold start
  (init deterministica, 12-18 epoche seed). Se mancano seed e live → `not_trainable`, nessun gate.
  Ogni run (6 h) prova a scaricare gli ultimi 4 frame VMI pubblici DPC
  (`radar-api.protezionecivile.it`); se la rete/API fallisce logga e continua con i dati già presenti.
- **Inferenza** (`infer.py`): ultimi 3 frame VMI, top-4 blocchi attivi, contesto RainViewer,
  output `predictions/nowcast_ml/latest.json` (q, mm/h approssimati, persistenza, `active:false`).
- **Gate A** (`src/verify_gate.py`): n_val ≥ 100; skill MSE vs persistenza ≥ +2%; IC90
  inferiore > 0 del ΔMSE bootstrap per giorno (5.000, seed 20261230). Superarlo = candidato
  revisionabile, mai attivazione automatica.
- **Stato**: `shadow_candidate`, `active:false`; validazione seed 288 patch: MSE 250,67 vs
  persistenza 290,57 q², skill +13,7% (16 giorni invernali). Vedi `docs/LEARNING_ENGINE.md`.
- **Teacher esterno IRENE** (`it4lia/irene`, ~735 MiB, richiede torch/GPU): solo opzione
  documentata, non usata su runner CPU e non bloccante.
- **Comandi**:
  ```bash
  python -m engines.nowcast_ml.train --root . --epochs-seed 12 --epochs-incremental 4
  python -m engines.nowcast_ml.train --root . --offline      # solo seed/live già salvati
  python -m engines.nowcast_ml.infer --root .
  ```

## Multi-lead (+5…+60 min) e contesto NWP

`engines/nowcast_ml/multilead.py` estende la stessa famiglia (MLP numpy residuale, skip di persistenza, clip [0,1]) a **12 lead diretti** (+5…+60) con input arricchiti (`features.py`, 843 dim):
- 3 frame radar 16×16 q/255 (768) + attività per frame (media/max q, 6);
- contesto RainViewer 18+1 maschera (storico: maschera 0, nessuna copertura storica);
- orografia statica 6 feature dai tile Italia (DEM SRTM 0,02°, `data/nowcast_ml/italia_grid.npz`);
- tempo ciclico 4 (ora UTC, giorno dell'anno);
- **contesto NWP 20 campi + 20 maschere per campo** (`nwp.py`): vento 10 m/925/850/700 u,v, RH850/700, T850/500, geopotenziali 850/700, CAPE, CIN, LI, freezing level, precipitation_probability, PWAT. Fonti: archivio storico Open-Meteo historical-forecast-api (6 punti Italia, IDW sui tile, `data/nowcast_ml/nwp/nwp_context.npz`, solo le ore valutate) e, per il live, `MeteoRisk-Light-v2 data/latest/meteorisk-points.json` (306 punti) / fetch storico del giorno. I giorni senza NWP hanno maschera 0 (cold start accettato); lo storico completo NWP non esiste e si accumula da ora.

Training continuo: `train_multilead.py` (warm-start da `models/nowcast_ml/multilead.npz` o dal +5 legacy, replay `data/nowcast_ml/seed_multilead.npz` 81 giorni/2430 patch + live `data/nowcast_ml/live_multilead/*.jsonl`, retention 30 giorni, split cronologico 65 train / 16 val tenuti fuori). Valutazione nazionale: `eval_italia.py` (griglia 2.610 tile 16 km passo 12 km su 304.935 px di terra italiana; MSE/skill per lead e giorno, CSI/POD/FAR 0,5/2/5 mm/h, confronto con serie ufficiale v2 `nowcast_verification.json`). Output: `metrics/nowcast_ml_italia.json`, `predictions/nowcast_ml/italia_case.json`. Workflow: `eval-nowcast-ml.yml` (giornaliero) e `train-nowcast.yml` (ogni 6 h). Modello sempre `active:false`.

## Fase 1 — note di correttezza (2026-12-31)

- **Unita' e metriche:** `evaluate_patches` calcola per lead MSE (q^2), skill, bootstrap per giorno e per evento in q^2 (rimosso il doppio scaling x255^2), MAE, bias, CSI/POD/FAR (0,5/2/5 mm/h) e FSS (1/5/10/20 px); accetta `patches_valid`/`y_valid` e esclude i pixel invalidi (mai zero).
- **NWP:** `nwp.features_at` e' causale (solo ora <= issue entro 3 h, altrimenti maschera 0; niente clamp al primo/ultimo record, niente ora futura). `POINTS` = 6 punti (non 12).
- **Validita' radar:** i builder v2 salvano `VALID`; `train_epochs(valid_out=...)` esclude i pixel invalidi dalla loss. I dataset v1 esistenti restano senza maschera (dichiarato in `data/nowcast_ml/README.md`).
- **Checkpoint:** `checkpoint_guard.py` archivia ogni candidato in `models/nowcast_ml/checkpoints/<family>/<version>.npz`, promuove solo se la MSE di validazione sugli stessi campioni non peggiora, non tocca il checkpoint corrente se rifiutato; rollback con `rollback_checkpoint`.
- **Campionamento:** `dpc.fetch_live_batch` e `eval_italia.record_live_issue` non guardano piu' il frame target; i builder hanno `--sampling uniform_no_target` (multi-lead, default) e `--selection last_input` (legacy, default).
- **Split/dedup (nuovi dataset):** `dataset_splits.py` (`dedupe_indices`, `chronological_event_split`, `find_cross_split_leakage`, `bootstrap_delta_by_event`); builder multi-lead v2 default `--split-mode event_chrono` (0=train,1=val,2=test,3=purged). Seed esistenti non ripartiti.
- **Test:** `python -m pytest tests -q` (cartella `tests/`, CI `.github/workflows/tests.yml`).