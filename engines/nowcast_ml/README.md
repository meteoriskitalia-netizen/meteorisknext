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
