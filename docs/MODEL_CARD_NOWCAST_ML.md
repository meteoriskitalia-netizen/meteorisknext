# Model Card — Engine A `nowcast_ml` (NOWCAST_ML)

**Generato:** 2026-12-31 (Fase 1, valori misurati sullo snapshot `main@7759431e` + modifiche Fase 1)
**Stato:** sperimentale, `active: false` in MeteoRisk-Light-v2 (nessuna attivazione automatica)
**Codice:** `engines/nowcast_ml/` · **Dati:** `data/nowcast_ml/` · **Metriche:** `metrics/nowcast_ml*`

## Identità e architettura

| Campo | Legacy +5 | Multi-lead (+5…+60) |
| :--- | :--- | :--- |
| Nome / versione | `nowcast_ml-20261231T110149Z` | `nowcast_ml_multi-20261231T110156Z` |
| Architettura | MLP residuale 786→48 ReLU→32 ReLU→256 lineare, skip persistenza, clip [0,1] | MLP residuale **843→48 ReLU→32 ReLU→3072** lineare (12 lead × 256), skip persistenza, clip [0,1] |
| Parametri | 47.792 | **143.456** |
| Input | 3 frame 16×16 q/255 (768) + 18 RainViewer (786) | 3 frame radar 768 + attività 6 + RV 18+1 mask + orografia 6 + tempo ciclico 4 + **NWP 20 valori + 20 maschere** = **843** |
| Lead | +5 min | **12 lead diretti +5, +10, …, +60 min** |
| Loss / ottimizzatore | MSE (q/255)²; Adam lr 1e-3, batch 64, wd 1e-5, grad clip 5 | MSE pesata per lead (1,0→1,25); `pixel_alpha` **0 nel workflow** (default codice 1,0; `pixel_alpha_strong` = 0,0 nel checkpoint); Adam lr 1e-3, batch 32, 25 epoche/run |
| Checkpoint | `models/nowcast_ml/latest.npz` (179.793 B, sha256 `85a2d8fded95b9ffe4f84502803ac4caa1ed92279329afab4e1260566359c8da`) | `models/nowcast_ml/multilead.npz` (535.643 B, sha256 `f6e6ebd60391460fcacc62000188c42af35b5c86cf66cade21c21c983854e7b2`) |
| Warm start | da `latest.npz` | da `multilead.npz` precedente, altrimenti +5 legacy (`init_from_legacy`) |
| Guardia checkpoint (Fase 1) | archivio immutabile + non-regressione su stessi campioni val | idem (`checkpoint_guard.py`) |

## Dati (misurati)

- **Seed multi-lead congelato:** `data/nowcast_ml/seed_multilead.npz` 1.240.147 B, X (2430, 3, 16, 16), Y (2430, 12, 16, 16), CTX (2430, 69); **81 giorni** (21 mag–16 dic 2026), 3 issue/giorno 10:45/10:50/10:55 UTC, split cronologico **1.950 train (65 gg) / 480 val (16 gg: 1–16 dic)**; 1.326 tile distinti; **1.270 coppie (52,3%) tutte-zero**; secondo l'audit 245 coppie identiche compaiono in train e val. **Nessun test set.**
- **Seed legacy congelato:** `data/nowcast_ml/seed_patches.npz` 571.890 B, X (1458, 3, 16, 16), split 1.170 train / 288 val, 81 giorni; selezione top-6 blocchi sul frame target (audit P1). RV zeri nel seed.
- **NWP storico:** `data/nowcast_ml/nwp/nwp_context.npz` 18.399 B, **53 istanti orari × 6 punti** (`POINTS`, IDW k=4); copertura archivio 28 giorni (17 nov–16 dic + 24–30 dic). Il CTX del seed congelato ha maschera NWP = 1 su tutti i 2.430 campioni (20/20 campi) a causa del vecchio clamp; **58/81 giorni usano il vettore del 17/11/2026** (audit P3). Non riscritto: dichiarato.
- **Griglia Italia:** `data/nowcast_ml/italia_grid.npz` 87.935 B, **2.610 tile** 16×16 km (stride 12 km), **304.935 pixel di terra**.
- **Live multi-lead:** `data/nowcast_ml/live_multilead/2026-12.jsonl` (79 campioni al 31/12), retention 30 giorni; selezione tile top-target nel codice precedente (corretta in avanti in Fase 1).
- **RainViewer:** 0/2430 campioni seed e 0/79 live multi-lead con mask 1 (nessuna copertura storica); 108 frame `kind=past` nell'archivio.
- **Validità radar:** il 6,51% dei pixel X/Y del seed (≈556.000 pixel-campo su 8,53 M) è invalido ma codificato q=0 senza maschera (audit P4). Il builder v2 (`seed_multilead_v2.npz`, non ancora generato) salva `VALID`.

## Metriche misurate (snapshot, senza riaddestrare)

- **Legacy +5, val seed 288 patch / 16 gg:** MSE 247,51 vs persistenza 290,57 q² → skill **+14,82%**; MAE 8,607 vs 8,215 q (**−4,8% peggiore**); ΔMSE bootstrap per giorno (q²) ci90 [3,24; 95,79]. Gate pre-registrato legacy: **passed** (n≥100, skill≥2%, ci90>0) — resta storico, non prova generalizzazione (val target-selected, solo dicembre, nessun test).
- **Multi-lead, val seed 480 patch / 16 gg:** MSE media lead 518,80 vs persistenza 482,29 q² → skill **−7,57%**; +5: −2,77% (89,31 vs 86,91), +60: −15,21% (893,90 vs 775,92). Traiettoria checkpoint 00:58 +10,73% → 01:18 +2,46% → 04:35 −2,67% → 11:01 −7,57%. MAE/CSI/FSS: calcolati dal nuovo `evaluate_patches` (non presenti nei JSON storici).
- **Italia (`metrics/nowcast_ml_italia.json`):** val/all81/prod/live generati il 2026-12-31T01:17Z dal modello **`nowcast_ml_multi-20261231T005837Z`** (non il corrente `110156Z`): i periodi sono marcati `stale: true` nei nuovi output; `--recompute-stale` azzera lo stato e rivaluta i giorni richiesti col modello corrente. `nwp_coverage` dichiarava 7/65 train ma il CTX committato ha mask 1 ovunque; ora la copertura usa `nwp_mask_mean` reale.
- **Bootstrap:** il vecchio JSON multi-lead pubblicava CI in q² moltiplicati per 255² (×65.025); codice corretto: `delta_mse_q = MSE_p − MSE_m` in q². I JSON storici NON sono stati riscritti (dichiarati affetti).
- **Baseline:** persistenza implementata correttamente (`X[:, N-1]` ripetuto a tutti i lead, stessi campioni/pixel/unità); rollout ricorsivo del legacy +5 come baseline aggiuntiva. Advezione/optical flow: non implementati (aperti).

## Gate

- **Legacy Engine A (pre-registrato, invariato):** n≥100, skill≥2%, ci90(ΔMSE)>0. Ora riporta anche diagnostica MAE/CSI/POD/FAR/FSS (non altera il pass).
- **Motore B (pre-registrato, invariato):** ≥2 fold con ≥10 positivi, AUC e PR-AUC > `max_dbz`, ECE≤0,10. Non superato (6 eventi/6 positivi, AUC 0,7745 vs 0,8284).
- **Multi-lead:** **nessun gate pre-registrato**; `verify_gate.py` lo riporta in `nowcast_ml_multilead` come **solo diagnostica** (`gate_evaluated: false`, `passed: null`). Definire soglie è una decisione scientifica, non presa qui.
- **Non-regressione checkpoint (nuova, dichiarata):** un candidato viene promosso solo se la sua MSE di validazione (media lead per multi-lead; singola per legacy) sugli **stessi** campioni di validazione è ≤ quella del checkpoint corrente; altrimenti il checkpoint corrente resta intatto e il candidato resta archiviato. Non modifica le soglie dei gate esistenti.

## Limitazioni dichiarate (aperte)

- Nessun test set indipendente, nessun evento etichettato, val solo 16 giorni di dicembre alle 10:45–10:55 UTC; 137 tile condivisi train/val; duplicati tutti-zero (245 cross-split secondo audit).
- Seed storico: NWP clampato (17/11), maschera validità assente, selezione tile sul target (4 attivi+6 casuali), 1.270 coppie tutte-zero; non riscritto (i builder v2 correggono solo in avanti).
- Unit`à`: metriche in q² (q = quantizzazione log1p di mm/h), non in mm/h; conversione Marshall–Palmer approssimata per VMI legacy; SRI vs VMI mescolati nel legacy live.
- Architettura MLP senza condivisione spaziale/convoluzioni: limite noto, nessun cambio architetturale in Fase 1.
- RainViewer non coperto nel seed; ablation non verificabile oggi. Advezione/optical flow/FSS nei report Italia non implementati (FSS ora in `evaluate_patches`).
- Il multi-lead non ha gate; le metriche Italia storiche sono ferme al modello 00:58. I file esistenti `models/nowcast_ml/multilead.json` e `metrics/nowcast_ml_multilead/latest.json` (snapshot del checkpoint `110156Z`) contengono ancora note/valori storici (es. una nota con numero di punti NWP errato, 12 invece di 6, e CI bootstrap ×65025): sono lasciati intatti come artefatti storici e dichiarati affetti; i valori reali sono in questo documento, in `docs/LEARNING_ENGINE.md` §3.5/§8 e nel codice.

## Riproducibilità / rollback

- Test suite: `tests/` (pytest) eseguita da `.github/workflows/tests.yml` e prima dei commit di training; nessun training nuovo eseguito in Fase 1.
- Checkpoint immutabili: `models/nowcast_ml/checkpoints/<family>/<version>.npz`; log promozioni `models/nowcast_ml/promotions.jsonl`; rollback con `checkpoint_guard.rollback_checkpoint(path_corrente, path_archiviato)`.
- Documento di dettaglio: `docs/LEARNING_ENGINE.md` §8; report Fase 1 in `work_mnext_fase1/REPORT.md` (fuori repo).
