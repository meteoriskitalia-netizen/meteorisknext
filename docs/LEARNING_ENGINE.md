# Motori di apprendimento Meteorisk — design, protocollo, gate ed esiti

**Repo:** `meteoriskitalia-netizen/meteorisknext` · **Data:** 2026-12-30 (aggiornato 2026-12-31, Fase 1) · **Stato:** due motori ML reali in `shadow`, nessuno attivo in MeteoRisk-Light-v2.

> **Weather data by RainViewer — https://www.rainviewer.com/** (attribuzione obbligatoria; uso di ricerca non commerciale).

## 1. Principi

1. **Si parte senza storico.** I motori possono iniziare da pesi casuali deterministici e dal primo dato che il recorder produce. Lo storico si costruisce *da* questo processo.
2. **Warm start è la modalità preferita.** Se esiste un corpus/cache locale o un checkpoint precedente, il training riparte da lì: seed compatti nel repo, cache pesanti restano fuori (script per rigenerarli) e i pesi sono aggiornati incrementalmente.
3. **Machine learning vero.** I parametri sono appresi da dati con loss e gradienti (Engine A: MLP residuale numpy + Adam, 47.792 parametri; Engine B: logistic L2 + MLP a 1 hidden layer + Teacher cold). Niente soglie spacciate per modello: le soglie restano baseline obbligatori di confronto.
4. **Nessuna attivazione automatica.** `active` è sempre `false`. I gate sono pre-registrati in `src/verify_gate.py`; superarli rende un modello revisionabile, non lo porta in produzione. L'eventuale lettura da v2 sarà un passo esplicito, versionato e reversibile con fallback `raw`.
5. **Nessun leakage.** Engine A: split per giorno (ultimi 20% di giorni del seed in validazione, mai usati in training, standardizzazione/early stop solo sul train). Engine B: leave-one-event-out, standardizzazione dentro ogni fold; mai split casuale di frame.
6. **Onestà dei numeri.** Ogni metrica pubblicata ha n, giorni/eventi, baseline e limiti dichiarati. Dove i dati non bastano si scrive «non addestrabile» o «demo di pipeline».

## 2. Architettura del repo

```text
Recorder RainViewer (10 min) ──► data/rainviewer/YYYY-MM-DD.jsonl ─┐
                                                                   ├─► Engine A nowcast_ml
DPC VMI pubblico (dentro train-nowcast, 6 h) ─► data/nowcast_ml/live/YYYY-MM.jsonl
data/nowcast_ml/seed_patches.npz (seed compatto 1 km) ─────────────┘
        │ warm-start + replay + live
        ▼
models/nowcast_ml/latest.npz + latest.json ─► metrics/nowcast_ml/ + predictions/nowcast_ml/

DWD mesocyclones + sweep_vol_z/v (recorder DWD, giornaliero) ─► data/structure_ml/events/*.jsonl
data/structure_ml/seed_cells_108.json (seed da prototipo) ──► Engine B structure_ml
        │ Student 2D (logistic + MLP), Teacher cold, warm-start
        ▼
models/structure_ml/{student,teacher}_latest.json + manifest.json ─► metrics/structure_ml/

metrics/gate.json + metrics/latest.json (src/verify_gate.py, src/summarize.py)
```

Workflow: `.github/workflows/recorder.yml` (`*/10 * * * *`), `train-nowcast.yml` (`0 */6 * * *`), `train-structure.yml` (`0 4 * * *`), tutti con `workflow_dispatch`, `permissions: contents: write`, concurrency dedicata, commit/push con rebase e retry; solo `GITHUB_TOKEN` implicito, nessun segreto.

## 3. Engine A — `nowcast_ml` (auto-supervisione, online)

### 3.1 Compito e dati

- **Unità**: patch 16×16 px = **16×16 km a 1 km** sul mosaico DPC (1400×1200).
- **Ingressi**: 3 frame passati a 5 min (`t−15, t−10, t−5`) quantizzati + 18 feature di contesto RainViewer disponibili all'ultimo frame di input (`t−5`).
- **Target**: frame successivo `t` (lead **+5 min**), appreso in auto-supervisione (nessuna etichetta esterna).
- **Rappresentazione**: `R` mm/h (SRI) oppure `dBZ→mm/h` con Marshall–Palmer `Z=200 R^1.6` (approssimazione dichiarata per VMI), `q = round(255·log1p(clip(R,0,100))/log1p(100))` uint8; `0` = nessun eco/nodata. Il modello opera su `q/255`.
- **Seed compatto**: `data/nowcast_ml/seed_patches.npz` (572 KB) da `work_enscal/cache/sri1km_*.npz` (81 giorni, 10 frame/giorno): 243 sequenze a 4 frame consecutivi da 5 min, top-6 blocchi attivi per sequenza → **1.458 patch** (1.170 train / 288 val, 16 giorni di validazione: 1–16 dicembre 2026). RV = zeri nel seed (nessuna copertura RainViewer storica).
- **Corpus completo non committato**: si rigenera con `python pipelines/build_nowcast_seed.py --sri-cache <dir>`; nel workspace restano `work_evostau/cache` (2 km, 47 giorni), `work_enscal/cache` (1 km, 81 giorni), `work_learn_pilot` (5.884 campioni tabellari), `nowcast-archive` (7 giorni). IRENE HF (`it4lia/irene`, ~735 MiB, torch/GPU) è solo opzione documentata, non usata.

### 3.2 Modello e training

- **Architettura**: input 786 → Dense 48 ReLU → Dense 32 ReLU → Dense 256 lineare (delta) + **skip di persistenza** (ultimo frame di input), clip `[0,1]`. Con pesi iniziali piccoli il modello non addestrato coincide con la persistenza; impara correzioni di crescita/decadimento/movimento. 47.792 parametri float32 (checkpoint `.npz` ~180 KB).
- **Loss**: MSE sul patch normalizzato. **Ottimizzatore**: Adam (lr 1e-3, batch 64, weight decay 1e-5, grad clip 5).
- **Cold start**: senza checkpoint, init He deterministica (seed 20261230), 18 epoche sul seed train (default 12, usato 18 nel commit iniziale) + 3 epoche di integrazione live se presente. Se non ci sono né seed né live → `not_trainable` (nessun gate).
- **Warm start**: se `models/nowcast_ml/latest.npz` esiste, si riparte da quei pesi; ogni run (6 h) scarica gli ultimi 4 frame VMI DPC, estrae fino a 4 patch attive, allega il contesto RainViewer e appende il lotto a `data/nowcast_ml/live/YYYY-MM.jsonl` (dedup per `target_time_ms`); poi addestra 4 epoche su tutti i lotti live + 512 patch di replay dal seed train. Il costo misurato locale è ~7 s per run.
- **Inferenza**: `python -m engines.nowcast_ml.infer` prende gli ultimi 3 frame VMI, sceglie i 4 blocchi più attivi e scrive `predictions/nowcast_ml/latest.json` (valori in q, mm/h approssimati, confronto persistenza, `active:false`).

### 3.3 Gate Engine A (pre-registrato)

Su validazione seed trattenuta (mai usata in training):
1. `n ≥ 100` patch;
2. skill relativo MSE vs persistenza `1 − MSE_model/MSE_persist ≥ +2%`;
3. IC90 inferiore > 0 del ΔMSE = MSE_persist − MSE_model, bootstrap appaiato **per giorno** (5.000 ricampionamenti, seed 20261230).

### 3.4 Esito commit iniziale

`models/nowcast_ml/latest.npz` (pesi reali, 180 KB), `nowcast_ml-20261230T213122Z`, stato `shadow_candidate`, `active:false`:
- cold start 18 epoche sul seed train: loss 0,008262 → 0,006263;
- warm start + 3 epoche su 4 live + 512 replay: loss 0,006020 → 0,005587;
- validazione seed (288 patch, 16 giorni): MSE modello **250,67** vs persistenza **290,57** q², skill **+13,73%**, MAE 8,63 vs 8,22, ΔMSE 39,90 q² IC90 [3,66; 85,74], IC95 [−0,19; 95,32] (bootstrap per giorno);
- gate: **passed** (tutti e 4 i check). Resta `shadow_candidate`: il campione di validazione è invernale e piccolo (16 giorni), il MAE è leggermente peggiore della persistenza (il modello riduce gli errori grandi, non quelli piccoli) e non c'è ancora validazione live plurisettimanale;
- lotto live 2026-12-30 (4 patch, 1 giorno): skill vs persistenza +7,3% col checkpoint precedente → +9,3% dopo l'update (diagnostica, non test indipendente).

## 4. Engine B — `structure_ml` (Doppler europeo → riflettività 2D)

### 4.1 Dati e label

- **Fonti verificate** (dettaglio in `work_euro_tracker/REPORT.md`): DWD Open Data `mesocyclones` XML + volumi `sweep_vol_z` (DBZH) / `sweep_vol_v` (VRADH), 17 siti, 5 min, **48 h**; EUMETNET OPERA ORD via MeteoGate/S3 `openradar-24h`, 123 piattaforme con Doppler, **24 h rolling**, 0 siti italiani. ORD è il prossimo recorder; oggi è implementato DWD.
- **Celle candidate**: composito di colonna DBZH su griglia 0,5 km, soglia ≥35 dBZ, area ≥3 km²; 12 feature 2D: `log_area, maxZ, meanZ, p95Z, log1p_a45, frac45, grad95, texture, compactness, eccentricity, log_major, range_km`.
- **Label**: positività operativa DWD se la cella è la più vicina all'evento mesociclone entro 5 km; altrimenti 0. Nel seed: 6 eventi (29–30/12/2026, tutti `meso_intensity` 1) → **108 celle, 6 positive** (una per evento). Seed: `data/structure_ml/seed_cells_108.json`.
- **Recorder DWD** (`engines/structure_ml/recorder.py`): listing `mesocyclones/` → XML nuovi rispetto a `data/structure_ml/recorder_state.json` → per ogni nuovo evento (max 2/run) scarica il gruppo di volumi `z`/`v` nella finestra [t−8 min, t+45 s], decodifica ODIM (h5py) ed estrae le celle (stesso codice del prototipo verificato). Output in `data/structure_ml/events/YYYY-MM.jsonl`. Primo run: inizializza il baseline allo snapshot corrente (il seed copre le 48 h attuali). Testato il decoder ODIM su un evento in cache (20 celle, 1 positiva); il download di un evento nuovo non è ancora stato esercitato in produzione.

### 4.2 Modelli

- **Teacher Doppler** (`teacher_latest.json`): MLP previsto su patch Doppler grezze (VRADH/DBZH, 32×32) per `p_rot`; stato attuale `cold_waiting_for_doppler_patches`, `trained:false`, init casuale deterministico (seed 20261230), nessun peso serializzato. Il training parte automaticamente quando esiste `data/structure_ml/teacher_samples.npz` (X, y).
- **Student 2D** (`student_latest.json`): logistic regression L2 (`λ=5`, Newton, bias non penalizzato) + MLP 1 hidden layer (8 unità, tanh, Adam 80 epoche, lr 0,03, 12 feature standardizzate) addestrati sulle celle 2D. Warm-start dai pesi dello checkpoint precedente per il modello finale; valutazione LOEO sempre rifatta da zero per fold (nessun leakage). Stato `learned_shadow`, `active:false`, etichetta «indizio appreso da Doppler europeo — NON rotazione misurata».

### 4.3 Gate Engine B (pre-registrato, da `ARCHITETTURA_STRUTTURE_ML.md`)

1. ≥2 fold walk-forward/LOEO con ≥10 positivi ciascuno;
2. ROC-AUC del miglior candidato > baseline obbligatorio `max_dbz`;
3. PR-AUC > baseline `max_dbz`;
4. ECE (5 bin) ≤ 0,10 (altrimenti nessuna probabilità pubblicabile, solo banda).

### 4.4 Esito commit iniziale

LOEO, 6 fold (1 positivo per fold), 108 celle, 6 positive:
- logistic L2: ROC-AUC **0,7745**, PR-AUC 0,1474, Brier 0,049, ECE 0,047 (coerente col pilota 0,773);
- MLP: ROC-AUC 0,5163, PR-AUC 0,0700, ECE 0,095;
- baseline `max_dbz`: ROC-AUC **0,8284**, PR-AUC 0,2944;
- gate: **non superato** (fold con ≥10 positivi: 0; AUC e PR-AUC sotto `max_dbz`; ECE ok). Resta `learned_shadow`; con questi numeri il modello appreso non aggiunge valore al baseline.

## 3.5 Engine A multi-lead (+5…+60 min, misurato 2026-12-31)

- **Architettura:** MLP residuale numpy **843→48 ReLU→32 ReLU→3072** (12 lead × 256), skip di persistenza, clip [0,1]; **143.456 parametri**; checkpoint `models/nowcast_ml/multilead.npz` 535.643 B (sha256 `f6e6ebd60391…4e7b2`). Input 843 = 768 radar (3×16×16) + 6 attività + 18 RV + 1 mask RV + 6 orografia + 4 tempo ciclico + 20 NWP + 20 maschere NWP.
- **Dati:** `data/nowcast_ml/seed_multilead.npz` 1.240.147 B: **2.430 campioni / 81 giorni** (21 mag–16 dic 2026), 3 issue/giorno (10:45/10:50/10:55 UTC), 12 lead +5…+60; split cronologico 1.950 train (65 gg) / 480 val (16 gg, 1–16 dic); nessun test set; 1.270/2.430 coppie tutte-zero. NWP `nwp_context.npz` 53 istanti × **6 punti** (`nwp.POINTS`; non 12) IDW k=4. Italia: `italia_grid.npz` 2.610 tile, 304.935 px di terra.
- **Training (`train_multilead.py`):** warm-start da `multilead.npz` o dal legacy +5; replay seed train + live `live_multilead` (retention 30 gg); 25 epoche, lr 0,001, batch 32; **`--pixel-alpha 0` nel workflow** (`pixel_alpha_strong=0.0` nel checkpoint; il default del codice `DEFAULT_PIXEL_ALPHA` è 1,0 — il commento "enfasi echo forti" vale solo col default, non col workflow). Con la Fase 1 il candidato è promosso solo se non peggiora la MSE di validazione sugli stessi campioni del checkpoint corrente (archivio immutabile in `models/nowcast_ml/checkpoints/multilead/`).
- **Valutazione (`multilead.evaluate_patches`):** per lead MSE (q²), skill vs persistenza, bootstrap giornaliero in q² (il fattore ×255² è stato rimosso in Fase 1), bootstrap a blocchi per evento, MAE/bias/CSI/POD/FAR (soglie 0,5/2/5 mm/h) e FSS (scale 1/5/10/20 px); maschere di validità opzionali che escludono i pixel invalidi.
- **Metriche correnti (checkpoint `nowcast_ml_multi-20261231T110156Z`, val 480 patch/16 gg):** MSE media lead 518,80 vs persistenza 482,29 q² → **skill −7,57%** (+5: −2,77%; +60: −15,21%). Traiettoria: +10,73% (00:58) → +2,46% (01:18) → −2,67% (04:35) → −7,57% (11:01). **Nessun gate multi-lead pre-registrato:** `verify_gate.py` lo riporta come diagnostica (`gate_evaluated: false`).
- **Italia (`eval_italia.py`, `metrics/nowcast_ml_italia.json`):** val/all81/prod/live esistenti sono ferme al modello **`nowcast_ml_multi-20261231T005837Z`** (eval 01:17Z); i nuovi output marcano `stale: true` e `state_freshness`; `--recompute-stale` azzera lo stato e rivaluta i giorni richiesti col checkpoint corrente (`resolve_checkpoint` dichiara versione/sha e segnala mismatch con `models/nowcast_ml/multilead.json`). I pixel invalidi sono esclusi da MSE/soglie/conteggi; i record legacy senza maschera restano affetti.
- **Limiti:** val solo dicembre 10:45–55 UTC, 137 tile condivisi train/val, 245 duplicati identici cross-split (tutti-zero), nessun test/evento; NWP del seed storico clampato al 17/11 (58/81 gg con maschera 1) e campionamento tile sul target (4 attivi+6 casuali): il seed esistente NON è riscritto (vedi §8). Dettaglio in `docs/MODEL_CARD_NOWCAST_ML.md`.

## 5. Esiti del pilota tabellare (riferimento storico, `work_learn_pilot/REPORT.md`)

Il pilota (47 giorni, 12 UTC, SRI 2 km, 5.884 patch, 6 fold walk-forward) misurava la correzione deterministica del campo `sm20` con Ridge/GBM/logistica su 20 feature tabellari (5.884 righe = 127,1 B/riga gzip). Numeri pre-registrati:

| Lead | Variante | CSI5 | FSS15@5 | bias5 |
| :---: | :--- | ---: | ---: | ---: |
| +30 | raw (produzione) | 0,1563 | 0,4333 | 1,232 |
| +30 | scalar | 0,1353 | 0,4022 | 0,684 |
| +30 | Ridge | 0,1296 | 0,3720 | 0,540 |
| +30 | GBM | 0,1270 | 0,3881 | 0,568 |
| +60 | raw (produzione) | 0,0784 | 0,2376 | 1,062 |
| +60 | scalar | 0,0591 | 0,1946 | 0,413 |
| +60 | Ridge | 0,0497 | 0,1553 | 0,319 |
| +60 | GBM | 0,0415 | 0,1424 | 0,261 |

ΔCSI5 vs raw: Ridge −0,0267 [−0,0409; −0,0138] (+30), −0,0286 [−0,0419; −0,0162] (+60); GBM −0,0293, −0,0369, IC90 tutti < 0. **Nessun gate superato.** Logistica `P(grow)`: BSS +0,039/+0,071, AUC 0,636/0,675, coda 0,8–1,0 mal calibrata (0,874→0,647; 0,858→0,542). RainViewer copriva 0/47 giorni; ~90 giorni di accumulo per il primo test onesto delle feature RainViewer (fine marzo 2027). Questi risultati giustificano il passaggio ai due motori ML con dati grezzi/sequenze e warm-start.

## 6. Limiti dichiarati

- Engine A: validazione solo su 16 giorni invernali del seed (prevalentemente asciutti); patch 16 km, non campo nazionale; conversione dBZ→mm/h approssimata; quantizzazione uint8; RainViewer non retrocoperto nel seed (zeri in training seed, reali nei lotti live); nessuna validazione estiva/convettiva; checkpoint ~180 KB aggiornato 4 volte/giorno può crescere nel tempo (storia git).
- Engine B: 6 eventi/6 positivi in 48 h invernali = demo di pipeline; Teacher non addestrato; ORD 24 h non ancora implementato nel recorder; download di un nuovo evento DWD da esercitare; dominio DWD C-band vs DPC X-band non validato; nessuna probabilità pubblicabile senza calibrazione.
- Nessun modello è stato validato per l'uso operativo e nessuno è attivo in MeteoRisk-Light-v2.

## 7. Prossimi passi

1. Lasciare girare `recorder.yml` (RainViewer ogni 10 min) e `train-nowcast.yml` (ogni 6 h) per accumulare lotti live e valutare lo skill su più settimane/stagioni; il gate Engine A va ri-verificato su un test live indipendente prima di qualsiasi discorso di attivazione.
2. Aggiungere il recorder ORD 24 h (CH/HR/FR/HU) e generare patch Doppler per il Teacher; aggiungere `teacher_samples.npz`; estendere lo Student con patch CNN/feature temporali.
3. Aumentare i positivi DWD con la stagione convettiva; solo allora il gate Engine B diventa informativo.
4. Verificare termini DWD/ORD e attribution prima di pubblicare output; mantenere RainViewer confinato a ricerca non commerciale.
5. Attivare GitHub Actions dalla UI se disabilitato; verificare i workflow al primo run reale.

## 8. Fase 1 — correzioni di correttezza (2026-12-31), forward-only

Nessun nuovo training, nessun cambio architetturale, nessuna soglia di gate modificata, nessuna modifica a MeteoRisk-Light-v2. I dataset/metriche/checkpoint esistenti **non sono stati riscritti**: le correzioni valgono per i nuovi dati, i nuovi run e i nuovi output; i difetti noti dei file storici sono dichiarati qui e in `data/nowcast_ml/README.md`.

1. **Unità bootstrap multi-lead** (`multilead.bootstrap_delta_by_day`): rimosso il secondo fattore 255²; `delta_mse_q` e CI sono in q² (= MSE_persistenza − MSE_modello). I JSON storici `metrics/nowcast_ml_multilead/*` restano con i valori ×65.025 e sono dichiarati affetti.
2. **NWP clamp e causalità** (`nwp.features_at`): solo righe con `valid_time <= issue` entro 3 ore; altrimenti valori 0 e **maschera 0** (mai il vettore del 17/11/2026 o ore future). `v2_points_to_matrix` usa l'ora troncata (non `round`). Il CTX del seed esistente resta clampato (58/81 giorni con maschera 1); eventuali contesti corretti vanno salvati in un NUOVO file (es. `nwp_context_v2.npz`).
3. **Maschera validità SRI**: il builder multi-lead v2 (`seed_multilead_v2.npz`, default `--sampling uniform_no_target`, `--split-mode event_chrono`) salva `VALID` (N,15,16,16 = 3 input + 12 target; 1 valido); il builder legacy v2 salva `VALID` (N,4,16,16). `multilead.evaluate_patches/train_epochs` accettano maschere e **escludono** i pixel invalidi (peso 0) da loss e metriche, mai zero; `eval_italia.run_issue` esclude i pixel invalidi in input o target da MSE/soglie/conteggi; i lead senza pixel validi restituiscono None (n.d.), non 0. I live record nuovi portano `VALID_zlib_b64` e `tile_selection`. I dataset esistenti restano senza maschera (6,51% pixel seed invalidi codificati q=0).
4. **Warm-start con guardia** (`checkpoint_guard.py`, usato da `train.py` e `train_multilead.py`): checkpoint immutabili/versionati in `models/nowcast_ml/checkpoints/<family>/<version>.npz`; il candidato è promosso solo se la MSE di validazione sugli stessi campioni è ≤ quella del checkpoint corrente (regola dichiarata, non tocca i gate); altrimenti il file live non viene toccato, il candidato resta archiviato e il log va in `models/nowcast_ml/promotions.jsonl`; `rollback_checkpoint()` ripristina un archivio. I vecchi checkpoint non sono stati cancellati/sovrascritti.
5. **Selezione senza futuro** (`dpc.fetch_live_batch` usa l'ultimo frame di INPUT; `build_nowcast_multilead_seed` default `uniform_no_target`; `build_nowcast_seed` default `last_input`; `eval_italia.record_live_issue` default `uniform_no_target`): il target/futuro non influenza più quali tile vengono campionati (le vecchie modalità restano come opzioni dichiarate `legacy_target`). Inoltre `dpc.rv_context_for_time` esclude i frame RainViewer `kind=nowcast`.
6. **Split/dedup/bootstrap per evento** (`dataset_splits.py`): `dedupe_indices` (chiavi giorno/tile/issue + coppie X/Y identiche, report duplicati), `chronological_event_split` (blocchi evento = giorni contigui, split 0/1/2/3 = train/val/test/purged con embargo), `find_cross_split_leakage`, `bootstrap_delta_by_event` (bootstrap a blocchi per evento, q²). Il builder multi-lead v2 li usa di default; il seed esistente NON è ripartito (245 duplicati cross-split dichiarati, nessun test).
7. **Gate esteso senza cambia soglie** (`src/verify_gate.py`): gate legacy e Motore B invariati (stesse soglie/check); il gate legacy riporta `diagnostics` MAE/CSI/POD/FAR/FSS (None se assenti, mai 0); nuovo blocco `nowcast_ml_multilead` **solo diagnostica** (`gate_evaluated: false`, `passed: null`, per-lead skill/MSE/MAE/CSI/FSS, `stale_vs_current_model`). Nessuna soglia multi-lead inventata.
8. **Italia e versione modello** (`eval_italia.py`): `resolve_checkpoint` dichiara versione/sha del checkpoint e segnala mismatch con `multilead.json`; `state_freshness` elenca i giorni `stale`; `--recompute-stale` resetta lo stato e rivaluta col modello corrente; ogni periodo riporta `model_version`, `model_versions`, `current_model_version`, `stale`. `nwp_coverage` usa `nwp_mask_mean` reale. Nessun riaddestramento.
9. **Test e CI:** nuova cartella `tests/` (pytest) e workflow `.github/workflows/tests.yml` (action pinnate a SHA) + step test in `train-nowcast.yml`/`train-structure.yml` prima del commit. Ambito: unità bootstrap, clamp/causalità NWP, valid mask, guardia checkpoint/rollback, no-future sampling, split/dedup/bootstrap eventi, gate, Italia/checkpoint, unità q↔mm/h, idempotenza, smoke dashboard n.d., compatibilità checkpoint esistenti.