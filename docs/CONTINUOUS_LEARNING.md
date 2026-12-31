# MeteoRisk Next — Apprendimento continuo (Fase 3C)

Il ciclo di apprendimento continuo mantiene i due motori indipendenti e
riutilizza tutto il codice delle fasi precedenti (nessuna duplicazione di
dataset, split, checkpoint guard, trainer o metriche):

- **Motore A (`nowcast_ml`)**: `engines/nowcast_ml/real_experiments.py`
  (`train_variant`, `evaluate_real`, `usable_leads`, `build_context`),
  `engines/nowcast_ml/multilead.py` (`MultiLeadMLP`, `bootstrap_delta_by_day`),
  `engines/nowcast_ml/dataset_splits.py`, `engines/nowcast_ml/checkpoint_guard.py`,
  `pipelines/build_real_radar_datasets.py` (costruzione sequenze recenti).
- **Motore B (`structure_ml`)**: `engines/structure_ml/experiments.py`
  (`load_split`, `run_dataset_experiment`, `verdict_block`, `fit_final`,
  `save_checkpoint`).
- **Recorder/archivio**: `src/radar_archive.py`, branch orphan `radar-archive`
  (frame SRI 5 min), indice su `main`.
- **LIVE_SHADOW**: `data/datasets/LIVE_SHADOW` (solo lettura nel ciclo).

File del ciclo:

| File | Ruolo |
|---|---|
| `config/continuous_learning.json` | configurazione unica: 6 attivita', frequenze, quote replay, guardie, QC, drift, limiti, retention |
| `src/continuous_cycle.py` | orchestratore + CLI (`--due-check`, `--force`, `--dry-run`, `--rollback`) |
| `.github/workflows/continuous-cycle.yml` | esecuzione periodica (cron 6h + `workflow_dispatch`) con commit di stato/metriche/checkpoint |
| `.github/workflows/recorder.yml` | step finale che chiama `--due-check` e fa dispatch del ciclo solo se dovuto |
| `models/continuous/registry.json` | registro append-only dei checkpoint sperimentali (versione, sha256, decisione) |
| `models/continuous/nowcast/<versione>/` | `model.npz` + `metadata.json` immutabili |
| `models/continuous/structure/<versione>/` | `checkpoint.json` + `metadata.json` immutabili |
| `metrics/continuous/state.json` | stato del ciclo (ultimo slot processato, ultime esecuzioni per attivita', champion sperimentali) |
| `metrics/continuous/latest.json` | ultimo report completo |
| `metrics/continuous/REPORT.md` | report leggibile del ciclo |
| `metrics/continuous/history/<run_id>.json` | storico report (trim configurabile) |
| `tests/test_continuous_cycle.py` | test automatici (14 casi) |

## 1. I 10 passi del ciclo

1. **Acquisizione/rilevamento nuovi dati** (`detect_archive_new`,
   `detect_structure_new`, `summarize_shadow`): confronta l'ultimo slot
   dell'archivio radar con `state.archive.last_processed_slot_ms`, l'impronta
   dei file `data/structure_ml/events/*.jsonl` con
   `state.structure.last_processed_fingerprint`, e i conteggi LIVE_SHADOW.
2. **Controllo qualita'** (`quick_qc` + QC dataset recente): verifica sha256
   dei dataset congelati contro il manifest Fase 2, integrita' archivio
   (`qc_failed`, `slot_mismatch`, `error` entro i massimi configurati), eventi
   struttura parsabili, LIVE_SHADOW leggibile; dopo la costruzione del dataset
   recente verifica numero minimo campioni, target osservati, frazione valida
   input e disgiunzione dei giorni da validation/test congelati.
3. **Aggiornamento dataset / preparazione sequenze**:
   `build_recent_dataset` riusa `pipelines/build_real_radar_datasets.py` su una
   finestra recente dell'archivio (default 24h, 1 tile/issue, cap 96 campioni
   equispaziati); `build_replay` seleziona interi giorni dal **solo**
   `REAL_RADAR_TRAIN` congelato (default 25% dei giorni, cap 320 campioni,
   seed deterministico). I target non osservati restano con `LEAD_OBSERVED=0`
   e `VALID=0`: mai trasformati in zero pioggia.
4. **Training sperimentale** (`run_nowcast_training`): warm start dal champion
   sperimentale corrente (prima esecuzione: ultimo checkpoint Fase 3A
   `nowcast_ml_real-20261231T152909Z`), copia profonda del modello per non
   mutare il riferimento, `train_variant` con la variante configurata
   (`arch_small_32_16`), stessi iperparametri registrati nel metadata.
5. **Validazione** (`evaluate_real` su `REAL_RADAR_VALIDATION` congelata):
   metriche per lead, aggregate, bootstrap giorno; il champion corrente viene
   valutato sugli stessi campioni.
6. **Confronto con il modello corrente** (diagnostico): MSE media lead,
   delta, bootstrap appaiato per giorno (delta = MSE corrente − MSE candidato)
   con CI90/CI95. Nessuna soglia gate multi-lead pre-registrata esiste: il
   confronto e' dichiarato **DIAGNOSTICO** (`gate_evaluated: false`,
   `diagnostic_only: true`). Le soglie dei gate esistenti
   (`src/verify_gate.py`, `metrics/gate.json`) non sono state modificate.
7. **Decisione** (`decide_nowcast`): il candidato diventa *champion
   sperimentale* (puntatore interno per il warm start successivo) solo se il
   guard di rappresentativita' della validation passa (n>=100, giorni>=10,
   lead>=8) **e** batte il corrente con margine >=1% **e** il CI95 del delta
   appaiato e' > 0. Altrimenti si tiene il corrente. Il TEST congelato non
   entra mai nella decisione (`test_used_for_decision: false`,
   `test_used_for_selection: false`); viene valutato solo come diagnostica
   quando il guard di validation passa.
8. **Archiviazione checkpoint immutabile** (`save_nowcast_candidate`):
   `models/continuous/nowcast/nowcast_cont-<UTC>/model.npz` + `metadata.json`
   (dataset, sha256, seed, iperparametri, loss per epoca, confronto,
   decisione, config, limiti). Se la versione esiste il salvataggio solleva
   errore; il registro e' append-only con sha256. `status: EXPERIMENTAL`,
   `level: 1`, `active: false`, `promoted: false`, `production_ready: false`.
9. **Shadow mode**: `summarize_shadow` legge `LIVE_SHADOW` (previsioni,
   verificate, pending, MSE vs persistenza per lead) senza scrivere nello
   store; i record verificati non entrano nel training automatico. La
   registrazione/verifica continua resta nel workflow `nowcast-shadow.yml`.
10. **Valutazione miglioramento e report**: `metrics/continuous/latest.json`,
    `REPORT.md`, `history/<run_id>.json`, aggiornamento `state.json`;
    `cleanup_retention` rimuove solo staging temporaneo e storico oltre il cap
    (mai checkpoint/modelli/dataset congelati).

`--dry-run` calcola e stampa senza scrivere nulla (non esegue cleanup).
Se nessuna attivita' con trigger e' dovuta il ciclo esce con
`status: noop_no_activity_due`, `written: false` e nessuna modifica al repo.
Se il QC fallisce il training non parte e `state.archive` non avanza.

## 2. Le 8 protezioni da regressione

| # | Protezione | Implementazione |
|---|---|---|
| 1 | Dataset congelati nel tempo per validation/test | `verify_frozen_datasets` verifica sha256 di `REAL_RADAR_{TRAIN,VALIDATION,TEST}.npz` contro il manifest; validation/test mai usati nel training; giorni recenti devono essere disgiunti da validation/test |
| 2 | Replay storico | `build_replay`: interi giorni campionati deterministicamente dal solo `REAL_RADAR_TRAIN` (quota e cap in config), verifica esplicita di non sovrapposizione con validation/test |
| 3 | Guardia di non-regressione | `decide_nowcast`: guard rappresentativita' validation + margine configurabile + CI95 bootstrap appaiato > 0; altrimenti tiene il corrente |
| 4 | Checkpoint immutabili | directory per versione, errore su versione esistente, sha256 in metadata e registry append-only, ricarica di verifica |
| 5 | Test indipendente intatto | TEST congelato verificato per hash, mai usato per training/selezione, solo diagnostica etichettata `used_for_decision: false` |
| 6 | Nessuna promozione automatica | `status_policy.automatic_promotion=false` (validato in `validate_config`); tutti i checkpoint `EXPERIMENTAL/active:false/promoted:false`; file seed/legacy/produzione mai toccati |
| 7 | Rollback | `python -m src.continuous_cycle --root . --rollback <versione> [--rollback-target <path>] [--set-champion]`: ripristino via `checkpoint_guard.rollback_checkpoint` (o copia per JSON), verifica sha256, log in `models/continuous/rollback_log.jsonl` |
| 8 | Monitoraggio drift/limiti | `drift_check`: rapporti fra statistiche recenti e congelate (validita' input, frazione bagnata, q media) con soglie in config; limiti di campioni/epoch/durata dichiarati in config e riportati nel report |

## 3. Le 6 attivita' periodiche (configurabili)

Tutte in `config/continuous_learning.json` → `activities`. Nessuna frequenza
e' hard-coded: `--due-check` e il ciclo leggono lo stesso file.

| Attivita' | Default `interval_minutes` | Trigger dispatch | Requisiti |
|---|---:|---|---|
| `data_qc` | 0 (a ogni ciclo attivo) | no | eseguita come primo passo di ogni ciclo attivo |
| `train_nowcast` | 360 (6h) | si | nuovi slot radar + QC ok + intervallo scaduto |
| `train_structure` | 1440 (24h) | si | nuovi eventi/celle struttura + QC ok + intervallo scaduto |
| `shadow_eval` | 120 (2h) | si | sola lettura LIVE_SHADOW |
| `report` | 360 (6h) | si | genera report/metriche |
| `cleanup_retention` | 1440 (24h) | si | pulizia staging + trim storico |

Per cambiare frequenza si modifica solo il JSON (es.
`"interval_minutes": 720` per il training A) e si committa. `--force` bypassa
solo la guardia di intervallo, **mai** i requisiti di nuovi dati/QC.

## 4. Workflow GitHub Actions e scheduler

- `.github/workflows/continuous-cycle.yml`: `schedule` (`25 */6 * * *`) +
  `workflow_dispatch` (`force` boolean). Concurrency `continuous-learning`
  (`cancel-in-progress: false`), timeout 35', permissions `contents: write`.
  Checkout `main` + checkout sparso `_radar_archive` (branch `radar-archive`,
  sola lettura), test continui, ciclo, commit di `metrics/continuous` e
  `models/continuous` (nessun altro path), push con retry/rebase.
- `recorder.yml` (che gira ogni 10' via cron-job.org job `9194326` e via
  schedule) ha in coda uno step che esegue
  `python -m src.continuous_cycle --root . --due-check` e chiama l'API
  `workflows/continuous-cycle.yml/dispatches` **solo** se `--due-check` esce 0
  (attivita' con trigger dovuta: nuovi dati + QC ok + intervallo scaduto).
  Se non dovuto stampa il motivo e non fa nulla. Disattivabile impostando la
  variabile repository `MNEXT_CONTINUOUS_LEARNING=false`.
- Il cron nativo di GitHub su questo repo puo' non partire: il trigger
  effettivo e' il dispatch condizionale da `recorder.yml`, piu'
  `workflow_dispatch` manuale. Non viene aumentata la frequenza del recorder.
- `workflow_dispatch` manuale:
  `POST /repos/meteoriskitalia-netizen/meteorisknext/actions/workflows/continuous-cycle.yml/dispatches`
  con `{"ref":"main"}` (oppure dalla UI Actions).

## 5. Decisione, stato e promozione manuale

Stato dei modelli prodotti dal ciclo: **EXPERIMENTAL (livello 1)**. Il ciclo
aggiorna solo `state.champions.nowcast` (puntatore interno al champion
sperimentale usato come warm start) quando la regola di cui sopra lo elegge.
Non modifica `models/nowcast_ml/*` seed/legacy, non scrive in
`models/nowcast_ml/experimental/real_radar/index.json`, non tocca
`metrics/gate.json`, `promotions.jsonl` o la dashboard.

Poiche' per il modello multi-lead **non esistono soglie pre-registrate**, il
confronto del ciclo e' solo diagnostico e non puo' produrre SHADOW VALIDATED
ne' OPERATIONAL CANDIDATE. La promozione resta **manuale** e richiede:

1. revisione umana di `metrics/continuous/latest.json`, `REPORT.md` e
   `models/continuous/nowcast/<versione>/metadata.json` (guard di validation,
   delta e CI, diagnostica test, drift, limiti);
2. definizione pre-registrata e documentata di criteri scientifici multi-lead
   (numerosita', skill, CI, regimi) in un documento/PR separata, senza
   modificare le soglie esistenti;
3. valutazione su dati successivi non usati nel training (es. LIVE_SHADOW
   accumulato o nuovo archivio) per SHADOW VALIDATED;
4. commit/PR esplicita con registrazione della decisione (livello, motivi,
   versione, sha256). Nessun workflow del ciclo esegue questo passo.

Rollback di un checkpoint (senza toccare l'originale):

```
python -m src.continuous_cycle --root . --rollback <versione>
python -m src.continuous_cycle --root . --rollback <versione> --set-champion
```

Il ripristino viene scritto in `models/continuous/nowcast/rollback/<versione>.npz`
(o `--rollback-target`), con verifica sha256 contro il registro e riga di log.

## 6. Motore B (structure_ml)

`detect_structure_new` confronta l'impronta di `data/structure_ml/events/*.jsonl`
e i conteggi con lo stato; alla prima esecuzione riconosce la baseline Fase 3B
(`metrics/structure_ml/experiments_f3b.json`) e non riaddestra senza nuovi
eventi. Con nuovi eventi esegue `run_structure_experiment`-equivalent via
`engines/structure_ml/experiments.py` (LOEO, seed e reale **mai** mescolati),
salva un candidato immutabile in `models/continuous/structure/<versione>/` e
applica il verdetto pre-dichiarato (>=5 eventi indipendenti e >=10 positivi;
altrimenti `NON CONCLUSIVO - CAMPIONI INSUFFICIENTI`, `keep_current`). Non
esiste test indipendente per B: la valutazione resta LOEO e il verdetto e'
dichiarato nel metadata.

## 7. Limiti dichiarati

- Archivio radar recente: al primo ciclo ~2 giorni UTC (frame ogni 5'), 1 tile
  per issue, cap 96 campioni; non rappresenta tutti i regimi/orari.
- Validation congelata: 12 giorni/288 campioni; test congelato: 16 giorni/384
  campioni, 1 blocco evento; entrambi piccoli e con shift stagionale.
- Nessun gate multi-lead pre-registrato: confronto diagnostico, nessuna
  promozione.
- Replay riduce ma non elimina il catastrophic forgetting.
- Motore B: 1 evento indipendente reale / 2 positivi / proxy L0; il verdetto
  resta non conclusivo e non viene addestrato senza nuovi eventi.
- LIVE_SHADOW: campione piccolo, riassunto in sola lettura.
- Drift: monitoraggio descrittivo, non modifica la decisione.
