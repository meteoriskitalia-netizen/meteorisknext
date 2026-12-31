# meteorisknext — laboratorio ML leggero per MeteoRisk

> **Weather data by RainViewer — https://www.rainviewer.com/**
> I dati RainViewer sono usati solo come contesto di ricerca non commerciale, con attribuzione visibile. Nessun modello di questo repo è attivo in MeteoRisk-Light-v2.

Questo repository è la casa dei **due motori di machine learning** di MeteoRisk che
imparano **senza bisogno di uno storico iniziale**: partono dal primo dato che arriva,
salvano pesi appresi in `models/` e migliorano con warm-start continuo. MeteoRisk-Light-v2
resta la produzione e non viene mai scritta da qui: quando (e solo se) un modello supererà
il gate pre-registrato, v2 potrà leggere un JSON di pesi via raw/Pages pubblico con un
passo esplicito e reversibile. Oggi **nessun modello è attivo**.

## Cosa c'è nel repo

| Componente | Cosa fa | Dove |
| :--- | :--- | :--- |
| **Motore A — `nowcast_ml`** | Rete neurale (MLP residuale numpy, pesi reali) auto-supervisionata: 3 patch DPC 1 km (5 min di passo) + 18 feature RainViewer → frame successivo (+5 min). Warm-start dai pesi precedenti + replay seed + lotti live DPC; checkpoint e previsione shadow. | `engines/nowcast_ml/` |
| **Motore B — `structure_ml`** | Teacher Doppler (VRADH/DBZH, cold finché non arrivano patch Doppler) + Student 2D (logistic L2 + MLP numpy su 12 feature di celle ≥35 dBZ) addestrato su etichette di eventi mesociclone DWD; inferenza sulla sola riflettività 2D. | `engines/structure_ml/` |
| **Recorder RainViewer** | API pubblica → griglia 0.5° di frazione di eco → 18 feature di contesto a monte, una riga JSON per frame in `data/rainviewer/YYYY-MM-DD.jsonl`, idempotente. | `src/recorder_rainviewer.py`, `src/rainviewer_lib.py` |
| **Recorder DWD** | `mesocyclones` XML (48 h) + volumi `sweep_vol_z`/`sweep_vol_v` dei nuovi eventi → celle 2D ≥35 dBZ etichettate e accodate in `data/structure_ml/events/YYYY-MM.jsonl`. ORD 24 h (MeteoGate/S3) è il prossimo recorder da aggiungere. | `engines/structure_ml/recorder.py`, `odim.py` |
| **Pipeline warm-start** | Costruisce il seed compatto di Engine A da cache SRI 1 km locale (nessuna cache da GB committata). | `pipelines/build_nowcast_seed.py` |
| **Gate e stato** | Gate pre-registrati per entrambi i motori + riepilogo unico. | `src/verify_gate.py`, `src/summarize.py`, `metrics/` |
| **Workflow** | `recorder.yml` (RainViewer ogni 10 min), `train-nowcast.yml` (ogni 6 h), `train-structure.yml` (giornaliero: recorder DWD + train). | `.github/workflows/` |

```text
engines/nowcast_ml/   model.py (MLP+Adam)  dpc.py (DPC VMI→patch)  train.py  infer.py
engines/structure_ml/ model.py (logistic+MLP)  features.py  dataset.py  train.py  infer.py  odim.py  recorder.py
pipelines/            build_nowcast_seed.py
src/                  rainviewer_lib.py  recorder_rainviewer.py  verify_gate.py  summarize.py
data/                 rainviewer/  nowcast_ml/  structure_ml/
models/               nowcast_ml/  structure_ml/      (pesi e manifest versionati)
metrics/              nowcast_ml/  structure_ml/      (metriche, storico, gate)
predictions/          nowcast_ml/                    (output shadow, non attivo)
docs/LEARNING_ENGINE.md   design, protocollo, gate, esiti del pilota
```

## Warm start (modalità preferita) e cold start (supportato)

Il cold start è pienamente supportato: ogni motore può partire da pesi iniziali casuali
deterministici e dal primo dato registrato. Il **warm start dai dati già disponibili è la
modalità preferita** e è quella usata nel commit iniziale.

- **Motore A**: seed compatto `data/nowcast_ml/seed_patches.npz` (**1.458 patch** 16×16 px a
  1 km: 1.170 train / 288 val su 16 giorni tenuti fuori; 81 giorni della cache
  `work_enscal/cache/sri1km_*.npz`, 4 frame consecutivi a 5 min → 3 input + target).
  Il file è **572 KB**; nessun GB di cache è nel repo. Si rigenera con
  `python pipelines/build_nowcast_seed.py --sri-cache <cartella_sri1km>`.
  In più `data/nowcast_ml/live/2026-12.jsonl` contiene il primo lotto live DPC VMI +
  contesto RainViewer reale (4 patch, 3,4 KB). Il training live riprende dai pesi salvati
  in `models/nowcast_ml/latest.npz` e aggiunge i nuovi lotti + replay dal seed.
  Teacher esterno IRENE (`it4lia/irene`, ~735 MiB, richiede torch/GPU): **solo opzione
  documentata, non usata e non bloccante** su runner CPU.
- **Motore B**: seed `data/structure_ml/seed_cells_108.json` (108 celle, 6 eventi
  mesociclone DWD, 6 positive — demo di pipeline, non evidenza statistica) dal prototipo
  `work_euro_tracker/proto_learn_demo.py`. Il recorder DWD aggiunge nuove celle; il
  Teacher (input Doppler) resta `cold_waiting_for_doppler_patches` con init casuale
  deterministico finché non esiste `data/structure_ml/teacher_samples.npz`. ORD 24 h
  (123 piattaforme con Doppler, 24 h rolling) è verificato come fonte ma il suo recorder
  non è ancora implementato: nota dichiarata in `engines/structure_ml/README.md`.

## Stato misurato del commit iniziale (2026-12-30)

- **Engine A `nowcast_ml-20261230T213122Z`** (`shadow_candidate`, `active:false`):
  warm-start riuscito da `shadow` cold (18 epoche seed) + 3 epoche su 4 patch live + 512
  replay. Validazione seed (288 patch, 16 giorni): MSE modello **250,67** vs persistenza
  **290,57** in unità q² (skill **+13,7%**), IC90 bootstrap per giorno del ΔMSE
  [positivo]; gate pre-registrato **superato** su questo piccolo campione invernale.
  NON attivato: serve revisione e shadow live continuativo. Sul lotto live (4 patch,
  1 giorno) lo skill vs persistenza passa da +7,3% (checkpoint precedente) a +9,3%.
- **Engine B `structure_ml-20261230T212941Z`** (`learned_shadow`, `active:false`):
  LOEO su 6 eventi/108 celle (6 positive). Logistic L2 ROC-AUC **0,775**, PR-AUC 0,147,
  ECE 0,047; MLP ROC-AUC 0,516; baseline obbligatorio `max_dbz` ROC-AUC **0,828**,
  PR-AUC 0,294. Il modello appreso **non batte** il baseline e ogni fold ha 1 positivo
  (<10 richiesti): gate **non superato**, resta in shadow. Coerente col pilota (0,773 vs 0,828).
- **RainViewer**: 18 frame archiviati il 2026-12-30 (14 seed 18:40–20:50 UTC convertiti
  dal pilota + 4 live 21:00–21:30 UTC), 15,9 KB totali, idempotenza verificata
  (secondo giro: 0 nuovi frame).

## Come si esegue (locale)

```bash
python -m pip install -r requirements.txt

# RainViewer (soft-fail: se l'API non risponde logga e resta verde)
python src/recorder_rainviewer.py --root . --soft-fail

# Engine A: warm-start + lotto live DPC VMI/RainViewer + training + gate
python -m engines.nowcast_ml.train --root . --epochs-seed 12 --epochs-incremental 4
python -m engines.nowcast_ml.infer --root .            # predictions/nowcast_ml/latest.json
# solo seed, senza rete:  python -m engines.nowcast_ml.train --root . --offline

# Engine B: recorder DWD (solo nuovi eventi) + trainer + inferenza su celle JSON
python -m engines.structure_ml.recorder --root . --max-events 2 --soft-fail
python -m engines.structure_ml.train --root .
python -m engines.structure_ml.infer --root . --cells cells.json --out predictions/structure.json

# Gate e riepilogo
python -m src.verify_gate --root . --out metrics/gate.json
python -m src.summarize --root . --out metrics/latest.json
```

Workflow: tutti usano solo il `GITHUB_TOKEN` implicito (`permissions: contents: write`),
concurrency dedicata e push con retry/rebase. Se GitHub Actions è disabilitato sul repo,
va riattivato dalla UI (Settings → Actions → Allow all actions): il PAT usato per il primo
commit non espone il permesso `actions` (403), quindi lo stato di attivazione non è
verificabile via API da qui.

Trigger periodico: il cron nativo GitHub (`schedule`) sul repo nuovo non parte; il trigger esterno del workflow `recorder.yml` è un job cron-job.org ogni 10 minuti (UTC, minuti 0/10/20/30/40/50) che chiama `workflow_dispatch`; il recorder poi auto-dispatcha i due train ML quando sono vecchi/assenti.

## Fonti dati, licenze e attribuzione

- **RainViewer** (`api.rainviewer.com/public/weather-maps.json`, tile `tilecache.rainviewer.com`):
  attribuzione obbligatoria **«Weather data by RainViewer»** con link a
  https://www.rainviewer.com/. Termini letti il 2026-12-30: uso gratuito **personale,
  educativo e di piccola comunità / non commerciale**, nessuna SLA, nessuna API key,
  cache aggressiva, abuso → blocco IP; fonti radar sottostanti con termini propri
  (`rainviewer.com/sources.html`), da riverificare prima di ogni uso pubblico continuativo.
  Storico API pubblico: **solo ~2 h** (13 frame a 10 min, nowcast 0), nessun archivio
  storico. Per questo il contesto va accumulato da ora; nel pilota 0/47 giorni lo coprivano.
- **DPC Radar API** (`radar-api.protezionecivile.it`, prodotti VMI pubblici): radar DPC,
  licenza opera derivata CC BY-SA 4.0 (vedi `LICENCE.md` di MeteoRisk-Light-v2). Usato da
  Engine A per i lotti live 1 km; nessuna credenziale.
- **DWD Open Data** (`opendata.dwd.de/weather/radar/`): volumi `sweep_vol_z`/`sweep_vol_v`
  e XML `mesocyclones` (48 h) per Engine B. **ORD / EUMETNET OPERA** (MeteoGate + S3
  `openradar-24h`, 24 h rolling, CC BY 4.0 / Etalab 2.0) è la fonte successiva per il
  dominio di confine (CH/HR/FR/HU): recorder da aggiungere.
- **MeteoRisk-Light-v2**: solo letture pubbliche (raw/Pages); nessuna scrittura, nessun
  segreto, nessun token nei file. I dati del pilota (cache SRI 2 km/1 km, campioni DPC)
  restano nel workspace e non sono committati.

## Gate, etica e limiti

- **Nessuna promessa**: i modelli sono in `shadow`/`shadow_candidate`; `active` è sempre
  `false`. Il gate è pre-registrato in `src/verify_gate.py` e documentato in
  `docs/LEARNING_ENGINE.md`; superarlo rende un candidato revisionabile, non lo attiva.
  Qualsiasi aggancio a v2 richiede un passo esplicito, versionato e reversibile con
  fallback al nowcast attuale.
- **Pilota (47 giorni, 12 UTC, SRI 2 km, 5.884 patch)**: la correzione deterministica del
  campo **non passa** — ΔCSI5 vs `raw`: Ridge −0,0267 (+30) / −0,0286 (+60), GBM −0,0293 /
  −0,0369, IC90 tutti sotto zero; anche FSS e bias peggiorano. La logistica
  `P(obs>base)` dà BSS +0,039/+0,071, AUC 0,636/0,675, coda alta mal calibrata (0,86
  predetto vs 0,54 osservato a +60): esplorativo, non attivabile. Dettagli in
  `docs/LEARNING_ENGINE.md`.
- **Engine A** è una rete auto-supervisionata su patch 16×16 km (non un campo nazionale):
  validazione su 16 giorni invernali (dicembre) del seed; conversione VMI dBZ→mm/h
  approssimata con Marshall–Palmer; quantizzazione uint8; il gate passato non dimostra
  abilità estiva/convettiva né autorizza l'uso operativo.
- **Engine B** ha 6 positivi da 6 eventi DWD in 48 h invernali: qualunque metrica è una
  demo di pipeline. Il recorder DWD è implementato e testato sul decoder ODIM con un
  evento in cache; il percorso di download di un evento nuovo e il recorder ORD vanno
  verificati in esercizio. Il Teacher non è addestrato (mancano patch Doppler grezze).
- **Sicurezza**: nessun token/PAT/segreti nei file o nei workflow; l'attribuzione
  RainViewer è in README, `data/rainviewer/README.md`, nei record e nei moduli.
- **Non incluso qui**: campioni tabellari del pilota 5.884 righe, cache SRI complete,
  notebook, pesi esterni IRENE.

## Engine A multi-lead (+5…+60 min) e Fase 1 di correttezza (2026-12-31, misurato)

- **Modello:** MLP residuale numpy **843→48→32→3072** (12 lead +5…+60, 143.456 parametri), checkpoint `models/nowcast_ml/multilead.npz` (535.643 B, sha256 `f6e6ebd60391…4e7b2`). Input 843 = 3 frame radar 16×16 (768) + attività 6 + RainViewer 18+1 maschera + orografia 6 + tempo ciclico 4 + **NWP 20 campi + 20 maschere**. `pixel_alpha` = **0 nel workflow** (`--pixel-alpha 0`; default codice 1,0).
- **Dati:** `data/nowcast_ml/seed_multilead.npz` 1.240.147 B, **2.430 campioni / 81 giorni** (21 mag–16 dic 2026), 3 issue/giorno 10:45–10:55 UTC, split 1.950 train (65 gg) / 480 val (16 gg, 1–16 dic), nessun test; `data/nowcast_ml/nwp/nwp_context.npz` 53 istanti × **6 punti** (non 12) IDW; griglia Italia 2.610 tile / 304.935 px di terra. Docs: `docs/LEARNING_ENGINE.md`, `docs/MODEL_CARD_NOWCAST_ML.md`.
- **Tabelle del repo:** `pipelines/build_nowcast_multilead_seed.py` (seed multi-lead), `engines/nowcast_ml/{features,multilead,nwp,eval_italia,dataset_splits,checkpoint_guard}.py`, `tests/` (pytest) e `.github/workflows/tests.yml`.
- **Correzioni Fase 1 (solo in avanti; dataset/metriche/checkpoint esistenti non riscritti):** bootstrap multi-lead in q² (rimosso ×255²); NWP causale con maschera 0 se manca (il seed storico resta clampato al 17/11: 58/81 giorni con maschera 1); maschera validità SRI (`VALID`) e pixel invalidi esclusi da loss/metriche; guardia di non-regressione e checkpoint immutabili/archiviati; campionamento tile senza guardare il target/futuro; split per giorno/evento con dedup e bootstrap a blocchi per evento per i nuovi dataset; `verify_gate.py` riporta multi-lead e MAE/CSI/FSS come diagnostica senza cambiare le soglie; `eval_italia.py` dichiara versione/stale del modello e supporta `--recompute-stale`. Test: `python -m pytest tests -q`.
- **Limiti dichiarati:** il multi-lead non ha gate pre-registrato e il checkpoint corrente `nowcast_ml_multi-20261231T110156Z` ha skill −7,57% sul val seed; le metriche Italia esistenti sono ferme al modello `005837Z` (marcate stale nei nuovi output); seed storico con duplicati (1.270 coppie tutte-zero, 245 cross-split) e selezione sul target.

## Fase 2 — recorder radar DPC SRI, QC, dataset reali e cinque insiemi (2026-12-31)

- **Recorder** (`src/radar_archive.py`, `src/recorder_sri.py`, `src/radar_archive_branch.py`, `recorder.yml`): acquisizione DPC SRI 1 km alla frequenza reale di 5 minuti (288 slot/giorno) con richiesta dello slot esatto (key diversa → `slot_mismatch`, mai sostituzione silenziosa), timestamp UTC originali, ID deterministici, dedup, gap, latenze, QC (shape, copertura valida ≥ 0,20, sentinelle, contenuto duplicato), freschezza (`LIVE/RECENT/DELAYED/STALE/MISSING/ERROR`), ripresa dopo interruzioni (finestra recente + backfill buchi fino a 7 giorni) ed errori registrati nei manifest. Frame compressi (`q` uint8 + `valid` packbits, npz) sul branch orphan `radar-archive` (commit singolo senza parent, `--force-with-lease`, retention 45 giorni); su `main` solo `data/radar_archive/index.json` e `manifests/YYYY-MM-DD.json`. L'auto-dispatch dei train in `recorder.yml` e i job di `train-nowcast.yml`, `train-structure.yml` ed `eval-nowcast-ml.yml` sono sospesi in Fase 2 con la guardia `if: ${{ vars.MNEXT_AUTO_DISPATCH_TRAIN == 'true' }}` (reversibile impostando la variabile repository a `true`): nessun training avviato.
- **QC e freschezza**: mai `missing → zero` (i pixel non validi hanno `q=0` ma `valid=False`, e i frame `qc_failed` non entrano nei dataset); soglie di freschezza 15/30/60 min e copertura minima 0,20 sono scelte ingegneristiche dichiarate.
- **Dataset multi-lead reali** (`pipelines/build_real_radar_datasets.py`, `data/datasets/`): primo `REAL_RADAR_*` costruito da **810 frame SRI reali** (cache locale `work_enscal/cache`, 81 giorni 2026-05-21…2026-12-16, 10 slot/giorno con buchi reali) → **324 issue** (4/giorno: 10:45–11:00 UTC), **1.944 campioni** (6 tile/issue, selezione uniforme deterministica senza target), **7.290 coppie lead-target realmente osservate** su 23.328 (target mancanti dichiarati: `LEAD_OBSERVED=0`, `VALID=0`; **+50 e +55 hanno 0 target** nella cache). Split cronologico per giorno/evento: train 53 gg / 1.272 campioni, validation 12 gg / 288, test 16 gg / 384 (blocco 1–16 dic), 0 giorni condivisi, 0 coppie non-zero condivise tra split. `SEED_DATASET` (seed storico) e `LIVE_SHADOW` (`src/shadow_eval.py`, 0 previsioni in Fase 2) separati.
- **Volumi**: frame compresso misurato: media 25.268 B sul campione cache 81 giorni (mediana 12.846) → ~7,3 MB/giorno (~2,7 GB/anno); giornata piovosa 2026-12-31: 171 frame = 17.892.458 B (media 104.634 B, max 126.277) → ~30 MB/giorno (~11 GB/anno) se sempre piovoso. Retention 45 giorni sul branch orphan: ~0,33–1,35 GB steady-state; su GitHub il repository è pubblico e leggero (main solo JSON, ~144 KB di manifest per un giorno pieno). Per archivio pluriennale è proposta (non introdotta) una destinazione esterna. Dettagli e numeri completi: `docs/RADAR_ARCHIVE.md` e `data/datasets/real_radar/manifest.json`.