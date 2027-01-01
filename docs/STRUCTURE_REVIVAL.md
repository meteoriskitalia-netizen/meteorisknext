# Motore B — Revival: acquisizione continua DWD, weak label Doppler, tracking, nuovi esperimenti

**Data:** 2027-01-01 (UTC) · **Repo:** `meteoriskitalia-netizen/meteorisknext`
**Stato:** EXPERIMENTAL — nessuna promozione (`active=false`, `promoted=false`).

## 1. Diagnosi dello stato precedente (misurata)

- `recorder.yml` è l'unico workflow chiamato con continuità (job cron-job.org
  `9194326`, ogni 10′; nelle 24 h esaminate ~140 run verdi). Prima del revival
  eseguiva solo RainViewer + radar SRI (Motore A): **nessuno step per il Motore B**.
- `train-structure.yml` (che conteneva il recorder DWD) è gated dalla variabile
  repository `vars.MNEXT_AUTO_DISPATCH_TRAIN == 'true'` ed è sospeso dalla Fase 2;
  l'ultimo run `schedule` è del 2026-12-31T11:41Z (prima del fix parser B2A) e il
  cron nativo sul repo nuovo non parte. Risultato: dopo il run manuale B2A
  (`recorder_state.json` aggiornato 2026-12-31T14:22:59Z, `last_meso_file=meso_20261231_1330.xml`)
  **zero eventi registrati automaticamente**.
- DWD `mesocyclones/` al 2027-01-01T02:15Z (finestra 48 h, 576 XML): **30 XML non vuoti,
  32 eventi, 15 eventi indipendenti** (regola provvisoria 20 km / 30 min).
  Dopo `last_meso_file=1330` c'erano **25 XML / 27 eventi** in attesa (inclusi 11-12
  eventi indipendenti); i file >48 h scadono e non sono recuperabili (perso l'evento
  `meso_20261231_1005`, precedente al salto di stato B2A; 2 eventi del 30/12 erano
  fuori dalla finestra del baseline B2A).

## 2. Acquisizione continua riaccesa

- `recorder.yml` (già invocato ogni 10′ da cron-job.org) ora contiene due step
  Motore B, **condizionati** a `vars.MNEXT_STRUCTURE_RECORDER != 'false'` e
  `continue-on-error` (non possono rompere RainViewer/SRI):
  1. `python -m engines.structure_ml.recorder --root . --max-events "${STRUCTURE_MAX_EVENTS}" --archive-stage _structure_stage --soft-fail`
     (`workflow_dispatch` input `structure_max_events`, default **4**; il cron-job.org
     che invia `{"ref":"main"}` senza inputs usa il default; concurrency esistente
     `rainviewer-recorder` serializza i run; lo stato `last_meso_file` rende il
     recorder idempotente; retry max 3 e stato bloccato sui fallimenti transitori).
  2. `python -m engines.structure_ml.archive_branch --repo-dir . --stage-dir _structure_stage --branch structure-archive --retention-days 7 --soft-fail`.
- Commit: lo step esistente ora aggiunge anche `data/structure_ml` (solo JSON
  compatti: celle, weak labels, feature Doppler per cella, manifest evento, calibrazione,
  XML originali non vuoti). `_structure_stage/` è in `.gitignore`.
- **Volumi**: ogni evento scarica 10 DBZH + 10 VRADH (ODIM H5) ≈ **2.44 MB/evento**
  (misurato su 27 eventi: 65.9 MB totali). I file grezzi e i
  manifest di archivio completi (`archive.py`, schema B2A) vanno **solo** nel branch
  orphan `structure-archive` (commit senza parent, `--force-with-lease`, retention
  7 giorni per data del path, pruning automatico; il blob identico è deduplicato da Git).
  Nessun volume HDF5 su `main`. Stima col tasso misurato di ~15 eventi/giorno:
  ~37 MB/giorno di download, ~256 MB in finestra di retention (prima
  della deduplicazione dei blob); `main` cresce solo di JSON compatti (ordine KB/evento).

## 3. Weak label L0 da Doppler reale + DBZH

File: `engines/structure_ml/doppler_metrics.py`, `engines/structure_ml/weak_labels.py`,
config versionata `engines/structure_ml/schemas/label_config_v1.json` (v1.1.0).

- **VRADH**: dealias region-based (`doppler.dealias_region_based`, ottimizzato con
  dilatazione su bounding-box: stessi risultati dei test B2A, ~7× più veloce), shear
  azimutale `window_rays=1`, couplet misurato attorno al gate di massimo |shear| della
  cella. Processate le **2 elevazioni più basse** (0.5° e 1.5°) per contenere il costo;
  i volumi completi restano nell'archivio orphan per ricalibrazioni future.
- **Soglie calibrate sulle distribuzioni osservate, non universali**: per ogni scansione
  si calcolano i quantili di `|shear|` azimutale e di `|Δv|` tra raggi adiacenti sui
  gate validi con range ≥ `min_range_km=5.0` (esclusione geometrica del cono vicino al
  radar). La soglia è il **quantile 0.95 per scansione** (configurabile), non un valore
  fisico fisso. Il couplet è valido solo se: `sign_change`, shear massimo > soglia,
  span robusto p90-p10 > soglia Δv, copertura finestra ≥ 0.5, frazione di gate di
  entrambi i segni ≥ 0.1, span grezzo ≤ 2×Nyquist (QC anti-over-unfolding: gli span
  >64 m/s a Nyquist 32 sono classificati `ambiguous_dealias_span` → `UNCERTAIN`, mai
  `PRESENT`).
- **Calibrazione misurata** (`data/structure_ml/calibration/doppler_calibration_v1.json`,
  54 scansioni, 27 eventi, siti ['asb', 'boo', 'eis', 'ess', 'fld', 'hnr', 'mem', 'pro', 'umd']):
  quantile 0.50 / 0.90 / 0.95 / 0.99 / 0.995 di |shear| (m/s/km) mediana per scansione:
  0.5000=0.4942, 0.9000=5.3651, 0.9500=10.0123, 0.9900=39.2987, 0.9950=55.384; di |Δv| adiacente (m/s): 0.5000=0.7149, 0.9000=2.5184, 0.9500=18.6305, 0.9900=35.9915, 0.9950=44.5095.
  Scelta del quantile 0.95: il 0.99–0.995 è dominato dal rumore geometrico vicino al
  radar (valori >30–60 m/s/km), il 0.95 dà soglie dell'ordine dello shear mesociclonico
  riportato in letteratura (configurabile, da sottoporre a revisione scientifica).
- **Classi (ontologia `ontology_v1`, 9 classi, validazione `label_schema_v1` su ogni
  record)**:
  - `convective_cell`: PRESENT da DBZH (≥35 dBZ, area ≥3 km²) + morfologia;
  - `intense_convective_cell`: PRESENT se max ≥50 dBZ, p95 ≥45 dBZ, area ≥5 km²
    (criteri operativi configurabili dichiarati; altrimenti NOT_PRESENT);
  - `organized_convective_cell`: PRESENT se elongazione major/minor ≥2.5 e area ≥10 km²
    oppure cella in allineamento ≥3 celle (gap ≤25 km); `squall_line` PRESENT/UNCERTAIN
    se allineamento + persistenza dell'evento indipendente;
  - `rotation_signature`: PRESENT (L0 weak) se couplet valido + shear > soglia
    per-scan; UNCERTAIN se parziale/ambiguo; NOT_PRESENT se Doppler valido senza firma;
    UNKNOWN se copertura VRADH insufficiente;
  - `supercell`: PRESENT **solo** se rotation_signature PRESENT + coerenza verticale
    (≥2 elevazioni con couplet) + persistenza (≥2 osservazioni dello stesso evento
    indipendente 20 km/30 min); altrimenti UNCERTAIN/NOT_PRESENT/UNKNOWN. **Mai
    "confermata"**: resta L0 weak, non verità meteorologica;
  - `bow_echo`, `hail_potential`, `dissipation`: UNKNOWN (mancano rispettivamente
    prodotto verificato di shape bow, VIL/MESH/CAPPI, tracking temporale validato).
- **Risultato etichette** (`data/structure_ml/labels/2026-12.jsonl`, 178 record):
  convective_cell P=178; intense_convective_cell P=12 N=166; organized_convective_cell
  P=125 N=53; rotation_signature P=21 U=58 N=99; supercell P=10 U=69 N=99; squall_line
  P=56 U=44 ?=78; bow_echo/hail_potential/dissipation ?=178 (UNKNOWN).
- **Sensibilità al quantile** (`metrics/structure_ml/doppler_label_sensitivity_v1.json`,
  stesse 178 celle, misure reali): q=0.90 → 49 PRESENT / 70 UNCERTAIN / 59 NOT_PRESENT;
  **q=0.95 → 21 / 58 / 99**; q=0.975 → 0 / 15 / 163; q=0.99 → 1 / 16 / 161; q=0.995 → 0 / 15 / 163.
  La soglia di quantile è quindi **la decisione scientifica dominante** (q=0.95 è il
  compromesso scelto e dichiarato; q≥0.975 azzera i positivi, q=0.90 li triplica).

## 4. Tracking base

`engines/structure_ml/tracking.py`: celle come componenti connesse DBZH già estratte;
collegamento greedy per stesso sito, distanza ≤15 km e Δt ≤15 min (parametri operativi
provvisori dichiarati), ID persistente `trk-<site>-NNNN`. Output
`data/structure_ml/tracks/tracks_latest.json`: 136 track su 197
celle, 36 con ≥2 rilevazioni.

## 5. Nuovo dataset ed esperimenti ML

- Dataset nuovo (non sovrascrive i precedenti): `data/structure_ml/datasets/structure_ml_revival_20270101T0256Z.json` — 197
  celle, 29 osservazioni evento, 11 eventi indipendenti
  con multilabel eleggibili, target binario weak L0 `rotation_signature`
  (PRESENT=21 vs NOT_PRESENT=99; UNCERTAIN/UNKNOWN esclusi e contati).
- Metriche: `metrics/structure_ml/experiments_revival_20270101T0256Z.json`. Protocollo F3B riusato: LOEO per evento indipendente,
  standardizzazione per fold, logistic L2 λ=5 e MLP 12→8→1, baseline `max_dbz`,
  `p95_dbz`, `area_km2`, `area45_km2`; bootstrap per evento (1000 repliche) e delta
  paired vs `max_dbz`. Due esperimenti: DBZH-only e DBZH+Doppler (complete-case).
- **Verdetto campionario**: gate F3B superato (11 eventi indipendenti ≥5, 21 positivi ≥10):
  l'esperimento è stato eseguito. **Risultato scientifico**: DBZH-only **NON** batte le
  baseline (logistic AUC 0.605 / PR 0.248, MLP AUC 0.621 / PR 0.236 vs `max_dbz`
  AUC 0.707 / PR 0.408 e `p95_dbz` AUC 0.718 / PR 0.398; delta paired logistic vs max_dbz
  AUC −0.096 [−0.252, −0.003], PR −0.159 [−0.324, −0.039]). DBZH+Doppler dà AUC 0.976
  (logistic) / 0.992 (MLP) e PR 0.837 / 0.965, ma **le feature Doppler sono le stesse
  grandezze che definiscono l'etichetta weak**: l'accuratezza è costitutivamente
  tautologica, non evidenza predittiva indipendente. Dettagli, CI bootstrap per evento
  e delta paired in `metrics/structure_ml/experiments_revival_20270101T0256Z.json`.

## 6. Limiti aperti e decisioni scientifiche necessarie

1. **Decisione scientifica**: quantile 0.95 e `min_range_km=5` sono una scelta
   ingegneristica informata sulla distribuzione osservata, non una validazione;
   servono verità indipendenti (segnalazioni terra, ESWD non usabile per licenza) e
   revisore esperto (L2). Il dealias resta `unresolved` su tutte le scansioni e può
   produrre artefatti; il QC `span ≤ 2×Nyquist` mitiga ma non elimina il problema.
2. Le etichette sono **L0 weak**; 7 classi su 9 restano in gran parte UNKNOWN
   (bow_echo, hail_potential, dissipation mai popolate; squall_line solo weak).
3. Elevazioni Doppler processate solo 2 (0.5°, 1.5°): coerenza verticale limitata;
   i volumi completi sono nell'orphan branch per ricalcolo futuro.
4. Persistenza basata sulle osservazioni XML DWD unite dalla regola provvisoria
   20 km / 30 min (non validata); multi-sito: si usa il primo sito elencato.
5. Un solo giorno di acquisizione (31/12/2026–01/01/2027, inverno, Germania):
   nessuna generalizzazione stagionale/geografica. Il gate campionario è superato
   (11 eventi indipendenti, 21 positivi) ma i modelli DBZH-only non superano le
   baseline; il forte risultato DBZH+Doppler è tautologico rispetto all'etichetta.
6. Retention orphan 7 giorni non ancora approvata formalmente; costo storage da
   monitorare. ORD non implementato.
7. `train-structure.yml` resta sospeso (var `MNEXT_AUTO_DISPATCH_TRAIN`): il
   training Student legacy non gira; gli esperimenti revival sono manuali/CI e non
   promuovono nulla.
