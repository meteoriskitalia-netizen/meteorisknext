# Dashboard MeteoRisk Next — console operativa (Fase 3D)

Documento di progetto della dashboard statica pubblicata su GitHub Pages:
<https://meteoriskitalia-netizen.github.io/meteorisknext/>

Generata da `site/build.py` (solo Python stdlib) in un unico `site/index.html`
autosufficiente (CSS e JS inline, dati embedded in `#site-data`) più `site/data.json`.
Nessuna CDN, nessuna richiesta esterna, nessun backend, nessun token/credenziale nel browser.
Se un file manca o è malformato la dashboard mostra `n.d.` / stato vuoto: nessun numero inventato.

## 1. Architettura

| Componente | Ruolo |
| :--- | :--- |
| `site/build.py` | Estrazione tollerante da `metrics/`, `models/`, `data/`, `predictions/`, `engines/structure_ml/schemas/`; calcolo dei 13 indicatori di stato (`status`) e dei dati di laboratorio (`lab`); render HTML. |
| `site/app.js` | Dashboard esistente (Panoramica, Motore A legacy, Italia multi-lead, Motore B, Recorder, Metodologia) + hook per le nuove schede + pannello Differenza (pred − obs) nel viewer campioni. |
| `site/lab_logic.js` | Logica pura (nessun DOM, nessuna rete): inventario parametri, validazione, simulazioni locali, annotazioni versionate, export/import JSON e CSV, adapter di storage. Testata in Node. |
| `site/lab_ui.js` | Cablaggio DOM delle nuove sezioni: Stato generale, estensioni Motore A/B, Parametri · Experiment Lab, Revisione manuale, Archivio revisioni, Machine Learning, toggle SEMPLICE/AVANZATA. |
| `site/style.css` | Stile esistente + componenti delle nuove sezioni; responsive 360/390/1440 senza overflow orizzontale. |
| `site/index.html`, `site/data.json` | Snapshot committato; a ogni deploy il workflow `pages.yml` rigenera `_site` dai dati correnti di `main`. |
| `.github/workflows/pages.yml` | Invariato: trigger `push` su `metrics/**`, `models/**`, `data/**`, `predictions/**`, `site/**`, `workflow_run` dei training, `workflow_dispatch`, `schedule`. |

### File letti (tollerante)

- Metriche legacy: `metrics/nowcast_ml/latest.json`, `metrics/nowcast_ml/history/*.json`, `metrics/structure_ml/latest.json`, `metrics/structure_ml/history/*.json`, `metrics/latest.json`, `metrics/gate.json`, `metrics/nowcast_ml_multilead/latest.json`, `metrics/nowcast_ml_italia.json`.
- Modelli/checkpoint: `models/nowcast_ml/{latest,multilead,candidate}.json`, `models/nowcast_ml/checkpoints/**`, `models/nowcast_ml/multilead_history/*.json`, `models/nowcast_ml/promotions.jsonl`, `models/structure_ml/{manifest,student_latest,teacher_latest}.json`, `models/*/manifest*.json`.
- Predizioni: `predictions/nowcast_ml/{latest,samples,italia_case}.json`, `predictions/structure_ml/latest.json` e ogni altro `predictions/*/*.json`.
- Dati/stato: `data/radar_archive/index.json`, `data/datasets/real_radar/manifest.json`, `data/datasets/LIVE_SHADOW/manifest.json`, `data/datasets/SEED_DATASET/manifest.json`, `data/nowcast_ml/seed_meta.json`, `seed_multilead_meta.json`, `data/structure_ml/events/*.jsonl`, `data/structure_ml/seed_cells_108.json`, `data/structure_ml/recorder_state.json`, `data/rainviewer/*.jsonl`, `data/nowcast_ml/live`, `data/nowcast_ml/live_multilead`.
- Schemi: `engines/structure_ml/schemas/ontology_v1.json`, `doppler_params_v1.json`.
- **File nuovi di 3A/3B**: qualsiasi `metrics/nowcast_ml*`, `metrics/structure_ml*` (anche con nomi/schemi nuovi), `models/*/manifest*.json`, `predictions/*/*.json` viene elencato in «Machine Learning → File dati letti» con timestamp, versione, stato e un estratto dei valori scalari. File mancanti o malformati → riga `available: false` / `n.d.`.

## 2. Stato generale (6.1) — 13 indicatori

Scheda iniziale (`#stato`, default). Ogni indicatore ha **colore** e **stato**:

- Colori: **verde** = operativo e verificato; **giallo** = sperimentale o con limitazioni; **rosso** = errore o regressione; **grigio** = dato mancante o funzione non disponibile.
- Stati: `Operativo`, `Sperimentale`, `In validazione`, `Non conclusivo`, `Non disponibile`, `Errore`.
- **Regola**: il training completato NON rende verde un modello. Verde per un motore solo se `active: true` e gate superato; con gate superato ma `active: false` → «In validazione» (giallo).

| # | Indicatore | Fonte | Regola colore |
|---:|---|---|---|
| 1 | Stato Motore A | `metrics/nowcast_ml/*`, `nowcast_ml_multilead/latest.json` | rosso su marca errore; verde solo active+gate; giallo In validazione / Non conclusivo / Sperimentale |
| 2 | Stato Motore B | `metrics/structure_ml/latest.json` | come sopra; con <10 eventi o fold insufficienti → «Non conclusivo» (giallo) |
| 3 | Stato recorder | `data/rainviewer/`, `recorder_state.json`, `radar_archive/index.json` | rosso con errori; verde con dati freschi; grigio senza dati |
| 4 | Ultimo aggiornamento dati | `freshness` archivio radar (fallback timestamp) | `LIVE/RECENT/DELAYED/STALE/MISSING/ERROR` → verde/giallo/giallo/grigio/rosso |
| 5 | Ultimo training | `created_at`/`model_version` | sempre giallo (Sperimentale) se presente; grigio se assente |
| 6 | Ultima validazione | metriche + Italia | giallo (In validazione / Non conclusivo / Sperimentale) |
| 7 | Versione dei modelli | versioni + checkpoint `.npz` | giallo; grigio se nessun modello |
| 8 | Numero di frame disponibili | archivio radar ok, RainViewer, REAL_RADAR | verde se dati presenti (disponibilità dati, non promozione) |
| 9 | Numero di eventi disponibili | dataset structure_ml, recorder reale | giallo; «Non conclusivo» sotto 10 eventi; grigio se 0 |
| 10 | Copertura dei dati | `real_radar/manifest.json` target osservati/mancanti | verde ≥95% senza leakage; giallo sotto; grigio se assente |
| 11 | Qualità delle acquisizioni | conteggi archivio radar (ok/error/qc_failed/missing/slot_mismatch) | verde senza problemi; rosso con ok=0 e problemi; giallo misto |
| 12 | Stato LIVE_SHADOW | `data/datasets/LIVE_SHADOW/manifest.json` + file jsonl | verde solo con previsioni verificate; giallo con previsioni in attesa; grigio 0 previsioni |
| 13 | Gate e test | `metrics/gate.json`, presenza workflow test | giallo (gate superato = candidato, attivazione nessuna); grigio se gate assente |

Freschezza: soglie da `data/radar_archive/index.json` (`live_max_s` 900, `recent_max_s` 1800, `delayed_max_s` 3600), altrimenti stesse soglie sul timestamp più recente.

## 3. Motore A (6.2) e Motore B (6.3)

- **Motore A** (scheda esistente + estensioni):
  - pannello **multi-lead +5…+60** da `metrics/nowcast_ml_multilead/latest.json`: stato esperimento (`shadow_candidate`, `active: false`, gate «solo diagnostica»), promozione non-regressione, 12 lead selezionabili (select o clic riga) con MSE/MAE/bias/skill/IC90, confronto con persistenza e rollout legacy +5, grafici interattivi skill e MSE per lead;
  - **LIVE_SHADOW**: previsioni registrate/verificate/pending, stato, regole; i lotti live di training sono mostrati a parte e NON spacciati per LIVE_SHADOW;
  - viewer campioni con 5 pannelli: input, predizione, osservato, persistenza e **differenza (pred − obs)** (rosso = sovrastima, blu = sottostima, in unità q);
  - la scheda **Italia** (slider lead +5…+60, mappa di skill, tabelle, confronto v2, caso esemplare) ha in cima il riquadro **«A cosa serve questa scheda»** e il selettore **«Modelli valutati»**: `Seed multi-lead (110156Z)` da `metrics/nowcast_ml_italia.json` + `predictions/nowcast_ml/italia_case.json` e `Real 3A (20261231T152909Z)` (sperimentale, REAL_RADAR) da `metrics/nowcast_ml_italia_real.json` + `predictions/nowcast_ml/italia_case_real.json`. Default = Real 3A se il file esiste, altrimenti Seed con la nota esplicita che il modello reale 3A non è ancora stato valutato su tutta l'Italia. Il Real 3A dichiara `excluded_leads: [50, 55]` (non addestrati: metriche n.d.) e i periodi con lo split REAL_RADAR (val = test 16 gg fuori training; all81 include 53 gg di training). Il viewer campioni del Motore A riporta la didascalia esplicita: 80 campioni mostrati (4/giorno seed val + 8/giorno live) estratti dal modello seed legacy `nowcast_ml-20261231T110149Z`, mentre il dataset completo del training è 1.944 campioni = 81 giorni × 4 emissioni × 6 patch 16×16 km (24 patch/giorno da 16×16 km ≈ 2% della terra italiana, su 2.610 tile).
- **Motore B** (scheda esistente + estensioni):
  - card **dataset**: dataset etichettato (seed + recorder) vs **dati reali del recorder DWD** (`data/structure_ml/events/*.jsonl`), separati; etichette dichiarate come proxy L0 (`dwd_mesocyclone_xml_point_rule_5km`), non rotazione misurata;
  - avviso **NON CONCLUSIVO — CAMPIONI INSUFFICIENTI** quando eventi/positivi/fold sono sotto soglia;
  - tabella metriche LOEO: ROC-AUC, PR-AUC, Brier, ECE, Δ vs baseline `max_dbz`; IC e metriche non pubblicate → `n.d.`;
  - fold per evento (se pubblicati), **ontologia 9 classi** con stato «NON CONCLUSIVO — CAMPIONI INSUFFICIENTI» e `n.d.` dove mancano esempi; nessuna classe viene dichiarata e nessuna «supercella confermata»;
  - ROC/calibrazione/soglia/celle esistenti restano.

## 4. Parametri (6.4) — inventario dal codice

Modificabili solo quelli esposti in sicurezza e **solo per simulazioni locali**; i due parametri Motore A non modificabili sono inventariati come `BLOCCATO` (legati all'architettura del checkpoint). Ogni parametro dichiara categoria, descrizione, effetto, limiti, default e fonte nel codice.

### Motore A — 11 parametri

| # | id | default | limiti | categoria | modificabile | fonte |
|---:|---|---:|---|---|---|---|
| 1 | `lead_min` | 30 | 5…60 step 5 | Visualizzazione | sì | `multilead.py: LEADS` |
| 2 | `threshold_light_mmh` | 0,5 | 0,1…5 | Soglia scientifica / valutazione | sì | `multilead.py EVAL_THRESHOLDS_MMH`, `eval_italia.py THRESHOLDS` |
| 3 | `threshold_moderate_mmh` | 2,0 | 0,5…10 | Soglia scientifica / valutazione | sì | idem |
| 4 | `threshold_heavy_mmh` | 5,0 | 1…30 | Soglia scientifica / valutazione | sì | idem |
| 5 | `pixel_alpha` | 0,0 (workflow; default codice 1,0) | 0…5 | Training / loss | sì | `multilead.py DEFAULT_PIXEL_ALPHA`, `--pixel-alpha`, model card |
| 6 | `strong_q_threshold` | 22 | 10…64 | Training / loss | sì | `multilead.py STRONG_Q = 22` |
| 7 | `lead_weight_max` | 1,25 | 1,0…2,0 | Training / loss | sì | `multilead.py DEFAULT_LEAD_WEIGHTS` (1,0→1,25) |
| 8 | `lr` | 0,001 | 0,0001…0,01 | Training | sì | `train.py --lr`, `train_multilead.py --lr` |
| 9 | `batch_size` | 32 | 4…256 step 4 | Training | sì | `train_multilead.py --batch-size 32` (legacy 64) |
| 10 | `input_frames` | 3 | bloccato | Elaborazione / architettura | no | `features.py N_IN = 3`, `model.py N_IN = 3` |
| 11 | `patch_px` | 16 | bloccato | Elaborazione / architettura | no | `dpc.py PATCH = 16`, `features.py PATCH = 16` |

Altri parametri inventariati (non esposti, mostrati come tag): `frame_spacing_min` 5, `rain_clip_mmh` 100, hidden 48/32, `epochs_seed` 12, `epochs_incremental` 4, `replay_size` 512, `multilead_epochs` 30, `seed` 20261230, `fss_scales_px` 1/5/10/20.

### Motore B — 7 parametri

| # | id | default | limiti | categoria | modificabile | fonte |
|---:|---|---:|---|---|---|---|
| 1 | `dbzh_min_dbz` | 35 | 20…60 | Elaborazione / soglia | sì | `recorder.py volume_cells` (35 dBZ) |
| 2 | `cell_min_area_km2` | 3,0 | 0,5…50 | Elaborazione / soglia | sì | `recorder.py volume_cells` (min 3 km²) |
| 3 | `association_radius_km` | 5,0 | 1…25 | Criteri di associazione delle celle | sì | `recorder.py LABEL_SOURCE ..._5km` |
| 4 | `event_link_km` | 20 | 5…100 | Parametri di tracking | sì | `events.py DEFAULT_B2A_EVENT_RULE link_km = 20` (provvisorio) |
| 5 | `event_link_min` | 30 | 5…180 | Parametri di tracking | sì | `events.py DEFAULT_B2A_EVENT_RULE link_min = 30` (provvisorio) |
| 6 | `confidence_threshold` | 0,50 | 0,05…0,95 | Soglie di confidenza | sì | slider soglia Motore B (esplorativo) |
| 7 | `doppler_fold_fraction` | 0,90 | 0,50…0,99 | Parametri Doppler | sì (config) | `schemas/doppler_params_v1.json` `dealias.fold_fraction` (placeholder NON calibrato) |

Altri parametri inventariati (non esposti): `l2_lambda` 5,0, `mlp_hidden` 8, `mlp_epochs` 80, `mlp_lr` 0,03, `seed` 20261230, `doppler_jump_factor` 1,5, `doppler_max_iterations` 4, `doppler_k_range` 4, `doppler_min_reference_gates` 4, `doppler_window_rays` 1, `doppler_persistence_dt_min` 10, `doppler_persistence_dist_km` 25, ontologia 9 classi.

### Comportamento

- Validazione lato client: numero non valido, fuori intervallo o parametro bloccato → messaggio d'errore, campo evidenziato, valore NON applicato. `sanitizeParams` riporta ai default i valori non validi (con elenco errori).
- Persistenza: `localStorage` chiave `mrnext.params.v1` (configurazione sperimentale); export/import JSON (`schema: meteorisknext-params-v1`) con validazione; **RESET** Motore A / Motore B / globale riporta ai default del codice; le configurazioni salvate e le annotazioni non vengono toccate.
- Nessun salvataggio sul server; nessuna modifica a modelli, checkpoint, configurazioni operative o dati ufficiali.

## 5. EXPERIMENT LAB (6.5) — 8 azioni + RESET

1. Seleziona modello: `engine_a_legacy`, `engine_a_multilead`, `engine_b_logistic`, `engine_b_mlp`.
2. Seleziona versione (dalle cronologie pubblicate; la versione etichetta la simulazione, i dati usati sono quelli pubblicati correnti).
3. Applica i parametri correnti alla simulazione (snapshot dei parametri).
4. Avvia simulazione locale (`AVVIA SIMULAZIONE`, etichetta **SIMULAZIONE**; nessun training, nessuna chiamata di rete).
5. Confronta con il risultato precedente (tabella precedente vs corrente vs Δ).
6. Visualizza le differenze (Δ vs parametri originali e vs risultato precedente).
7. Salva configurazione (nome + snapshot in `localStorage` `mrnext.savedConfigs.v1`, con Carica/Elimina).
8. Esporta risultati (JSON `schema: meteorisknext-simulation-export-v1` con configurazione, simulazione, precedente e confronto; CSV `metric,value`).
- **RESET**: parametri originali + output simulazione azzerato (senza toccare configurazioni salvate/annotazioni).

### Formule dichiarate delle simulazioni (deterministiche, sui JSON pubblicati)

- **Motore A legacy +5** (`predictions/nowcast_ml/samples.json`, campioni dei giorni in `val_days`, 256 px per campione):
  - MSE/MAE/Bias in unità q su tutti i pixel; skill = 1 − MSE_modello/MSE_persistenza;
  - loss pesata: peso = 1 + `pixel_alpha` se target q ≥ `strong_q_threshold`, altrimenti 1; skill pesato analogo;
  - soglie `threshold_*_mmh` → q = round(255·log1p(clip(R,0,100))/log1p(100)); CSI/POD/FAR da hits/misses/false alarms per modello e persistenza.
- **Motore A multi-lead** (`metrics/nowcast_ml_multilead/latest.json`, 12 lead pubblicati): pesi lineari `w_i = 1 + (lead_weight_max − 1)·i/(n−1)`; MSE pesate modello/persistenza e skill pesato = 1 − MSE_pesata_modello/MSE_pesata_persistenza; lead selezionato = `lead_min`. È un ricalcolo algebrico sui valori per lead pubblicati (nessun ricalcolo pixel).
- **Motore B** (`predictions/structure_ml/latest.json`, celle OOF): filtri `max_dbz ≥ dbzh_min_dbz` e `area_km2 ≥ cell_min_area_km2`; probabilità ≥ `confidence_threshold` = positivo → TP/FP/FN/TN, precision, recall, F1, specificità, FPR; ROC-AUC Mann-Whitney (pareggi 0,5) sul sottoinsieme per modello e baseline `max_dbz`; celle entro `association_radius_km` da `dmin_km` (proxy L0); gruppi temporali degli eventi con intervallo ≤ `event_link_min`; cluster spaziali single-link Haversine delle celle con distanza ≤ `event_link_km`; Doppler: `n.d.` (nessun campione Doppler pubblicato).
- Risultati etichettati `SIMULAZIONE`, `official_data_untouched: true`, `local_only: true`; le funzioni non mutano i dati di input (verificato nei test).

## 6. Revisione manuale (6.6)

- **7 esiti Motore A**: Previsione corretta · Intensità sovrastimata · Intensità sottostimata · Posizione errata · Fenomeno non previsto · Precipitazione prevista ma non osservata · Osservazione insufficiente (*aperta*).
- **7 esiti Motore B**: Classe proposta corretta · Classe errata · Classe aggiuntiva · Classe mancante · UNKNOWN (*aperta*) · UNCERTAIN (*aperta*) · NOT_PRESENT.
- **Dettaglio**: Motore A mostra input/predizione/osservato/persistenza del campione reale con statistiche; Motore B mostra cella, evento, probabilità OOF, feature radar e morfologia. Etichette Motore B dichiarate come proxy L0, mai conferma di supercella.
- **Annotazione versionata** (`schema: meteorisknext-annotation-v1`): `annotation_id`, `observation_id`, `engine`, `created_at`, `version` (incrementale per osservazione), `supersedes`, `model_version`, `observation`, `original_output` (snapshot integrale dell'output originale), `outcome`, `correction` (classe corretta opzionale per B, ontologia 9 classi + UNKNOWN/UNCERTAIN/NOT_PRESENT), `label_level: "L2_DRAFT"`, `is_independent_L3: false`, `independent_confirmation: false`, `provenance: "dashboard_manual_review_local"`, `reviewer`, `motivation`, `note`, `status` (`open`/`resolved`).
- **Append-only**: salvare di nuovo sulla stessa osservazione crea una nuova versione con `supersedes`; le versioni precedenti restano. Il dato originale (in `site-data` / `data.json`) non viene mai modificato.
- **Mai L3 automatico**: anche se un file importato dichiara `label_level: "L3"` o `is_independent_L3: true`, viene normalizzato a `L2_DRAFT` / `false` e l'originale dichiarato è conservato in `imported_claimed_level`.
- **LocalStorage** chiave `mrnext.annotations.v1`; se il browser lo blocca, banner e fallback in memoria (solo sessione) + export per conservare.

## 7. Archivio revisioni (6.7)

- Statistiche: revisioni totali, osservazioni distinte, versioni successive, aperte, con correzione, accordo modello–revisione sulle osservazioni risolte (descrittivo, non metrica di modello).
- Elenco filtrabile (tutte / aperte / risolte / con correzione) con stato, livello, note; sintesi per motore/esito/evento; differenze modello vs revisione; storico versioni con `supersedes` e provenienza import.
- **Export JSON**: `{schema: "meteorisknext-annotations-export-v1", export_version: 1, exported_at, generator, count, note, annotations: [...]}`.
- **Export CSV** (RFC4180, quoting di virgole/virgolette/newline): colonne `annotation_id, observation_id, engine, created_at, version, supersedes, model_version, observation_timestamp, event, outcome, correction, status, label_level, is_independent_L3, motivation, note, provenance, original_output` (JSON serializzato per correzione e output originale).
- **Import JSON/CSV**: validazione (engine, observation_id, esito ammesso); le annotazioni valide sono accodate come nuove versioni (`version` ricalcolata, `supersedes` collegato, `imported_from_version`/`imported_at` registrati); `annotation_id` già presenti = duplicate ignorate; righe non valide conteggiate e segnalate. Nessuna cancellazione.

## 8. Sezione Machine Learning (6.8)

Modelli disponibili (Motore A legacy, multi-lead, Motore B logistic/MLP, Teacher cold), versioni, data ultimo training, dataset (campioni/giorni/celle/eventi), epoche, lr/batch/λ/hidden, loss (seed/incremental/ultime epoche), validazione, baseline, differenza vs checkpoint precedente (promozione non-regressione), stato, motivi gate, checkpoint `.npz` con famiglia/byte/corrente, registro promozioni, grafici loss per epoca ed evoluzione per versione (A skill %; B ROC-AUC logistic vs baseline), prestazioni per lead, classi (9 con `n.d.` e «NON CONCLUSIVO — CAMPIONI INSUFFICIENTI»), dataset (split REAL_RADAR, target mancanti mai zero, seed, recorder reale, LIVE_SHADOW), file dati letti, glossario (18 voci). Spiegazione semplice di cosa è un modello ML e dei livelli `EXPERIMENTAL` / `SHADOW VALIDATED` / `OPERATIONAL CANDIDATE`: nessun passaggio automatico; entrambi i motori sono sperimentali/shadow con `active: false`.

## 9. SEMPLICE / AVANZATA e accessibilità (7)

- Toggle in header (`#mode-simple` / `#mode-advanced`), stato in `localStorage` `mrnext.mode.v1`, default SEMPLICE.
- **SEMPLICE**: Stato generale, Panoramica, Motore A/B (viste essenziali + grafici), Italia, Recorder, Machine Learning, Metodologia; schede e blocchi `.adv-only` nascosti (Parametri · Experiment Lab, Revisione manuale, Archivio revisioni, blocchi diagnostici).
- **AVANZATA**: tutto visibile. Deep-link a scheda avanzata in modalità SEMPLICE → torna a Stato generale.
- Responsive: griglie a 1 colonna su mobile, tabelle in contenitori `overflow-x:auto`, badge a capo; verificato con Edge headless a 1440×900, 390×844, 360×800 su tutte le 11 schede (overflow X = 0).
- Accessibilità: skip link, ruoli ARIA, `aria-selected`/`aria-pressed`, `aria-live` per messaggi, etichette su tutti gli input, tooltip (`title`) e legenda.

## 10. Motore A e Motore B: condivisione (9)

- **Condiviso**: stato recorder, timestamp, qualità radar, archivio, metadati, strumenti di visualizzazione, gestione revisioni (con `engine` esplicito), infrastruttura di training, scheda Stato generale e sezione Machine Learning.
- **Non condiviso automaticamente**: etichette, target, pesi, checkpoint, metriche, gate, validazioni. Nella dashboard i due motori restano separati in tutte le sezioni e nelle annotazioni; una futura sperimentazione A+B dovrà essere un modello separato.

## 11. Sicurezza (8)

- Sito statico: nessuna chiamata di rete, nessun `fetch`/`XMLHttpRequest`/`WebSocket`, nessuna CDN, nessun token/credenziale GitHub nel browser o nei file.
- Nessun pulsante modifica modelli, checkpoint, configurazioni operative o dati ufficiali; nessuna scrittura automatica sul repository.
- Parametri: solo simulazioni locali; validazione con limiti e messaggi; RESET; export/import; storico configurazioni in `localStorage`.
- Revisioni: solo `localStorage` + export/import espliciti; nessun backend simulato; il testo chiarisce che non esiste un salvataggio permanente sul server.

## 12. Test (10)

- `tests/test_site_status.py` (pytest): build su repo vuoto → 13 indicatori grigi / `n.d.`; regole di colore (mai verde per solo training; verde solo active+gate; rosso su errore; freschezza); snapshot reale (13 indicatori, 6 stati, 4 colori, multi-lead 12 lead, ontologia 9 classi, dataset split/mancanti); HTML con tutte le sezioni, 7+7 esiti, nessuna stringa «supercella confermata», nessuna richiesta esterna/token, nessun `fetch`; scansione tollerante di file nuovi sconosciuti e file malformati; sola lettura (hash invariati); solo stdlib; `pages.yml`; sintassi JS.
- `tests/site_lab_logic.test.mjs` (Node, lanciato da `tests/test_site_lab_js.py`): 12 test — inventario 11+7 con default dal codice, validazione/limiti/bloccati, RESET, simulazione Motore A con soglie/pixel_alpha, multi-lead pesi, Motore B soglie/filtri/AUC/cluster, `runSimulation` etichetta SIMULAZIONE e non muta i dati e tollera dati mancanti, annotazioni versionate append-only mai L3 con output originale preservato, export/import JSON+CSV roundtrip e merge versionato, archivio + store locale con fallback in memoria, CSV RFC4180, dati mancanti = `n.d.` mai inventati.
- `tests/test_site_lab_js.py` (pytest): esegue la suite Node (skip solo se `node` assente).
- Edge headless (CDP, script in `work_mnext_f3d/edge_f3d_test.mjs`): 39 controlli interattivi (stato, SEMPLICE/AVANZATA, parametri+validazione+localStorage, 8 azioni Lab + RESET, simulazioni A/multi-lead/B, revisione A con v1→v2 e B, archivio export/import JSON/CSV, ML, Motore A/B extra, nessuna regressione schede esistenti, responsive 11 schede × 3 viewport, 0 errori console, 0 richieste esterne) — esito in `work_mnext_f3d/REPORT.md`.
- Mappatura dei 16 test obbligatori (§10 direttiva) in `work_mnext_f3d/REPORT.md`.

## 13. Limiti dichiarati

- Dashboard statica: le annotazioni e i parametri vivono solo nel browser dell'utente; la convergenza delle revisioni nel repository richiede un workflow esplicito futuro, non automatizzato qui.
- La simulazione Motore A usa i campioni di validazione pubblicati (`samples.json`, patch 16×16), non l'intero archivio; il multi-lead è un ricalcolo algebrico sui valori per lead pubblicati.
- Motore B: etichette proxy binarie L0, 6 eventi/6 positivi, nessun esempio per le 9 classi, Teacher cold, nessun dato Doppler pubblicato per la simulazione (`n.d.`).
- I dati cambiano a ogni run dei workflow: i numeri in `site/data.json` sono lo snapshot del commit; il deploy rigenera `_site` da `main`.
