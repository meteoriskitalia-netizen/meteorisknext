# Motore B — Esperimenti Fase 3B (EXPERIMENTAL)

Stato: **EXPERIMENTAL** · `active: false` · nessuna promozione · nessuna modifica a
`MeteoRisk-Light-v2` · nessuna modifica ai modelli/metriche/dataset legacy.
Tutto quello che segue e' misurato sul repository `meteorisknext` al 2026-12-31.

Riproduzione:

```bash
python -m pytest tests -q
python -m engines.structure_ml.experiments --root .
```

Output: `metrics/structure_ml/experiments_f3b.json` (tutti i numeri, fold, CI,
confusion matrix, reliability table) e checkpoint sperimentali separati in
`models/structure_ml/experiments/<model_version>/` (+ `manifest.json`).
La cache Doppler `data/structure_ml/doppler_features_f3b.json` si rigenera dai file
ODIM locali con `python -m engines.structure_ml.doppler_features --root . --sample-dir <dir>`
(i volumi HDF5 grezzi non sono committati).

---

## 1. Audit del dataset disponibile (main, 2026-12-31)

| Insieme | Celle | Eventi (rilevazioni) | Eventi indipendenti (regola 20 km / 30 min) | Positivi | Giorni | Etichette |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Reale** (`data/structure_ml/events/2026-12.jsonl`) | 19 | 2 (`isn` 12:45, `eis` 12:50) | **1** (le 2 rilevazioni sono a ~6,3 km e 5 min) | 2 (1 per evento) | 1 (2026-12-31) | L0 proxy, `label_source=dwd_mesocyclone_xml_point_rule_5km`, `proximity_to_dwd_mesocyclone_point_within_5km_not_rotation_measured` |
| **Seed legacy** (`seed_cells_108.json`) | 108 | 6 | **5** (eventi 2 e 3 `ros` 12:55/13:00 fusi) | 6 (1 per evento) | 2 (2026-12-29/30) | L0 proxy legacy, nessun `label_source` per riga |

- **9 classi dell'ontologia: NON popolate (0/9)**. Esiste solo l'etichetta binaria proxy
  L0 (cella piu' vicina al punto evento DWD entro 5 km); le etichette restano L0 e non
  vengono trasformate in L2/L3. Nessuna classe puo' essere valutata.
- **Archivio reale**: in git ci sono solo le 19 righe di feature 2D DBZH e i manifest
  compatti per evento (`events/manifests/*.json`: 20 file per evento con sha256/byte,
  `scan_summary` DBZH/VRADH, regola etichetta). **Nessun volume DBZH/VRADH grezzo e'
  in `data/`**; il recorder B2A li scarica in una directory temporanea e la cancella.
  Il manifest dichiara la presenza di VRADH (10 scan, NI ~31,9–32,0 m/s, valid fraction
  0,19–0,65) ma **nessuna feature Doppler per cella era stata salvata**.
- **Nuovi eventi dal recorder**: nessuno oltre ai 2 del B2A (stato `recorder_state.json`
  invariato, workflow `train-structure` sospeso da `vars.MNEXT_AUTO_DISPATCH_TRAIN`).

### Dataset Doppler Fase 3B (nuovo, riproducibile)

Per i primi esperimenti Doppler sono stati ri-scaricati in locale i **40 file ODIM**
(20 DBZH + 20 VRADH, 7.319.409 B) gia' usati dal recorder B2A per i 2 eventi registrati:
tutti gli sha256 coincidono con i manifest e `odim.volume_cells` riproduce esattamente le
19 celle (diff max 0.0 su tutte le feature). I file grezzi restano locali; nel repo va
solo `data/structure_ml/doppler_features_f3b.json` (19 celle, provenienza/sha256 per
file, licenza DWD Open Data CC BY 4.0). Feature Doppler (12, pipeline `doppler.py` B2A,
parametri dealias/shear **PLACEHOLDER non calibrati** da `schemas/doppler_params_v1.json`):

`dop_low_coverage`, `dop_mean_coverage`, `dop_low_vmin`, `dop_low_vmax`, `dop_low_span`,
`dop_low_rot_vel_est`, `dop_low_abs_shear_max`, `dop_low_abs_shear_p95`,
`dop_any_el_abs_shear_max`, `dop_couplet_span`, `dop_couplet_abs_shear_max`,
`dop_couplet_sign_change` (finestra al centroide: ±5 raggi, ±4 gate, shear ±1 raggio;
soglia minima 3 gate validi per le statistiche; il dato mancante resta `None`/NaN, mai 0).
Tutti i 19 celle hanno feature complete (0 celle escluse). Lo dealiasing region-based
lascia tutte le 20 scansioni con stato `unresolved` (es. 0,5°: `isn` 4595 gate piegati,
659 irrisolti, valid fraction 0,646; `eis` 818 piegati, 152 irrisolti, valid fraction
0,364): i valori sono misure esplorative, **non** prova di rotazione (valori estremi
isolati come shear 110 (m/s)/km sono il segnale che i parametri non sono calibrati).

---

## 2. Esperimenti ML (addestramento eseguito, split per evento)

Protocollo: seed e reale **mai mescolati**; split leave-one-event-out (LOEO) con
standardizzazione rifatta su ogni fold; esclusi `dmin_km` e `centdist_km` (dipendono
dall'etichetta). Modelli: **logistic regression L2** (λ=5, Newton) e **MLP** 12→8→1 tanh
(Adam full-batch, 80 epoche, lr 0.03, seed 20261230) — config del trainer esistente.
Baseline a singola feature: `max_dbz` (obbligatoria), `p95_dbz`, `area_km2`, `area45_km2`.
Metriche pooled OOF: ROC-AUC, PR-AUC, Brier, ECE (5 bin), reliability table, matrice di
confusione a soglia 0.5 fissa, precision/recall/F1; **CI bootstrap per evento** (1000
repliche, seed 20261231; con 2–5 eventi gli intervalli sono instabili: pochi insiemi
distinti). Soglia di conclusione dichiarata: >= 5 eventi indipendenti **e** >= 10 positivi.

### 2.1 Seed (108 celle / 5 eventi indipendenti / 6 positivi) — LOEO primario

| Modello | ROC-AUC [CI95] | PR-AUC [CI95] | Brier | ECE5 | TP/FP/FN/TN @0.5 | Prec/Rec/F1 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Logistic L2 λ=5 | 0.78922 [0.652–0.944] | 0.15425 [0.093–0.473] | 0.072482 | 0.04709 | 0/4/6/98 | 0.00 / 0.00 / 0.00 |
| MLP 12→8→1 | 0.59967 [0.480–0.821] | 0.09720 [0.051–0.275] | 0.095342 | 0.10029 | 1/7/5/95 | 0.125 / 0.167 / 0.143 |
| baseline max_dbz | 0.82843 | 0.29443 | n.d. | n.d. | n.d. | n.d. |
| baseline p95_dbz | 0.81863 | 0.22008 | n.d. | n.d. | n.d. | n.d. |
| baseline area_km2 | 0.81127 | 0.20715 | n.d. | n.d. | n.d. | n.d. |
| baseline area45_km2 | 0.75572 | 0.18320 | n.d. | n.d. | n.d. | n.d. |

Delta paired bootstrap vs max_dbz: logistic AUC **−0.041** [−0.106, +0.006], PR-AUC
**−0.145** [−0.376, −0.002]; MLP AUC −0.225 [−0.338, −0.123], PR-AUC −0.221 [−0.516, −0.036].
Confronto legacy (6 eventi, non indipendente): logistic AUC 0.77451 / PR-AUC 0.14740 /
Brier 0.072927, MLP AUC 0.51634 — identici ai numeri pre-3B (riproducibilita' della config).

### 2.2 Reale (19 celle / 2 rilevazioni = 1 evento indipendente / 2 positivi) — LOEO per rilevazione (non indipendente)

| Modello | ROC-AUC [CI95] | PR-AUC [CI95] | Brier | ECE5 | TP/FP/FN/TN @0.5 | Prec/Rec/F1 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Logistic L2 λ=5 | 0.70588 [0.706–1.0] | 0.58333 [0.583–1.0] | 0.073380 | 0.07983 | 1/0/1/17 | 1.00 / 0.50 / 0.667 |
| MLP 12→8→1 | 0.82353 [0.824–1.0] | 0.39286 [0.393–1.0] | 0.119858 | 0.12983 | 1/2/1/15 | 0.333 / 0.50 / 0.400 |
| baseline max_dbz | 0.89706 | 0.66667 | n.d. | n.d. | n.d. | n.d. |
| baseline p95_dbz | **0.98529** | **0.83333** | n.d. | n.d. | n.d. | n.d. |
| baseline area_km2 | 0.61765 | 0.20833 | n.d. | n.d. | n.d. | n.d. |
| baseline area45_km2 | 0.75000 | 0.55263 | n.d. | n.d. | n.d. | n.d. |

Delta vs max_dbz: logistic AUC −0.097 [−0.191, 0.000], PR-AUC −0.042 [−0.083, 0.000];
MLP AUC −0.054 [−0.074, 0.000], PR-AUC −0.257 [−0.500, 0.000]. LOEO per evento
indipendente: **non valutabile (1 solo evento indipendente)**.

### 2.3 Esperimento Doppler (19 celle, complete-case, stesse 2 rilevazioni)

Confronto diretto DBZH (12 feature) vs DBZH+Doppler (24 feature) sullo stesso insieme:

| Modello | ROC-AUC [CI95] | PR-AUC [CI95] | Brier | ECE5 | TP/FP/FN/TN @0.5 | F1 |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| logistic DBZH | 0.70588 [0.706–1.0] | 0.58333 [0.583–1.0] | 0.073380 | 0.07983 | 1/0/1/17 | 0.667 |
| logistic DBZH+Doppler | 0.79412 [0.794–1.0] | 0.30952 [0.310–1.0] | 0.088461 | 0.03900 | 0/0/2/17 | 0.00 |
| MLP DBZH | 0.82353 [0.824–1.0] | 0.39286 [0.393–1.0] | 0.119858 | 0.12983 | 1/2/1/15 | 0.400 |
| MLP DBZH+Doppler | 0.91176 [0.912–1.0] | 0.70000 [0.500–1.0] | 0.079543 | 0.06309 | 0/0/2/17 | 0.00 |
| baseline max_dbz | 0.89706 | 0.66667 | | | | |
| baseline p95_dbz | 0.98529 | 0.83333 | | | | |

Delta Doppler − senza Doppler (paired bootstrap): logistic AUC +0.011 [−0.143, +0.088],
PR-AUC −0.297 [−0.667, 0.000]; MLP AUC +0.045 [0.000, +0.088], PR-AUC +0.156 [0.000, +0.307].
Nessun CI con limite inferiore > 0; la migliore PR-AUC resta la baseline `p95_dbz` (0.833).
A soglia 0.5 i modelli con Doppler non rilevano nessuno dei 2 positivi.

**Teacher/Student (`comparison.compare_models`)**: teacher = score OOF del logistic
DBZH+Doppler (proxy sperimentale, nessun checkpoint Teacher addestrato); studente non
addestrato (specifica input: DBZH + temporale obbligatori, Doppler opzionale →
`requires_doppler: false`). Teacher advantage **non dimostrato**: PR-AUC 0.310 vs
miglior baseline 0.667 (delta −0.357 [−0.667, 0.000]); ragioni:
`insufficient_independent_events_or_positives`, `teacher_not_above_best_baseline`,
`paired_bootstrap_ci_not_positive`, `secondary_metric_worse_than_best_baseline`.
→ **`distillation_authorized: false`; distillazione NON eseguita.**

### 2.4 Auto-supervisione

**Non eseguita (non appropriata)**: 127 celle totali, 6 eventi indipendenti in tutto
(5 seed + 1 reale), nessun archivio di patch/sequenze in git, 1 solo giorno reale.
Criteri di prontezza: archivio patch/sequenze DBZH multi-evento, storage fuori `main`,
validazione su evento indipendente e geografica.

---

## 3. Verdetti (espliciti)

- **NON CONCLUSIVO — CAMPIONI INSUFFICIENTI** per il dataset reale (19 celle, 1 evento
  indipendente, 2 positivi) e per il seed (108 celle, 5 eventi indipendenti, 6 positivi).
- I numeri descrivono una **demo di pipeline su pochi campioni**, non capacita' generale
  di riconoscimento meteorologico.
- Le 9 classi restano non popolate; le etichette sono proxy L0, non rotazione misurata.
- Nessun modello supera in modo misurabile le baseline a singola feature (`max_dbz`,
  `p95_dbz`) con CI robusti; i modelli non sono promossi (`active: false`,
  `promoted: false`, stato `EXPERIMENTAL`).

## 4. Checkpoint e rollback

`models/structure_ml/experiments/structure_ml_exp_f3b_20261231T152921Z/`:
`seed_dbzh.json` (sha256 `e1c7e30d…0b63`), `real_dbzh.json` (`5fedb43c…98f1`),
`real_dbzh_doppler.json` (`58861f70…89c`), `manifest.json`. Ogni file contiene feature,
media/deviazione, pesi logistic+MLP e metadati; ricaricabile con
`experiments.predict_with_checkpoint`. I file legacy (`models/structure_ml/student_latest.json`,
`teacher_latest.json`, `metrics/structure_ml/latest.json`, `predictions/structure_ml/latest.json`,
`data/structure_ml/seed_cells_108.json`, `events/2026-12.jsonl`) **non sono stati toccati**.
Rollback: rimuovere i nuovi file (o ripristinare il commit precedente); nessuna migrazione
di dati o modifica distruttiva.

## 5. Limiti e problemi aperti

1. 1 evento indipendente reale e 5 del seed: nessuna conclusione statistica possibile.
2. Etichette L0 proxy (prossimita' al punto evento DWD entro 5 km, 1 positiva/evento),
   non rotazione; il gate B1 (>=2 fold con >=10 positivi) resta irraggiungibile.
3. Feature solo 2D scala (12 da DBZH); nessuna sequenza, tracking, patch.
4. Doppler: parametri dealias/shear PLACEHOLDER non calibrati; dealiasing `unresolved`
   su tutte le scansioni; shear estremo vicino al radar; 1 sola data reale. Le feature
   Doppler esistono solo per le 19 celle reali (non per il seed).
5. Bootstrap per evento con 2 eventi ha 3 soli insiemi distinti: CI instabili.
6. Auto-supervisione e distillazione non eseguite (nessun dato/Teacher utile).
7. Eventi 2 e 3 del seed non indipendenti (fusi).
