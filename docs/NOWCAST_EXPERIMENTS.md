# Motore A — Esperimenti ML su REAL_RADAR (Fase 3A)

**Stato:** esperimento controllato, modello **EXPERIMENTAL — livello 1** (`active:false`, `promoted:false`, `production_ready:false`).
Nessuna promozione automatica, nessun gate dichiarato superato, `MeteoRisk-Light-v2` non toccato.
Le metriche sotto sono **misurate** dal run GitHub Actions `52990718958` (commit `f7698f7`, 2026-12-31T15:29Z).

## 1. Dataset e audit

- **REAL_RADAR** (congelato in Fase 2): `data/datasets/real_radar/REAL_RADAR_{TRAIN,VALIDATION,TEST}.npz`.
  sha256: manifest `fea36d47…`, TRAIN `068154c4…`, VALIDATION `bcfe808d…`, TEST `e149f735…` (completi in `metrics/nowcast_ml_real/nowcast_ml_real-20261231T152909Z.json` → `dataset.sha256`).
- **Nessun SEED_DATASET** usato in training o valutazione (`seed_used_for_training_or_eval:false`).
- Campioni: TRAIN 53 giorni / 1.272; VALIDATION 12 giorni / 288 (30 ott–29 nov); TEST 16 giorni / 384 (1–16 dic). Giorni condivisi tra split: 0 (manifest).
- Target osservati totali: 7.290 / 23.328 (TRAIN 4.770, VAL 1.080, TEST 1.440).
- **Lead utilizzabili** (target osservati sia in TRAIN sia in VALIDATION): **+5, +10, +15, +20, +25, +30, +35, +40, +45, +60**.
- **Lead esclusi: +50 e +55** — 0 target osservati in tutti gli split (buca reale della cache Fase 2). Non addestrati (peso 0), non valutati (`status:not_trainable`), non registrati in LIVE_SHADOW.

| Lead | train oss. | val oss. | test oss. | test px validi | test px >=0.5 mm/h | >=2 | >=5 | >=10/20/50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| +5 | 954 | 216 | 288 | 72.475 | 280 | 24 | 0 | 0 / 0 / 0 |
| +10 | 636 | 144 | 192 | 48.338 | 277 | 62 | 5 | 0 / 0 / 0 |
| +15 | 636 | 144 | 192 | 48.322 | 232 | 44 | 0 | 0 / 0 / 0 |
| +20 | 318 | 72 | 96 | 24.137 | 0 | 0 | 0 | 0 / 0 / 0 |
| +25 | 318 | 72 | 96 | 24.320 | 130 | 64 | 20 | 0 / 0 / 0 |
| +30 | 636 | 144 | 192 | 48.322 | 182 | 0 | 0 | 0 / 0 / 0 |
| +35 | 318 | 72 | 96 | 24.137 | 0 | 0 | 0 | 0 / 0 / 0 |
| +40 | 318 | 72 | 96 | 24.320 | 133 | 93 | 20 | 0 / 0 / 0 |
| +45 | 318 | 72 | 96 | 24.018 | 57 | 30 | 0 | 0 / 0 / 0 |
| +60 | 318 | 72 | 96 | 24.304 | 0 | 0 | 0 | 0 / 0 / 0 |
| +50/+55 | 0 | 0 | 0 | — | — | — | — | — |

Il **test è secco** (1–2,5% di pixel bagnati, 0 pixel ≥10 mm/h): POD/CSI/F1 a 10/20/50 mm/h sono **n.d.** sul test e non vengono inventati; a 5 mm/h ci sono eventi solo a +10 (5 px), +25 (20 px), +40 (20 px) e il modello ha 0 hit in tutti e tre (CSI 0,0; persistenza 0,0). La VALIDATION è più umida (fino a ~15% di pixel bagnati) e ha eventi fino a 50 mm/h.

## 2. Metodo (pre-registrato)

- **Architettura**: famiglia esistente `MultiLeadMLP` (MLP numpy, skip di persistenza, clip [0,1], 12 uscite dirette, **non ricorsiva**). 843 input = 3 frame radar 16×16 q/255 + attività (6) + contesto 69.
- **Contesto**: solo informazione disponibile e causale — orografia statica dal `tile_id` (`italia_grid.npz`) + tempo ciclico da `time_ms` (issue). RainViewer e NWP **non sono nel dataset REAL_RADAR** → 0 con maschera 0 (non inventati).
- **Target mancanti mai zero**: il loss usa solo pixel con i 3 frame input validi & target valido & `LEAD_OBSERVED=1` & lead utilizzabile. I target mancanti restano `VALID=0` e peso 0; le metriche escludono gli stessi pixel (mai riempiti a 0).
- **Training**: 25 epoche, Adam lr 1e-3, batch 32, weight decay 1e-5, grad clip 5, seed 20261230. Nessun warm start nella baseline (tranne la variante `warmstart_seed_multilead`).
- **Varianti confrontate** (stesso train 53 gg, stessa validation, stessi seed/iperparametri salvo la variante):

| Variante | Tecnica | Validation MSE media lead (q²) | Skill vs persistenza | CSI@0.5 | CSI@2 | CSI@5 |
|---|---|---:|---:|---:|---:|---:|
| `arch_small_32_16` **selezionata** | hidden 32/16, loss baseline | **274,98** | −1,05% | 0,4699 | 0,3539 | 0,1523 |
| `warmstart_seed_multilead` | init dal checkpoint seed `multilead.npz` | 278,59 | −2,38% | 0,4784 | 0,3631 | 0,1548 |
| `no_correction` | baseline senza correzioni (valid mask only) | 282,72 | −3,90% | 0,4507 | 0,3250 | 0,1434 |
| `event_balanced` | pesi per evento (ri-peso, no duplicazione) | 282,72 | −3,90% | 0,4507 | 0,3250 | 0,1434 |
| `lead_weighted_existing` | pesi per lead esistenti 1,0→1,25 | 291,01 | −6,94% | 0,4588 | 0,3330 | 0,1421 |
| `stratified_wet_dry` | pesi strato secco/bagnato 50/50 (ri-peso) | 296,88 | −9,10% | 0,4636 | 0,3465 | 0,1561 |
| `arch_large_64_32` | hidden 64/32, loss baseline | 302,63 | −11,21% | 0,4580 | 0,3254 | 0,1349 |
| `weighted_pixels` | loss pesate pixel forte (alpha=1, q>22) | 315,90 | −16,09% | 0,4604 | 0,3310 | 0,1403 |
| `focal_mse_gamma2` | focal-MSE gamma=2 (stop-gradient) | 346,63 | −27,38% | 0,4516 | 0,3211 | 0,1299 |

  Persistenza in validation: MSE 272,12 q². `event_balanced` coincide con `no_correction` perché in TRAIN tutti i 53 blocchi evento (1 giorno ciascuno, gap>1) hanno esattamente 24 campioni → pesi 1. Le tecniche di ri-peso **non duplicano** campioni; ognuna è confrontata con la baseline senza correzioni: tutte peggiorano la validation rispetto a `no_correction`, tranne le due ablation di architettura (small migliore) e il warm start.
- **Selezione**: minimo MSE media per lead in VALIDATION (lead utilizzabili). Il TEST **non** è stato usato per la selezione (`test_used_for_selection:false`) ed è stato valutato **una volta sola** dal run ufficiale. Sul TEST il modello selezionato è `arch_small_32_16`: 79.760 parametri (843→32→16→3072).
- **Limite metodologico dichiarato**: tutte le varianti sono sotto persistenza in validation (incluse le baseline advezione −20,8%, legacy +5 ricorsivo −4,0%, multi-lead seed −27,3%); il modello selezionato è il meno peggio in validation, non un modello che batte la persistenza.

## 3. Confronto con le baseline (stessi campioni validi, stessi lead)

**TEST (16 giorni, 384 campioni, 1 sola valutazione)** — medie sui 10 lead utilizzabili:

| Modello | MSE media lead (q²) | Skill vs pers. | MAE media (q) | CSI@0.5 | CSI@2 | CSI@5 |
|---|---:|---:|---:|---:|---:|---:|
| **Nuovo modello selezionato** (`arch_small_32_16`, A) | **12,48** | **+1,41%** | 0,590 | 0,339 | 0,138 | 0,000 |
| Persistenza | 12,66 | 0 | 0,249 | 0,324 | 0,111 | 0,000 |
| Advezione / optical flow globale (phase correlation) | 10,13 | +19,97% | — | 0,304 | 0,058 | 0,000 |
| Legacy +5 ricorsivo (`latest.npz`) | 35,12 | −177,4% | — | 0,320 | 0,129 | 0,000 |
| Multi-lead seed congelato (`multilead.npz`) | 118,55 | −836,4% | — | 0,120 | 0,084 | 0,000 |

- L'advezione vince la MSE media sul test **solo** perché il test è secco e la stima di moto è nulla nel 97,9% dei campioni (shift medio |1,3%| px); nei rari campioni in movimento il contenuto viene spostato fuori patch. Per lead è peggiore di persistenza a +5 (−175%) e +10 (−51%) e ha CSI@0.5 0,668 vs 0,817 del modello a +5. In **validation** l'advezione è −20,8%. Non è un segnale di capacità previsionale sui fenomeni.
- La MAE media del nuovo modello sul test (0,590 q) è **peggiore** di persistenza (0,249 q) pur avendo MSE leggermente migliore: il modello corregge alcuni casi ad alto errore ma aggiunge residui su casi asciutti. Sui casi asciutti aggregati (1.401 campioni-lead): MSE modello 4,00 vs persistenza 3,80 q² (skill −5,5%).
- Per lead (test, modello selezionato): skill MSE positivo in 8 lead su 10 (negativo a +25 e +40; MAE peggiore della persistenza in 9 lead su 10), ma il **bootstrap giornaliero (IC90, 16 giorni)** esclude lo 0 solo in 3 lead: positivo solo a +15 `[+0,12; +9,86]`; **negativo** a +25 `[-5,31; -0,02]` e +40 `[-11,48; -3,87]`; gli altri 7 includono lo 0. Il bootstrap **per evento** sul test ha `n_events=1` (i 16 giorni di dicembre sono un unico blocco contiguo) → non informativo, dichiarato. In validation il bootstrap giornaliero esclude lo 0 solo a +25 `[+4,64; +64,04]` e +40 `[+6,95; +153,0]`; gli altri includono 0.

**Per lead — modello selezionato (test)**:

| Lead | n | MSE mod. | MSE pers. | Skill | MAE | Bias | Corr | CSI0.5 (pers.) | POD0.5 | FAR0.5 | CSI2 | CSI5 | FSS1@0.5 | IC90 ΔMSE giorno |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| +5 | 288 | 0,94 | 1,09 | +13,4% | 0,144 | +0,08 | 0,945 | 0,817 (0,774) | 0,911 | 0,112 | 0,400 | n.d. | 0,899 | [−0,08; 0,48] |
| +10 | 192 | 5,95 | 6,37 | +6,6% | 0,422 | +0,20 | 0,801 | 0,657 (0,617) | 0,787 | 0,202 | 0,183 | 0,000 | 0,793 | [−0,32; 1,37] |
| +15 | 192 | 8,89 | 13,07 | +32,0% | 0,211 | +0,04 | 0,633 | 0,478 (0,518) | 0,664 | 0,369 | 0,126 | n.d. | 0,647 | [+0,12; 9,86] |
| +20 | 96 | 0,35 | 0,70 | +50,1% | 0,040 | −0,01 | 0,155 | 0,000 (0,000) | n.d. | 1,000 | n.d. | n.d. | 0,000 | [−0,02; 1,07] |
| +25 | 96 | 22,65 | 20,04 | −13,0% | 1,477 | +1,01 | 0,504 | 0,417 (0,415) | 0,523 | 0,327 | 0,222 | 0,000 | 0,589 | [−5,31; −0,02] |
| +30 | 192 | 10,96 | 15,07 | +27,2% | 0,335 | +0,29 | 0,585 | 0,544 (0,482) | 0,918 | 0,428 | 0,000 | n.d. | 0,705 | [−0,12; 9,47] |
| +35 | 96 | 1,07 | 1,26 | +14,7% | 0,080 | −0,02 | −0,002 | 0,000 (0,000) | n.d. | 1,000 | n.d. | n.d. | 0,000 | [−0,02; 0,57] |
| +40 | 96 | 38,87 | 31,85 | −22,0% | 2,016 | +1,35 | 0,285 | 0,166 (0,188) | 0,271 | 0,700 | 0,173 | 0,000 | 0,285 | [−11,48; −3,87] |
| +45 | 96 | 12,14 | 13,21 | +8,1% | 0,475 | +0,32 | 0,506 | 0,311 (0,250) | 0,719 | 0,647 | 0,000 | n.d. | 0,474 | [−0,27; 3,72] |
| +60 | 96 | 22,98 | 23,94 | +4,0% | 0,699 | +0,66 | −0,002 | 0,000 (0,000) | n.d. | 1,000 | 0,000 | n.d. | 0,000 | [−1,05; 4,80] |

(n.d. = denominatore 0 / nessun evento osservato o previsto; mai 0 inventato. Valori completi di POD/FAR/CSI/precision/recall/F1 a 0,5/2/5/10/20/50 mm/h, FSS 1/5/10/20 px, bootstrap giorno+evento, regimi e celle sono nel JSON di metriche.)

**Regimi (test, aggregati sui lead utilizzabili)**: asciutto 1.401 campioni-lead / 357.829 px, MSE 4,00 vs 3,80 (skill −5,5%); debole 13 campioni / 3.328 px, MSE 73,8 vs 118,6 (+37,8%); moderata 3 campioni / 768 px, MSE 858 vs 1.075 (+20,2%); intensa 3 campioni / 768 px, MSE 1.769 vs 1.793 (+1,3%). **I casi asciutti dominano il test e il vantaggio MSE complessivo non si accompagna a un vantaggio sui fenomeni intensi** (solo 19 campioni-lead con pioggia ≥0,5 mm/h, di cui 15 con previsione bagnata).
**Celle/posizione (test, modello)**: 19 campioni-lead con pioggia osservata; 15 con previsione bagnata; 4 con previsione tutta asciutta. Distanza media dei centroidi 0,64 px a +5, 1,72 a +10, 2,21 a +15, 2,87 a +25, 0,66 a +30, 5,83 a +40, 3,57 a +45 (n≤5 per lead, non conclusivo). Rapporto area prevista/oss. 0,99 (+5), 1,89 (+10), 1,03 (+15), 0,61 (+25), 1,21 (+30), 0,63 (+40), 2,02 (+45). Bias di intensità sui pixel bagnati osservati: −1,3 q (+5), −11,1 (+10), −13,8 (+15), −36,8 (+25), +8,2 (+30), −57,1 (+40), −17,2 (+45). Componenti connesse medie: 1,0–1,2 osservate, 1,0–5,0 previste. Campione troppo piccolo per conclusioni.

**Validation per lead (modello selezionato, sintesi)**: skill MSE positivo solo a +10 (+0,9%), +25 (+11,7%), +40 (+26,7%); negativo negli altri 7 (da −1,0% a −17,7% a +60). CSI@0.5 a +5 0,716 vs 0,728 persistenza; a +40 0,041 vs 0,013; a +60 0,461 vs 0,438. MAE peggiore della persistenza in 9 lead su 10 (migliore solo a +40).

## 4. LIVE_SHADOW (popolato in Fase 3A)

- Store: `data/datasets/LIVE_SHADOW/{predictions.jsonl,verified.jsonl,manifest.json}` (schema `src/shadow_eval.py`, predizioni compatte zlib+base64).
- Workflow: `.github/workflows/nowcast-shadow.yml` (schedule `*/15 * * * *` + `workflow_dispatch`), run iniziali `52991098914` (15:31:01Z) e `52991289132` (15:32:15Z), entrambi **success**.
- **Registrazione prima del target**: per ogni lead si registra solo se il frame target **non è osservato nell'archivio** all'istante di registrazione (manifest su main); `recorded_at_ms`, `issue_ms`, `input_frame_ms`, `target_ms` e `target_after_record` sono nel record. I lead +5/+10 dell'issue 15:10Z sono stati registrati alle 15:31:16Z, 12 s prima del commit `c71357f` (15:31:28Z) che pubblicava i frame 15:15/15:20 sul branch `radar-archive`; l'issue 15:20Z è stata registrata alle 15:32:31Z (manifest locale fermo a 15:20Z). Per trasparenza: 4 lead dell'issue 15:10Z e 2 dell'issue 15:20Z avevano l'orario nominale del target già passato ma il frame non era ancora nell'archivio; 6+8 lead erano nel futuro.
- **Conteggi al 2026-12-31T15:32:31Z**: **80 previsioni registrate** (2 issue × 4 tile × 10 lead), **8 verificate** (issue 15:10Z, lead +5 e +10, 4 tile), **72 pending** (target non ancora nell'archivio). Tutti i pixel target erano validi (valid_frac 1,00).
- **Prime metriche verificate** (8 confronti, 1 issue, 2 lead, 4 tile — descrittive, un solo evento): MSE media 259,94 vs persistenza 240,27 q² → **Δ medio = −19,67 q² (modello peggiore del −8,2%)**; MAE 7,01 vs 5,87; 1 confronto su 8 a favore del modello, 7 a sfavore. La MSE è dominata da 1 tile con MSE ~504–513 q². Nessuna conclusione statistica: servono più issue/lead.
- I record verificati **non** entrano nel training automatico. Retention 30 giorni.
- `manifest.json`: `status:active_shadow_predictions`, `model_versions:["nowcast_ml_real-20261231T152909Z"]`, `counts` aggiornati.

## 5. Checkpoint, versionamento, rollback

- **Versione**: `nowcast_ml_real-20261231T152909Z` · **stato**: `EXPERIMENTAL` (livello 1), `active:false`, `promoted:false`, `production_ready:false`.
- **Checkpoint selezionato**: `models/nowcast_ml/experimental/real_radar/nowcast_ml_real-20261231T152909Z/model.npz` — 306.364 B, sha256 `10f0c32037150ffbf82579895e00dc319f7ae31fdc6d0cd2a98e430b52ea27cb` (79.760 parametri, hidden 32/16).
- **Tutte le 9 varianti** sono archiviate immutabili in `…/<versione>/variants/<nome>.npz` con sha256 in `metadata.json` e `index.json` (append-only). Una versione esistente non viene mai sovrascritta (il salvataggio solleva `RuntimeError`).
- **Checkpoint seed esistenti non toccati** (verificato byte-identico al commit base): `models/nowcast_ml/latest.npz` `85a2d8fded95b9ff…`, `models/nowcast_ml/multilead.npz` `bb0f229fe9a1de2b…`, `multilead.json`, `latest.json`.
- **Rollback**: copiare `variants/<variante>.npz` o `model.npz` (o usare `checkpoint_guard.rollback_checkpoint(dst, src)`) e verificare lo sha256; per rimuovere la versione sperimentale: `git revert <commit>` (nessun file operativo o seed è stato modificato). La versione selezionata usata da LIVE_SHADOW è indicata in `models/nowcast_ml/experimental/real_radar/index.json` (ultima voce con checkpoint presente); per cambiare modello shadow basta aggiungere una nuova versione all'indice.
- **Metriche**: `metrics/nowcast_ml_real/nowcast_ml_real-20261231T152909Z.json` (1,69 MB, completo) e `metrics/nowcast_ml_real/latest.json` (puntatore + numeri chiave).

## 6. Riproduzione, test, CI

```bash
python -m pytest tests -q
python -m engines.nowcast_ml.real_experiments --root . --epochs 25 --n-boot 5000
python -m engines.nowcast_ml.real_shadow --root . --k-tiles 4 --retention-days 30
```
- Test locali (Python 3.14.7, pytest 9.1.1): `pytest tests -q --capture=sys` → **140 passed, 1 skipped** (16 nuovi: `tests/test_nowcast_real_experiment.py`, `tests/test_nowcast_shadow.py`). Coprono: lead utilizzabili/esclusi, target mancanti mai zero, maschera validità, metriche e soglie n.d., advezione phase correlation, varianti sbilanciamento senza duplicazione, checkpoint immutabile, nessuna promozione, nessuna modifica ai checkpoint seed, test valutato una sola volta, guardia LIVE_SHADOW predizione-prima-del-target, verifica differita con qualità/maschera target, manifest, retention.
- CI GitHub: `Tests (pytest)` run **52990697735** su commit `64d276d` → **success**; workflow training run **52990718958** → **success** (step 6+7 ok); workflow LIVE_SHADOW run **52991098914**, **52991289132** → **success**.
- Nota: i commit del bot (`f7698f7`, `82df338`, `bbd52fa`) non riattivano `tests.yml` per design di GitHub Actions (`GITHUB_TOKEN`); la CI verde è sul commit di codice `64d276d` e sul commit di documentazione.

## 7. Limiti e problemi aperti

1. **Statistica debole**: validation 12 giorni / 72–216 campioni per lead; test 16 giorni contigui / 1 solo blocco evento (bootstrap evento non informativo) e **secco** (19 campioni-lead con pioggia ≥0,5 mm/h, 0 pixel ≥10 mm/h). Il risultato MSE del test (+1,4% medio) non è significativo per lead (IC90 include 0 in 7/10) e non c'è evidenza sui fenomeni intensi (CSI@5 = 0,0 sul test).
2. **Validation peggiore della persistenza** per tutte le varianti (−1,05% la migliore): il modello non è un candidato SHADOW VALIDATED; resta livello 1.
3. **Shift stagionale/dominio**: train maggio–ottobre secco, validation novembre umido, test dicembre secco; solo 4 issue/giorno (10:45–11:00 UTC), 6 tile uniformi per issue (la maggioranza dei campioni è asciutta).
4. **Contesto assente**: RainViewer/NWP non presenti in REAL_RADAR → maschera 0; le baseline seed sono state addestrate con contesto NWP diverso (dominio diverso, penalizzate).
5. **Target +50/+55 assenti**: non addestrabili finché l'archivio non copre quegli offset. Lead +20/+35/+60 senza eventi ≥0,5 mm/h nel test.
6. **Soglie alte**: nel test nessun evento ≥10/20/50 mm/h; la valutazione di quei regimi è impossibile oggi (n.d. dichiarato). In validation il modello prende pochi hit ≥10 mm/h (CSI 0,24 a +5, 0,08 a +10, 0,03 a +15/+35, 0,44 a +20, 0 a +25/+30/+45, 0,04 a +60).
7. **Architettura**: MLP densa su patch 16×16 senza condivisione spaziale/conv o tracking; `arch_small` vince per minor overfit (train loss 64→49 q²), non per capacità.
8. **Sbilanciamento**: focal/pesi pixel/strati peggiorano la validation; `event_balanced` è inerte su questo split (tutti eventi da 24 campioni). Nessuna tecnica di duplicazione usata.
9. **Advezione** implementata come phase correlation globale (solo traslazione intera, niente flusso denso); sul test secco il suo skill MSE è un artefatto di predizioni quasi nulle.
10. **LIVE_SHADOW**: 8 confronti su 1 issue non bastano; il run schedulato ogni 15 min continuerà a registrare/verificare. Da monitorare crescita file e retention 30 giorni (~1,4 MB/ora stimati con 4 tile × 10 lead).
11. **Overfitting / early stopping**: 25 epoche fisse da protocollo pre-registrato; nessuna selezione dell'epoca su validation (da esplorare in un esperimento successivo, senza riusare il test).
12. **Promozione**: nessun gate multi-lead pre-registrato; nessuna attivazione. Per SHADOW VALIDATED servono più giorni/eventi, test umido e gate ex-ante.

## 8. File introdotti/modificati in Fase 3A

- Nuovi: `engines/nowcast_ml/real_experiments.py`, `engines/nowcast_ml/real_shadow.py`, `.github/workflows/nowcast-real-experiment.yml`, `.github/workflows/nowcast-shadow.yml`, `tests/test_nowcast_real_experiment.py`, `tests/test_nowcast_shadow.py`, `docs/NOWCAST_EXPERIMENTS.md`, `models/nowcast_ml/experimental/real_radar/**`, `metrics/nowcast_ml_real/**`, `data/datasets/LIVE_SHADOW/{predictions.jsonl,verified.jsonl,manifest.json}`.
- Modificati: `src/shadow_eval.py` (formato compatto + metriche verifica + manifest/retention, retro-compatibile), `engines/nowcast_ml/multilead.py` (`load_weights` inferisce `hidden` dalle forme dei pesi, nessun cambio di architettura).
