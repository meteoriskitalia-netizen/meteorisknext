# FULL-TERRITORY + ALL-FRAMES (Engine A, EXPERIMENTAL)

Nuovo esperimento separato da `REAL_RADAR_*` (Fase 3A) e dal seed storico.
Nessuna promozione, nessuna attivazione, checkpoint nuovi immutabili.

## Perche'

Il dataset Fase 2/3A usava 6 tile 16×16 km per issue e 4 emissioni/giorno nella
fascia 10:45–11:00 UTC: ~2% dei tile di terra e ~1,4% degli slot SRI giornalieri.
Il modello vedeva quindi una piccola porzione del Paese e una sola ora del giorno.
Questo esperimento copre **tutta la griglia SRI 1400×1200 (terra + mare)** e
**tutti i frame SRI ogni 5 minuti** disponibili nell'archivio pubblico.

## Griglia full (terra + mare)

`data/nowcast_ml/full_grid.npz` (nuovo, `italia_grid.npz` invariato):

| Voce | Valore |
| :--- | ---: |
| griglia SRI | 1400 × 1200 px, 1 km (1.680.000 km²) |
| tile 16×16 km | 88 × 75 = **6.600** (non sovrapposti; ultima riga 8 px in griglia + 8 fuori) |
| pixel di terra | 304.935 (tile con terra ≥1: 1.474) |
| pixel di mare | 1.375.065 (tile tutto-mare: 5.126) |
| copertura | 100% della griglia; pixel fuori copertura radar restano `valid=False` |

## Frame: tutti gli slot da 5 minuti

Fonti: DPC Radar API pubblica (`radar-api.protezionecivile.it`, SRI 1 km, PT5M).
Gli shard giornalieri `full/YYYY-MM-DD.npz` (q uint8 1400×1200 + valid packbits +
slot_ms) sono sul branch orphan **`radar-archive`**; su `main` solo manifest e
statistiche. I frame `frames/YYYY-MM-DD/*.npz` del recorder live restano intatti.

- Giorni dell'archivio del dataset: 81 giorni del manifest `REAL_RADAR_*`
  (2026-05-21 → 2026-12-16) con lo stesso split per giorno (train 53 / val 12 /
  test 16, 0 giorni condivisi) + 2 giorni extra con RainViewer (2026-12-30/31).
- Issue = ogni slot T con T−10, T−5, T presenti e almeno un target T+5..T+60
  presente (nel giorno UTC). I target mancanti sono `LEAD_OBSERVED=0` ed esclusi
  da loss e metriche (mai zero pioggia); le maschere di validità sono conservate.
- Dataset `REAL_RADAR_FULL` = manifest `data/datasets/real_radar_full/manifest.json`
  (mai materializzato: sarebbe >1,5 TB; il training streamma gli shard).

## Contesto esterno (fuori dal radar DPC): RainViewer

`features.py` prevede già 18 feature RainViewer + 1 maschera (settori W/Wfar/N/Nfar/NW/SW,
approccio, massa/centroide a monte, eco nel dominio). Ora sono **attivate davvero**
con i record osservati archiviati in `data/rainviewer/*.jsonl` (solo `kind=past`,
finestra ≤600 s, mai nowcast):
- coperti: 2026-12-30 (dalle 18:40Z) e 2026-12-31 (archivio recorder), split `extra`;
- 2026-05-21 → 2026-12-16: nessuno storico RainViewer disponibile → maschera 0
  (dichiarato, nessun dato inventato);
- NWP: nessun archivio storico per queste date → maschera 0 (come in REAL_RADAR).

## Training in streaming

`engines/nowcast_ml/full_territory.py train`:
- modello `MultiLeadMLP` (843 → 32 → 16 → 3072, 12 lead diretti, skip di persistenza),
  warm start dal checkpoint 3A `arch_small_32_16` (solo REAL_RADAR, nessun seed);
- una passata = tutti gli issue (≈285/giorno × giorni) di tutti i giorni di train;
  ogni issue estrae un sottoinsieme uniforme casuale di `batch_tiles` tile da
  TUTTI i 6.600 (nessuna esclusione geografica o oraria);
- loss MSE pesata per lead sui soli pixel validi (input e target validi, lead
  osservato); Adam lr 1e-3; nessun campionamento condizionato al target.

## Valutazione (full grid, terra + mare)

`engines/nowcast_ml/eval_italia.py --full-shards ... --grid data/nowcast_ml/full_grid.npz`:
tutti i 6.600 tile; schedule deterministico un issue ogni `stride` slot da 5 min
(default 12 = ogni 60 min, 24/giorno) su tutti i giorni dello split; metriche per
lead: MSE/skill vs persistenza, MAE/bias, CSI/POD/FAR a 0,5/2/5 mm/h, separate per
**terra** e **mare** (maschera possesso + land mask) e aggregate. Output:
`metrics/nowcast_ml_italia_full.json`. Il vecchio `metrics/nowcast_ml_italia.json`
(griglia terra 2.610 tile) non viene toccato.

## Comandi

```bash
# costruzione griglia (fonti DEM/geojson non committate)
python pipelines/build_full_grid.py --geojson province_italiane.geojson --orography orography_it_0p05.json
# manifest dataset (dagli shard/meta locali)
python pipelines/build_real_radar_full.py --meta-dir cache/meta
# training + valutazione
python -m engines.nowcast_ml.full_territory train --root . --shards-dir /tmp/radar_full/full \
  --epochs 1 --batch-tiles 128 --init models/nowcast_ml/experimental/real_radar/nowcast_ml_real-20261231T152909Z/variants/arch_small_32_16.npz --include-extra-rv --save
CKPT="$(ls -dt models/nowcast_ml/experimental/full_territory/nowcast_ml_full-*/ | head -1)model.npz"
python -m engines.nowcast_ml.eval_italia --root . --grid data/nowcast_ml/full_grid.npz \
  --model "$CKPT" --full-shards /tmp/radar_full/full --full-splits val,test,extra --full-stride 12 \
  --out metrics/nowcast_ml_italia_full.json
```


## Risultati misurati (2027-01-01, run locale registrato)

- **Dataset (83 giorni, 2026-05-21 → 2026-12-16 + 2026-12-30/31)**: 23.903 frame
  su 23.904 attesi (unico slot mancante 2026-11-25 00:25Z, non pubblicato dalla
  fonte); train 53 gg / 15.264 frame / 15.105 issue, val 12 gg / 3.455 frame /
  3.417 issue, test 16 gg / 4.608 frame / 4.560 issue, extra 2 gg / 576 frame /
  570 issue; 156.103.200 tile-sample; shard **674.324.005 B** (branch orphan
  `radar-full-archive`, commit `291e2173fe`, 0 parent, 83 file; `radar-archive`
  resta per il recorder live); TIFF sorgente 9,72 GB; materializzato ~1,24 TB.
- **RainViewer**: 348 issue con maschera 1 (2026-12-31: 285/285; 2026-12-30:
  63 dalle 18:40Z); 0 sugli 81 giorni storici (maschera 0).
- **Training** (`nowcast_ml_full-20270101T035145Z`, EXPERIMENTAL livello 1,
  active/promoted false, sha256 `246459f204aab66732db9ab667cbb4ca94a7dba0dd19e403855d0f0f776c37ca`,
  290.422 B): 1 epoca su 55 giorni (53 train + 2 extra RV), 15.675 issue,
  2.006.400 campioni (128 tile/issue da tutti i 6.600), 15.840/15.840 frame usati
  (15.785 come input, 15.675 come target), 6.600/6.600 tile coperti
  (min 239, max 374, media 304 per tile), loss 0,000772, 2.480 s (~41 min) su
  CPU 20 thread, working set ~0,65 GB.
- **Valutazione** (tutti i 6.600 tile, 6 issue/giorno ogni 4h, maschere valide):
  test 16 gg / 96 issue: skill MSE medio lead **+7,95%** (terra **+16,82%**,
  mare **+2,09%**); MSE 20,23 vs 21,98 q²; MAE 0,480 vs 0,482 (terra 0,424 vs
  0,479; mare 0,508 vs 0,483). CSI sotto persistenza (0,5: 0,304 vs 0,446;
  2: 0,201 vs 0,310; 5: 0,154 vs 0,188). Val: skill +4,78% (terra +3,64%,
  mare +5,73%). Extra RV (2 gg): skill −9,12% (fuori distribuzione, n=12 issue).
  Confronto 3A patch (stesso split test ma 6 tile/issue, 4 issue/giorno, 384
  campioni): skill +1,41%, CSI@0,5 0,339 vs pers 0,324.
- **Limiti**: 1 epoca, 1 seed, nessuna selezione in validation; bootstrap
  giorno IC90 positivo solo a +15/+20 sul test; CSI/POD/FAR peggiori della
  persistenza (MSE guadagna sulle intensità alte, la soglia penalizza il
  modello); RainViewer attivo solo su 2 giorni e il modello non mostra
  vantaggio su quei giorni; NWP assente (maschera 0); 6 issue/giorno in
  valutazione (non tutti i 288 slot); mare con copertura radar parziale.


## Multi-epoca, selezione validation, metriche complete v2 e GitHub Actions (2027-01-01)

### Cosa e' stato aggiunto

- **Trainer** (`engines/nowcast_ml/full_territory.py`): `--select-on-val` valuta la
  validation (schedule deterministico, default `--val-stride 96` = 3 issue/giorno
  x 12 giorni = 36 issue, tutti i 6.600 tile) dopo OGNI epoca, salva snapshot
  locali non committati (con sha256) e sceglie l'epoca migliore con criterio
  PRE-DICHIARATO: `max skill_mean_leads_all = 1 - mean_leads(MSE_model_q) /
  mean_leads(MSE_persistence_q)` su tutti i pixel validi. In caso di parita'
  vince l'epoca piu' bassa. Il test non viene mai usato per selezionare. Il
  checkpoint finale e' quello dell'epoca scelta (stato EXPERIMENTAL livello 1,
  active=false, promoted=false, immutabile).
- **Metriche complete** (`engines/nowcast_ml/full_metrics.py`, schema
  `meteorisk-nowcast-ml-italia-full/2`): soglie 0,5/2/5/10/20/50 mm/h,
  MSE/RMSE/MAE/bias/Pearson correlation per modello e persistenza,
  CSI/POD(recall)/FAR/precision/F1 per soglia/lead/scope (all/land/sea),
  FSS (scala 5 e 20 px = 5/20 km, formula identica a `multilead.fss_score`,
  pool di numeratore/denominatore) su un sottoinsieme deterministico di issue
  (1/giorno, 16 issue test, 192 lead-issue), bootstrap a blocchi per giorno
  (unita' = giorno UTC, 5000 ricampionamenti, seed 20270101; NESSUN bootstrap
  i.i.d. sui pixel; event bootstrap non applicabile e dichiarato), selezione
  esatta degli slot dal file di verifica v2 (`--prod-verification`), conteggi
  per-slot (`--per-slot`), confronto v2 (`compare-v2`) e valutazione parallela
  per giorno (`--workers`, ProcessPoolExecutor).
- **Workflow**: `nowcast-full-territory.yml` aggiornato (fetch da
  `radar-full-archive`; `timeout-minutes` su ogni step: test 15, fetch 25,
  train 300, eval 45, commit 15; job 360; concurrency `ml-train-shared`; input
  `commit_result`; log di `fetch_elapsed_s`, `du -sb` shard, `.git`,
  `/usr/bin/time -v` con Maximum resident set size, timestamp inizio/fine
  train/eval, riepilogo eval). Nuovo `nowcast-full-evals.yml` (workflow_dispatch,
  concurrency `ml-eval-shared`, timeout per step: install 10, fetch 10, eval 20,
  commit 10, job 30) per valutazioni di supporto su Actions.

### Comandi

```bash
# training multi-epoca con selezione validation (su Actions o locale)
python -m engines.nowcast_ml.full_territory train --root . --shards-dir /tmp/radar_full/full \
  --grid data/nowcast_ml/full_grid.npz --epochs 4 --batch-tiles 128 --lr 0.001 --seed 20261230 \
  --init models/nowcast_ml/experimental/real_radar/nowcast_ml_real-20261231T152909Z/variants/arch_small_32_16.npz \
  --include-extra-rv --select-on-val --val-stride 96 --val-offset 0 \
  --snapshot-dir /tmp/epoch_snapshots --save

# metriche complete test (12 issue/giorno ogni 2h, 16 giorni = 192 issue) + FSS
python -m engines.nowcast_ml.full_metrics eval --root . --shards-dir /tmp/radar_full/full \
  --grid data/nowcast_ml/full_grid.npz \
  --model models/nowcast_ml/experimental/full_territory/nowcast_ml_full-20270101T112429Z/model.npz \
  --splits test --stride 24 --offset 0 --workers 2 --fss --fss-issues-per-day 1 --fss-scales 5,20 \
  --out metrics/nowcast_ml_italia_full_v2.json

# confronto produzione v2 sugli stessi slot verificati (5 giorni prod, 213 slot)
python -m engines.nowcast_ml.full_metrics eval --root . --shards-dir <prod_days> \
  --grid data/nowcast_ml/full_grid.npz --model <ckpt full2> \
  --days 2026-12-24,2026-12-25,2026-12-26,2026-12-27,2026-12-30 \
  --prod-verification <nowcast_verification.json> --prod-window 08:00-13:00 \
  --thresholds 0.5,2.0,5.0 --leads 15,30,60 --per-slot --workers 5 --out prod_eval.json
python -m engines.nowcast_ml.full_metrics compare-v2 --root . --metrics prod_eval.json \
  --verification-json <nowcast_verification.json> --out metrics/nowcast_ml_italia_full_v2_vs_v2.json
```

### Misure reali su GitHub Actions (ubuntu-latest, 4 vCPU / 16 GB)

- **Run di misura 1 epoca** (`workflow_dispatch` run `53128754044`, commit
  `c17e4f1`, `epochs=1`, `test_stride=48`, `fss=false`, `commit_result=false`):
  job **success**, dispatch 10:58:04Z -> fine 11:03:46Z (**5m42s**). Checkout
  9 s; test suite 33 s; fetch shard orphan: **1-2 s**, `674.324.005 B`
  (`644 MiB`) in `/tmp/radar_full/full`, `.git` 705 MB; training step
  **3m50s** con epoca 1 = **194,5 s** (15.675 issue, 2.006.400 campioni, loss
  0,000772) + validation 35,2 s; RSS massimo training **2.244.004 kB**
  (~2,14 GiB); evaluation 96 issue in 50,4 s, RSS massimo **1.549.288 kB**.
- **Run completo 4 epoche** (run `53130044519`, commit `0df464fd`, default
  `epochs=4`, `test_stride=24`, `fss=true`, `commit_result=true`): job
  **success**, dispatch 11:09:55Z -> fine 11:27:07Z (**17m12s**). Fetch 1 s,
  training step 13m28s: epoche **177,4 / 168,8 / 170,1 / 170,8 s** (~2,9 min),
  validation **30,8 / 29,6 / 30,2 / 29,3 s**; RSS massimo training
  **2.256.332 kB** (~2,15 GiB); evaluation completa 192 issue + FSS in
  **2m32s**, RSS massimo **1.620.060 kB** (~1,55 GiB). Checkpoint e metriche
  committati su main (commit `da7ba27`).
- **Run extra eval** (`53132595695`, workflow `nowcast-full-evals.yml`,
  `d88daf3`): job **success** in 1m51s (validation completa 72 issue + full1
  recheck 192 issue, workflow `nowcast-full-evals.yml`).
- **Risposta "GitHub regge?"**: SI', con ampio margine. Sul runner standard
  4 vCPU/16 GB un'epoca costa ~3,0-3,2 min (vs 35-40 min su questo host
  locale, ~12x), picco RAM ~2,15 GiB su 16 GB, download 674 MB in ~1-2 s;
  il run da 4 epoche + eval completa costa 17 min su un limite di 6h. Con
  `timeout-minutes: 300` sullo step di training si potrebbero eseguire in
  teoria decine di epoche nello stesso job; il collo di bottiglia non e'
  GitHub ma la divergenza della validation dopo l'epoca 1 con lr costante.
  Checkout del solo main 9-10 s; il fetch dello shard orphan non scarica la
  storia del dataset.

### Modello selezionato e curva validation (run 4 epoche, 55 giorni)

Criterio pre-dichiarato: massimo `skill_mean_leads_all` su validation
(12 giorni val, 36 issue, tutti i 6.600 tile; test mai usato).

| Epoca | Train loss | Train s | Val s | Val skill all | Val skill land | Val skill sea | Val MSE mod/pers (q2) | Snapshot sha256 (12) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.000769 | 177.4 | 30.8 | **+4.86%** | +4.29% | +5.37% | 139.72 / 146.86 | `633232ce1919` |
| 2 | 0.000780 | 168.8 | 29.6 | -1.06% | -1.11% | -1.02% | 148.42 / 146.86 | `fcfdbbe9d341` |
| 3 | 0.000793 | 170.1 | 30.2 | -6.41% | -6.02% | -6.74% | 156.27 / 146.86 | `a38fa4c720e3` |
| 4 | 0.000777 | 170.8 | 29.3 | -7.48% | -7.12% | -7.78% | 157.84 / 146.86 | `2505e038d70b` |

**Selezionata l'epoca 1** (miglior validation, tie-break non necessario):
`nowcast_ml_full-20270101T112429Z`, `model.npz` **291.162 B**, sha256
`4a0432e82c32ad0bb0b301e8ee16cee585545ac15451de509082fb15fcdf033b`,
79.760 parametri, EXPERIMENTAL livello 1, `active=false`, `promoted=false`,
`test_used_for_selection=false`; `index.json` append-only (full1 intatto).
La baseline "senza correzioni" (Adam lr 1e-3 costante, nessuno schedule,
nessun early stopping oltre alla selezione) **peggiora e diverge** dopo
l'epoca 1: la selezione su validation e' l'unica difesa e recupera l'epoca 1.
Su questo host locale l'epoca 1 aveva prodotto pesi identici bit-per-bit al
checkpoint full1 (`246459f2...`, 6/6 array uguali, maxdiff 0.0); su Actions
(BLAS/CPU diversi) i pesi differiscono per arrotondamento numerico: sul test
full2 epoca1 dà skill +8,42% vs full1 +8,12% (differenza non sostanziale).

### Metriche complete test (selezionato, 16 giorni / 192 issue, stride 24)

- Aggregato: MSE 19,96 vs persistenza 21,79 q2; skill **+8,42%** (terra
  **+15,86%**, mare **+3,92%**); RMSE 4,39 vs 4,57; MAE 0,468 vs 0,474 (terra
  0,406 vs 0,456; mare 0,499 vs 0,482, peggio); bias -0,302 q; corr 0,556 vs
  0,636. Bootstrap per giorno (16 giorni): IC90 skill all [-6,18%, +16,29%]
  (include 0), terra [+13,67%, +20,94%] (positivo), mare [-17,34%, +15,19%]
  (include 0).
- CSI/POD/FAR/precision/recall/F1 per 0,5/2/5/10/20/50 mm/h (dettaglio in
  `metrics/nowcast_ml_italia_full_v2.json`): CSI modello **sotto** persistenza
  a 0,5/2/5/10/20 in tutti gli scope (es. all 0,308 vs 0,437 a 0,5; 0,213 vs
  0,321 a 2; 0,163 vs 0,201 a 5); a 50 mm/h eventi rarissimi (CSI 0,0085 vs
  0,0081, non informativo). Il modello e' piu' conservativo: precision piu'
  alta (0,668 vs 0,594 a 0,5), FAR piu' basso (0,332 vs 0,406), ma POD/recall
  molto piu' basso (0,352 vs 0,601) -> F1 e CSI peggiori.
- FSS (sottoinsieme 1 issue/giorno, 16 issue; scale 5/20 km): sotto
  persistenza a tutte le soglie 0,5-20 per all/land/sea; a 50 mm/h nessun
  evento in molti lead (FSS evaluabile 8/12 lead all/sea, 2/12 land, valore 0).
- Validazione completa (72 issue, 6/giorno): skill all +5,19% (terra +4,04%,
  mare +6,15%), IC90 [+1,71%, +8,16%]; CSI sotto persistenza come sul test.

### Confronto con produzione v2 (5 giorni prod, 213 slot verificati)

Stessi `source_slot`/lead 15/30/60/soglie 0,5/2/5 del file
`nowcast_verification.json` (sha256 `21e4f2ed...`, series generated_at
2026-12-30T22:49:41Z; 3.780 righe verified, 213 slot, 0 slot mancanti).
Domini: full2 = griglia SRI 1400x1200 (1,68M px; land 304.935; sea 1.375.065),
v2 = dominio nowcast v2 (~0,84M px variabile); CSI/POD/FAR normalizzati ma su
pixel diversi; v2 non pubblica MSE. Per i 4 giorni prod mancanti
(2026-12-24..27) sono stati scaricati 1.152 frame SRI (511.124.306 B TIFF,
~47 MB shard) in cache locale non committata; 2026-12-30 riusato.

- **mean CSI 9 celle**: full2 all **0,2018**, land 0,1862, sea 0,2173;
  persistenza full2 0,2905 / 0,2597 / 0,3110; **v2_orog 0,2652**,
  v2_no_orog 0,2718, persistenza v2 0,2955. Full2 **perde** contro v2 e
  contro la persistenza; v2_orog e' a sua volta sotto la persistenza v2.
- Per lead/soglia: full2 CSI 0,442/0,336/0,287 (lead 15, thr 0,5/2/5) vs
  v2_orog 0,537/0,369/0,257; lead 30 full2 0,259/0,186/0,169 vs v2 0,399/
  0,233/0,154; lead 60 full2 0,052/0,048/0,037 vs v2 0,250/0,118/0,069.
- MSE full2 sugli stessi slot (unica fonte MSE; v2 assente): all +0,45%
  (lead 15 +2,49%, 30 -0,28%, 60 +0,07%), land +4,12%, sea **-1,91%**.

### Confronto full1 e 3A patch

- **full1 stesso test/schedule** (192 issue, 12/giorno, 6.600 tile): skill
  +8,12% (land +15,77%, sea +3,49%), CSI 0,5/2/5 = 0,305/0,213/0,163 (full2
  0,308/0,213/0,163): differenze entro +/-0,003 CSI e +0,30/+0,08/+0,42 pp di
  skill; nessuna evidenza che le epoche extra migliorino il modello.
- **3A patch** (stessi 16 giorni test ma 6 tile/issue, 4 issue/giorno, 384
  campioni, 10 lead utilizzabili, dominio terra): skill +1,41%, CSI 0,5/2/5 =
  0,339/0,138/0,000 vs persistenza 0,324/0,111/0,000, MAE 0,590 vs 0,249.
  Confronto indicativo: dominio e campionamento diversi.

### Decisione

**Il modello NON e' un candidato per il gate** (nessuna promozione). Dati i
numeri: su test batte la persistenza in MSE (all +8,4%, land +15,9%) ma non
in CSI/POD/FAR/F1/FSS a tutte le soglie 0,5-20; su validation conferma (CSI
sotto persistenza; skill +5,2% con IC90 positivo); nei 5 giorni di produzione
batte la persistenza solo in MSE land (+4,1%), perde in MSE mare (-1,9%) e in
CSI contro persistenza e v2_orog (0,202 vs 0,265 vs 0,290). Gate mancanti:
CSI/POD/FAR/F1/FSS >= persistenza alle soglie operative; MSE skill con IC90
positivo su all e mare; superiorita' a v2 sugli stessi slot prod; training
stabile oltre l'epoca 1 (LR schedule/early stopping/regolarizzazione,
altrimenti la selezione si limita a recuperare l'epoca 1); piu' seed; piu'
giorni prod/test; contesto NWP storico (oggi maschera 0) e RainViewer
(storico assente); calibrazione/eventuale soglia tarata solo in validation;
FSS su tutti gli issue e dominio allineato alla verifica v2.
