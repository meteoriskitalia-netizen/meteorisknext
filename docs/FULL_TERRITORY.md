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
