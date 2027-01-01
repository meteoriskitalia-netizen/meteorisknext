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
