# Engine B — `structure_ml`

**Cosa è**: motore ML per strutture convettive da Doppler europeo → sola riflettività 2D
(Italia). Due modelli appresi previsti:

1. **Teacher Doppler** (`teacher_latest.json`): MLP su patch Doppler grezze (VRADH/DBZH) per
   `p_rot`. Oggi `cold_waiting_for_doppler_patches` (init casuale deterministico, seed
   20261230, nessun peso serializzato): parte quando il recorder fornirà
   `data/structure_ml/teacher_samples.npz`. È il primo modello da addestrare appena arriva
   Doppler grezzo; non blocca lo Student.
2. **Student 2D** (`student_latest.json`): logistic regression L2 (λ=5, Newton) + MLP 1 hidden
   layer (8 tanh, Adam 80 epoche) su 12 feature di celle ≥35 dBZ; warm-start dai pesi
   precedenti, valutazione **leave-one-event-out** (nessun frame split casuale). È l'unico
   modello che gira su celle italiane senza Doppler.

**Dati**:
- `data/structure_ml/seed_cells_108.json`: seed dal prototipo verificato
  `work_euro_tracker` (6 eventi mesociclone DWD 29-30/12/2026, 108 celle, 6 positive; demo di
  pipeline, NON evidenza statistica).
- `data/structure_ml/events/YYYY-MM.jsonl`: celle registrate dal recorder DWD.
- `data/structure_ml/recorder_state.json`: ultimo XML `mesocyclones` controllato.
- **Recorder DWD** (`recorder.py` + `odim.py`): listing `opendata.dwd.de/weather/radar/mesocyclones/`
  → solo XML nuovi → per ogni evento (max 2/run) scarica `sweep_vol_z` (DBZH) e `sweep_vol_v`
  (VRADH) nella finestra evento, decodifica ODIM HDF5, estrae celle 2D ≥35 dBZ e le etichetta
  (cella più vicina all'evento entro 5 km). Primo run: inizializza il baseline allo snapshot
  corrente (il seed copre le 48 h attuali). Testato il decoder ODIM su un evento in cache
  (20 celle, 1 positiva); il download live di un nuovo evento è da esercitare.
- **ORD 24 h** (EUMETNET OPERA via MeteoGate/S3, 123 piattaforme Doppler, CH/HR/FR/HU vicino
  all'Italia): fonte verificata ma **recorder non ancora implementato** — prossimo passo.
  DWD e ORD hanno licenze aperte (DWD Open Data; ORD CC BY 4.0 / Etalab 2.0): verificare i
  termini prima della pubblicazione. RainViewer è escluso dal training di produzione.

**Gate B** (`src/verify_gate.py`): ≥2 fold con ≥10 positivi; ROC-AUC e PR-AUC del miglior
candidato > baseline obbligatorio `max_dbz`; ECE (5 bin) ≤ 0,10. Esito attuale (LOEO, 108
celle, 6 positive): logistic ROC-AUC 0,7745 / PR-AUC 0,1474 / ECE 0,047; MLP 0,5163 / 0,0700;
baseline `max_dbz` ROC-AUC 0,8284 / PR-AUC 0,2944 → gate **non superato**, stato
`learned_shadow`, `active:false`. Coerente col pilota (LOEO-AUC 0,773 vs 0,828).

**Inferenza** (`infer.py`): input JSON di celle (`{"rows":[...]}` o lista) → output con
`p_rot_logistic`, `p_rot_mlp`, `band`, `p_rot` (null finché non calibrato),
`label: "indizio appreso da Doppler europeo — NON rotazione misurata"`, `valid_italy:false`.

```bash
python -m engines.structure_ml.recorder --root . --max-events 2 --soft-fail
python -m engines.structure_ml.train --root .
python -m engines.structure_ml.infer --root . --cells cells.json --out predictions/structure.json
```
