# Engine B — `structure_ml` (stato B2A, 2026-12-31)

Motore ML per strutture convettive da Doppler europeo → sola riflettività 2D (Italia).
**Stato onesto**: demo di pipeline, NON evidenza statistica; `active:false`, `learned_shadow`.

## Moduli

| Modulo | Ruolo |
| :--- | :--- |
| `recorder.py` | Recorder DWD: XML `mesocyclones/` (parser namespace-safe, errori registrati, XML originale conservato in `data/structure_ml/meso_xml/`), volumi `sweep_vol_z` (DBZH) + `sweep_vol_v` (VRADH), celle ≥35 dBZ, manifest compatto per evento, stato con retry (`--max-attempts`). |
| `odim.py` | Decoder ODIM HDF5 (`load_scan` con NI/wavelength/source/timestamp UTC/az_center + `scan_metadata`) e celle 2D (`volume_cells`, regola invariata: 35 dBZ, area ≥3 km², positiva = cella più vicina al punto DWD entro 5 km). |
| `archive.py` | Schema archivio: layout separato raw/processed/features/labels/manifest, manifest per osservazione (`schemas/archive_manifest_v1.json`), maschera di validità (hash/statistiche), validatore. Nessun volume grande in Git. |
| `labels.py` | Ontologia multilabel (9 classi + UNKNOWN/UNCERTAIN/NOT_PRESENT) e livelli L0–L3 (`schemas/ontology_v1.json`, `schemas/label_schema_v1.json`). Validatore etichette. |
| `events.py` | Eventi indipendenti: fusione spazio-temporale delle osservazioni con ID persistente, merge relations, report; CLI. |
| `doppler.py` | Pipeline VRADH: lettura ODIM, QC, dealiasing region-based, shear azimutale, misure di coppia/couplet, persistenza. Parametri espliciti (`schemas/doppler_params_v1.json`, non calibrati). |
| `comparison.py` | Infrastruttura confronto Doppler baseline / logistic / MLP / Teacher / Student con bootstrap per evento; gate del vantaggio Teacher prima della distillazione; verifica che lo Student non richieda Doppler. Nessun training. |
| `dataset.py`, `features.py`, `model.py`, `train.py`, `infer.py` | Student 2D legacy (12 feature scalari, logistic + MLP 8 hidden, LOEO). Invariati in B2A. |

## Etichette e livelli

Le righe del recorder portano `label_level="L0"`, `label_source`, `label_timestamp_utc`,
`event_id`, `dwd_event_id`, `label_semantics`. `label=1` significa **cella più vicina al punto
XML DWD entro 5 km** (1 positiva/evento): è un pattern automatico L0, **non** rotazione misurata
e **non** una supercella confermata. Le etichette legacy (seed 108) restano congelate; lo schema
B2A si applica ai nuovi record. Vedi `docs/MOTORE_B_B2A.md`.

## Comandi

```bash
python -m engines.structure_ml.recorder --root . --max-events 2 --soft-fail
python -m engines.structure_ml.events --xml-dir <dir> --out events_report.json
python -m engines.structure_ml.train --root .
```

## Dati e limiti

- `data/structure_ml/seed_cells_108.json`: seed legacy (6 eventi → 5 indipendenti, 108 celle,
  6 positive; demo).
- `data/structure_ml/events/YYYY-MM.jsonl`: celle registrate dal recorder (B2A: 2 eventi reali,
  19 celle, 2 positive) + `events/manifests/*.json` (metadati DBZH/VRADH, 20 file/evento).
- `data/structure_ml/meso_xml/YYYY/MM/`: XML DWD originali non vuoti (CC BY 4.0, DWD Open Data).
- **ORD 24 h** (EUMETNET OPERA) non implementato. I volumi HDF5 grezzi non sono committati:
  vedi `docs/MOTORE_B_RADAR_ARCHIVE.md` per schema, licenze, costi e retention.
- Teacher: `cold_waiting_for_doppler_patches`, nessun peso; confronto Teacher/Student
  predisposto ma non eseguito (nessun training in B2A).

Documenti: `docs/MOTORE_B_RADAR_ARCHIVE.md`, `docs/MOTORE_B_B2A.md`.


## Revival (2027-01-01) — acquisizione continua, weak label Doppler, tracking

- ecorder.py\: invocato ogni 10' da ecorder.yml\ (job cron-job.org), max 4 eventi/run, volumi grezzi solo nello stage \_structure_stage\ -> branch orphan \structure-archive\ (retention 7 giorni); su main solo JSON compatti (celle, weak labels, feature Doppler, manifest, calibrazione, XML).
- \doppler_metrics.py\ + \weak_labels.py\: dealias region-based VRADH, shear azimutale e couplet per cella, soglie a **quantile per scansione** (config \schemas/label_config_v1.json\), etichette L0 weak validate da \labels.py\ (9 classi; bow_echo/hail_potential/dissipation restano UNKNOWN senza prodotto verificato).
- \rchive_branch.py\: push orphan \structure-archive\ con \--force-with-lease\ e pruning per data.
- \	racking.py\: tracking base delle celle DBZH (15 km / 15 min, configurable) -> \data/structure_ml/tracks/tracks_latest.json\.
- evival_experiments.py\: nuovo dataset versionato (non sovrascrive i vecchi) + esperimenti logistic/MLP vs baseline max_dbz/p95_dbz con LOEO per evento indipendente e bootstrap; verdetto esplicito se campioni insufficienti.
Vedi \docs/STRUCTURE_REVIVAL.md\.
