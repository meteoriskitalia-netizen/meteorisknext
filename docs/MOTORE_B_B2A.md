# Motore B — Fase B2A: recorder, ontologia, eventi, Doppler, Teacher/Student

**Data:** 2026-12-31 · **Repo:** `meteoriskitalia-netizen/meteorisknext` (main).
**Autorizzazione:** solo B2A (correzione recorder + verifica acquisizione radar; schema archivio,
ontologia, livelli, eventi indipendenti, pipeline Doppler, infrastruttura confronto
Teacher/Student). **NON autorizzati:** training, acquisizione massiva, B3–B9, modifiche a
MeteoRisk-Light-v2 (sola lettura).

## 1. Correzione P1 — parser XML DWD `mesocyclones`

Bug B1: `site = ev.findtext(".//elevations/elevation")` restituiva il testo ("1.5") e
`site.attrib` sollevava `AttributeError`; il `try/except: continue` scartava gli eventi in
silenzio e lo stato avanzava.

Correzione (`engines/structure_ml/recorder.py`):
- `parse_meso_document(xml_bytes, fname)` -> `{events, errors, n_events, empty, has_events,
  sha256, bytes, root}`; `parse_meso_xml(xml_bytes, fname, errors=None, raise_on_error=False)`
  mantiene la firma legacy e non solleva mai salvo `raise_on_error=True` (classe `MesoXMLError`).
- **Namespace**: tutti i tag/attributi sono confrontati per *local name* (default namespace,
  prefissi, attributi prefissati); testato con XML reale + due varianti namespace.
- **Multipli `<event>`**: iterazione su tutti gli elementi `event` (caso reale:
  `meso_20261231_1400.xml` contiene 2 eventi con stesso orario e sito, ~28 km di distanza).
- **Elevazioni**: `elevation` lette come `{site: [angoli]}` dall'attributo `site` e dal testo
  separato da virgole (es. `1.5,4.5`); multi-sito (`tur`+`mem`, `asb`+`boo`, `eis`+`isn`).
- **Campi mancanti**: obbligatori (`time`, `lat`, `lon`) -> evento saltato con errore
  `event_skipped_missing_fields`; opzionali mancanti -> `None` e `missing_optional_fields`;
  numeri non validi -> `bad_number` e valore `None`; elevazioni non valide -> `bad_elevation_value`.
- **XML vuoto valido** (solo `<radar-stations>`, 173 B): 0 eventi, 0 errori (`empty=True`).
  **Byte vuoti**: errore `empty_file`. **XML malformato/troncato**: errore `malformed_xml`, 0 eventi.
- **Nessun errore silenzioso nel recorder**: errori in `data/structure_ml/recorder_errors.jsonl`;
  XML originali non vuoti (e malformati) conservati byte-identici in
  `data/structure_ml/meso_xml/YYYY/MM/`; `last_meso_file` avanza solo oltre file scaricati,
  parsati e con eventi risolti; i fallimenti transitori (fetch, parse, download volume,
  eccezioni) sono ritentati fino a `--max-attempts` (default 3) e poi registrati come
  `failed_events`/`failed_files`; gli eventi già processati non si ripetono.
- **Chiave osservazione**: `dwd-<site>-<YYYYMMDDTHHMMSSZ>-<6hex>` (time+site+lat/lon arrotondati).
  L'`ID` XML DWD **non** è persistente (misurato: ID 2/3/9 riusati per eventi diversi e ID che
  cambiano nella stessa cella, es. `mem` 13:35 ID 9 → 13:40 ID 8, 4,6 km in 5 min).
- **Verifica reale eseguita**: listing DWD 2026-12-31: 576 XML, 119–124 KB totali, 10 XML con
  eventi (566 vuoti), **11 eventi**, 3 multi-sito, 1 XML con 2 eventi, 0 errori di parsing.
  Recorder eseguito su `main`: evento `dwd-isn-20261231T124500Z-e48338` → 15 celle (1 positiva,
  48,9 dBZ), evento `dwd-eis-20261231T125000Z-d89a54` → 4 celle (1 positiva, 41,7 dBZ);
  20 file per evento (10 DBZH + 10 VRADH), 4.214.414 B e 3.104.995 B; manifest compatti in
  `data/structure_ml/events/manifests/`; `last_meso_file` da `1135` a `1330`; 0 errori.
  Le righe registrate portano `label_level="L0"`, `label_source`, `label_timestamp_utc`,
  `event_id`, `dwd_event_id`, `label_semantics` ("proximity ... NOT rotation measured").

## 2. Ontologia multilabel (9 classi + astensione)

File: `engines/structure_ml/schemas/ontology_v1.json`, validatore `engines/structure_ml/labels.py`.

Classi (multilabel, sovrapponibili, nessuna one-hot): 1 `convective_cell`, 2
`intense_convective_cell`, 3 `organized_convective_cell`, 4 `supercell`, 5
`rotation_signature`, 6 `squall_line`, 7 `bow_echo`, 8 `hail_potential`, 9 `dissipation`.
Stati per ogni classe: `PRESENT`, `NOT_PRESENT` (evidenza di assenza), `UNCERTAIN`
(ambigua/insufficiente), `UNKNOWN` (dato mancante). Regola anti-singola-feature: per L0/L1 una
classe `PRESENT` richiede **≥2 tipi di evidenza distinti** e i tipi obbligatori della classe
(es. `supercell` e `rotation_signature` includono `doppler`; `squall_line`/`bow_echo`
`morphology`/`temporal`). Nessuna soglia numerica nell'ontologia: staranno in config versionate
da calibrare. `supercell` da XML DWD mesocyclone è al più un proxy L0/L1, mai conferma.

## 3. Livelli di affidabilità L0–L3

File: `engines/structure_ml/schemas/label_schema_v1.json`; ogni record etichetta richiede:
`label_id`, `ontology_version`, `event_id`, `timestamp_utc`, `source`, `reliability_level`,
`method`, `labels` (tutte le 9 classi), `class_evidence`, `evidence`, `created_at`.

| Livello | Significato | Requisiti verificati dal validatore | Verità meteo? |
| :--- | :--- | :--- | :--- |
| **L0** | pattern rilevato automaticamente | fonte, timestamp, evento, metodo, ≥1 evidenza; `PRESENT` con ≥2 tipi | **NO** (dichiarato) |
| **L1** | classificazione supportata da evidenza radar | come L0 + ≥1 evidenza radar (riflettività/Doppler/morfologia/temporale/geometria) | no (non rivista) |
| **L2** | rivista da esperto | `review`: reviewer, reviewed_at, decision (confirmed/rejected/modified) | sì |
| **L3** | confermata da fonte indipendente | `confirmation`: independent_source ≠ source etichetta, reference, confirmed_at, is_independent=true | sì |

Le etichette esistenti (seed 108, righe recorder) **non** vengono migrate automaticamente;
`label_level` sulle righe B2A è un'annotazione di provenienza L0.

## 4. Eventi indipendenti

File: `engines/structure_ml/events.py` (CLI `python -m engines.structure_ml.events`).
Identità persistente ancorata alla prima osservazione del componente spazio-temporale:
`indep-<YYYYMMDDTHHMMSSZ>-<site>-<sha1(prima obs)[:8]>`; una nuova osservazione entro il gate
(dt ≤ `link_min`, distanza ≤ `link_km`, parametri espliciti) entra nello stesso evento senza
cambiare ID; un'osservazione che collega due eventi già esistenti li fonde nell'ID più antico e
registra `merge_relations`; nessuno split a ogni osservazione. L'ID DWD è solo un attributo di
audit (riusato tra eventi e variabile nello stesso evento).

Report misurati (parametri operativi provvisori `link_km=20`, `link_min=30`, da validare):
- **seed 108**: 6 osservazioni → **5 eventi indipendenti** (eventi 2 e 3 `ros` 12:55/13:00 fusi);
  ID DWD 2 riusato da 3 eventi indipendenti.
- **48 h DWD (2026-12-31)**: 576 XML → 11 eventi/10 XML → **7 eventi indipendenti**
  (fusioni: 12:45+12:50 `isn/eis`; 13:35+13:40 `mem`; 13:50+14:00 `eis`; 13:55+14:00 `eis`;
  i due eventi delle 14:00 restano separati, ~28 km). 2 eventi con ID cambiato dentro l'evento;
  ID 3 e 9 riusati tra eventi indipendenti.

## 5. Pipeline Doppler (VRADH) — solo misure, soglie da calibrare

File: `engines/structure_ml/doppler.py` + `schemas/doppler_params_v1.json`.
Riuso (read-only) di `MeteoRisk-Light-v2/scripts/radar_engine/doppler.py`: lettura ODIM VRADH,
dealias region-based con periodicità azimutale 0/360, shear azimutale, geometria 4/3.
Aggiunte B2A: parametri tutti espliciti (nessun default scientifico nascosto), geometria gate
lat/lon, `qc_measurements`, `couplet_measurements`, `rotation_persistence_tracks`. Verificato su
VRADH reale DWD `mem` el 0,5°: valid_fraction 0,3636, near-Nyquist 4,46% dei validi, dealias
`unresolved` con 621 regioni/456 gate irrisolti, |shear| p50 0,665 / p99 69,9 / max 1476,7
(m/s)/km vicino al radar → serve calibrazione (geometria, range minimo, QC) prima di ogni soglia.
Nessuna classe di ontologia viene assegnata dalla pipeline.

## 6. Confronto Teacher/Student — infrastruttura (nessun training)

File: `engines/structure_ml/comparison.py`. Confronta gli stessi campioni etichettati con
bootstrap **appaiato per evento indipendente** (non per riga): modelli
`doppler_baseline`, `logistic_regression`, `mlp`, `teacher`, `student`; metriche ROC-AUC, PR-AUC,
Brier, ECE (dove i punteggi sono probabilità). Regola: `distillation_authorized=true` solo se il
Teacher batte la migliore baseline sulla metrica primaria (default PR-AUC) con IC bootstrap
inferiore > 0, ROC-AUC non peggiore, e soglie minime di eventi/positivi (parametriche).
Verifica input Student: deve richiedere `dbzh` + `temporal` e **non** `doppler` (Doppler solo
opzionale). Test con dati sintetici: vantaggio netto → autorizzato; Teacher uguale/assente/
insufficiente → non autorizzato. Nessun modello addestrato, nessun checkpoint scritto.

## 7. Patrimonio riutilizzato e compatibilità (nessun trasferimento automatico di pesi)

| Risorsa esistente | Uso in B2A | Note / compatibilità |
| :--- | :--- | :--- |
| `engines/structure_ml/recorder.py`, `odim.py` | corretti/estesi (non riscritti da zero) | `odim.load_scan` mantiene chiavi legacy + aggiunge NI/wavelength/source/ISO/az_center; `volume_cells` invariato (soglie 35 dBZ/3 km²/finestra 5 km non toccate) |
| `engines/structure_ml/features.py`, `model.py`, `train.py`, `infer.py` | non modificati; `features.py` riusato da `comparison.py` | baseline logistic/MLP e gate esistenti invariati; nessun training eseguito |
| `engines/nowcast_ml/*` (Motore A) | non toccato | possibili input B (senza dipendenza): timestamp/QC/sequenze, feature radar, maschere; condivisione futura di recorder/archivio/manifest (B9 o accordo separato) |
| `MeteoRisk-Light-v2/scripts/radar_engine/doppler.py` | riuso read-only di dealiasing/shear/lettura VRADH | adattato a DWD NI (`dataset1/how/NI`) e parametri espliciti; attribution nel docstring |
| `.../severe_stack.py`, `morphology.py`, `taxonomy.py`, `tracking.py`, `storm_tracking.py`, `preprocess.py`, `source_opera.py`, `history.py` | valutati read-only (docstring/funzioni) | **non portati in B2A**: candidati per B3+ (tracking, MESH/overhang, morfologia, tassonomia multi-asse); unità/timestamp da verificare caso per caso; licenze v2 da riconciliare prima di copiare codice/dati |
| `work_euro_tracker/REPORT.md`, `ARCHITETTURA_STRUTTURE_ML.md` | riferimenti di progetto | ORD 24 h, stime costi, niente dati trasferiti |
| Dati `data/structure_ml/seed_cells_108.json` | lasciato congelato (legacy) | 108 celle/6 eventi→5 indipendenti; non riscritto |
| `src/summarize.py`, `src/verify_gate.py`, `site/build.py` | non modificati | leggono `events/*.jsonl` (nuove righe compatibili: campi extra ignorati) |

## 8. Problemi aperti (non risolti in B2A)

1. **Nessuna acquisizione massiva**: ORD non implementato; solo 2 eventi DWD registrati (19 celle).
2. **Soglie Doppler e soglie weak-label non calibrate**: `doppler_params_v1.json` è placeholder;
   lo shear vicino al radar è dominato dalla geometria; serve analisi su stagione convettiva.
3. **Teacher/Student**: nessun addestramento (vietato in B2A); `teacher_samples.npz` non esiste;
   Teacher resta stub; il confronto è solo infrastruttura.
4. **Etichette**: il recorder produce ancora la regola binaria proxy (1 positiva/evento, entro
   5 km dal punto DWD); 9 classi non popolate; gate B1 (≥10 positivi per fold) irraggiungibile.
5. **Storage/retention/licenze ORD**: decisione e budget non approvati; ORD termini da ri-verificare.
6. **Workflow**: il recorder resta eseguito dal job giornaliero `train-structure.yml` (max 2
   eventi/run, finestra DWD 48 h): con >2 eventi/giorno il ritardo può superare 48 h; serve
   workflow dedicato più frequente (non modificato in B2A per non toccare aree condivise).
7. **Sito multi-radar**: per eventi multi-sito si usa il primo sito elencato (compatibilità);
   scelta del radar più vicino da implementare.
8. **Doc storico**: `docs/LEARNING_ENGINE.md` riporta Brier 0,049 vs 0,0729 misurato (P12 B1) e
   afferma recorder ORD non implementato (vero); aggiornamento non fatto in B2A.
