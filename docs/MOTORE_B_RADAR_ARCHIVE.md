# Archivio radar Motore B — schema, licenze, costi e retention (B2A)

**Stato:** B2A — **progettazione + schema manifest + validazione**; **nessuna acquisizione massiva**
(autorizzazione B2A: correzione recorder e verifica acquisizione radar). Questo documento
fissa il contratto dell'archivio prima di qualsiasi raccolta estesa (fase successiva da
autorizzare).

Riferimenti nel codice: `engines/structure_ml/archive.py`,
`engines/structure_ml/schemas/archive_manifest_v1.json`,
`engines/structure_ml/schemas/doppler_params_v1.json`, `.gitignore`.

---

## 1. Principi

1. **Separazione netta dei livelli** (nessun file mescola dati grezzi e derivati):
   | Parte | Contenuto | Formato | Dove vive | In Git? |
   | :--- | :--- | :--- | :--- | :--- |
   | **Dati originali** (`original_data`) | file ODIM HDF5 scaricati così come pubblicati (SCAN per elevazione) | `.h5` | `radar_archive/raw/{source}/{radar}/{yyyy}/{mm}/{dd}/` (branch dati orphan / object storage) | **NO** (`.gitignore`: `data/structure_ml/radar_archive/`) |
   | **Dati elaborati** (`processed_data`) | array decodificati/quantizzati (DBZH, VRADH, maschera di validità, geometria) | `.npz`/`.zarr` | `radar_archive/processed/{source}/{radar}/{yyyy}/{mm}/{dd}/` | **NO** |
   | **Feature** (`features`) | feature scalari/patch per cella o volume, con riferimenti all'osservazione | `.jsonl`/`.npz` | `radar_archive/features/...` | solo piccoli indici, non gli array |
   | **Etichette** (`labels`) | record conformi a `schemas/label_schema_v1.json` (9 classi + UNKNOWN/UNCERTAIN/NOT_PRESENT, L0–L3) | `.jsonl`/`.json` | `data/structure_ml/labels/` (piccole) | sì se piccole e versionate |
   | **Manifest** (`manifest`) | 1 voce JSON per osservazione + catalogo | `.jsonl` | `radar_archive/manifest/{yyyy}/{mm}/` (catalogo dell'archivio) | no se in archive; i manifest compatti per-evento del recorder stanno in `data/structure_ml/events/manifests/` (pochi KB) |
2. **Ogni osservazione** (una scansione ODIM = una elevazione) ha nel manifest:
   `observation_id`, **timestamp UTC** (inizio/fine), **fonte** (`dwd`/`ord` + dettaglio),
   **radar** (id, WMO, NOD, lat/lon/quota), **qualità** (gain, offset, nodata, undetect,
   Nyquist + fonte, lunghezza d'onda, PRF, n_valid/n_total, valid_fraction, min/max, sha256/byte
   del file originale), **geometria** (product, elevazione, nrays, nbins, rstart, rscale, a1gate,
   portata max), **maschera di validità** (definizione `raw != nodata & raw != undetect`, forma,
   conteggi, `packbits_sha256`, riferimento allo storage della maschera).
3. **Identificativo osservazione** deterministico:
   `<source>:<radar>:<YYYYMMDDTHHMMSSZ>:<quantity>:el<gradi>` (es.
   `dwd:mem:20261231T135851Z:DBZH:el5.50`).
4. **Nessun volume radar grande nel repo Git.** `meteorisknext` è ~7,7 MB (misura B1); i dati
   grezzi DWD/ORD sono decine di GB/giorno (sotto). I manifest del recorder stanno su `main`
   solo in forma compatta (scan summary, non tutti i dettagli per scansione).

## 2. Formato ODIM misurato (DWD, 2026-12-31)

Misure reali su file `opendata.dwd.de/weather/radar/sites/` (solo pochi file scaricati):

- **Convenzione:** `ODIM_H5/V2_2`; prodotto `SCAN` (un file per elevazione, non PVOL).
- **Rete:** 17 siti DWD (`asb, boo, drs, eis, ess, fbg, fld, hnr, isn, mem, neu, nhb, oft, pro, ros, tur, umd`), 5 min.
- **Volume = 10 file per prodotto** con 10 elevazioni: `0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 8, 12, 17, 25°`.
  Le elevazioni basse hanno 360 raggi × 720 bin (rscale 250 m → 180 km), le alte 360 × 240 (60 km).
- **Stringhe di esempio (sito `mem`, volume 2026-12-31 13:55–13:59 UTC):**
  - DBZH: `ras07-stqual-vol5minng01_sweeph5onem_dbzh_09-2026123113590800-mem-10950-hd5`, 86.846 B (el 25°).
    Volume completo DBZH (10 file): **1.602.488 B**.
  - VRADH: `ras07-stqual-vol5minng01_sweeph5onem_vradh_00-2026123113555700-mem-10950-hd5`, 130.359 B (el 5,5°);
    el 0,5° (`_05-...135753`): 224.407 B. Volume completo VRADH (10 file): **1.430.815 B**.
  - **Totale volume Z+V: 3.033.303 B (~3,03 MB)**.
- **Metadati** (`dataset1`): `what` = startdate/starttime/enddate/endtime/product=SCAN;
  `where` = nrays, nbins, a1gate, elangle, rstart=0, rscale=250 m;
  `how` = startazA/stopazA (360), NI = **31,94 m/s** (dataset1/how/NI; Nyquist dual-PRF),
  wavelength 5,323 cm, highprf 1200 / lowprf 800 Hz, scan_index, task.
  `data1/what` = quantity (`DBZH` o `VRADH`), gain/offset/nodata/undetect:
  DBZH gain ≈0,002930 / offset −64,003; VRADH gain ≈0,003906 / offset −128,0; nodata 65535, undetect 0.
  Radice: `what.source = "WMO:10950,NOD:demem"`, `where` = lat 48,042145 / lon 10,219222 / height 724,4 m.
- **Valori reali VRADH el 0,5° (mem 13:57:53Z):** 94.255/259.200 gate validi (36,36%),
  min −31,942 / max +31,95 m/s, 4.202 gate (4,46% dei validi) con |v| ≥ 0,9·NI.
  Dealiasing region-based (parametri non calibrati, vedi §5): 621 regioni, 909 gate modificati,
  456 gate irrisolti (NaN), status `unresolved`; shear azimutale con |shear| p50 0,665,
  p99 69,9, max 1476,7 (m/s)/km — i valori enormi stanno nei gate più vicini al radar (geometria:
  arco di 1° a 0,6 km ≈ 10 m) e mostrano che **le soglie scientifiche vanno definite dopo
  l'analisi dei dati reali** (nessuna soglia è incorporata nella pipeline B2A).
- **Disponibilità DWD:** 48 h rolling. Listing misurato 2026-12-31: 5.761 file DBZH e 5.762 VRADH
  per il solo sito `mem` (≈576 volumi in 48 h); `mesocyclones/` 576 XML in 48 h (11 eventi in 10 XML,
  di cui 1 XML con 2 eventi, 3 eventi multi-sito; 566 XML vuoti da 173 B).

### Stime di volume (misurate su 1 volume, non misura di lungo periodo)

| Scenario | Byte/volume | Giorno/sito (288 vol.) | 17 siti/giorno | 48 h (finestra DWD) |
| :--- | ---: | ---: | ---: | ---: |
| 10 elevazioni DBZH+VRADH | 3,03 MB | ~873 MB | **~14,8 GB/giorno** | ~29,7 GB |
| solo 4 elevazioni basse (0,5–3,5°: 680.187 B Z + 621.027 B V = 1,30 MB) | 1,30 MB | ~375 MB | **~6,4 GB/giorno** | ~12,7 GB |
| manifest 1 voce/scansione (~1,5–2 KB × 20 file/volume) | ~35 KB | ~10 MB | ~170 MB | ~340 MB |

ORD (EUMETNET OPERA, da `work_euro_tracker/REPORT.md`, non ri-verificato in B2A):
finestra **24 h rolling**, 123 piattaforme con Doppler, 0 siti italiani, ~11 piattaforme entro
~180 km dal confine; S3 `openradar-24h` senza CORS (solo server-side). Recorder ORD **non
implementato** in B2A.

## 3. Licenze e condizioni d'uso (verificate in B2A dove indicato)

- **DWD Open Data** (`https://opendata.dwd.de/README.txt`, letto il 2026-12-31): accesso gratuito
  senza registrazione; termini al link `https://www.dwd.de/EN/service/legal_notice/legal_notice_node.html`.
  La legal notice (letta) dichiara: i servizi di dati spaziali DWD sono riutilizzabili sotto
  **Creative Commons BY 4.0 (CC BY 4.0)** con **attribuzione della fonte**; il server Open Data
  memorizza l'IP fino a 7 giorni per sicurezza. Attribuzione usata nei manifest:
  `Deutscher Wetterdienst (DWD) Open Data` + URL sorgente. Nessun token richiesto.
- **ORD / EUMETNET OPERA**: dal report 30/12 non ri-verificato qui: CC BY 4.0; Etalab 2.0 per siti
  francesi. Da ri-verificare prima di un recorder ORD. Finestra 24 h → copiare subito o perdere.
- **RainViewer**: licenza d'uso personale/educativo (già dichiarato in `data/rainviewer/README.md`)
  → **escluso dal training di produzione** (resta solo contesto di ricerca dichiarato).
- **MeteoRisk-Light-v2 (DPC)**: sola lettura; nessun dato DPC nel training di B (vedi
  `docs/MOTORE_B_B2A.md` §7).

## 4. Retention e costi: opzioni (decisione rimandata a dopo B2A)

| Opzione | Pro | Contro | Idoneità |
| :--- | :--- | :--- | :--- |
| **Nessun archivio massivo** (solo manifest compatti + celle derivate su `main`, come B2A) | repo ~7,7 MB + ~50 KB; zero costi | nessun DBZH/VRADH rileggibile; Teacher non addestrabile | **stato B2A** |
| **Branch dati orphan** (commit senza parent + `push --force-with-lease`, gc periodica, come v2) | integrato con GitHub; storico limitato per costruzione | repo pubblico: attenzione quota/banda; nessuna storia; backup esterni assenti | ok per finestre brevi (7–14 giorni) con retention esplicita |
| **Object storage / bucket** (S3-compatibile) | scala, lifecycle/retention, costo trasparente | richiede credenziali e budget (non presenti oggi) | raccomandato per B3+ se si accumula ≥7 giorni |
| **GitHub Release assets / artifacts** | semplici; artifact retention configurabile (max 90 gg) | limite 2 GiB/asset; artifact scadono; non pensati per streaming | solo campioni/checkpoint |

Retention proposta (da confermare con l'utente prima di acquisire): **grezzo** 7 giorni (poi
solo derivati/manifest), **elaborati** 30 giorni, **feature/etichette/manifest** permanenti
(piccoli). Con 4 elevazioni basse: 7 gg × 6,4 GB ≈ 45 GB; con 10 elevazioni: 7 gg × 14,8 GB ≈
104 GB — **fuori portata per Git**. Costi di trasferimento: ~1,0–1,3 MB per volume (4 elev.) o
3,0 MB (10 elev.); ~20 file HTTP per evento (misurato nel test reale: 4.214.414 B / 20 file per
`isn` 12:45 e 3.104.995 B / 20 file per `eis` 12:50).

**Regola operativa:** prima di qualsiasi acquisizione massiva: (1) licenza e attribuzione
verificate e scritte nel manifest; (2) destinazione fuori Git con retention e costo dichiarati;
(3) campione verificato (formato ODIM, qualità, unità, timestamp); (4) autorizzazione esplicita.

## 5. Pipeline Doppler VRADH (misure, non verità)

`engines/structure_ml/doppler.py` riusa e migliora (read-only) il modulo v2
`scripts/radar_engine/doppler.py`: `read_vradh`, `decode_vradh`, dealiasing region-based
periodico, `azimuthal_shear`, geometria 4/3. In B2A:

- lettura VRADH da ODIM SCAN (NI da `how`/`dataset1/how`, fallback PRF·λ/4 dichiarato);
  azimut = centro `(startazA+stopazA)/2`; NaN su nodata/undetect;
- **nessuna soglia nascosta**: `fold_fraction`, `jump_factor`, `k_range`, `min_reference_gates`,
  `window_rays`, `max_dt_min`, `max_dist_km` sono argomenti espliciti obbligatori (o parametri
  di funzione) e `schemas/doppler_params_v1.json` marca i valori d'esempio come
  `UNCALIBRATED_PLACEHOLDER_PENDING_REAL_DATA_ANALYSIS`;
- misure: `qc_measurements` (copertura, range, frazione vicino a Nyquist), `dealias_region_based`
  (status ok/no_nyquist/unresolved, regioni, gate piegati/irrisolti), `azimuthal_shear` (m/s/km),
  `couplet_measurements` (vmax, vmin, span, rot_vel_est = span/2, sign_change, shear max/min),
  `rotation_persistence_tracks` (tracking temporale con gate espliciti);
- **nessuna classe di ontologia viene assegnata** dalla pipeline: solo evidenze misurabili
  (candidate a L0/L1 dopo definizione delle soglie sui dati reali).
