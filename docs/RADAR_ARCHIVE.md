# Archivio radar DPC SRI 1 km, QC e dataset reali (Fase 2)

Documento operativo della **Fase 2** (autorizzazione 2026-12-31, repo `meteoriskitalia-netizen/meteorisknext`).
Nessun training, nessuna modifica a MeteoRisk-Light-v2, nessun gate modificato.

## 1. Fonte e frequenza reale

- **Fonte**: DPC Radar API pubblica `https://radar-api.protezionecivile.it`.
  - `GET /findLastProductByType?type=SRI` → ultimo slot disponibile (`period: "PT5M"`).
  - `POST /downloadProduct {"productType":"SRI","productDate":<ms UTC>}` → URL S3 pre-firmata + `key` tipo `SRI/31-12-2026-13-45.tif`.
- **Frequenza reale**: **5 minuti** (288 slot/giorno, allineati a :00/:05/:10/... UTC).
- **Slot esatto**: il recorder chiede lo slot `s` e accetta il frame solo se la `key` restituita ha
  timestamp UTC **uguale** a `s`. Se la fonte restituisce uno slot diverso → `status: slot_mismatch`
  (nessuna sostituzione silenziosa). Slot non ancora pubblicato → HTTP 500 S3 `HeadObject Forbidden`
  → `status: missing` (ritentato entro `--retry-window-s`, default 3600 s).
- **Formato immagine**: GeoTIFF `float32` 1400×1200 mm/h, griglia mosaico 1 km; sentinelle `< -9000`
  (fuori copertura) → `valid=False`. Copertura reale del mosaico ~0.37–0.56 della griglia.
- **Attribuzione/licenza**: opera derivata DPC, CC BY-SA 4.0 (vedi `LICENCE.md` di MeteoRisk-Light-v2).
  Ricerca non commerciale; nessuna credenziale.

## 2. Architettura del recorder

File:
- `src/radar_archive.py` — logica pura: slot UTC, ID, decodifica/quantizzazione, QC, formato frame,
  classificazione freschezza, gap, manifest giornaliero, indice, client HTTP DPC.
- `src/recorder_sri.py` — ciclo di acquisizione (`record_once`) e CLI.
- `src/radar_archive_branch.py` — pubblicazione frame sul branch orphan `radar-archive` (git plumbing,
  commit singolo senza parent, `--force-with-lease`, retention).
- `.github/workflows/recorder.yml` — ogni 10 min (cron-job.org + schedule nativo): RainViewer (esistente)
  + recorder SRI + commit su `main` dei soli manifest/indice (`data/radar_archive/`).

Flusso di un run:
1. `findLastProductByType` → ultimo slot `L`.
2. Candidati: finestra recente `[L-287*5min .. L]` dal più recente, più i buchi precedenti l'ultimo
   tentativo (recupero dopo interruzioni, fino a 7 giorni; `--max-backfill-slots`). Gli slot `ok`
   non vengono mai ritentati; i falliti entro `retry_window_s` sì. `--max-new` limita i tentativi per run.
3. Per ogni slot: richiesta esatta → download TIFF → decodifica → QC → frame compresso in staging.
4. Push dei nuovi frame sul branch orphan `radar-archive` (se `--push-branch`), con retention
   (`--retention-days`, default 45): i frame più vecchi della soglia sono rimossi dal tree, il branch
   resta a **1 commit** (orphan root, nessuna storia che accumula blob).
5. Solo se il push riesce, gli slot diventano `ok` con `storage: branch`. Se il push fallisce →
   `status: error`, `error: branch_push_failed...`, ritentabile automaticamente al run successivo.
6. Scrittura atomica dei manifest giornalieri e di `index.json` (main: solo JSON piccoli).

Layout:
- **main** (piccolo): `data/radar_archive/index.json` + `data/radar_archive/manifests/YYYY-MM-DD.json`.
- **branch orphan `radar-archive`**: `frames/YYYY-MM-DD/sri_YYYYMMDDTHHMMSSZ.npz`
  (formato npz compresso: `q` uint8 1400×1200, `valid_packed` packbits, `slot_ms`, `source`).
- **mai** frame su `main`; **mai** sovrascrittura di un frame esistente (se stesso path con contenuto
  diverso → errore, il branch resta intatto; stesso contenuto → skip).

### Recupero dopo interruzioni
- Lo slot non pubblicato resta `missing` e viene ritentato finché `now - slot ≤ retry_window_s`.
- Dopo un'interruzione, i buchi tra l'ultimo tentativo e la finestra recente vengono riempiti
  automaticamente (la finestra recente ha priorità per la freschezza). Backfill storico esplicito:
  `python src/recorder_sri.py --root . --stage-dir _radar_stage --start-slot 2026-12-31T00:00:00Z --end-slot 2026-12-31T13:45:00Z --max-new 300 --push-branch radar-archive`.

## 3. Controlli di qualità (2B)

Per ogni slot tentato il manifest registra: `slot_ms`, `slot_utc`, `attempts`, `first_attempt_at`,
`last_attempt_at`, `http_status`, `key`, `error`, `latency_s` (= istante del tentativo riuscito − slot;
per i backfill è l'età dello slot, non il ritardo di pubblicazione), `mode` (`live` se ≤30 min, altrimenti
`backfill`), `qc`, `frame_id`, `frame_path`, `bytes`, `sha256`, `storage`, `pushed_commit`.

QC frame (`qc_frame`):
- shape 1400×1200; slot allineato a 5 min; `slot_mismatch` se la key non coincide;
- **maschera di validità**: sentinelle/non finiti → `valid=False`; `q=0` sui pixel invalidi ma **mai**
  confusi con zero pioggia (`invalid_pixels_with_rain_value` è errore);
- copertura valida minima `MIN_VALID_FRACTION = 0.20` (scelta ingegneristica dichiarata; cache reale
  0.37–0.56); `all_pixels_invalid` se nessun pixel valido;
- contenuto duplicato: se `content_sha256(q, valid)` coincide con lo slot `ok` precedente nella stessa
  giornata → warning `duplicate_content_of:<frame_id>` (il frame resta, non viene scartato in silenzio);
- errori QC → `status: qc_failed`, nessun frame pubblicato, motivo in `error`.

Deduplicazione:
- ID univoco deterministico `sri_YYYYMMDDTHHMMSSZ` + path per giorno; uno slot già `ok` non viene
  riscaricato né riscritto (idempotenza);
- duplicati di contenuto tra slot → warning registrato in manifest.

Freschezza (`classify_freshness`, soglie ingegneristiche dichiarate):
- `LIVE`: ultimo frame valido ≤ 15 min;
- `RECENT`: ≤ 30 min; `DELAYED`: ≤ 60 min; `STALE`: > 60 min;
- `MISSING`: nessun frame valido mai registrato (e nessun errore recente);
- `ERROR`: ultimo tentativo fallito (`error`/`slot_mismatch`/`qc_failed`) e nessun frame valido entro 30 min.
Stato corrente in `index.json.freshness` (calcolato all'ultimo run), con `as_of_utc`, `age_s`, soglie.

Gap: `summary.gaps_between_ok` nel manifest giornaliero elenca i buchi tra slot `ok` consecutivi
(`from_utc`, `to_utc`, `missing_slots`, `duration_s`); l'indice aggrega `n_missing_slots_between_ok`,
`longest_gap_s`, `n_gaps`. Gli errori (`missing`, `error`, `qc_failed`, `slot_mismatch`) sono contati
separatamente in `summary`/`counts` e non diventano mai frame validi.

## 4. Sequenze multi-lead e cinque insiemi (2C/2D)

Builder: `pipelines/build_real_radar_datasets.py` (CLI: `--frames-dir <cache_o_archivio>`,
`--grid data/nowcast_ml/italia_grid.npz`, `--out-dir data/datasets`, `--tiles-per-issue 6`,
`--pair-dedupe report|global|off`, split `--val-frac 0.15 --test-frac 0.15 --embargo-days 2 --event-gap-days 1`).

- Input T−10, T−5, T; target T+5…T+60 (12 lead); issue richiesta solo se i 3 input esistono;
  target solo se il frame al tempo esatto esiste (`LEAD_OBSERVED`, `VALID`); target mancante mai zero.
- Tile scelti in modo uniforme e deterministico da (giorno, issue, seed), senza guardare i target.
- `VALID` (N,15,16,16) = 3 input + 12 target; `LEAD_OBSERVED` (N,12) dichiara i target osservati.
- Split cronologico per blocchi giorno/evento interi (`dataset_splits.chronological_event_split`),
  embargo; nessun giorno condiviso tra train/validation/test; leakage check nel manifest.
- `SEED_DATASET`: manifest puntatore ai seed storici (`data/nowcast_ml/seed_*.npz`), mai mescolati.
- `LIVE_SHADOW`: `src/shadow_eval.py` registra previsioni real-time e le verifica solo quando il frame
  target è osservato e valido; target mancante = pending (nessuna metrica inventata); i verificati non
  entrano automaticamente nel training. In Fase 2: 0 previsioni (nessun training/inferenza).

## 5. Volumi, limiti GitHub e retention (numeri misurati)

Misure 2026-12-31:
- TIFF grezzo SRI: 639.018 B per frame (esempio 13:45Z); 288 slot/giorno → ~184 MB/giorno → ~67 GB/anno (non sostenibile su GitHub).
- Frame compresso npz (`q` uint8 + `valid` packbits): campione 81 giorni cache (1 frame/giorno) media
  **25.268 B** (mediana 12.846, min 7.300, max 189.332); frame live 13:45Z (pioggia 6,9% pixel) ~85 KB.
  Stima: ~**7,3 MB/giorno** (~2,7 GB/anno) su base campione; con retention 45 giorni steady-state
  ~**330 MB** sul branch orphan (più i JSON manifest su main, ~50 KB/giorno).
- Limiti piattaforma: repo GitHub consigliato < 5 GB (cap utente 100 GB; limite pack push 2 GiB);
  branch `radar-archive` a commit singolo tiene la storia=1 ma la gc di GitHub recupera con ritardo;
  Actions artifact: utilissimi solo come buffer (retention max 90 giorni, accesso via API, non adatti
  a dataset riproducibili); Pages non è un archivio (pubblicazione statica, non va usata per i frame).
  Su repo pubblico Actions/minuti non sono il collo di bottiglia; lo è lo storage Git.
- Misura reale 2026-12-31 (giornata piovosa, 171 slot contigui 00:00–14:10Z): **17.892.458 B** di frame
  (media **104.634 B**, min 63.587, max 126.277; TIFF grezzi 121.471.086 B, ~5,7× in meno) → ~30 MB/giorno
  (~11 GB/anno) se tutte le giornate fossero così piovose; manifest giorno 144.401 B.
- **Scelta conservativa applicata (in attesa di decisione)**: frame compressi solo su branch orphan
  `radar-archive`, retention **45 giorni**, main solo manifest/indice; nessuna dipendenza esterna.
- **Proposta per decisione**: per archivio pluriennale usare storage oggetti esterno (S3/R2/OCI)
  o rilasci periodici; oppure retention GitHub più corta (30 giorni) + export. Non introdotto in Fase 2.

## 6. Comandi e rollback

- Record locale/workflow: `python src/recorder_sri.py --root . --stage-dir _radar_stage --push-branch radar-archive --retention-days 45 --soft-fail`.
- Solo staging (senza branch): omettere `--push-branch`; gli slot restano `storage: staged_only` (non `ok` per il dataset? il manifest li marca `storage: staged_only`; non usare per dataset di produzione).
- Dataset: `python pipelines/build_real_radar_datasets.py --frames-dir <cache>`.
- Rollback branch dati: `git push --force-with-lease origin <commit_precedente>:refs/heads/radar-archive` (ogni commit ha `parent: null`, ma il commit precedente è noto da `index.json.storage.last_push`); oppure cancellare il branch se si vuole ripartire.
- Rollback codice: `git revert <commit_fase2>`; i manifest/dataset nuovi sono file nuovi e possono restare o essere rimossi senza toccare i dati seed esistenti.
- Auto-dispatch training: sospeso in Fase 2 in `recorder.yml` (`if: vars.MNEXT_AUTO_DISPATCH_TRAIN == 'true'`); per riattivarlo impostare la variabile repository a `true`.
- Training/valutazione periodica: in Fase 2 nessun training ne' eval automatica. I job di `train-nowcast.yml`, `train-structure.yml` e `eval-nowcast-ml.yml` hanno la stessa guardia `if: ${{ vars.MNEXT_AUTO_DISPATCH_TRAIN == 'true' }}` (reversibile impostando la variabile repository a `true`); nessuna soglia, dato o checkpoint e' stato modificato. Nota: il cron nativo `schedule` di GitHub su questo repo risulta attivo (run 13:43Z del 31/12 prima della guardia), quindi la sola sospensione dell'auto-dispatch non bastava a garantire "nessun training".
