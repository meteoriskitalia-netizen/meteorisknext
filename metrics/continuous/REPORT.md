# MeteoRisk Next — Continuous Learning — Report ciclo

**Run:** `cont-20261231T223149Z` · **Generato:** 2026-12-31T22:31:49Z · **Stato:** `qc_blocked` · **Durata:** 16.5s

> Tutti i modelli prodotti restano **EXPERIMENTAL (livello 1)**: `active=false`, `promoted=false`. Nessuna promozione automatica; il test congelato non e' usato per la decisione.

## Attivita' (6, configurabili in `config/continuous_learning.json`)

| Attivita' | Due | Eseguita | Stato | Motivo |
|---|---|---|---|---|
| `data_qc` | True | True | ok | interval_zero_always_when_cycle_runs |
| `train_nowcast` | True | False | error | OverflowError('Python integer 256 out of bounds for uint8') |
| `train_structure` | True | False | skipped_no_new_data | no_new_structure_data_since_last_cycle |
| `shadow_eval` | True | True | executed | interval_elapsed (7770s >= 7200s) |
| `report` | False | True | executed | cooldown (7770s < 21600s) |
| `cleanup_retention` | False | False | skipped_not_due | cooldown (22905s < 86400s) |

## Rilevamento dati

- Archivio radar: ultimo slot valido `2026-12-31T22:20:00Z`, frame ok 376, nuovo rispetto all'ultimo processato: **True** (new_slots_since_last_processed)
- Motore B struttura: nuovo: **False** (no_new_structure_data_since_last_cycle), celle reali 19, eventi 2

## QC

- QC rapido: **True** (checks: {'frozen_datasets_sha256': True, 'archive_index_exists': True, 'archive_qc_failed_ok': True, 'archive_slot_mismatch_ok': True, 'archive_errors_ok': True, 'archive_has_frames': True, 'structure_events_parse_ok': True, 'live_shadow_manifest_readable': True})
- QC dataset recente: non eseguito

## Motore A — nessun training

- OverflowError('Python integer 256 out of bounds for uint8')

## Motore B — struttura

- Non eseguito: skipped_no_new_data (no_new_structure_data_since_last_cycle)

## LIVE_SHADOW (sola lettura)

- Previsioni 120 · verificate 80 · pending 40
- Verificati: MSE modello 148.6822 vs persistenza 125.3702 (Δ 23.312 q²), skill -0.185945; issue distinte 2
- I record verificati non entrano nel training automatico.

## 8 protezioni da regressione

- `1_validation_test_congelati`: {'status': 'ok', 'detail': 'sha256 REAL_RADAR_TRAIN/VALIDATION/TEST verificati; validation/test mai usati in training; giorni recenti disgiunti da val/test', 'checks': {'frozen_datasets_sha256': True, 'archive_index_exists': True, 'archive_qc_failed_ok': True, 'archive_slot_mismatch_ok': True, 'archive_errors_ok': True, 'archive_has_frames': True, 'structure_events_parse_ok': True, 'live_shadow_manifest_readable': True}}
- `2_replay_storico`: {'status': 'idle', 'detail': 'replay interi giorni dal solo REAL_RADAR_TRAIN congelato, quota 0.25, max 320 campioni'}
- `3_guardia_non_regressione`: {'status': 'ok', 'detail': "guard rappresentativita' validation + margine 1.00% + CI95 bootstrap appaiato > 0; altrimenti tiene il corrente", 'decision': None}
- `4_checkpoint_immutabili`: {'status': 'ok', 'detail': 'versioni nuove in models/continuous/<engine>/<version>/; se la versione esiste il salvataggio solleva errore; registry append-only con sha256', 'registry_entries': 1}
- `5_test_indipendente_intatto`: {'status': 'ok', 'detail': 'TEST congelato non usato per training/selezione (test_used_for_selection=false); valutato solo se il guard di validation passa, come diagnostica', 'test_used_for_decision': False}
- `6_nessuna_promozione_automatica`: {'status': 'ok', 'detail': 'status=EXPERIMENTAL, level=1, active=false, promoted=false, production_ready=false; file seed/legacy/produzione non modificati', 'automatic_promotion': False}
- `7_rollback`: {'status': 'ok', 'detail': 'python -m src.continuous_cycle --root . --rollback <version> [--set-champion]; ripristino via checkpoint_guard.rollback_checkpoint con verifica sha256 e log'}
- `8_monitoraggio_drift_limiti`: {'status': 'idle', 'detail': "statistiche recenti vs congelate (validita' input, frazione bagnata, q media) + limiti campioni/epoch; solo segnalazione", 'drift': None}

## Limiti dichiarati

- Dataset recente Motore A: finestra configurabile (default 24h) dell'archivio SRI con 1 tile per issue e cap 96 campioni; al primo ciclo l'archivio copre ~2 giorni UTC (294 frame).
- VALIDATION congelata (12 giorni, 288 campioni) e TEST congelato (16 giorni, 384 campioni, 1 blocco evento) sono piccoli e stagionalmente sbilanciati; il TEST resta diagnostico e non e' usato per la decisione.
- Nessuna soglia di gate pre-registrata esiste per il modello multi-lead: il confronto e' dichiarato DIAGNOSTICO; nessun modello diventa SHADOW VALIDATED o OPERATIONAL CANDIDATE nel ciclo.
- La decisione del ciclo elegge solo un 'champion sperimentale' interno per il warm start; tutti i checkpoint restano EXPERIMENTAL livello 1, active=false, promoted=false.
- Motore B: 19 celle reali, 2 rilevazioni, 1 evento indipendente, 2 positivi (proxy L0) -> NON CONCLUSIVO - CAMPIONI INSUFFICIENTI; con nessun nuovo evento il training B non parte.
- Replay storico: campione deterministico di interi giorni dal REAL_RADAR_TRAIN congelato (quota configurabile); riduce ma non elimina il rischio di catastrophic forgetting.
- LIVE_SHADOW e' riassunto in sola lettura; i record verificati non entrano automaticamente nel training.
- Il monitoraggio drift e' descrittivo (rapporti fra statistiche recenti e congelate) e non modifica la decisione.

