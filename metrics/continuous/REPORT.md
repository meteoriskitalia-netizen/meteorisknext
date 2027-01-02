# MeteoRisk Next — Continuous Learning — Report ciclo

**Run:** `cont-20270102T044237Z` · **Generato:** 2027-01-02T04:42:37Z · **Stato:** `completed` · **Durata:** 21.1s

> Tutti i modelli prodotti restano **EXPERIMENTAL (livello 1)**: `active=false`, `promoted=false`. Nessuna promozione automatica; il test congelato non e' usato per la decisione.

## Attivita' (6, configurabili in `config/continuous_learning.json`)

| Attivita' | Due | Eseguita | Stato | Motivo |
|---|---|---|---|---|
| `data_qc` | True | True | ok | interval_zero_always_when_cycle_runs |
| `train_nowcast` | True | True | executed | interval_elapsed (22027s >= 21600s) |
| `train_structure` | False | False | skipped_not_due | cooldown (22027s < 86400s) |
| `shadow_eval` | False | False | skipped_not_due | cooldown (6636s < 7200s) |
| `report` | False | True | executed | cooldown (6636s < 21600s) |
| `cleanup_retention` | False | False | skipped_not_due | cooldown (22027s < 86400s) |

## Rilevamento dati

- Archivio radar: ultimo slot valido `2027-01-02T04:30:00Z`, frame ok 738, nuovo rispetto all'ultimo processato: **True** (new_slots_since_last_processed)
- Motore B struttura: nuovo: **False** (no_new_structure_data_since_last_cycle), celle reali 265, eventi 39

## QC

- QC rapido: **True** (checks: {'frozen_datasets_sha256': True, 'archive_index_exists': True, 'archive_qc_failed_ok': True, 'archive_slot_mismatch_ok': True, 'archive_errors_ok': True, 'archive_has_frames': True, 'structure_events_parse_ok': True, 'live_shadow_manifest_readable': True})
- QC dataset recente: {'passed': True, 'checks': {'n_recent_ge_min': True, 'observed_targets_ge_min': True, 'input_valid_fraction_ge_min': True, 'recent_days_disjoint_from_frozen_eval': True}, 'reasons': [], 'n_recent_samples': 96, 'n_observed_lead_targets': 1126, 'input_valid_fraction': 0.96875, 'recent_days': ['2027-01-01', '2027-01-02'], 'overlap_days_with_frozen_eval': []}

## Motore A — candidato `nowcast_cont-20270102T044237Z`

- Checkpoint: `models/continuous/nowcast/nowcast_cont-20270102T044237Z/model.npz` (sha256 `68644249dd03a9964bdc7812df90ddc4ded638a50a4c14cdb22d43b6b3e7f7dd`, 304066 B), parent `nowcast_ml_real-20261231T152909Z`
- Dataset: recenti 96 campioni (2) + replay 312 campioni (13 giorni); combinato 408 (15 giorni)
- Lead utilizzabili: [5, 10, 15, 20, 25, 30, 35, 40, 45, 60]
- VALIDATION (congelata): candidato MSE 255.2304 vs corrente 274.9771 (q², media lead); skill candidato 0.062059
- Decisione: **select_candidate_experimental** — beats_current_with_margin_and_paired_ci95_positive (guard=True, margine=0.01, CI95 delta corrente−candidato=[1.2117, 38.9165])
- `promoted=false`, `active=false`, `status=EXPERIMENTAL`; `test_used_for_decision=false`
- TEST (diagnostico, mai usato per la decisione): MSE candidato 10.2314 vs corrente 12.4809 (Δ -2.2495 q²)

## Motore B — struttura

- Non eseguito: skipped_not_due (None)

## LIVE_SHADOW (sola lettura)

- Previsioni 1080 · verificate 1000 · pending 80
- Verificati: MSE modello 89.4804 vs persistenza 74.6072 (Δ 14.8732 q²), skill -0.199353; issue distinte 26
- I record verificati non entrano nel training automatico.

## Drift / limiti

- Stato drift: **warning**, warning: [{'vs': 'frozen_train', 'metric': 'wet_fraction', 'ratio': 4.1387, 'bounds': [0.25, 4.0]}, {'vs': 'frozen_train', 'metric': 'mean_q', 'ratio': 5.4871, 'bounds': [0.25, 4.0]}]
- Statistiche recenti: {'n_samples': 96, 'n_days': 2, 'input_valid_fraction': 0.96875, 'observed_target_pixels_valid': 279040, 'wet_fraction_observed_targets': 0.072112, 'mean_q_valid_input': 5.8899, 'mean_q_valid_input_std': 21.7602}

## 8 protezioni da regressione

- `1_validation_test_congelati`: {'status': 'ok', 'detail': 'sha256 REAL_RADAR_TRAIN/VALIDATION/TEST verificati; validation/test mai usati in training; giorni recenti disgiunti da val/test', 'checks': {'frozen_datasets_sha256': True, 'archive_index_exists': True, 'archive_qc_failed_ok': True, 'archive_slot_mismatch_ok': True, 'archive_errors_ok': True, 'archive_has_frames': True, 'structure_events_parse_ok': True, 'live_shadow_manifest_readable': True, 'recent_dataset_qc': True}}
- `2_replay_storico`: {'status': 'ok', 'detail': 'replay interi giorni dal solo REAL_RADAR_TRAIN congelato, quota 0.25, max 320 campioni'}
- `3_guardia_non_regressione`: {'status': 'ok', 'detail': "guard rappresentativita' validation + margine 1.00% + CI95 bootstrap appaiato > 0; altrimenti tiene il corrente", 'decision': {'rule': 'diagnostic_non_regression_guard', 'diagnostic_only': True, 'gate_evaluated': False, 'multi_lead_pre_registered_gate_exists': False, 'pre_registered_rule_in_config': True, 'checks': {'n_val_samples_ge_min': True, 'n_val_days_ge_min': True, 'n_val_leads_ge_min': True, 'comparable_samples': True, 'paired_ci95_available': True}, 'validation_guard_passed': True, 'margin_rel': 0.01, 'candidate_val_mse_mean_leads': 255.2304, 'current_val_mse_mean_leads': 274.9771, 'delta_mse_candidate_minus_current': -19.7467, 'relative_delta': -0.071812, 'beats_current_with_margin': True, 'paired_day_bootstrap_current_minus_candidate': {'n_days': 12, 'delta_mse_q': 18.1794, 'ci90': [2.7887, 35.303], 'ci95': [1.2117, 38.9165], 'std_q': 34.6982, 'unit': 'q^2', 'method': 'paired_day_bootstrap', 'delta_definition': 'MSE_current - MSE_candidate (day-equal-weight, mean over usable leads); >0 = candidate better', 'n_samples_used': 265}, 'ci95_current_minus_candidate_positive': True, 'require_ci95_upper_lt_zero': True, 'decision': 'select_candidate_experimental', 'select_candidate_as_experimental_champion': True, 'reason': 'beats_current_with_margin_and_paired_ci95_positive', 'reasons': [], 'automatic_promotion': False, 'promoted': False, 'status_after': 'EXPERIMENTAL', 'test_used_for_decision': False, 'test_diagnostic_available': True, 'note': 'Confronto DIAGNOSTICO: nessuna soglia gate multi-lead pre-registrata esiste; la decisione elegge solo il champion sperimentale interno per il warm start. Nessuna promozione a SHADOW VALIDATED/OPERATIONAL CANDIDATE.'}}
- `4_checkpoint_immutabili`: {'status': 'ok', 'detail': 'versioni nuove in models/continuous/<engine>/<version>/; se la versione esiste il salvataggio solleva errore; registry append-only con sha256', 'registry_entries': 8}
- `5_test_indipendente_intatto`: {'status': 'ok', 'detail': 'TEST congelato non usato per training/selezione (test_used_for_selection=false); valutato solo se il guard di validation passa, come diagnostica', 'test_used_for_decision': False}
- `6_nessuna_promozione_automatica`: {'status': 'ok', 'detail': 'status=EXPERIMENTAL, level=1, active=false, promoted=false, production_ready=false; file seed/legacy/produzione non modificati', 'automatic_promotion': False}
- `7_rollback`: {'status': 'ok', 'detail': 'python -m src.continuous_cycle --root . --rollback <version> [--set-champion]; ripristino via checkpoint_guard.rollback_checkpoint con verifica sha256 e log'}
- `8_monitoraggio_drift_limiti`: {'status': 'warning', 'detail': "statistiche recenti vs congelate (validita' input, frazione bagnata, q media) + limiti campioni/epoch; solo segnalazione", 'drift': {'recent': {'n_samples': 96, 'n_days': 2, 'input_valid_fraction': 0.96875, 'observed_target_pixels_valid': 279040, 'wet_fraction_observed_targets': 0.072112, 'mean_q_valid_input': 5.8899, 'mean_q_valid_input_std': 21.7602}, 'frozen_train': {'n_samples': 1272, 'n_days': 53, 'input_valid_fraction': 0.910775, 'observed_target_pixels_valid': 1107517, 'wet_fraction_observed_targets': 0.017424, 'mean_q_valid_input': 1.0734, 'mean_q_valid_input_std': 8.4201}, 'frozen_validation': {'n_samples': 288, 'n_days': 12, 'input_valid_fraction': 0.917055, 'observed_target_pixels_valid': 254064, 'wet_fraction_observed_targets': 0.087982, 'mean_q_valid_input': 6.0542, 'mean_q_valid_input_std': 20.7012}, 'ratios': {'frozen_train': {'wet_fraction_ratio': 4.1387, 'mean_q_ratio': 5.4871, 'input_valid_fraction_ratio': 1.0637}, 'frozen_validation': {'wet_fraction_ratio': 0.8196, 'mean_q_ratio': 0.9729, 'input_valid_fraction_ratio': 1.0564}}, 'warnings': [{'vs': 'frozen_train', 'metric': 'wet_fraction', 'ratio': 4.1387, 'bounds': [0.25, 4.0]}, {'vs': 'frozen_train', 'metric': 'mean_q', 'ratio': 5.4871, 'bounds': [0.25, 4.0]}], 'status': 'warning', 'note': 'monitoraggio descrittivo; non modifica la decisione'}}

## Limiti dichiarati

- Dataset recente Motore A: finestra configurabile (default 24h) dell'archivio SRI con 1 tile per issue e cap 96 campioni; al primo ciclo l'archivio copre ~2 giorni UTC (294 frame).
- VALIDATION congelata (12 giorni, 288 campioni) e TEST congelato (16 giorni, 384 campioni, 1 blocco evento) sono piccoli e stagionalmente sbilanciati; il TEST resta diagnostico e non e' usato per la decisione.
- Nessuna soglia di gate pre-registrata esiste per il modello multi-lead: il confronto e' dichiarato DIAGNOSTICO; nessun modello diventa SHADOW VALIDATED o OPERATIONAL CANDIDATE nel ciclo.
- La decisione del ciclo elegge solo un 'champion sperimentale' interno per il warm start; tutti i checkpoint restano EXPERIMENTAL livello 1, active=false, promoted=false.
- Motore B: 19 celle reali, 2 rilevazioni, 1 evento indipendente, 2 positivi (proxy L0) -> NON CONCLUSIVO - CAMPIONI INSUFFICIENTI; con nessun nuovo evento il training B non parte.
- Replay storico: campione deterministico di interi giorni dal REAL_RADAR_TRAIN congelato (quota configurabile); riduce ma non elimina il rischio di catastrophic forgetting.
- LIVE_SHADOW e' riassunto in sola lettura; i record verificati non entrano automaticamente nel training.
- Il monitoraggio drift e' descrittivo (rapporti fra statistiche recenti e congelate) e non modifica la decisione.

