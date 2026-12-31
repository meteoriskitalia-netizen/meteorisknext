# MeteoRisk Next — Continuous Learning — Report ciclo

**Run:** `cont-20261231T161004Z` · **Generato:** 2026-12-31T16:10:04Z · **Stato:** `completed` · **Durata:** 21.4s

> Tutti i modelli prodotti restano **EXPERIMENTAL (livello 1)**: `active=false`, `promoted=false`. Nessuna promozione automatica; il test congelato non e' usato per la decisione.

## Attivita' (6, configurabili in `config/continuous_learning.json`)

| Attivita' | Due | Eseguita | Stato | Motivo |
|---|---|---|---|---|
| `data_qc` | True | True | ok | never_run |
| `train_nowcast` | True | True | executed | never_run |
| `train_structure` | True | False | skipped_no_new_data | no_new_structure_data_since_phase3b |
| `shadow_eval` | True | True | executed | never_run |
| `report` | True | True | executed | never_run |
| `cleanup_retention` | True | True | executed | never_run |

## Rilevamento dati

- Archivio radar: ultimo slot valido `2026-12-31T15:50:00Z`, frame ok 298, nuovo rispetto all'ultimo processato: **True** (no_previous_processed_slot (first cycle: 298 frame ok in archivio))
- Motore B struttura: nuovo: **False** (no_new_structure_data_since_phase3b), celle reali 19, eventi 2

## QC

- QC rapido: **True** (checks: {'frozen_datasets_sha256': True, 'archive_index_exists': True, 'archive_qc_failed_ok': True, 'archive_slot_mismatch_ok': True, 'archive_errors_ok': True, 'archive_has_frames': True, 'structure_events_parse_ok': True, 'live_shadow_manifest_readable': True})
- QC dataset recente: {'passed': True, 'checks': {'n_recent_ge_min': True, 'observed_targets_ge_min': True, 'input_valid_fraction_ge_min': True, 'recent_days_disjoint_from_frozen_eval': True}, 'reasons': [], 'n_recent_samples': 96, 'n_observed_lead_targets': 1126, 'input_valid_fraction': 0.97545, 'recent_days': ['2026-12-30', '2026-12-31'], 'overlap_days_with_frozen_eval': []}

## Motore A — candidato `nowcast_cont-20261231T161004Z`

- Checkpoint: `models/continuous/nowcast/nowcast_cont-20261231T161004Z/model.npz` (sha256 `c3df5b72aa36b2b775fd5d55d9d2eb746bcda9e3b455605cef7bb17fc6583f3d`, 304287 B), parent `nowcast_ml_real-20261231T152909Z`
- Dataset: recenti 96 campioni (2) + replay 312 campioni (13 giorni); combinato 408 (15 giorni)
- Lead utilizzabili: [5, 10, 15, 20, 25, 30, 35, 40, 45, 60]
- VALIDATION (congelata): candidato MSE 252.9414 vs corrente 274.9771 (q², media lead); skill candidato 0.070471
- Decisione: **keep_current_experimental** — paired_day_bootstrap_ci95_not_positive (guard=True, margine=0.01, CI95 delta corrente−candidato=[-2.7642, 50.4192])
- `promoted=false`, `active=false`, `status=EXPERIMENTAL`; `test_used_for_decision=false`
- TEST (diagnostico, mai usato per la decisione): MSE candidato 10.1176 vs corrente 12.4809 (Δ -2.3633 q²)

## Motore B — struttura

- Non eseguito: skipped_no_new_data (no_new_structure_data_since_phase3b)

## LIVE_SHADOW (sola lettura)

- Previsioni 80 · verificate 8 · pending 72
- Verificati: MSE modello 259.9365 vs persistenza 240.271 (Δ 19.6655 q²), skill -0.081847; issue distinte 1
- I record verificati non entrano nel training automatico.

## Drift / limiti

- Stato drift: **warning**, warning: [{'vs': 'frozen_train', 'metric': 'wet_fraction', 'ratio': 4.9232, 'bounds': [0.25, 4.0]}, {'vs': 'frozen_train', 'metric': 'mean_q', 'ratio': 5.869, 'bounds': [0.25, 4.0]}]
- Statistiche recenti: {'n_samples': 96, 'n_days': 2, 'input_valid_fraction': 0.97545, 'observed_target_pixels_valid': 282040, 'wet_fraction_observed_targets': 0.085782, 'mean_q_valid_input': 6.2998, 'mean_q_valid_input_std': 20.4088}

## Pulizia / retention

- Cancellati: []; storico tenuto: 0; checkpoint cancellati: 0

## 8 protezioni da regressione

- `1_validation_test_congelati`: {'status': 'ok', 'detail': 'sha256 REAL_RADAR_TRAIN/VALIDATION/TEST verificati; validation/test mai usati in training; giorni recenti disgiunti da val/test', 'checks': {'frozen_datasets_sha256': True, 'archive_index_exists': True, 'archive_qc_failed_ok': True, 'archive_slot_mismatch_ok': True, 'archive_errors_ok': True, 'archive_has_frames': True, 'structure_events_parse_ok': True, 'live_shadow_manifest_readable': True, 'recent_dataset_qc': True}}
- `2_replay_storico`: {'status': 'ok', 'detail': 'replay interi giorni dal solo REAL_RADAR_TRAIN congelato, quota 0.25, max 320 campioni'}
- `3_guardia_non_regressione`: {'status': 'ok', 'detail': "guard rappresentativita' validation + margine 1.00% + CI95 bootstrap appaiato > 0; altrimenti tiene il corrente", 'decision': {'rule': 'diagnostic_non_regression_guard', 'diagnostic_only': True, 'gate_evaluated': False, 'multi_lead_pre_registered_gate_exists': False, 'pre_registered_rule_in_config': True, 'checks': {'n_val_samples_ge_min': True, 'n_val_days_ge_min': True, 'n_val_leads_ge_min': True, 'comparable_samples': True, 'paired_ci95_available': True}, 'validation_guard_passed': True, 'margin_rel': 0.01, 'candidate_val_mse_mean_leads': 252.9414, 'current_val_mse_mean_leads': 274.9771, 'delta_mse_candidate_minus_current': -22.0357, 'relative_delta': -0.080136, 'beats_current_with_margin': True, 'paired_day_bootstrap_current_minus_candidate': {'n_days': 12, 'delta_mse_q': 18.7449, 'ci90': [-0.9958, 46.0509], 'ci95': [-2.7642, 50.4192], 'std_q': 52.9824, 'unit': 'q^2', 'method': 'paired_day_bootstrap', 'delta_definition': 'MSE_current - MSE_candidate (day-equal-weight, mean over usable leads); >0 = candidate better', 'n_samples_used': 265}, 'ci95_current_minus_candidate_positive': False, 'require_ci95_upper_lt_zero': True, 'decision': 'keep_current_experimental', 'select_candidate_as_experimental_champion': False, 'reason': 'paired_day_bootstrap_ci95_not_positive', 'reasons': ['ci95_not_positive'], 'automatic_promotion': False, 'promoted': False, 'status_after': 'EXPERIMENTAL', 'test_used_for_decision': False, 'test_diagnostic_available': True, 'note': 'Confronto DIAGNOSTICO: nessuna soglia gate multi-lead pre-registrata esiste; la decisione elegge solo il champion sperimentale interno per il warm start. Nessuna promozione a SHADOW VALIDATED/OPERATIONAL CANDIDATE.'}}
- `4_checkpoint_immutabili`: {'status': 'ok', 'detail': 'versioni nuove in models/continuous/<engine>/<version>/; se la versione esiste il salvataggio solleva errore; registry append-only con sha256', 'registry_entries': 1}
- `5_test_indipendente_intatto`: {'status': 'ok', 'detail': 'TEST congelato non usato per training/selezione (test_used_for_selection=false); valutato solo se il guard di validation passa, come diagnostica', 'test_used_for_decision': False}
- `6_nessuna_promozione_automatica`: {'status': 'ok', 'detail': 'status=EXPERIMENTAL, level=1, active=false, promoted=false, production_ready=false; file seed/legacy/produzione non modificati', 'automatic_promotion': False}
- `7_rollback`: {'status': 'ok', 'detail': 'python -m src.continuous_cycle --root . --rollback <version> [--set-champion]; ripristino via checkpoint_guard.rollback_checkpoint con verifica sha256 e log'}
- `8_monitoraggio_drift_limiti`: {'status': 'warning', 'detail': "statistiche recenti vs congelate (validita' input, frazione bagnata, q media) + limiti campioni/epoch; solo segnalazione", 'drift': {'recent': {'n_samples': 96, 'n_days': 2, 'input_valid_fraction': 0.97545, 'observed_target_pixels_valid': 282040, 'wet_fraction_observed_targets': 0.085782, 'mean_q_valid_input': 6.2998, 'mean_q_valid_input_std': 20.4088}, 'frozen_train': {'n_samples': 1272, 'n_days': 53, 'input_valid_fraction': 0.910775, 'observed_target_pixels_valid': 1107517, 'wet_fraction_observed_targets': 0.017424, 'mean_q_valid_input': 1.0734, 'mean_q_valid_input_std': 8.4201}, 'frozen_validation': {'n_samples': 288, 'n_days': 12, 'input_valid_fraction': 0.917055, 'observed_target_pixels_valid': 254064, 'wet_fraction_observed_targets': 0.087982, 'mean_q_valid_input': 6.0542, 'mean_q_valid_input_std': 20.7012}, 'ratios': {'frozen_train': {'wet_fraction_ratio': 4.9232, 'mean_q_ratio': 5.869, 'input_valid_fraction_ratio': 1.071}, 'frozen_validation': {'wet_fraction_ratio': 0.975, 'mean_q_ratio': 1.0406, 'input_valid_fraction_ratio': 1.0637}}, 'warnings': [{'vs': 'frozen_train', 'metric': 'wet_fraction', 'ratio': 4.9232, 'bounds': [0.25, 4.0]}, {'vs': 'frozen_train', 'metric': 'mean_q', 'ratio': 5.869, 'bounds': [0.25, 4.0]}], 'status': 'warning', 'note': 'monitoraggio descrittivo; non modifica la decisione'}}

## Limiti dichiarati

- Dataset recente Motore A: finestra configurabile (default 24h) dell'archivio SRI con 1 tile per issue e cap 96 campioni; al primo ciclo l'archivio copre ~2 giorni UTC (294 frame).
- VALIDATION congelata (12 giorni, 288 campioni) e TEST congelato (16 giorni, 384 campioni, 1 blocco evento) sono piccoli e stagionalmente sbilanciati; il TEST resta diagnostico e non e' usato per la decisione.
- Nessuna soglia di gate pre-registrata esiste per il modello multi-lead: il confronto e' dichiarato DIAGNOSTICO; nessun modello diventa SHADOW VALIDATED o OPERATIONAL CANDIDATE nel ciclo.
- La decisione del ciclo elegge solo un 'champion sperimentale' interno per il warm start; tutti i checkpoint restano EXPERIMENTAL livello 1, active=false, promoted=false.
- Motore B: 19 celle reali, 2 rilevazioni, 1 evento indipendente, 2 positivi (proxy L0) -> NON CONCLUSIVO - CAMPIONI INSUFFICIENTI; con nessun nuovo evento il training B non parte.
- Replay storico: campione deterministico di interi giorni dal REAL_RADAR_TRAIN congelato (quota configurabile); riduce ma non elimina il rischio di catastrophic forgetting.
- LIVE_SHADOW e' riassunto in sola lettura; i record verificati non entrano automaticamente nel training.
- Il monitoraggio drift e' descrittivo (rapporti fra statistiche recenti e congelate) e non modifica la decisione.

