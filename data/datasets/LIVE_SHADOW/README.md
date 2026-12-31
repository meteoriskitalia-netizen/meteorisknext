# LIVE_SHADOW

Previsioni real-time verificate a posteriori; vedi `manifest.json`, `src/shadow_eval.py` e `engines/nowcast_ml/real_shadow.py`.
- **Fase 2:** infrastruttura pronta, 0 previsioni (nessun training/inferenza).
- **Fase 3A (2026-12-31):** popolato dal modello `nowcast_ml_real-20261231T152909Z` (EXPERIMENTAL, livello 1, non attivo) con il workflow `.github/workflows/nowcast-shadow.yml` (ogni 15 min + manuale): le previsioni sono registrate solo se il frame target non e' ancora osservato nell'archivio; la verifica differita confronta con i target osservati (solo pixel validi, mai target mancante = zero). Vedi `docs/NOWCAST_EXPERIMENTS.md`.

