# data/nowcast_ml

- `seed_patches.npz` (~572 KB): seed compatto di Engine A da `work_enscal/cache/sri1km_*.npz`
  (81 giorni, 10 frame/giorno, 1 km, mm/h). Sequenze di 4 frame consecutivi a 5 min, top-6
  blocchi 16×16 px attivi → 1.458 patch (X: 3 input uint8; Y: target uint8; RV: 18 feature,
  zeri nel seed; split 0=train 1.170 / 1=val 288 su 16 giorni 2026-12-01..16).
- `seed_meta.json`: provenienza, quantizzazione, sha256, conteggi.
- `live/YYYY-MM.jsonl`: lotti live DPC VMI + contesto RainViewer (uno per run di
  `train-nowcast`, dedup per `target_time_ms`): `X/Y` compressi zlib+base64, `rv`, `rv_meta`,
  `blocks`, `frame_times_ms`. `data/nowcast_ml/live/2026-12.jsonl` contiene il primo lotto
  reale del 2026-12-30 (4 patch, ~3,4 KB).
- La cache SRI completa NON è committata: si rigenera il seed con
  `python pipelines/build_nowcast_seed.py --sri-cache <cartella_sri1km>`.

## Avvertenza Fase 1 (2026-12-31) — dataset esistenti congelati e difetti dichiarati

I file esistenti NON sono stati riscritti (nessun nuovo training, nessun ricalcolo):
- `seed_multilead.npz` (v1, 2.430 campioni / 81 giorni, 1.950 train / 480 val): CTX con NWP clampato al 17/11/2026 con maschera 1 su 58/81 giorni (tutti i 2.430 campioni hanno maschera 1); nessuna maschera di validità (6,51% dei pixel X/Y invalidi codificati q=0); selezione tile sul target (4 attivi + 6 casuali); 1.270 coppie tutte-zero, 245 identiche tra train e val; nessun test set/evento.
- `seed_patches.npz` (v1 legacy, 1.458 patch / 81 giorni): selezione top-6 blocchi sul frame target; nessuna maschera di validità.
- `nwp/nwp_context.npz`: 53 istanti orari × 6 punti (non 12). Un contesto NWP corretto per i nuovi dati va salvato in un NUOVO file (es. `nwp_context_v2.npz`), senza sovrascrivere questo.
- `live/2026-12.jsonl` e `live_multilead/2026-12.jsonl`: lotti creati con la vecchia selezione sul target e senza maschera di validità.

I builder aggiornati producono file **v2** (default `seed_multilead_v2.npz` e `seed_patches_v2.npz`, non committati) con `VALID` (N,15,16,16 = 3 input + 12 target per multi-lead; N,4,16,16 per legacy), campionamento `uniform_no_target` (multi-lead) / `last_input` (legacy), dedup, split `event_chrono` (0=train, 1=val, 2=test, 3=purged) e NWP causale. Vedi `docs/LEARNING_ENGINE.md` §8.