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
