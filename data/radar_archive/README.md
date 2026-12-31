# data/radar_archive — manifest e indice del recorder SRI (Fase 2)

Su `main` restano **solo JSON piccoli** (nessun frame):

- `index.json` — indice aggregato (`schema: meteorisk-radar-index-v1`): conteggi per stato
  (`ok`, `missing`, `error`, `qc_failed`, `slot_mismatch`), `last_valid_slot_utc`,
  `freshness.state` (`LIVE`/`RECENT`/`DELAYED`/`STALE`/`MISSING`/`ERROR`), gap aggregati,
  `storage` (branch `radar-archive`, retention 45 giorni, ultimo commit pushato).
- `manifests/YYYY-MM-DD.json` — un manifest per giorno UTC (`schema: meteorisk-radar-day-v1`):
  una entry per slot tentato (`slot_ms`, `slot_utc`, `status`, `attempts`, `key`, `http_status`,
  `error`, `latency_s`, `mode`, `frame_id`, `frame_path`, `bytes`, `sha256`, `qc`, `storage`,
  `pushed_commit`) + `summary` con conteggi e `gaps_between_ok`.

I frame compressi (`q` uint8 + `valid` packbits) vivono sul branch orphan `radar-archive`
in `frames/YYYY-MM-DD/sri_YYYYMMDDTHHMMSSZ.npz` (retention 45 giorni, commit singolo senza
parent, push `--force-with-lease`). Il recorder non sovrascrive mai un frame esistente.

Documentazione completa: `docs/RADAR_ARCHIVE.md`.
