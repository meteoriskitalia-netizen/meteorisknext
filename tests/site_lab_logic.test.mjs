// Fase 3D dashboard — pure logic tests (run with: node tests/site_lab_logic.test.mjs)
import assert from 'node:assert/strict';
import vm from 'node:vm';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const plain = (x) => JSON.parse(JSON.stringify(x));
// Evaluate lab_logic.js like the browser does (inline <script>, no module system),
// so the test does not depend on package.json "type" of parent directories.
const sandbox = {
  console, Buffer,
  atob: (s) => Buffer.from(String(s), 'base64').toString('binary'),
  btoa: (s) => Buffer.from(String(s), 'binary').toString('base64')
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(join(here, '..', 'site', 'lab_logic.js'), 'utf8'), sandbox, { filename: 'site/lab_logic.js' });
const L = sandbox.MRNextLab;

let passed = 0;
const failures = [];
function test(name, fn) {
  try { fn(); passed++; } catch (e) { failures.push({ name, error: e }); }
}
function b64(arr) {
  const buf = Buffer.alloc(256);
  for (let i = 0; i < 256; i++) buf[i] = Math.max(0, Math.min(255, arr[i] | 0));
  return buf.toString('base64');
}
function constGrid(q) { const a = new Array(256); for (let i = 0; i < 256; i++) a[i] = q; return a; }
function sample(day, predArr, obsArr, persistArr, i) {
  return {
    id: 's' + (i || 0), day: day || '2026-12-01', split: 'val', source: 'seed_val',
    target_time_iso: (day || '2026-12-01') + 'T10:50:00Z', block: [0, 0],
    pred_q_b64: b64(predArr), obs_q_b64: b64(obsArr), persist_q_b64: b64(persistArr)
  };
}
function syntheticData() {
  // 2 validation samples: model perfect on one, persistence worse; second sample shifted
  const obs1 = constGrid(0); for (let i = 0; i < 128; i++) obs1[i] = 100;
  const pred1 = obs1.slice();
  const pers1 = constGrid(0); for (let i = 0; i < 64; i++) pers1[i] = 100;
  const obs2 = constGrid(0);
  const pred2 = constGrid(0); pred2[0] = 80; pred2[1] = 80;
  const pers2 = constGrid(0); for (let i = 0; i < 8; i++) pers2[i] = 50;
  const doc = {
    model_version: 'nowcast_ml-test', lead_min: 5,
    val_days: [{ day: '2026-12-01' }, { day: '2026-12-02' }],
    samples: [sample('2026-12-01', pred1, obs1, pers1, 1), sample('2026-12-02', pred2, obs2, pers2, 2),
      sample('2026-12-29', constGrid(0), constGrid(0), constGrid(0), 3)]
  };
  doc.samples[2].split = 'live'; doc.samples[2].source = 'live';
  doc.model_version = 'nowcast_ml-test';
  const cells = [
    { id: 'cell-0', event: 'ev1', event_time: '2026-12-29T00:10:00', day: '2026-12-29', lat: 50.0, lon: 10.0, label: 1, prob_logistic: 0.9, prob_mlp: 0.8, max_dbz: 50, area_km2: 8, dmin_km: 2 },
    { id: 'cell-1', event: 'ev1', event_time: '2026-12-29T00:10:00', day: '2026-12-29', lat: 50.2, lon: 10.2, label: 0, prob_logistic: 0.4, prob_mlp: 0.6, max_dbz: 40, area_km2: 5, dmin_km: 12 },
    { id: 'cell-2', event: 'ev2', event_time: '2026-12-29T00:45:00', day: '2026-12-29', lat: 52.0, lon: 12.0, label: 1, prob_logistic: 0.7, prob_mlp: 0.2, max_dbz: 38, area_km2: 2, dmin_km: 4 },
    { id: 'cell-3', event: 'ev3', event_time: '2026-12-29T05:00:00', day: '2026-12-29', lat: 55.0, lon: 15.0, label: 0, prob_logistic: 0.95, prob_mlp: 0.9, max_dbz: 20, area_km2: 1, dmin_km: 30 }
  ];
  return {
    nowcast_ml: { samples: doc },
    structure_ml: { predictions: { model_version: 'structure_ml-test', cells, events: [
      { event: 'ev1', event_time: '2026-12-29T00:10:00' }, { event: 'ev2', event_time: '2026-12-29T00:45:00' }, { event: 'ev3', event_time: '2026-12-29T05:00:00' }
    ] } },
    lab: { multilead: { model_version: 'multi-test', leads: [
      { lead_min: 5, mse_model_q: 100, mse_persistence_q: 120, skill_vs_persistence: 0.1667 },
      { lead_min: 10, mse_model_q: 110, mse_persistence_q: 130, skill_vs_persistence: 0.1538 }
    ] } }
  };
}

/* 1. parameter inventory: 11 Engine A + 7 Engine B, real defaults, categories, effects */
test('param inventory: 11 Engine A + 7 Engine B with defaults, categories and effects', () => {
  assert.equal(L.getParamDefs('engine_a').length, 11);
  assert.equal(L.getParamDefs('engine_b').length, 7);
  const a = L.defaults('engine_a'), b = L.defaults('engine_b');
  assert.equal(a.lead_min, 30);
  assert.equal(a.threshold_light_mmh, 0.5);
  assert.equal(a.threshold_moderate_mmh, 2.0);
  assert.equal(a.threshold_heavy_mmh, 5.0);
  assert.equal(a.pixel_alpha, 0);
  assert.equal(a.strong_q_threshold, 22);
  assert.equal(a.lead_weight_max, 1.25);
  assert.equal(a.lr, 0.001);
  assert.equal(a.batch_size, 32);
  assert.equal(a.input_frames, 3);
  assert.equal(a.patch_px, 16);
  assert.equal(b.dbzh_min_dbz, 35);
  assert.equal(b.cell_min_area_km2, 3.0);
  assert.equal(b.association_radius_km, 5.0);
  assert.equal(b.event_link_km, 20);
  assert.equal(b.event_link_min, 30);
  assert.equal(b.confidence_threshold, 0.5);
  assert.equal(b.doppler_fold_fraction, 0.9);
  for (const engine of ['engine_a', 'engine_b']) {
    for (const d of L.getParamDefs(engine)) {
      assert.ok(d.category && d.description && d.effect && d.source, 'meta ' + d.id);
      assert.ok(d.source.length > 5, 'source ' + d.id);
    }
  }
  assert.equal(L.getParamDefs('engine_a').filter(d => !d.editable).length, 2);
  assert.equal(L.getParamDefs('engine_b').filter(d => !d.editable).length, 0);
  assert.ok(L.LOCKED_EXTRAS.engine_a.length >= 8 && L.LOCKED_EXTRAS.engine_b.length >= 10);
});

/* 2. validation + limits + locked params */
test('validation rejects out-of-range, non-numeric and locked parameters; sanitize falls back to defaults', () => {
  assert.equal(L.validateValue(L.getParamDef('engine_a', 'lead_min'), 30).ok, true);
  assert.equal(L.validateValue(L.getParamDef('engine_a', 'lead_min'), 33).ok, false);
  assert.equal(L.validateValue(L.getParamDef('engine_a', 'lead_min'), 'abc').ok, false);
  assert.equal(L.validateValue(L.getParamDef('engine_a', 'threshold_light_mmh'), 0.5).ok, true);
  assert.equal(L.validateValue(L.getParamDef('engine_a', 'threshold_light_mmh'), 99).ok, false);
  assert.equal(L.validateValue(L.getParamDef('engine_a', 'threshold_light_mmh'), 'x').ok, false);
  assert.equal(L.validateValue(L.getParamDef('engine_a', 'input_frames'), 3).ok, false);
  const s = L.sanitizeParams('engine_a', { lead_min: 45, threshold_light_mmh: 999, input_frames: 9, unknown_key: 1 });
  assert.equal(s.params.lead_min, 45);
  assert.equal(s.params.threshold_light_mmh, 5); // 999 clamped to max 5
  assert.equal(s.params.input_frames, 3);
  assert.ok(s.errors.length >= 1);
  assert.equal(s.params.unknown_key, undefined);
  const s2 = L.sanitizeParams('engine_b', { dbzh_min_dbz: 5 });
  assert.equal(s2.params.dbzh_min_dbz, 20); // clamped to min
  assert.ok(s2.errors.some(e => e.id === 'dbzh_min_dbz'));
});

/* 3. reset */
test('RESET restores original defaults (single engine or all)', () => {
  const cur = { engine_a: Object.assign(L.defaults('engine_a'), { lead_min: 60, pixel_alpha: 2 }), engine_b: Object.assign(L.defaults('engine_b'), { confidence_threshold: 0.9 }) };
  const ra = L.resetParams(cur, 'engine_a');
  assert.deepEqual(plain(ra.engine_a), plain(L.defaults('engine_a')));
  assert.equal(ra.engine_b.confidence_threshold, 0.9);
  const all = L.resetParams(cur);
  assert.deepEqual(plain(all), plain(L.allDefaults()));
  const d = L.allDefaults(); d.engine_a.lead_min = 5;
  assert.equal(L.defaults('engine_a').lead_min, 30);
});

/* 4. Engine A simulation with modified parameters (thresholds, pixel alpha) */
test('Engine A simulation changes with thresholds/pixel_alpha and is deterministic', () => {
  const data = syntheticData();
  const before = JSON.stringify(data);
  const p = L.defaults('engine_a');
  const r1 = L.simulateEngineA(data, p);
  assert.equal(r1.available, true);
  assert.equal(r1.n_samples, 2, 'only val_days samples used (live excluded)');
  assert.ok(r1.mse_model_q < r1.mse_persistence_q);
  assert.ok(r1.skill > 0);
  const r1b = L.simulateEngineA(data, p);
  assert.deepEqual(plain(r1), plain(r1b), 'deterministic');
  const p2 = Object.assign({}, p, { threshold_light_mmh: 5.0, threshold_heavy_mmh: 30 });
  const r2 = L.simulateEngineA(data, p2);
  assert.notEqual(JSON.stringify(r2.events), JSON.stringify(r1.events), 'threshold change changes CSI/POD/FAR');
  assert.equal(r2.events.light.mmh, 5.0);
  const p3 = Object.assign({}, p, { pixel_alpha: 2.0, strong_q_threshold: 22 });
  const r3 = L.simulateEngineA(data, p3);
  assert.notEqual(r3.weighted_mse_model_q, r1.weighted_mse_model_q, 'pixel_alpha weights strong target pixels');
  assert.equal(r1.delta.mse_model_q, 0);
  assert.equal(JSON.stringify(data), before, 'simulation never mutates input data');
  assert.equal(L.qFromMmh(0.5), 22);
  assert.equal(L.qFromMmh(0), 0);
  assert.equal(L.qFromMmh(100), 255);
});

/* 5. Engine A multi-lead weighted simulation */
test('Engine A multi-lead weighted skill responds to lead_weight_max and lead_min', () => {
  const data = syntheticData();
  const p = L.defaults('engine_a');
  const m1 = L.simulateEngineAMultilead(data, p);
  assert.equal(m1.available, true);
  assert.equal(m1.n_leads_used, 2);
  const p2 = Object.assign({}, p, { lead_weight_max: 2.0, lead_min: 10 });
  const m2 = L.simulateEngineAMultilead(data, p2);
  assert.notEqual(m1.weighted_skill, m2.weighted_skill);
  assert.equal(m2.selected_lead.lead_min, 10);
  assert.equal(m1.delta_weighted_skill, 0);
  const none = L.simulateEngineAMultilead({ lab: { multilead: { leads: [] } } }, p);
  assert.equal(none.available, false);
  assert.ok(none.note.indexOf('n.d.') >= 0);
});

/* 6. Engine B simulation: threshold, filters, AUC, clusters */
test('Engine B simulation: threshold/filters change confusion and AUC; AUC matches Mann-Whitney', () => {
  const data = syntheticData();
  const p = L.defaults('engine_b');
  const b1 = L.simulateEngineB(data, p, 'logistic');
  assert.equal(b1.available, true);
  assert.equal(b1.n_cells, 4);
  // default filters: dbzh>=35 removes cell-3 (20 dBZ); area>=3 removes cell-2 (2 km2) -> eligible 2 (cell-0 pos, cell-1 neg)
  assert.equal(b1.n_eligible, 2);
  assert.equal(b1.confusion.tp, 1); assert.equal(b1.confusion.tn, 1);
  assert.equal(b1.roc_auc, 1);
  const p2 = Object.assign({}, p, { dbzh_min_dbz: 20, cell_min_area_km2: 0.5, confidence_threshold: 0.95 });
  const b2 = L.simulateEngineB(data, p2, 'logistic');
  assert.equal(b2.n_eligible, 4);
  assert.equal(b2.confusion.tp, 0);
  assert.equal(b2.confusion.fn, 2);
  assert.ok(b2.roc_auc < 1);
  const p3 = Object.assign({}, p, { event_link_min: 60, event_link_km: 30 });
  const b3 = L.simulateEngineB(data, p3, 'logistic');
  assert.ok(b3.event_groups.temporal_groups <= b1.event_groups.temporal_groups);
  assert.ok(b3.association.cells_within >= b1.association.cells_within);
  assert.equal(b3.doppler.available, false);
  const mlp = L.simulateEngineB(data, p, 'mlp');
  assert.equal(mlp.model, 'mlp');
  assert.notEqual(JSON.stringify(plain(mlp.confusion)), JSON.stringify(plain(b1.confusion)));
  assert.equal(L.aucScore([{ score: 1, label: 1 }, { score: 0.5, label: 1 }, { score: 0.5, label: 0 }, { score: 0, label: 0 }]), 0.875);
});

/* 7. runSimulation: label SIMULAZIONE, no mutation, missing data tolerated */
test('runSimulation labels SIMULAZIONE, does not mutate data, tolerates missing data and invalid params', () => {
  const data = syntheticData();
  const before = JSON.stringify(data);
  const sim = L.runSimulation(data, { model: 'engine_b_logistic', version: 'v-test', params: { engine_a: { lead_min: 45 }, engine_b: { confidence_threshold: 0.3 } } }, '2026-12-31T16:00:00Z');
  assert.equal(sim.label, 'SIMULAZIONE');
  assert.equal(sim.official_data_untouched, true);
  assert.equal(sim.local_only, true);
  assert.equal(sim.generated_at, '2026-12-31T16:00:00Z');
  assert.equal(sim.params.engine_a.lead_min, 45);
  assert.equal(sim.results.engine_b.threshold, 0.3);
  assert.equal(JSON.stringify(data), before);
  const sim2 = L.runSimulation(data, { model: 'engine_a_legacy', params: { engine_a: { lead_min: 99 } } }, '2026-12-31T16:00:00Z');
  assert.ok(sim2.param_errors.length >= 1);
  assert.equal(sim2.params.engine_a.lead_min, 30); // invalid select option -> default 30 + error reported
  const empty = L.runSimulation({}, { model: 'engine_a_legacy' }, '2026-12-31T16:00:00Z');
  assert.equal(empty.results.engine_a.available, false);
  const cmp = L.compareResults(sim, sim2);
  assert.ok(cmp.length > 0);
  const csv = L.simulationToCSV(sim);
  assert.ok(csv.indexOf('metric,value') === 0);
});

/* 8. annotations: versioned, append-only, never L3, original preserved */
test('manual annotations are versioned append-only, never L3, original output preserved', () => {
  assert.equal(L.OUTCOMES_A.length, 7);
  assert.equal(L.OUTCOMES_B.length, 7);
  const origOut = { prob_logistic: 0.77, max_dbz: 48.2 };
  const d1 = { engine: 'engine_b', observation_id: 'B:ev1:cell-0', model_version: 'structure_ml-test', observation: { event: 'ev1' }, original_output: origOut, outcome: 'Classe errata', correction: { class_label: 'intense_convective_cell' }, note: 'prima nota', motivation: 'm1', label_level: 'L3', is_independent_L3: true };
  const r1 = L.addAnnotation([], d1, '2026-12-31T16:00:00Z');
  const a1 = r1.annotation;
  assert.equal(a1.version, 1); assert.equal(a1.supersedes, null);
  assert.equal(a1.is_independent_L3, false, 'manual annotation can never be L3');
  assert.equal(a1.label_level, 'L2_DRAFT');
  assert.equal(a1.independent_confirmation, false);
  assert.deepEqual(plain(a1.original_output), plain(origOut));
  const r2 = L.addAnnotation(r1.list, Object.assign({}, d1, { outcome: 'UNKNOWN', correction: null, note: 'seconda' }), '2026-12-31T16:05:00Z');
  const a2 = r2.annotation;
  assert.equal(a2.version, 2);
  assert.equal(a2.supersedes, a1.annotation_id);
  assert.equal(a2.status, 'open');
  assert.equal(r2.list.length, 2);
  assert.equal(r1.list.length, 1, 'previous list untouched');
  assert.equal(r2.list[0].note, 'prima nota');
  assert.equal(r2.list[0].outcome, 'Classe errata');
  assert.deepEqual(plain(r2.list[0].original_output), plain(origOut));
  assert.throws(() => L.buildAnnotation({ engine: 'engine_x', observation_id: 'x', outcome: 'y' }, [], null));
  assert.throws(() => L.buildAnnotation({ engine: 'engine_a', observation_id: 'x', outcome: 'Classe errata' }, [], null));
  const origOutA = { pred_mean_q: 40 };
  const ra = L.addAnnotation([], { engine: 'engine_a', observation_id: 'A:1', original_output: origOutA, outcome: 'Osservazione insufficiente' }, '2026-12-31T16:00:00Z');
  assert.equal(ra.annotation.status, 'open');
  assert.equal(L.isCorrection(ra.annotation), false);
  const rb = L.addAnnotation([], { engine: 'engine_a', observation_id: 'A:2', original_output: {}, outcome: 'Intensità sovrastimata' }, '2026-12-31T16:00:00Z');
  assert.equal(L.isCorrection(rb.annotation), true);
});

/* 9. export/import JSON + CSV roundtrip and versioned merge */
test('export/import JSON and CSV roundtrip; import merges append-only and never grants L3', () => {
  let list = [];
  const drafts = [
    { engine: 'engine_a', observation_id: 'A:day1', model_version: 'v1', observation: { timestamp: '2026-12-01T10:50:00Z', day: '2026-12-01' }, original_output: { pred_mean_q: 12.5, note: 'a,b "c"\nline2' }, outcome: 'Previsione corretta', note: 'ok, bene "quoted"', motivation: 'ok' },
    { engine: 'engine_b', observation_id: 'B:ev1:cell-1', observation: { event: 'ev1', day: '2026-12-29' }, original_output: { prob_logistic: 0.41 }, outcome: 'Classe errata', correction: { class_label: 'bow_echo' }, note: 'correzione', motivation: '' },
    { engine: 'engine_b', observation_id: 'B:ev1:cell-1', observation: { event: 'ev1' }, original_output: { prob_logistic: 0.41 }, outcome: 'UNCERTAIN', correction: null, note: 'v2', motivation: '' }
  ];
  drafts.forEach((d, i) => { list = L.addAnnotation(list, d, '2026-12-31T16:0' + i + ':00Z').list; });
  const json = L.exportAnnotationsJSON(list, '2026-12-31T16:10:00Z');
  const pack = JSON.parse(json);
  assert.equal(pack.export_version, 1);
  assert.equal(pack.count, 3);
  const pj = L.parseAnnotationsImport(json);
  assert.equal(pj.format, 'json'); assert.equal(pj.annotations.length, 3); assert.equal(pj.errors.length, 0);
  const csv = L.exportAnnotationsCSV(list);
  const pc = L.parseAnnotationsImport(csv);
  assert.equal(pc.format, 'csv'); assert.equal(pc.annotations.length, 3, 'CSV roundtrip rows: ' + JSON.stringify(pc.errors));
  assert.deepEqual(plain(pc.annotations.map(a => a.outcome)), plain(list.map(a => a.outcome)));
  assert.deepEqual(plain(pc.annotations[0].original_output), plain(list[0].original_output));
  assert.deepEqual(plain(pc.annotations[1].correction), plain(list[1].correction));
  const m = L.mergeImported([], pj.annotations, '2026-12-31T16:20:00Z');
  assert.equal(m.imported, 3); assert.equal(m.duplicates, 0); assert.equal(m.invalid, 0);
  assert.equal(m.list[1].version, 1); assert.equal(m.list[2].version, 2); assert.equal(m.list[2].supersedes, m.list[1].annotation_id);
  assert.equal(m.list[0].is_independent_L3, false);
  const m2 = L.mergeImported(m.list, pj.annotations, '2026-12-31T16:21:00Z');
  assert.equal(m2.imported, 0); assert.equal(m2.duplicates, 3);
  const forged = L.normalizeImported({ engine: 'engine_a', observation_id: 'A:9', outcome: 'Previsione corretta', label_level: 'L3', is_independent_L3: true, independent_confirmation: true }, '2026-12-31T16:00:00Z');
  assert.equal(forged.is_independent_L3, false); assert.equal(forged.independent_confirmation, false); assert.equal(forged.label_level, 'L2_DRAFT');
  assert.equal(forged.imported_claimed_level, 'L3');
  const bad = L.parseAnnotationsImport('{"annotations":[{"engine":"engine_a","observation_id":"x","outcome":"Classe errata"}]}');
  assert.equal(bad.annotations.length, 0); assert.equal(bad.errors.length, 1);
  const badCsv = L.parseAnnotationsImport('foo,bar\n1,2\n');
  assert.ok(badCsv.errors.length >= 1);
});

/* 10. archive stats + local storage adapter (persist, import, memory fallback) */
test('archive stats and local store: persist annotations/configs, import merge, memory fallback', () => {
  function fakeBackend() {
    const m = new Map();
    return { getItem: k => m.has(k) ? m.get(k) : null, setItem: (k, v) => m.set(k, String(v)), removeItem: k => m.delete(k) };
  }
  const be = fakeBackend();
  const st = L.createStore(be);
  assert.equal(st.available(), true);
  const add1 = L.addAnnotationToStore(st, { engine: 'engine_a', observation_id: 'A:x', original_output: { v: 1 }, outcome: 'Previsione corretta' }, '2026-12-31T16:00:00Z');
  assert.equal(add1.ok, true);
  const add2 = L.addAnnotationToStore(st, { engine: 'engine_a', observation_id: 'A:x', original_output: { v: 1 }, outcome: 'Posizione errata', note: 'v2' }, '2026-12-31T16:05:00Z');
  assert.equal(add2.annotation.version, 2);
  const stored = L.loadAnnotations(st);
  assert.equal(stored.length, 2);
  const exp = L.exportAnnotationsJSON(stored, '2026-12-31T16:10:00Z');
  const st2 = L.createStore(fakeBackend());
  const imp = L.importAnnotationsToStore(st2, exp, '2026-12-31T16:20:00Z');
  assert.equal(imp.ok, true); assert.equal(imp.imported, 2);
  assert.equal(L.loadAnnotations(st2).length, 2);
  const stats = L.archiveStats(L.loadAnnotations(st2));
  assert.equal(stats.total, 2); assert.equal(stats.observations, 1); assert.equal(stats.versions, 1);
  assert.equal(stats.corrections, 1); assert.equal(stats.open, 0);
  const imp2 = L.importAnnotationsToStore(st2, exp, '2026-12-31T16:21:00Z');
  assert.equal(imp2.imported, 0); assert.equal(imp2.duplicates, 2);
  const cfg = L.saveConfig(st, 'test-cfg', { model: 'engine_b_logistic', params: L.allDefaults() }, '2026-12-31T16:30:00Z');
  assert.equal(cfg.ok, true); assert.equal(L.loadSavedConfigs(st).length, 1);
  const mem = L.createStore(null);
  assert.equal(mem.available(), false);
  const r = mem.set('k', { a: 1 });
  assert.equal(r.ok, true); assert.equal(r.memory_only, true);
  assert.deepEqual(plain(mem.get('k', null)), { a: 1 });
  const quota = L.createStore({ getItem: () => null, setItem: () => { const e = new Error('QuotaExceeded'); throw e; }, removeItem: () => {} });
  assert.equal(quota.available(), false);
  assert.equal(quota.set('k', 1).ok, true); // falls back to memory
});

/* 11. CSV edge cases */
test('CSV parser handles quotes, commas, newlines and doubled quotes (RFC4180)', () => {
  const rows = L.parseCSV('a,b\r\n"x, y","he said ""hi"""\r\n"line1\nline2",z\r\n');
  assert.equal(rows.length, 3);
  assert.deepEqual(plain(rows[1]), ['x, y', 'he said "hi"']);
  assert.equal(rows[2][0], 'line1\nline2');
  assert.equal(L.csvCell('a,b'), '"a,b"');
  assert.equal(L.csvCell('a"b'), '"a""b"');
});

/* 12. missing data never becomes zero/invented */
test('missing data stays n.d.: simulations return unavailable with note, never fabricated numbers', () => {
  const r = L.simulateEngineA({}, L.defaults('engine_a'));
  assert.equal(r.available, false);
  assert.ok(String(r.note).indexOf('n.d.') >= 0);
  const b = L.simulateEngineB({}, L.defaults('engine_b'), 'logistic');
  assert.equal(b.available, false);
  assert.ok(String(b.note).indexOf('n.d.') >= 0);
  const m = L.simulateEngineAMultilead({}, L.defaults('engine_a'));
  assert.equal(m.available, false);
  const s = L.archiveStats([]);
  assert.equal(s.total, 0); assert.equal(s.agreement.rate, null);
});

if (failures.length) {
  for (const f of failures) { console.error('FAIL:', f.name, '\n', f.error && f.error.stack || f.error); }
  console.error(`${failures.length} failed, ${passed} passed`);
  process.exit(1);
}
console.log(`site_lab_logic: ${passed} tests passed`);
