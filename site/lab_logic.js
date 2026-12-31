/* MeteoRisk Next — Fase 3D dashboard: pure logic (no DOM, no network, no storage side effects).
 * UMD: usable in the browser (window.MRNextLab) and in Node tests (module.exports).
 *
 * Separation of concerns (direttiva §6.4-6.8, §8):
 *  - PARAMS / DEFAULTS: parameters that really exist in engines/ (with code source).
 *  - Simulation functions: pure, local, labelled SIMULAZIONE; they never touch official data.
 *  - Annotation functions: append-only, versioned, never L3, original output preserved.
 *  - Storage: adapter over localStorage (or injected backend) with in-memory fallback.
 */
(function (root, factory) {
  'use strict';
  var api = factory();
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.MRNextLab = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  var SCHEMA = 'meteorisknext-dashboard-lab-v1';
  var SIM_SCHEMA = 'meteorisknext-simulation-v1';
  var ANN_SCHEMA = 'meteorisknext-annotation-v1';
  var EXPORT_SCHEMA = 'meteorisknext-annotations-export-v1';
  var KEYS = {
    params: 'mrnext.params.v1',
    savedConfigs: 'mrnext.savedConfigs.v1',
    simHistory: 'mrnext.simHistory.v1',
    lastSim: 'mrnext.lastSim.v1',
    annotations: 'mrnext.annotations.v1',
    mode: 'mrnext.mode.v1'
  };

  /* ------------------------------------------------------------------ */
  /* Parameters inventory (real parameters from engines/ code)         */
  /* ------------------------------------------------------------------ */
  var PARAMS = {
    engine_a: [
      { id: 'lead_min', label: 'Lead temporale', category: 'Visualizzazione', editable: true, type: 'select',
        options: [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60], default: 30, unit: 'min',
        description: 'Lead selezionato per le viste/simulazioni del Motore A multi-lead.',
        effect: 'Cambia l\'orizzonte mostrato e il lead di riferimento; non modifica il modello.',
        source: 'engines/nowcast_ml/multilead.py: LEADS = (5..60 step 5)' },
      { id: 'threshold_light_mmh', label: 'Soglia pioggia debole', category: 'Soglia scientifica / valutazione', editable: true,
        type: 'number', default: 0.5, min: 0.1, max: 5, step: 0.1, unit: 'mm/h',
        description: 'Soglia di intensità per la classe debole (CSI/POD/FAR).',
        effect: 'Nella simulazione locale ricalcola CSI/POD/FAR per questa soglia sui campioni di validazione.',
        source: 'engines/nowcast_ml/multilead.py: EVAL_THRESHOLDS_MMH; eval_italia.py: THRESHOLDS = (0.5, 2.0, 5.0)' },
      { id: 'threshold_moderate_mmh', label: 'Soglia pioggia moderata', category: 'Soglia scientifica / valutazione', editable: true,
        type: 'number', default: 2.0, min: 0.5, max: 10, step: 0.25, unit: 'mm/h',
        description: 'Soglia di intensità per la classe moderata.',
        effect: 'Nella simulazione locale ricalcola CSI/POD/FAR per questa soglia.',
        source: 'engines/nowcast_ml/multilead.py: EVAL_THRESHOLDS_MMH; eval_italia.py: THRESHOLDS' },
      { id: 'threshold_heavy_mmh', label: 'Soglia pioggia intensa', category: 'Soglia scientifica / valutazione', editable: true,
        type: 'number', default: 5.0, min: 1, max: 30, step: 0.5, unit: 'mm/h',
        description: 'Soglia di intensità per la classe intensa.',
        effect: 'Nella simulazione locale ricalcola CSI/POD/FAR per questa soglia.',
        source: 'engines/nowcast_ml/multilead.py: EVAL_THRESHOLDS_MMH; eval_italia.py: THRESHOLDS' },
      { id: 'pixel_alpha', label: 'Peso pixel forti (loss)', category: 'Training / loss', editable: true,
        type: 'number', default: 0.0, min: 0, max: 5, step: 0.1, unit: '',
        description: 'Peso aggiuntivo per i pixel forti nella loss pesata (default workflow 0).',
        effect: 'Nella simulazione: peso = 1 + pixel_alpha per i pixel con target q ≥ strong_q_threshold; 0 = MSE non pesata.',
        source: 'engines/nowcast_ml/multilead.py: DEFAULT_PIXEL_ALPHA (codice 1.0; workflow/checkpoint 0.0); docs/MODEL_CARD_NOWCAST_ML.md' },
      { id: 'strong_q_threshold', label: 'Soglia pixel forte (q)', category: 'Training / loss', editable: true,
        type: 'number', default: 22, min: 10, max: 64, step: 1, unit: 'q',
        description: 'Soglia in unità q (0-255) oltre la quale un pixel è "forte" (22 q ≈ 0,5 mm/h).',
        effect: 'Nella simulazione decide quali target ricevono il peso 1 + pixel_alpha.',
        source: 'engines/nowcast_ml/multilead.py: STRONG_Q = 22' },
      { id: 'lead_weight_max', label: 'Peso massimo lead +60', category: 'Training / loss', editable: true,
        type: 'number', default: 1.25, min: 1.0, max: 2.0, step: 0.05, unit: '',
        description: 'Peso lineare del lead +60 (pesi da 1,0 a +5 fino a questo valore).',
        effect: 'Nella simulazione multi-lead cambia la media pesata dei lead e lo skill pesato aggregato.',
        source: 'engines/nowcast_ml/multilead.py: DEFAULT_LEAD_WEIGHTS = (1.0, 1.0, 1.0, 1.05, ..., 1.25)' },
      { id: 'lr', label: 'Learning rate (Adam)', category: 'Training', editable: true,
        type: 'number', default: 0.001, min: 0.0001, max: 0.01, step: 0.0001, unit: '',
        description: 'Learning rate usato dal trainer (legacy e multi-lead).',
        effect: 'Solo configurazione simulata/annotata: la dashboard non esegue training e non applica il valore a nessun modello.',
        source: 'engines/nowcast_ml/train.py --lr 1e-3; train_multilead.py --lr 1e-3' },
      { id: 'batch_size', label: 'Batch size', category: 'Training', editable: true,
        type: 'number', default: 32, min: 4, max: 256, step: 4, unit: '',
        description: 'Dimensione del mini-batch (multi-lead default 32, legacy 64).',
        effect: 'Solo configurazione simulata/annotata: nessun training viene avviato dalla dashboard.',
        source: 'engines/nowcast_ml/train_multilead.py --batch-size 32; train.py --batch 64' },
      { id: 'input_frames', label: 'Frame di input (N_IN)', category: 'Elaborazione / architettura', editable: false,
        type: 'number', default: 3, min: 3, max: 3, step: 1, unit: 'frame',
        description: 'Numero di frame radar passati usati come input.',
        effect: 'Sola lettura: legato all\'architettura del checkpoint (dimensioni input 786/843).',
        source: 'engines/nowcast_ml/features.py: N_IN = 3; model.py: N_IN = 3' },
      { id: 'patch_px', label: 'Dimensione patch (px)', category: 'Elaborazione / architettura', editable: false,
        type: 'number', default: 16, min: 16, max: 16, step: 1, unit: 'px',
        description: 'Lato della patch radar 16×16 (a 1 km = 16 km).',
        effect: 'Sola lettura: legata a dataset e pesi del checkpoint.',
        source: 'engines/nowcast_ml/dpc.py: PATCH = 16; features.py: PATCH = 16' }
    ],
    engine_b: [
      { id: 'dbzh_min_dbz', label: 'Soglia DBZH celle', category: 'Elaborazione / soglia', editable: true,
        type: 'number', default: 35, min: 20, max: 60, step: 1, unit: 'dBZ',
        description: 'Soglia di riflettività DBZH per formare le celle (35 dBZ nel recorder).',
        effect: 'Nella simulazione tiene solo le celle con max_dbz ≥ soglia e ricalcola confusione/AUC sul sottoinsieme.',
        source: 'engines/structure_ml/recorder.py: volume_cells (soglia 35 dBZ)' },
      { id: 'cell_min_area_km2', label: 'Area minima cella', category: 'Elaborazione / soglia', editable: true,
        type: 'number', default: 3.0, min: 0.5, max: 50, step: 0.5, unit: 'km²',
        description: 'Area minima di una cella (3 km² nel recorder).',
        effect: 'Nella simulazione tiene solo le celle con area_km2 ≥ soglia.',
        source: 'engines/structure_ml/recorder.py: volume_cells (min 3 km²)' },
      { id: 'association_radius_km', label: 'Raggio associazione etichetta (DWD)', category: 'Criteri di associazione delle celle', editable: true,
        type: 'number', default: 5.0, min: 1, max: 25, step: 0.5, unit: 'km',
        description: 'Distanza entro cui una cella è collegata al punto evento mesociclone DWD (regola proxy L0).',
        effect: 'Nella simulazione conta le celle con dmin_km ≤ raggio; non crea etichette L2/L3.',
        source: 'engines/structure_ml/recorder.py: LABEL_SOURCE = dwd_mesocyclone_xml_point_rule_5km' },
      { id: 'event_link_km', label: 'Distanza associazione eventi (tracking)', category: 'Parametri di tracking', editable: true,
        type: 'number', default: 20, min: 5, max: 100, step: 1, unit: 'km',
        description: 'Distanza massima per unire osservazioni nello stesso evento (parametro provvisorio).',
        effect: 'Nella simulazione raggruppa spazialmente le celle (single-link, Haversine) con questa soglia.',
        source: 'engines/structure_ml/events.py: DEFAULT_B2A_EVENT_RULE link_km = 20 (provvisorio)' },
      { id: 'event_link_min', label: 'Finestra temporale associazione eventi', category: 'Parametri di tracking', editable: true,
        type: 'number', default: 30, min: 5, max: 180, step: 5, unit: 'min',
        description: 'Intervallo temporale massimo per unire osservazioni nello stesso evento.',
        effect: 'Nella simulazione unisce eventi consecutivi con intervallo ≤ link_min e conta i gruppi.',
        source: 'engines/structure_ml/events.py: DEFAULT_B2A_EVENT_RULE link_min = 30 (provvisorio)' },
      { id: 'confidence_threshold', label: 'Soglia di confidenza / decisione', category: 'Soglie di confidenza', editable: true,
        type: 'number', default: 0.5, min: 0.05, max: 0.95, step: 0.01, unit: '',
        description: 'Probabilità minima per classificare una cella come positiva (soglia esplorativa).',
        effect: 'Nella simulazione aggiorna TP/FP/FN/TN, precision, recall, F1, FPR sul sottoinsieme filtrato.',
        source: 'dashboard: slider soglia Motore B (esplorativo); probabilità out-of-fold logistic/MLP' },
      { id: 'doppler_fold_fraction', label: 'Doppler: frazione di folding (dealias)', category: 'Parametri Doppler', editable: true,
        type: 'number', default: 0.9, min: 0.5, max: 0.99, step: 0.01, unit: '',
        description: 'Frazione del Nyquist usata dal dealias region-based (placeholder NON calibrato).',
        effect: 'Parametro Doppler: nessun dato Doppler osservato è pubblicato nei JSON letti, quindi in simulazione il risultato resta n.d.',
        source: 'engines/structure_ml/schemas/doppler_params_v1.json: dealias.fold_fraction = 0.9 (UNCALIBRATED_PLACEHOLDER)' }
    ]
  };

  var LOCKED_EXTRAS = {
    engine_a: [
      ['frame_spacing_min', 5, 'dpc.py STEP_S = 300 (5 min)'],
      ['rain_clip_mmh', 100, 'dpc.py RAIN_CLIP = 100.0 mm/h'],
      ['hidden_layers', '48, 32', 'model.py / multilead.py DEFAULT_HIDDEN'],
      ['epochs_seed', 12, 'train.py --epochs-seed'],
      ['epochs_incremental', 4, 'train.py --epochs-incremental'],
      ['replay_size', 512, 'train.py --replay'],
      ['multilead_epochs', 30, 'train_multilead.py --epochs (workflow: 25)'],
      ['seed', 20261230, 'model.py / multilead.py DEFAULT_SEED'],
      ['fss_scales_px', '1, 5, 10, 20', 'multilead.py EVAL_FSS_SCALES_PX'],
      ['input_frames', 3, 'features.py N_IN (bloccato)'],
      ['patch_px', 16, 'features.py PATCH (bloccato)']
    ],
    engine_b: [
      ['l2_lambda', 5.0, 'structure_ml/train.py LAM = 5.0'],
      ['mlp_hidden', 8, 'structure_ml/train.py HIDDEN = 8 (in student_latest.json)'],
      ['mlp_epochs', 80, 'structure_ml/train.py MLP_EPOCHS = 80'],
      ['mlp_lr', 0.03, 'structure_ml/train.py fit lr=0.03'],
      ['seed', 20261230, 'structure_ml/train.py SEED'],
      ['doppler_jump_factor', 1.5, 'doppler_params_v1.json dealias.jump_factor (non calibrato)'],
      ['doppler_max_iterations', 4, 'doppler_params_v1.json dealias.max_iterations'],
      ['doppler_k_range', 4, 'doppler_params_v1.json dealias.k_range'],
      ['doppler_min_reference_gates', 4, 'doppler_params_v1.json dealias.min_reference_gates'],
      ['doppler_window_rays', 1, 'doppler_params_v1.json shear.window_rays'],
      ['doppler_persistence_dt_min', 10.0, 'doppler_params_v1.json persistence.max_dt_min'],
      ['doppler_persistence_dist_km', 25.0, 'doppler_params_v1.json persistence.max_dist_km'],
      ['ontology_classes', 9, 'structures_ml/schemas/ontology_v1.json (multilabel) + UNKNOWN/UNCERTAIN/NOT_PRESENT']
    ]
  };

  var OUTCOMES_A = [
    { id: 'Previsione corretta', label: 'Previsione corretta', open: false, correct: true },
    { id: 'Intensità sovrastimata', label: 'Intensità sovrastimata', open: false, correct: false },
    { id: 'Intensità sottostimata', label: 'Intensità sottostimata', open: false, correct: false },
    { id: 'Posizione errata', label: 'Posizione errata', open: false, correct: false },
    { id: 'Fenomeno non previsto', label: 'Fenomeno non previsto', open: false, correct: false },
    { id: 'Precipitazione prevista ma non osservata', label: 'Precipitazione prevista ma non osservata', open: false, correct: false },
    { id: 'Osservazione insufficiente', label: 'Osservazione insufficiente', open: true, correct: null }
  ];
  var OUTCOMES_B = [
    { id: 'Classe proposta corretta', label: 'Classe proposta corretta', open: false, correct: true },
    { id: 'Classe errata', label: 'Classe errata', open: false, correct: false },
    { id: 'Classe aggiuntiva', label: 'Classe aggiuntiva', open: false, correct: false },
    { id: 'Classe mancante', label: 'Classe mancante', open: false, correct: false },
    { id: 'UNKNOWN', label: 'UNKNOWN', open: true, correct: null },
    { id: 'UNCERTAIN', label: 'UNCERTAIN', open: true, correct: null },
    { id: 'NOT_PRESENT', label: 'NOT_PRESENT', open: false, correct: false }
  ];
  var OUTCOMES = { engine_a: OUTCOMES_A, engine_b: OUTCOMES_B };

  /* ------------------------------------------------------------------ */
  /* small utilities                                                    */
  /* ------------------------------------------------------------------ */
  function clone(o) { return o == null ? o : JSON.parse(JSON.stringify(o)); }
  function isNum(v) { return typeof v === 'number' && isFinite(v); }
  function asNum(v) { if (isNum(v)) return v; if (typeof v === 'string' && v.trim() !== '') { var n = Number(v); return isFinite(n) ? n : null; } return null; }
  function round(v, nd) { if (!isNum(v)) return null; var f = Math.pow(10, nd == null ? 4 : nd); return Math.round(v * f) / f; }
  function isIso(v) { return typeof v === 'string' && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(v); }

  function getParamDefs(engine) { return PARAMS[engine] || []; }
  function getParamDef(engine, id) {
    var defs = PARAMS[engine] || [];
    for (var i = 0; i < defs.length; i++) if (defs[i].id === id) return defs[i];
    return null;
  }
  function defaults(engine) {
    var out = {};
    getParamDefs(engine).forEach(function (d) { out[d.id] = d.default; });
    return out;
  }
  function allDefaults() { return { engine_a: defaults('engine_a'), engine_b: defaults('engine_b') }; }

  function validateValue(def, raw) {
    if (!def) return { ok: false, value: null, error: 'Parametro sconosciuto' };
    if (!def.editable) return { ok: false, value: def.default, error: 'Parametro bloccato (sola lettura): ' + (def.effect || '') };
    if (def.type === 'select') {
      var n = Number(raw);
      if (raw === '' || raw == null || !isFinite(n) || def.options.indexOf(n) < 0) {
        return { ok: false, value: def.default, error: 'Valore non ammesso (opzioni: ' + def.options.join(', ') + ')' };
      }
      return { ok: true, value: n };
    }
    var v = asNum(raw);
    if (v === null) return { ok: false, value: def.default, error: 'Numero non valido' };
    if (v < def.min || v > def.max) return { ok: false, value: Math.max(def.min, Math.min(def.max, v)), error: 'Fuori intervallo [' + def.min + '…' + def.max + ']' + (def.unit ? ' ' + def.unit : '') };
    return { ok: true, value: v };
  }

  function sanitizeParams(engine, raw) {
    var out = defaults(engine);
    var errors = [];
    if (raw && typeof raw === 'object') {
      getParamDefs(engine).forEach(function (d) {
        if (!Object.prototype.hasOwnProperty.call(raw, d.id)) return;
        if (!d.editable) {
          if (raw[d.id] !== d.default) errors.push({ id: d.id, message: 'Parametro bloccato: valore ignorato, resta ' + d.default });
          return;
        }
        var r = validateValue(d, raw[d.id]);
        if (r.ok) out[d.id] = r.value;
        else { errors.push({ id: d.id, message: r.error }); if (d.type === 'number') out[d.id] = r.value == null ? d.default : r.value; }
      });
    }
    return { params: out, errors: errors };
  }

  function resetParams(current, engine) {
    if (engine) {
      var c = clone(current || {});
      c[engine] = defaults(engine);
      return c;
    }
    return allDefaults();
  }

  /* ------------------------------------------------------------------ */
  /* Simulation: decoding and metrics                                   */
  /* ------------------------------------------------------------------ */
  function qFromMmh(mmh) {
    var c = Math.max(0, Math.min(100, Number(mmh)));
    if (!isFinite(c)) return 0;
    return Math.round(255 * Math.log1p(c) / Math.log1p(100));
  }

  function decodeGrid(b64) {
    if (typeof b64 !== 'string' || !b64) return null;
    var bin;
    try {
      if (typeof atob === 'function') {
        bin = atob(b64);
        if (bin.length !== 256) return null;
        var arr = new Uint8Array(256);
        for (var i = 0; i < 256; i++) arr[i] = bin.charCodeAt(i);
        return arr;
      }
      if (typeof Buffer !== 'undefined') {
        var buf = Buffer.from(b64, 'base64');
        if (buf.length !== 256) return null;
        return new Uint8Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
      }
    } catch (e) { return null; }
    return null;
  }

  function csiPodFar(hits, misses, fa) {
    var h = hits, m = misses, f = fa;
    var csi = (h + m + f) > 0 ? h / (h + m + f) : null;
    var pod = (h + m) > 0 ? h / (h + m) : null;
    var far = (h + f) > 0 ? f / (h + f) : null;
    return { hits: h, misses: m, false_alarms: f, csi: round(csi, 4), pod: round(pod, 4), far: round(far, 4) };
  }

  function thresholdMetrics(grids, params) {
    var keys = ['light', 'moderate', 'heavy'];
    var tvals = [params.threshold_light_mmh, params.threshold_moderate_mmh, params.threshold_heavy_mmh];
    var tq = tvals.map(qFromMmh);
    var acc = {};
    keys.forEach(function (k) {
      acc[k] = { model: { h: 0, m: 0, f: 0 }, persistence: { h: 0, m: 0, f: 0 } };
    });
    var nPix = grids.length * 256;
    var sumModel = 0, sumPersist = 0, sumAbsModel = 0, sumAbsPersist = 0, sumBias = 0;
    var wSum = 0, wModel = 0, wPersist = 0;
    var strongQ = params.strong_q_threshold, alpha = params.pixel_alpha;
    for (var s = 0; s < grids.length; s++) {
      var g = grids[s];
      for (var i = 0; i < 256; i++) {
        var p = g.pred[i], o = g.obs[i], pe = g.persist[i];
        var dm = p - o, dpe = pe - o;
        sumModel += dm * dm; sumPersist += dpe * dpe;
        sumAbsModel += Math.abs(dm); sumAbsPersist += Math.abs(dpe);
        sumBias += dm;
        var w = 1 + (o >= strongQ ? alpha : 0);
        wSum += w; wModel += w * dm * dm; wPersist += w * dpe * dpe;
        for (var ti = 0; ti < keys.length; ti++) {
          var th = tq[ti], a = acc[keys[ti]];
          var pm = p >= th, om = o >= th, pem = pe >= th;
          if (pm && om) a.model.h++; else if (!pm && om) a.model.m++; else if (pm && !om) a.model.f++;
          if (pem && om) a.persistence.h++; else if (!pem && om) a.persistence.m++; else if (pem && !om) a.persistence.f++;
        }
      }
    }
    var mseM = nPix ? sumModel / nPix : null, mseP = nPix ? sumPersist / nPix : null;
    var events = {};
    keys.forEach(function (k, i) {
      events[k] = { mmh: tvals[i], q: tq[i],
        model: csiPodFar(acc[k].model.h, acc[k].model.m, acc[k].model.f),
        persistence: csiPodFar(acc[k].persistence.h, acc[k].persistence.m, acc[k].persistence.f) };
    });
    return {
      n_samples: grids.length, n_pixels: nPix,
      mse_model_q: round(mseM, 4), mse_persistence_q: round(mseP, 4),
      mae_model_q: nPix ? round(sumAbsModel / nPix, 4) : null,
      mae_persistence_q: nPix ? round(sumAbsPersist / nPix, 4) : null,
      bias_model_q: nPix ? round(sumBias / nPix, 4) : null,
      skill: (mseM != null && mseP) ? round(1 - mseM / mseP, 6) : null,
      weighted_mse_model_q: wSum ? round(wModel / wSum, 4) : null,
      weighted_mse_persistence_q: wSum ? round(wPersist / wSum, 4) : null,
      weighted_skill: (wModel != null && wPersist) ? round(1 - wModel / wPersist, 6) : null,
      pixel_alpha: alpha, strong_q_threshold: strongQ, events: events
    };
  }

  function selectValidationSamples(doc) {
    if (!doc || !Array.isArray(doc.samples)) return { samples: [], label: 'nessun campione' };
    var valDays = {};
    (doc.val_days || []).forEach(function (d) { if (d && d.day) valDays[d.day] = true; });
    var hasVal = Object.keys(valDays).length > 0;
    var sel = doc.samples.filter(function (s) {
      if (!s || !s.pred_q_b64 || !s.obs_q_b64 || !s.persist_q_b64) return false;
      if (hasVal) return !!valDays[s.day];
      return s.split === 'val' || s.source === 'seed_val';
    });
    if (sel.length) return { samples: sel, label: hasVal ? 'validazione seed (giorni in val_days)' : 'campioni split val' };
    var all = doc.samples.filter(function (s) { return s && s.pred_q_b64 && s.obs_q_b64 && s.persist_q_b64; });
    return { samples: all, label: 'tutti i campioni pubblicati (nessuna selezione val disponibile)' };
  }

  function simulateEngineA(data, params) {
    var doc = (data && data.nowcast_ml && data.nowcast_ml.samples) || {};
    var sel = selectValidationSamples(doc);
    if (!sel.samples.length) {
      return { available: false, note: 'n.d.: predictions/nowcast_ml/samples.json assente o senza griglie valide' };
    }
    var grids = [];
    for (var i = 0; i < sel.samples.length; i++) {
      var s = sel.samples[i];
      var p = decodeGrid(s.pred_q_b64), o = decodeGrid(s.obs_q_b64), pe = decodeGrid(s.persist_q_b64);
      if (p && o && pe) grids.push({ pred: p, obs: o, persist: pe });
    }
    if (!grids.length) return { available: false, note: 'n.d.: griglie non decodificabili' };
    var res = thresholdMetrics(grids, params);
    var base = thresholdMetrics(grids, defaults('engine_a'));
    res.baseline = base;
    res.delta = deltaNumeric(base, res);
    res.source_label = sel.label;
    res.model_version = doc.model_version || null;
    res.lead_min = doc.lead_min || 5;
    res.dataset = 'predictions/nowcast_ml/samples.json (' + res.source_label + ')';
    res.available = true;
    return res;
  }

  function weightedLeads(leads, leadWeightMax) {
    var n = leads.length;
    var w = [];
    var m = 0, p = 0, sw = 0;
    for (var i = 0; i < n; i++) {
      var wi = 1 + (leadWeightMax - 1) * (n > 1 ? i / (n - 1) : 0);
      w.push(round(wi, 4));
      var l = leads[i];
      if (isNum(l.mse_model_q) && isNum(l.mse_persistence_q)) {
        m += wi * l.mse_model_q; p += wi * l.mse_persistence_q; sw += wi;
      }
    }
    return { weights: w, n_used: sw > 0 ? n : 0, mse_model_q: sw ? round(m / sw, 4) : null,
             mse_persistence_q: sw ? round(p / sw, 4) : null,
             skill_weighted: (sw && p) ? round(1 - m / p, 6) : null };
  }

  function simulateEngineAMultilead(data, params) {
    var ml = (data && data.lab && data.lab.multilead) || {};
    var leads = ml.leads || [];
    if (!leads.length) return { available: false, note: 'n.d.: metrics/nowcast_ml_multilead/latest.json assente o senza lead' };
    var cur = weightedLeads(leads, params.lead_weight_max);
    var base = weightedLeads(leads, defaults('engine_a').lead_weight_max);
    var selected = null;
    for (var i = 0; i < leads.length; i++) if (leads[i].lead_min === params.lead_min) selected = leads[i];
    var res = {
      available: true, model_version: ml.model_version || null, n_leads: leads.length, n_leads_used: cur.n_used,
      lead_weight_max: params.lead_weight_max, lead_min: params.lead_min, weights: cur.weights,
      weighted_mse_model_q: cur.mse_model_q, weighted_mse_persistence_q: cur.mse_persistence_q,
      weighted_skill: cur.skill_weighted,
      baseline_weighted_skill: base.skill_weighted,
      delta_weighted_skill: (isNum(cur.skill_weighted) && isNum(base.skill_weighted)) ? round(cur.skill_weighted - base.skill_weighted, 6) : null,
      selected_lead: selected, leads: leads,
      dataset: 'metrics/nowcast_ml_multilead/latest.json (valori per lead pubblicati)'
    };
    res.baseline = { weighted_skill: base.skill_weighted, weighted_mse_model_q: base.mse_model_q, weighted_mse_persistence_q: base.mse_persistence_q, lead_weight_max: defaults('engine_a').lead_weight_max };
    res.delta = deltaNumeric(res.baseline, res);
    return res;
  }

  function aucScore(pairs) {
    var pos = [], neg = [];
    for (var i = 0; i < pairs.length; i++) {
      var pr = pairs[i];
      if (!isNum(pr.score)) continue;
      if (pr.label === 1) pos.push(pr.score); else neg.push(pr.score);
    }
    if (!pos.length || !neg.length) return null;
    var conc = 0;
    for (var a = 0; a < pos.length; a++) for (var b = 0; b < neg.length; b++) {
      if (pos[a] > neg[b]) conc += 1; else if (pos[a] === neg[b]) conc += 0.5;
    }
    return round(conc / (pos.length * neg.length), 5);
  }

  function haversineKm(lat1, lon1, lat2, lon2) {
    var R = 6371.0;
    var rad = Math.PI / 180;
    var dLat = (lat2 - lat1) * rad, dLon = (lon2 - lon1) * rad;
    var s = Math.sin(dLat / 2) * Math.sin(dLat / 2) + Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
    return 2 * R * Math.asin(Math.min(1, Math.sqrt(s)));
  }

  function clusterCount(points, maxDistKm, distFn) {
    var n = points.length;
    if (!n) return 0;
    var parent = [];
    for (var i = 0; i < n; i++) parent.push(i);
    function find(x) { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
    function union(a, b) { var ra = find(a), rb = find(b); if (ra !== rb) parent[rb] = ra; }
    for (var a = 0; a < n; a++) for (var b = a + 1; b < n; b++) {
      if (distFn(points[a], points[b]) <= maxDistKm) union(a, b);
    }
    var roots = {};
    for (var k = 0; k < n; k++) roots[find(k)] = true;
    return Object.keys(roots).length;
  }

  function engineBMetrics(cells, events, params, model) {
    var scoreKey = model === 'mlp' ? 'prob_mlp' : 'prob_logistic';
    var eligible = cells.filter(function (c) {
      if (!c) return false;
      if (isNum(c.max_dbz) && c.max_dbz < params.dbzh_min_dbz) return false;
      if (isNum(c.area_km2) && c.area_km2 < params.cell_min_area_km2) return false;
      return true;
    });
    var tp = 0, fp = 0, fn = 0, tn = 0, pos = 0;
    var thr = params.confidence_threshold;
    eligible.forEach(function (c) {
      var sc = asNum(c[scoreKey]);
      var lab = c.label === 1 || c.label === '1' || c.label === true ? 1 : 0;
      if (lab === 1) pos++;
      var predPos = isNum(sc) && sc >= thr;
      if (lab === 1 && predPos) tp++; else if (lab === 1 && !predPos) fn++;
      else if (lab === 0 && predPos) fp++; else tn++;
    });
    var precision = (tp + fp) > 0 ? round(tp / (tp + fp), 4) : null;
    var recall = (tp + fn) > 0 ? round(tp / (tp + fn), 4) : null;
    var f1 = (precision != null && recall != null && (precision + recall) > 0) ? round(2 * precision * recall / (precision + recall), 4) : null;
    var specificity = (tn + fp) > 0 ? round(tn / (tn + fp), 4) : null;
    var fpr = (tn + fp) > 0 ? round(fp / (tn + fp), 4) : null;
    var accuracy = eligible.length ? round((tp + tn) / eligible.length, 4) : null;
    var auc = aucScore(eligible.map(function (c) { return { score: asNum(c[scoreKey]), label: c.label }; }));
    var aucBase = aucScore(eligible.map(function (c) { return { score: asNum(c.max_dbz), label: c.label }; }));
    var within = cells.filter(function (c) { return isNum(c.dmin_km) && c.dmin_km <= params.association_radius_km; }).length;
    var withinPos = cells.filter(function (c) { return isNum(c.dmin_km) && c.dmin_km <= params.association_radius_km && (c.label === 1 || c.label === '1' || c.label === true); }).length;
    var evTimes = (events || []).map(function (e) { return e && e.event_time ? Date.parse(e.event_time) : NaN; })
      .filter(function (t) { return isFinite(t); }).sort(function (a, b) { return a - b; });
    var uniq = [];
    evTimes.forEach(function (t) { if (!uniq.length || uniq[uniq.length - 1] !== t) uniq.push(t); });
    var merged = 0;
    for (var i = 1; i < uniq.length; i++) if ((uniq[i] - uniq[i - 1]) / 60000 <= params.event_link_min) merged++;
    var temporalGroups = uniq.length ? (uniq.length - merged) : 0;
    var geoPts = eligible.filter(function (c) { return isNum(c.lat) && isNum(c.lon); }).map(function (c) { return { lat: c.lat, lon: c.lon }; });
    var spatialClusters = clusterCount(geoPts, params.event_link_km, function (a, b) { return haversineKm(a.lat, a.lon, b.lat, b.lon); });
    return {
      n_cells: cells.length, n_eligible: eligible.length, n_positives_eligible: pos,
      threshold: thr, confusion: { tp: tp, fp: fp, fn: fn, tn: tn },
      precision: precision, recall: recall, f1: f1, specificity: specificity, fpr: fpr, accuracy: accuracy,
      roc_auc: auc, roc_auc_baseline_max_dbz: aucBase,
      delta_auc_vs_max_dbz: (isNum(auc) && isNum(aucBase)) ? round(auc - aucBase, 5) : null,
      association: { radius_km: params.association_radius_km, cells_within: within, positives_within: withinPos },
      event_groups: { link_km: params.event_link_km, link_min: params.event_link_min, n_events: uniq.length, temporal_groups: temporalGroups, spatial_clusters: spatialClusters },
      filters: { dbzh_min_dbz: params.dbzh_min_dbz, cell_min_area_km2: params.cell_min_area_km2 }
    };
  }

  function simulateEngineB(data, params, model) {
    var pred = (data && data.structure_ml && data.structure_ml.predictions) || {};
    var cells = pred.cells || [];
    if (!cells.length) return { available: false, note: 'n.d.: predictions/structure_ml/latest.json assente o senza celle' };
    var m = model === 'mlp' ? 'mlp' : 'logistic';
    var cur = engineBMetrics(cells, pred.events || [], params, m);
    var base = engineBMetrics(cells, pred.events || [], defaults('engine_b'), m);
    var res = clone(cur);
    res.available = true;
    res.model = m;
    res.model_version = pred.model_version || null;
    res.params = clone(params);
    res.baseline = base;
    res.delta = deltaNumeric(base, cur);
    res.doppler = { available: false, note: 'n.d. — nessun campione Doppler osservato pubblicato nei file letti (fold_fraction resta configurazione)' };
    res.dataset = 'predictions/structure_ml/latest.json (probabilità out-of-fold LOEO)';
    return res;
  }

  function deltaNumeric(base, cur) {
    var out = {};
    var flatBase = flattenNumerics(base), flatCur = flattenNumerics(cur);
    Object.keys(flatCur).forEach(function (k) {
      if (!Object.prototype.hasOwnProperty.call(flatBase, k)) return;
      var d = flatCur[k] - flatBase[k];
      out[k] = round(d, 6);
    });
    return out;
  }

  function flattenNumerics(obj, prefix, out, depth) {
    out = out || {};
    prefix = prefix || '';
    depth = depth || 0;
    if (!obj || typeof obj !== 'object' || depth > 5) return out;
    Object.keys(obj).forEach(function (k) {
      if (k === 'baseline' || k === 'delta' || k === 'weights' || k === 'leads' || k === 'selected_lead' || k === 'params' || k === 'dataset' || k === 'source_label' || k === 'note') return;
      var v = obj[k];
      var path = prefix ? prefix + '.' + k : k;
      if (isNum(v)) out[path] = v;
      else if (v && typeof v === 'object' && !Array.isArray(v)) flattenNumerics(v, path, out, depth + 1);
    });
    return out;
  }

  function runSimulation(data, config, nowIso) {
    config = config || {};
    var model = config.model || 'engine_a_legacy';
    var rawParams = config.params || {};
    var sa = sanitizeParams('engine_a', rawParams.engine_a);
    var sb = sanitizeParams('engine_b', rawParams.engine_b);
    var params = { engine_a: sa.params, engine_b: sb.params };
    var errors = sa.errors.concat(sb.errors);
    var out = {
      schema: SIM_SCHEMA, label: 'SIMULAZIONE', generated_at: nowIso || new Date().toISOString(),
      model: model, version: config.version || null, params: clone(params),
      param_errors: errors, official_data_untouched: true, local_only: true,
      results: {}
    };
    if (model === 'engine_a_legacy') out.results.engine_a = simulateEngineA(data, params.engine_a);
    else if (model === 'engine_a_multilead') out.results.engine_a_multilead = simulateEngineAMultilead(data, params.engine_a);
    else if (model === 'engine_b_logistic') out.results.engine_b = simulateEngineB(data, params.engine_b, 'logistic');
    else if (model === 'engine_b_mlp') out.results.engine_b = simulateEngineB(data, params.engine_b, 'mlp');
    else out.results = { note: 'Modello non riconosciuto: ' + model };
    out.metrics = flattenNumerics(out.results);
    out.notes = [
      'Simulazione locale deterministica sui JSON pubblicati: non esegue training e non modifica modelli, checkpoint, configurazioni operative o dati ufficiali.',
      'Valori etichettati SIMULAZIONE; il confronto con la configurazione predefinita è in results.*.baseline / delta.'
    ];
    return out;
  }

  function compareResults(prev, cur) {
    var a = flattenNumerics((prev && prev.results) || {});
    var b = flattenNumerics((cur && cur.results) || {});
    var keys = {};
    Object.keys(a).forEach(function (k) { keys[k] = true; });
    Object.keys(b).forEach(function (k) { keys[k] = true; });
    var rows = [];
    Object.keys(keys).sort().forEach(function (k) {
      var av = Object.prototype.hasOwnProperty.call(a, k) ? a[k] : null;
      var bv = Object.prototype.hasOwnProperty.call(b, k) ? b[k] : null;
      rows.push({ metric: k, prev: av, cur: bv, delta: (av != null && bv != null) ? round(bv - av, 6) : null });
    });
    return rows;
  }

  function simulationToCSV(sim) {
    var rows = [['metric', 'value']];
    var flat = flattenNumerics((sim && sim.results) || {});
    Object.keys(flat).sort().forEach(function (k) { rows.push([k, String(flat[k])]); });
    return rows.map(function (r) { return csvCell(r[0]) + ',' + csvCell(r[1]); }).join('\r\n') + '\r\n';
  }

  /* ------------------------------------------------------------------ */
  /* Annotations: versioned, append-only, never L3                      */
  /* ------------------------------------------------------------------ */
  function outcomesFor(engine) { return OUTCOMES[engine] || []; }
  function outcomeDef(engine, outcome) {
    var arr = outcomesFor(engine);
    for (var i = 0; i < arr.length; i++) if (arr[i].id === outcome) return arr[i];
    return null;
  }

  function isOpenOutcome(engine, outcome) {
    var d = outcomeDef(engine, outcome);
    return !!(d && d.open);
  }

  function buildAnnotation(draft, existing, nowIso) {
    existing = existing || [];
    if (!draft || (draft.engine !== 'engine_a' && draft.engine !== 'engine_b')) throw new Error('engine non valido (engine_a | engine_b)');
    var od = outcomeDef(draft.engine, draft.outcome);
    if (!od) throw new Error('esito non ammesso per ' + draft.engine);
    if (!draft.observation_id || typeof draft.observation_id !== 'string') throw new Error('observation_id mancante');
    var same = existing.filter(function (a) { return a && a.observation_id === draft.observation_id; });
    var last = same.length ? same[same.length - 1] : null;
    var created = nowIso || new Date().toISOString();
    var suffix = Math.random().toString(16).slice(2, 6);
    var aid = 'ann-' + created.replace(/[-:.TZ]/g, '').slice(0, 14) + '-' + (same.length + 1) + '-' + suffix;
    var correction = draft.correction == null ? null : clone(draft.correction);
    var ann = {
      schema: ANN_SCHEMA,
      annotation_id: aid,
      observation_id: draft.observation_id,
      engine: draft.engine,
      created_at: created,
      version: same.length + 1,
      supersedes: last ? last.annotation_id : null,
      model_version: draft.model_version || null,
      observation: clone(draft.observation || {}),
      original_output: clone(draft.original_output == null ? null : draft.original_output),
      outcome: draft.outcome,
      correction: correction,
      label_level: 'L2_DRAFT',
      is_independent_L3: false,
      independent_confirmation: false,
      provenance: 'dashboard_manual_review_local',
      reviewer: draft.reviewer || 'local_user',
      motivation: draft.motivation == null ? '' : String(draft.motivation).slice(0, 1000),
      note: draft.note == null ? '' : String(draft.note).slice(0, 1000),
      status: isOpenOutcome(draft.engine, draft.outcome) ? 'open' : 'resolved'
    };
    return ann;
  }

  function normalizeImported(a, nowIso) {
    if (!a || typeof a !== 'object') return null;
    if (a.engine !== 'engine_a' && a.engine !== 'engine_b') return null;
    if (!a.observation_id || typeof a.observation_id !== 'string') return null;
    if (!outcomeDef(a.engine, a.outcome)) return null;
    var out = clone(a);
    var claimed = out.label_level || null;
    out.schema = ANN_SCHEMA;
    out.observation = out.observation && typeof out.observation === 'object' ? out.observation : {};
    out.original_output = out.original_output === undefined ? null : out.original_output;
    out.correction = out.correction && typeof out.correction === 'object' ? out.correction : null;
    out.motivation = out.motivation == null ? '' : String(out.motivation).slice(0, 1000);
    out.note = out.note == null ? '' : String(out.note).slice(0, 1000);
    out.label_level = 'L2_DRAFT';
    out.is_independent_L3 = false;
    out.independent_confirmation = false;
    if (claimed && claimed !== 'L2_DRAFT') out.imported_claimed_level = claimed;
    out.provenance = out.provenance || 'imported_annotation';
    out.created_at = isIso(out.created_at) ? out.created_at : (nowIso || new Date().toISOString());
    out.status = isOpenOutcome(out.engine, out.outcome) ? 'open' : 'resolved';
    if (!out.annotation_id || typeof out.annotation_id !== 'string') {
      out.annotation_id = 'imp-' + out.created_at.replace(/[-:.TZ]/g, '').slice(0, 14) + '-' + Math.random().toString(16).slice(2, 6);
    }
    return out;
  }

  function mergeImported(existing, imported, nowIso) {
    var list = (existing || []).slice();
    var ids = {};
    list.forEach(function (a) { if (a && a.annotation_id) ids[a.annotation_id] = true; });
    var importedCount = 0, duplicates = 0, invalid = 0;
    (imported || []).forEach(function (raw) {
      var norm = normalizeImported(raw, nowIso);
      if (!norm) { invalid++; return; }
      if (ids[norm.annotation_id]) { duplicates++; return; }
      var same = list.filter(function (a) { return a && a.observation_id === norm.observation_id; });
      var last = same.length ? same[same.length - 1] : null;
      var claimedVersion = norm.version;
      norm.imported_from_version = claimedVersion == null ? null : claimedVersion;
      norm.version = same.length + 1;
      norm.supersedes = last ? last.annotation_id : null;
      norm.imported_at = nowIso || new Date().toISOString();
      ids[norm.annotation_id] = true;
      list.push(norm);
      importedCount++;
    });
    return { list: list, imported: importedCount, duplicates: duplicates, invalid: invalid };
  }

  function addAnnotation(existing, draft, nowIso) {
    var ann = buildAnnotation(draft, existing || [], nowIso);
    var list = (existing || []).slice();
    list.push(ann);
    return { list: list, annotation: ann };
  }

  function csvCell(v) {
    var s = v == null ? '' : (typeof v === 'string' ? v : JSON.stringify(v));
    if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
    return s;
  }

  function parseCSV(text) {
    var rows = [], row = [], cur = '', inQ = false, i = 0;
    text = String(text || '').replace(/^\uFEFF/, '');
    while (i < text.length) {
      var ch = text[i];
      if (inQ) {
        if (ch === '"') {
          if (text[i + 1] === '"') { cur += '"'; i += 2; continue; }
          inQ = false; i++; continue;
        }
        cur += ch; i++; continue;
      }
      if (ch === '"') { inQ = true; i++; continue; }
      if (ch === ',') { row.push(cur); cur = ''; i++; continue; }
      if (ch === '\r') { if (text[i + 1] === '\n') i++; row.push(cur); rows.push(row); row = []; cur = ''; i++; continue; }
      if (ch === '\n') { row.push(cur); rows.push(row); row = []; cur = ''; i++; continue; }
      cur += ch; i++;
    }
    if (cur.length || row.length) { row.push(cur); rows.push(row); }
    return rows.filter(function (r) { return r.length > 1 || (r.length === 1 && r[0] !== ''); });
  }

  var CSV_COLS = ['annotation_id', 'observation_id', 'engine', 'created_at', 'version', 'supersedes', 'model_version',
    'observation_timestamp', 'event', 'outcome', 'correction', 'status', 'label_level', 'is_independent_L3',
    'motivation', 'note', 'provenance', 'original_output'];

  function exportAnnotationsCSV(list) {
    var lines = [CSV_COLS.join(',')];
    (list || []).forEach(function (a) {
      var obs = a.observation || {};
      var row = [
        a.annotation_id, a.observation_id, a.engine, a.created_at, a.version == null ? '' : String(a.version), a.supersedes || '',
        a.model_version || '', obs.timestamp || obs.target_time_iso || obs.event_time || '', obs.event || obs.day || '',
        a.outcome, a.correction ? JSON.stringify(a.correction) : '', a.status || '', a.label_level || '',
        String(a.is_independent_L3 === true), a.motivation || '', a.note || '', a.provenance || '',
        a.original_output == null ? '' : JSON.stringify(a.original_output)
      ];
      lines.push(row.map(csvCell).join(','));
    });
    return lines.join('\r\n') + '\r\n';
  }

  function exportAnnotationsJSON(list, nowIso) {
    return JSON.stringify({
      schema: EXPORT_SCHEMA, export_version: 1, exported_at: nowIso || new Date().toISOString(),
      generator: 'meteorisknext dashboard (static, localStorage)',
      count: (list || []).length,
      note: 'Annotazioni manuali locali: non sono conferme indipendenti L3; original_output preservato.',
      annotations: list || []
    }, null, 1) + '\n';
  }

  function parseAnnotationsImport(text) {
    var res = { format: null, annotations: [], errors: [], export_version: null, exported_at: null };
    if (typeof text !== 'string' || !text.trim()) { res.errors.push('testo vuoto'); return res; }
    var t = text.replace(/^\uFEFF/, '').trim();
    if (t[0] === '{' || t[0] === '[') {
      var doc;
      try { doc = JSON.parse(t); } catch (e) { res.errors.push('JSON non valido: ' + e.message); return res; }
      res.format = 'json';
      var arr = [];
      if (Array.isArray(doc)) arr = doc;
      else if (doc && Array.isArray(doc.annotations)) { arr = doc.annotations; res.export_version = doc.export_version == null ? null : doc.export_version; res.exported_at = doc.exported_at || null; }
      else if (doc && doc.observation_id) arr = [doc];
      else { res.errors.push('JSON senza lista annotations'); return res; }
      arr.forEach(function (a, i) {
        var norm = normalizeImported(a, null);
        if (norm) res.annotations.push(norm); else res.errors.push('annotazione #' + (i + 1) + ' non valida');
      });
      return res;
    }
    res.format = 'csv';
    var rows = parseCSV(t);
    if (rows.length < 2) { res.errors.push('CSV senza righe dati'); return res; }
    var header = rows[0].map(function (h) { return String(h).trim(); });
    var idx = {};
    header.forEach(function (h, i) { idx[h] = i; });
    if (idx.observation_id == null || idx.engine == null || idx.outcome == null) {
      res.errors.push('CSV: colonne obbligatorie mancanti (observation_id, engine, outcome)'); return res;
    }
    for (var r = 1; r < rows.length; r++) {
      var cells = rows[r];
      var raw = {};
      header.forEach(function (h, i) { raw[h] = cells[i] == null ? '' : cells[i]; });
      var a = {
        annotation_id: raw.annotation_id || undefined,
        observation_id: raw.observation_id, engine: raw.engine, created_at: raw.created_at,
        version: raw.version === '' ? undefined : Number(raw.version),
        supersedes: raw.supersedes || null, model_version: raw.model_version || null,
        observation: { timestamp: raw.observation_timestamp || null, event: raw.event || null },
        outcome: raw.outcome, status: raw.status || undefined,
        label_level: raw.label_level || undefined,
        is_independent_L3: raw.is_independent_L3,
        motivation: raw.motivation || '', note: raw.note || '', provenance: raw.provenance || 'imported_csv'
      };
      if (raw.correction) { try { a.correction = JSON.parse(raw.correction); } catch (e) { a.correction = { note: raw.correction }; } }
      if (raw.original_output) { try { a.original_output = JSON.parse(raw.original_output); } catch (e) { a.original_output = raw.original_output; } }
      var norm = normalizeImported(a, null);
      if (norm) res.annotations.push(norm); else res.errors.push('riga CSV ' + (r + 1) + ' non valida');
    }
    return res;
  }

  function isCorrection(a) {
    if (!a) return false;
    if (a.correction && (a.correction.class_label || a.correction.label || a.correction.values)) return true;
    var d = outcomeDef(a.engine, a.outcome);
    return !!(d && d.correct === false && !d.open);
  }

  function archiveStats(list) {
    list = list || [];
    var st = { total: list.length, observations: 0, versions: 0, open: 0, resolved: 0, corrections: 0,
      by_engine: { engine_a: 0, engine_b: 0 }, by_outcome: {}, by_event: {}, agreement: null, latest: [] };
    var byObs = {};
    list.forEach(function (a) {
      if (!a) return;
      st.by_engine[a.engine] = (st.by_engine[a.engine] || 0) + 1;
      st.by_outcome[a.outcome] = (st.by_outcome[a.outcome] || 0) + 1;
      var ev = (a.observation && (a.observation.event || a.observation.day)) || 'n.d.';
      st.by_event[ev] = (st.by_event[ev] || 0) + 1;
      if (a.status === 'open') st.open++; else st.resolved++;
      if (isCorrection(a)) st.corrections++;
      byObs[a.observation_id] = a;
    });
    st.observations = Object.keys(byObs).length;
    st.versions = Math.max(0, st.total - st.observations);
    var latest = Object.keys(byObs).map(function (k) { return byObs[k]; });
    st.latest = latest;
    var resolved = latest.filter(function (a) { return a.status !== 'open'; });
    var correct = resolved.filter(function (a) { var d = outcomeDef(a.engine, a.outcome); return !!(d && d.correct === true); });
    st.agreement = { resolved_observations: resolved.length, correct: correct.length,
      rate: resolved.length ? round(correct.length / resolved.length, 4) : null };
    return st;
  }

  /* ------------------------------------------------------------------ */
  /* Storage adapter (localStorage or injected backend) + in-memory     */
  /* ------------------------------------------------------------------ */
  function createStore(backend) {
    var mem = {};
    var available = false;
    var reason = '';
    try {
      if (backend && typeof backend.getItem === 'function' && typeof backend.setItem === 'function') {
        var probe = '__mrnext_probe__';
        backend.setItem(probe, '1');
        backend.removeItem(probe);
        available = true;
      } else reason = 'backend non disponibile';
    } catch (e) { available = false; reason = 'localStorage non disponibile (' + (e && e.message ? e.message : 'errore') + ')'; }
    function getRaw(key) {
      if (available) { try { return backend.getItem(key); } catch (e) { available = false; reason = 'lettura localStorage fallita: ' + e.message; } }
      return Object.prototype.hasOwnProperty.call(mem, key) ? mem[key] : null;
    }
    function setRaw(key, val) {
      if (available) {
        try { backend.setItem(key, val); return { ok: true }; }
        catch (e) { return { ok: false, error: 'salvataggio locale non riuscito: ' + (e && e.message ? e.message : 'quota/errore') }; }
      }
      mem[key] = val;
      return { ok: true, memory_only: true };
    }
    return {
      available: function () { return available; },
      reason: function () { return reason; },
      get: function (key, fallback) {
        var raw = getRaw(key);
        if (raw == null) return fallback;
        try { return JSON.parse(raw); } catch (e) { return fallback; }
      },
      set: function (key, value) {
        var raw;
        try { raw = JSON.stringify(value); } catch (e) { return { ok: false, error: e.message }; }
        return setRaw(key, raw);
      },
      remove: function (key) {
        if (available) { try { backend.removeItem(key); } catch (e) {} }
        delete mem[key];
      }
    };
  }

  function loadAnnotations(store) {
    var list = store.get(KEYS.annotations, []);
    if (!Array.isArray(list)) return [];
    return list.filter(function (a) { return a && typeof a === 'object' && a.observation_id; });
  }

  function saveAnnotations(store, list) {
    return store.set(KEYS.annotations, list || []);
  }

  function addAnnotationToStore(store, draft, nowIso) {
    var list = loadAnnotations(store);
    var r;
    try { r = addAnnotation(list, draft, nowIso); } catch (e) { return { ok: false, error: e.message }; }
    var saved = saveAnnotations(store, r.list);
    if (!saved.ok) return { ok: false, error: saved.error };
    return { ok: true, annotation: r.annotation, total: r.list.length, memory_only: !!saved.memory_only };
  }

  function importAnnotationsToStore(store, text, nowIso) {
    var parsed = parseAnnotationsImport(text);
    if (!parsed.annotations.length) {
      return { ok: false, imported: 0, duplicates: 0, invalid: parsed.errors.length, errors: parsed.errors, format: parsed.format, total: loadAnnotations(store).length };
    }
    var existing = loadAnnotations(store);
    var merged = mergeImported(existing, parsed.annotations, nowIso);
    var saved = saveAnnotations(store, merged.list);
    if (!saved.ok) return { ok: false, error: saved.error, errors: parsed.errors };
    return { ok: true, format: parsed.format, export_version: parsed.export_version, imported: merged.imported,
      duplicates: merged.duplicates, invalid: merged.invalid + parsed.errors.length, errors: parsed.errors, total: merged.list.length };
  }

  function loadSavedConfigs(store) {
    var list = store.get(KEYS.savedConfigs, []);
    return Array.isArray(list) ? list : [];
  }
  function saveConfig(store, name, config, nowIso) {
    var list = loadSavedConfigs(store);
    var entry = { id: 'cfg-' + Date.now() + '-' + list.length, name: String(name || 'configurazione').slice(0, 60),
      saved_at: nowIso || new Date().toISOString(), config: clone(config || {}) };
    list.push(entry);
    var r = store.set(KEYS.savedConfigs, list);
    return r.ok ? { ok: true, entry: entry, configs: list } : { ok: false, error: r.error };
  }
  function deleteSavedConfig(store, id) {
    var list = loadSavedConfigs(store).filter(function (c) { return c && c.id !== id; });
    store.set(KEYS.savedConfigs, list);
    return list;
  }

  return {
    SCHEMA: SCHEMA, SIM_SCHEMA: SIM_SCHEMA, ANN_SCHEMA: ANN_SCHEMA, EXPORT_SCHEMA: EXPORT_SCHEMA, KEYS: KEYS,
    PARAMS: PARAMS, LOCKED_EXTRAS: LOCKED_EXTRAS, OUTCOMES: OUTCOMES, OUTCOMES_A: OUTCOMES_A, OUTCOMES_B: OUTCOMES_B,
    CSV_COLS: CSV_COLS,
    clone: clone, isNum: isNum, asNum: asNum, round: round,
    getParamDefs: getParamDefs, getParamDef: getParamDef, defaults: defaults, allDefaults: allDefaults,
    validateValue: validateValue, sanitizeParams: sanitizeParams, resetParams: resetParams,
    qFromMmh: qFromMmh, decodeGrid: decodeGrid, csiPodFar: csiPodFar, thresholdMetrics: thresholdMetrics,
    selectValidationSamples: selectValidationSamples, simulateEngineA: simulateEngineA,
    weightedLeads: weightedLeads, simulateEngineAMultilead: simulateEngineAMultilead,
    aucScore: aucScore, haversineKm: haversineKm, clusterCount: clusterCount, engineBMetrics: engineBMetrics,
    simulateEngineB: simulateEngineB, runSimulation: runSimulation, compareResults: compareResults,
    simulationToCSV: simulationToCSV, flattenNumerics: flattenNumerics, deltaNumeric: deltaNumeric,
    outcomesFor: outcomesFor, outcomeDef: outcomeDef, isOpenOutcome: isOpenOutcome, isCorrection: isCorrection,
    buildAnnotation: buildAnnotation, normalizeImported: normalizeImported, mergeImported: mergeImported,
    addAnnotation: addAnnotation, exportAnnotationsCSV: exportAnnotationsCSV, exportAnnotationsJSON: exportAnnotationsJSON,
    parseCSV: parseCSV, csvCell: csvCell, parseAnnotationsImport: parseAnnotationsImport, archiveStats: archiveStats,
    createStore: createStore, loadAnnotations: loadAnnotations, saveAnnotations: saveAnnotations,
    addAnnotationToStore: addAnnotationToStore, importAnnotationsToStore: importAnnotationsToStore,
    loadSavedConfigs: loadSavedConfigs, saveConfig: saveConfig, deleteSavedConfig: deleteSavedConfig
  };
});
