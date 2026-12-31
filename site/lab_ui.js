/* MeteoRisk Next — Fase 3D dashboard UI wiring (status, Motore A/B extras, Parametri + Experiment Lab,
 * Revisione manuale, Archivio revisioni, Machine Learning, modalita' SEMPLICE/AVANZATA).
 * Vanilla JS, no external requests, no credentials. Loaded after app.js and lab_logic.js (inline). */
(function () {
  'use strict';

  var L = window.MRNextLab || {};
  var DATA = {};
  try { DATA = JSON.parse((document.getElementById('site-data') || {}).textContent || '{}') || {}; } catch (e) { DATA = {}; }

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $$(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }
  function esc(v) {
    return String(v == null ? '' : v).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function isNum(v) { return typeof v === 'number' && isFinite(v); }
  function fmtNum(v, nd, sign) {
    nd = nd == null ? 2 : nd;
    if (!isNum(v)) return 'n.d.';
    var f = v;
    if (Math.abs(f) < 0.5 * Math.pow(10, -nd)) f = 0;
    var s = Math.abs(f).toFixed(nd).replace('.', ',');
    if (f < 0) s = '-' + s; else if (sign && f > 0) s = '+' + s;
    return s;
  }
  function fmtInt(v) { if (!isNum(v)) return 'n.d.'; return Math.round(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g, '.'); }
  function fmtPct(v, nd, sign) { return isNum(v) ? fmtNum(v * 100, nd == null ? 2 : nd, sign !== false) + '%' : 'n.d.'; }
  function fmtPctNum(v, nd, sign) { return isNum(v) ? fmtNum(v, nd == null ? 1 : nd, sign) + '%' : 'n.d.'; }
  function fmtDt(iso, withTime) {
    if (!iso) return 'n.d.';
    var d = new Date(iso);
    if (isNaN(d.getTime())) return String(iso);
    var p = function (n) { return String(n).padStart(2, '0'); };
    var s = d.getUTCFullYear() + '-' + p(d.getUTCMonth() + 1) + '-' + p(d.getUTCDate());
    if (withTime !== false) s += ' ' + p(d.getUTCHours()) + ':' + p(d.getUTCMinutes()) + ' UTC';
    return s;
  }
  function fmtBytes(v) {
    if (!isNum(v)) return 'n.d.';
    if (v < 1024) return Math.round(v) + ' B';
    if (v < 1048576) return fmtNum(v / 1024, 1) + ' KB';
    return fmtNum(v / 1048576, 2) + ' MB';
  }
  function badge(text, kind) { return '<span class="badge ' + (kind || 'neutral') + '">' + esc(text) + '</span>'; }
  function kv(rows) { return '<dl class="kv">' + rows.map(function (r) { return '<dt>' + esc(r[0]) + '</dt><dd>' + r[1] + '</dd>'; }).join('') + '</dl>'; }
  function empty(msg) { return '<div class="empty">' + esc(msg) + '</div>'; }
  function tbl(headers, rows, cls) {
    var h = headers.map(function (x) { return '<th scope="col">' + esc(x) + '</th>'; }).join('');
    return '<table class="' + (cls || 'compact') + '"><thead><tr>' + h + '</tr></thead><tbody>' + rows + '</tbody></table>';
  }
  function nowIso() { return new Date().toISOString(); }
  function clone(o) { return L.clone ? L.clone(o) : JSON.parse(JSON.stringify(o)); }

  var ui = {
    mode: 'simple',
    params: L.allDefaults ? L.allDefaults() : { engine_a: {}, engine_b: {} },
    applied: null,
    appliedStale: false,
    lastSim: null,
    prevSim: null,
    lastExport: null,
    savedConfigs: [],
    annotations: [],
    revA: { day: null, idx: 0 },
    revB: { event: 'all', cellId: null },
    mlHidden: {},
    mlHiddenEvo: {},
    arcFilter: 'all',
    initDone: false
  };
  var STORE = null;

  /* ------------------------------------------------------------------ */
  /* storage + mode                                                     */
  /* ------------------------------------------------------------------ */
  function initStore() {
    var backend = null;
    try { backend = window.localStorage; } catch (e) { backend = null; }
    STORE = L.createStore(backend);
    var saved = STORE.get(L.KEYS.params, null);
    if (saved && typeof saved === 'object') {
      var a = L.sanitizeParams('engine_a', saved.engine_a);
      var b = L.sanitizeParams('engine_b', saved.engine_b);
      ui.params = { engine_a: a.params, engine_b: b.params };
    } else {
      ui.params = L.allDefaults();
    }
    ui.annotations = L.loadAnnotations(STORE);
    ui.savedConfigs = L.loadSavedConfigs(STORE);
    var m = STORE.get(L.KEYS.mode, 'simple');
    ui.mode = (m === 'advanced') ? 'advanced' : 'simple';
    ui.applied = { model: 'engine_a_legacy', version: null, params: clone(ui.params) };
    var banner = STORE.available() ? '' : 'Salvataggio locale non disponibile in questo browser (' + (STORE.reason ? STORE.reason() : 'localStorage') + '): i dati restano solo in memoria per questa sessione. Usa Export per conservarli.';
    ['lab-storage-banner', 'rev-storage-banner'].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.textContent = banner;
    });
  }

  function applyMode(mode, persist) {
    ui.mode = (mode === 'advanced') ? 'advanced' : 'simple';
    document.body.classList.toggle('mode-simple', ui.mode === 'simple');
    document.body.classList.toggle('mode-advanced', ui.mode === 'advanced');
    var bs = $('#mode-simple'), ba = $('#mode-advanced');
    if (bs) bs.setAttribute('aria-pressed', ui.mode === 'simple' ? 'true' : 'false');
    if (ba) ba.setAttribute('aria-pressed', ui.mode === 'advanced' ? 'true' : 'false');
    if (persist && STORE) STORE.set(L.KEYS.mode, ui.mode);
    if (ui.mode === 'simple') {
      var tab = (window.__MNET__ && window.__MNET__.state && window.__MNET__.state.tab) || '';
      if (tab === 'lab' || tab === 'revisione' || tab === 'archivio') {
        if (window.__MNET__ && window.__MNET__.activateTab) window.__MNET__.activateTab('stato');
      }
    }
  }

  function ensureInit() {
    if (ui.initDone) return;
    ui.initDone = true;
    if (!STORE) initStore();
    applyMode(ui.mode, false);
    renderParams('engine_a');
    renderParams('engine_b');
    initLabControls();
    initRevisioneControls();
    initArchivioControls();
    initModeControls();
    renderSavedConfigs();
    renderRecentAnnotations();
  }

  function initModeControls() {
    [['#mode-simple', 'simple'], ['#mode-advanced', 'advanced']].forEach(function (pair) {
      var b = $(pair[0]);
      if (b) b.addEventListener('click', function () { applyMode(pair[1], true); });
    });
  }

  window.__MNET_TAB_GUARD__ = function (id) {
    ensureInit();
    if (ui.mode === 'simple' && (id === 'lab' || id === 'revisione' || id === 'archivio')) return 'stato';
    return null;
  };
  window.__MNET_TAB_HOOK__ = function (id) {
    ensureInit();
    if (id === 'stato') renderStatus();
    else if (id === 'motore-a') renderMotoreAExtra();
    else if (id === 'motore-b') renderMotoreBExtra();
    else if (id === 'lab') { renderParams('engine_a'); renderParams('engine_b'); renderLabState(); }
    else if (id === 'revisione') { initRevAData(); initRevBData(); renderRecentAnnotations(); }
    else if (id === 'archivio') renderArchivio();
    else if (id === 'ml') renderML();
  };
  window.__MNET_RESIZE_HOOK__ = function () {
    var tab = (window.__MNET__ && window.__MNET__.state && window.__MNET__.state.tab) || '';
    if (tab === 'motore-a') renderMotoreACharts();
    else if (tab === 'ml') renderMLCharts();
    else if (tab === 'lab') { /* charts none */ }
  };

  /* ------------------------------------------------------------------ */
  /* 6.1 Status page                                                    */
  /* ------------------------------------------------------------------ */
  function renderStatus() {
    var st = DATA.status || {};
    var ind = st.indicators || [];
    var legend = $('#status-legend');
    if (legend) {
      var lg = (st.legend || {});
      var colors = lg.colors || [];
      var states = lg.states || [];
      legend.innerHTML = colors.map(function (c) {
        return '<span class="chip"><span class="dot ' + esc(c.key) + '"></span>' + esc(c.label) + '</span>';
      }).join('') + '<span class="small muted">Stati: ' + esc(states.join(' · ')) + '</span>';
    }
    var sum = $('#status-summary');
    if (sum) {
      var c = st.summary || {};
      sum.textContent = ind.length ? (ind.length + ' indicatori · verde ' + (c.green || 0) + ' · giallo ' + (c.yellow || 0) + ' · rosso ' + (c.red || 0) + ' · grigio ' + (c.gray || 0) + ' · generato ' + fmtDt(st.generated_at)) : 'Indicatori non disponibili (n.d.).';
    }
    var box = $('#status-indicators');
    if (!box) return;
    if (!ind.length) { box.innerHTML = empty('Stato non disponibile: data.json senza sezione status (n.d.).'); return; }
    box.innerHTML = ind.map(function (x) {
      return '<article class="ind ' + esc(x.color) + '" data-ind="' + esc(x.id) + '" title="' + esc(x.tip || '') + '">' +
        '<div class="ind-head"><h3>' + esc(x.label) + '</h3><span class="ind-num">#' + esc(x.n) + '</span></div>' +
        '<div class="ind-val">' + esc(x.value) + '</div>' +
        '<span class="ind-state"><span class="dot ' + esc(x.color) + '"></span>' + esc(x.state) + '</span>' +
        '<p class="ind-detail">' + esc(x.detail) + '</p>' +
        '<p class="ind-src">Fonte: <code>' + esc(x.source) + '</code></p></article>';
    }).join('');
  }

  /* ------------------------------------------------------------------ */
  /* 6.2 Motore A extras: multi-lead + LIVE_SHADOW + diff viewer        */
  /* ------------------------------------------------------------------ */
  var mlLeadState = { lead: null, hiddenSkill: {}, hiddenMse: {} };

  function multileadData() { return (DATA.lab && DATA.lab.multilead) || { available: false, leads: [] }; }

  function renderMotoreAExtra() {
    renderMultileadPanel();
    renderRealExperiments();
    renderLiveShadow();
  }

  function renderRealExperiments() {
    var list = (DATA.lab && DATA.lab.real_experiments) || [];
    var boxes = [document.getElementById('a-real-exp')];
    ['a-real-exp', 'ml-real-exp'].forEach(function (id, i) {
      var box = document.getElementById(id);
      if (!box) return;
      if (!list.length) { box.hidden = true; box.innerHTML = ''; return; }
      box.hidden = false;
      box.innerHTML = list.map(function (r) {
        var va = r.validation_aggregate || {}, ta = r.test_aggregate || {};
        var testTxt = r.test_evaluated
          ? ('test: MSE ' + fmtNum(ta.mse_model_q_mean_leads, 2) + ' vs persistenza ' + fmtNum(ta.mse_persistence_q_mean_leads, 2) + ' q² · skill ' + fmtPct(ta.skill_mean_leads, 2, true) + ' · CSI@0,5 ' + fmtNum(ta['csi_0.5_mean_leads'], 3) + ' vs ' + fmtNum(ta['csi_0.5_persistence_mean_leads'], 3))
          : 'test: non valutato (n.d.)';
        var excl = (r.excluded_leads || []).map(function (e) { return '+' + e.lead_min + ' min (' + (e.reason || 'n.d.') + ')'; }).join('; ') || 'nessuno';
        return '<article class="card" data-real-exp="' + esc(r.engine_dir) + '"><h4>' + esc(r.engine_dir === 'nowcast_ml_real' ? 'Motore A · esperimento REAL_RADAR' : ('Esperimento ' + r.engine_dir)) + '</h4>' +
          '<p class="badges">' + badge(r.status || 'n.d.', 'warn') + ' ' + badge((r.level_label || ('livello ' + (r.level != null ? r.level : 'n.d.'))), 'shadow') + ' ' + badge(r.active ? 'active: true' : 'active: false', r.active ? 'warn' : 'neutral') + ' ' + badge(r.promoted ? 'promosso' : 'non promosso', r.promoted ? 'warn' : 'neutral') + '</p>' +
          kv([
            ['Modello', '<code>' + esc(r.model_version || 'n.d.') + '</code> · ' + esc(fmtDt(r.generated_at))],
            ['Variante scelta', esc(r.selected_variant || 'n.d.') + ' · lead esclusi: ' + esc(excl)],
            ['Validazione', 'MSE ' + fmtNum(va.mse_model_q_mean_leads, 2) + ' vs persistenza ' + fmtNum(va.mse_persistence_q_mean_leads, 2) + ' q² · skill ' + pctHtml(va.skill_mean_leads) + ' · CSI@0,5 ' + fmtNum(va['csi_0.5_mean_leads'], 3) + ' vs ' + fmtNum(va['csi_0.5_persistence_mean_leads'], 3)],
            ['Test', esc(testTxt)],
            ['Checkpoint', r.checkpoint ? '<code>' + esc(r.checkpoint) + '</code>' : 'n.d.'],
            ['Nota', esc(r.note || 'n.d.')]
          ]) + '</article>';
      }).join('');
    });
  }

  function renderMultileadPanel() {
    var ml = multileadData();
    var statusBox = $('#a-multilead-status');
    var sel = $('#a-ml-lead');
    var tableBox = $('#a-ml-table');
    if (!statusBox) return;
    if (!ml.available || !(ml.leads || []).length) {
      statusBox.innerHTML = empty('Motore A multi-lead non disponibile: metrics/nowcast_ml_multilead/latest.json assente (n.d.).');
      if (sel) sel.innerHTML = '<option value="">n.d.</option>';
      if (tableBox) tableBox.innerHTML = '';
      var det0 = $('#a-ml-lead-detail'); if (det0) det0.innerHTML = '';
      var cs = $('#a-ml-chart-skill'), cm = $('#a-ml-chart-mse');
      if (cs) cs.innerHTML = empty('n.d.');
      if (cm) cm.innerHTML = empty('n.d.');
      return;
    }
    var leads = ml.leads;
    if (mlLeadState.lead == null || !leads.some(function (l) { return l.lead_min === mlLeadState.lead; })) mlLeadState.lead = (leads.filter(function (l) { return l.lead_min === 30; })[0] || leads[0]).lead_min;
    var mlModel = ml.model || {};
    var promo = ml.promotion || {};
    var agg = (ml.validation || {}).aggregate || {};
    statusBox.innerHTML = kv([
      ['Esperimento', badge(ml.status || 'n.d.', 'shadow') + ' ' + badge(ml.active === true ? 'active: true' : 'active: false', ml.active === true ? 'warn' : 'neutral') + ' ' + badge('gate: solo diagnostica', 'neutral')],
      ['Modello', '<code>' + esc(ml.model_version || 'n.d.') + '</code> · addestrato ' + esc(fmtDt(mlModel.created_at)) + ' · ' + fmtInt(mlModel.n_params) + ' parametri'],
      ['Validazione seed (16 gg)', fmtInt((ml.validation || {}).n) + ' patch · skill medio lead ' + pctHtml(agg.skill) + ' · MSE ' + fmtNum(agg.mse_model_q, 2) + ' vs persistenza ' + fmtNum(agg.mse_persistence_q, 2) + ' q²'],
      ['Promozione checkpoint', promo.promote === true ? 'candidato promosso a checkpoint corrente (non regressione, ΔMSE ' + fmtNum(promo.delta_mse_model_q, 2) + ' q²)' : (promo.promote === false ? 'non promosso: ' + esc(promo.reason || 'n.d.') : 'n.d.') + ' — <strong>nessuna attivazione</strong>'],
      ['Baseline', 'persistenza (ultimo frame a ogni lead)' + (ml.rollout_available ? ' · rollout legacy +5 ricorsivo' : ' · rollout legacy non disponibile')],
      ['Nota', esc(ml.note || 'n.d.')]
    ]);
    if (sel) {
      sel.innerHTML = leads.map(function (l) {
        return '<option value="' + esc(l.lead_min) + '"' + (l.lead_min === mlLeadState.lead ? ' selected' : '') + '>+' + esc(l.lead_min) + ' min</option>';
      }).join('');
      sel.value = String(mlLeadState.lead);
      if (!sel.__wired) {
        sel.__wired = true;
        sel.addEventListener('change', function () { mlLeadState.lead = Number(sel.value); renderMultileadPanel(); });
      }
    }
    renderMotoreACharts();
    renderMultileadTable(leads, ml);
    renderMultileadLeadDetail(leads, ml);
  }

  function pctHtml(v) {
    if (!isNum(v)) return '<span class="muted">n.d.</span>';
    return '<strong class="' + (v >= 0 ? 'good' : 'bad') + '">' + fmtPct(v, 2, true) + '</strong>';
  }

  function renderMultileadTable(leads, ml) {
    var box = $('#a-ml-table');
    if (!box) return;
    var rows = leads.map(function (l) {
      var sel = l.lead_min === mlLeadState.lead ? ' class="it-sel"' : '';
      var ci = (l.ci90 && (isNum(l.ci90[0]) || isNum(l.ci90[1]))) ? '[' + fmtNum(l.ci90[0], 2) + '; ' + fmtNum(l.ci90[1], 2) + ']' : 'n.d.';
      return '<tr' + sel + ' data-lead="' + esc(l.lead_min) + '"><th scope="row">+' + esc(l.lead_min) + ' min</th><td>' + fmtInt(l.n) + '</td><td>' + fmtInt(l.n_days) + '</td><td>' +
        fmtNum(l.mse_model_q, 2) + '</td><td>' + fmtNum(l.mse_persistence_q, 2) + '</td><td>' + pctHtml(l.skill_vs_persistence) + '</td><td>' + ci + '</td><td>' +
        (isNum(l.baseline_skill) ? fmtPct(l.baseline_skill, 2, true) : 'n.d.') + '</td><td>' + fmtNum(l.mae_model_q, 2) + '</td><td>' + fmtNum(l.bias_model_q, 2) + '</td></tr>';
    }).join('');
    box.innerHTML = tbl(['Lead', 'n', 'giorni', 'MSE ML', 'MSE persist.', 'Skill', 'IC90 ΔMSE (q²)', 'Skill rollout legacy', 'MAE ML (q)', 'Bias (q)'], rows);
    $$('tr[data-lead]', box).forEach(function (tr) {
      tr.style.cursor = 'pointer';
      tr.addEventListener('click', function () { mlLeadState.lead = Number(tr.getAttribute('data-lead')); renderMultileadPanel(); });
    });
  }

  function renderMultileadLeadDetail(leads, ml) {
    var box = $('#a-ml-lead-detail');
    if (!box) return;
    var l = leads.filter(function (x) { return x.lead_min === mlLeadState.lead; })[0];
    if (!l) { box.innerHTML = empty('Lead non disponibile (n.d.).'); return; }
    var th = l.thresholds || {};
    var thRows = ['0.5', '2.0', '5.0'].map(function (k) {
      var t = th[k];
      if (!t) return '<tr><td>' + esc(k) + ' mm/h</td><td>n.d.</td><td>n.d.</td><td>n.d.</td><td>n.d.</td></tr>';
      var m = t.model || {}, p = t.persistence || {};
      return '<tr><td>' + esc(k) + ' mm/h</td><td>' + fmtNum(m.csi, 3) + ' / ' + fmtNum(p.csi, 3) + '</td><td>' + fmtNum(m.pod, 3) + ' / ' + fmtNum(p.pod, 3) + '</td><td>' + fmtNum(m.far, 3) + ' / ' + fmtNum(p.far, 3) + '</td><td>' + fmtNum(l.mse_model_q, 2) + ' / ' + fmtNum(l.mse_persistence_q, 2) + '</td></tr>';
    }).join('');
    box.innerHTML = '<h4>Lead selezionato +' + esc(l.lead_min) + ' min</h4>' + kv([
      ['Skill vs persistenza', pctHtml(l.skill_vs_persistence) + ' <span class="small muted">(ΔMSE ' + fmtNum(l.delta_mse_q, 2) + ' q²; IC90 [' + fmtNum((l.ci90 || [])[0], 2) + '; ' + fmtNum((l.ci90 || [])[1], 2) + '])</span>'],
      ['MSE / MAE / Bias', fmtNum(l.mse_model_q, 2) + ' vs ' + fmtNum(l.mse_persistence_q, 2) + ' q² · MAE ' + fmtNum(l.mae_model_q, 2) + ' q · bias ' + fmtNum(l.bias_model_q, 2) + ' q'],
      ['Baseline rollout legacy +5', isNum(l.baseline_skill) ? fmtPct(l.baseline_skill, 2, true) + ' (MSE ' + fmtNum(l.baseline_mse_model_q, 2) + ' q²)' : 'n.d.'],
      ['Dati sufficienti?', (l.n && l.n > 0) ? 'sì: ' + fmtInt(l.n) + ' patch su ' + fmtInt(l.n_days) + ' giorni' : '<span class="warn">n.d. — orizzonte senza dati sufficienti</span>']
    ]) + '<div class="table-wrap" style="margin-top:8px">' + tbl(['Soglia', 'CSI ML / persist.', 'POD ML / persist.', 'FAR ML / persist.', 'MSE ML / persist. (q²)'], thRows) + '</div>';
  }

  function renderMotoreACharts() {
    var ml = multileadData();
    var boxS = $('#a-ml-chart-skill'), boxM = $('#a-ml-chart-mse');
    if (!boxS || !boxM) return;
    var M = window.__MNET__ || {};
    if (!ml.available || !(ml.leads || []).length || !M.renderLineChart) {
      if (boxS) boxS.innerHTML = empty('n.d.');
      if (boxM) boxM.innerHTML = empty('n.d.');
      return;
    }
    var pts = (ml.leads || []).map(function (l) { return l; });
    M.renderLineChart(boxS, {
      points: pts, hidden: mlLeadState.hiddenSkill,
      xLabel: function (p) { return '+' + p.lead_min; },
      emptyText: 'Dati per lead non disponibili (n.d.).',
      ariaLabel: 'Skill per lead del Motore A multi-lead',
      series: [
        { key: 'ml', label: 'ML multi-lead', color: '#5eead4', get: function (p) { return isNum(p.skill_vs_persistence) ? p.skill_vs_persistence * 100 : null; }, fmt: function (v) { return fmtNum(v, 2, true) + '%'; } },
        { key: 'roll', label: 'Rollout legacy +5 (baseline)', color: '#fbbf24', dash: true, get: function (p) { return isNum(p.baseline_skill) ? p.baseline_skill * 100 : null; }, fmt: function (v) { return fmtNum(v, 2, true) + '%'; } }
      ]
    });
    M.renderLineChart(boxM, {
      points: pts, hidden: mlLeadState.hiddenMse,
      xLabel: function (p) { return '+' + p.lead_min; },
      emptyText: 'Dati per lead non disponibili (n.d.).',
      ariaLabel: 'MSE per lead del Motore A multi-lead',
      series: [
        { key: 'model', label: 'MSE ML', color: '#5eead4', get: function (p) { return isNum(p.mse_model_q) ? p.mse_model_q : null; }, fmt: function (v) { return fmtNum(v, 2) + ' q²'; } },
        { key: 'persist', label: 'MSE persistenza', color: '#fbbf24', dash: true, get: function (p) { return isNum(p.mse_persistence_q) ? p.mse_persistence_q : null; }, fmt: function (v) { return fmtNum(v, 2) + ' q²'; } }
      ]
    });
    var ls = $('#a-ml-legend'), lm = $('#a-ml-legend-mse');
    if (ls && M.renderLegend) M.renderLegend(ls, [{ key: 'ml', label: 'ML multi-lead', color: '#5eead4' }, { key: 'roll', label: 'Rollout legacy +5 (baseline)', color: '#fbbf24', dash: true }], mlLeadState.hiddenSkill, function (k) { mlLeadState.hiddenSkill[k] = !mlLeadState.hiddenSkill[k]; renderMotoreACharts(); });
    if (lm && M.renderLegend) M.renderLegend(lm, [{ key: 'model', label: 'MSE ML', color: '#5eead4' }, { key: 'persist', label: 'MSE persistenza', color: '#fbbf24', dash: true }], mlLeadState.hiddenMse, function (k) { mlLeadState.hiddenMse[k] = !mlLeadState.hiddenMse[k]; renderMotoreACharts(); });
  }

  function renderLiveShadow() {
    var box = $('#a-live-shadow');
    if (!box) return;
    var ds = (DATA.lab && DATA.lab.datasets) || {};
    var ls = ds.live_shadow || {};
    var lt = ds.live_training || {};
    var has = ls.manifest_available || ls.predictions_total != null || ls.verified_total != null;
    var head = '<p class="small muted">LIVE_SHADOW registra una previsione <strong>prima</strong> che il frame futuro sia disponibile e la confronta con il target osservato quando arriva (target mancante = resta mancante, mai zero). Fonte: <code>data/datasets/LIVE_SHADOW/manifest.json</code> + <code>predictions.jsonl</code>/<code>verified.jsonl</code>.</p>';
    if (!has) { box.innerHTML = head + empty('LIVE_SHADOW non disponibile (manifest assente): n.d.'); return; }
    var statusTxt = ls.status || 'n.d.';
    var banner = '';
    if ((ls.verified_total || 0) > 0) banner = badge('LIVE_SHADOW con verifica attiva', 'ok');
    else if ((ls.predictions_total || 0) > 0) banner = badge('LIVE_SHADOW: previsioni in attesa di verifica', 'warn');
    else banner = badge('LIVE_SHADOW: 0 previsioni verificate', 'neutral');
    var vs = ls.verified_summary || { available: false, n: 0, leads: [] };
    var vHtml = '';
    if (vs.available && (vs.leads || []).length) {
      var rows = vs.leads.map(function (l) {
        return '<tr><td>+' + esc(l.lead_min) + ' min</td><td>' + fmtInt(l.n) + '</td><td>' + fmtNum(l.mse_model_q2, 3) + '</td><td>' + fmtNum(l.mse_persistence_q2, 3) + '</td><td>' + (isNum(l.skill) ? pctHtml(l.skill) : 'n.d.') + '</td><td>' + fmtNum(l.mae_model_q, 3) + '</td><td>' + fmtNum(l.mae_persistence_q, 3) + '</td></tr>';
      }).join('');
      vHtml = '<h4>Risultati verificati contro il target osservato (' + fmtInt(vs.n) + ' record)</h4>' +
        '<div class="table-wrap">' + tbl(['Lead', 'n verificati', 'MSE ML (q²)', 'MSE persistenza (q²)', 'Skill', 'MAE ML (q)', 'MAE persist. (q)'], rows) + '</div>' +
        '<p class="small muted">Primo issue ' + esc(fmtDt(vs.first_issue)) + ' → ultimo ' + esc(fmtDt(vs.last_issue)) + ' · modelli: ' + esc((vs.models || []).join(', ') || 'n.d.') + '. ' + esc(vs.note || '') + '</p>';
    } else {
      vHtml = empty('Nessun record verificato in data/datasets/LIVE_SHADOW/verified.jsonl: previsioni in attesa di target (n.d. di risultato).');
    }
    box.innerHTML = head + '<p class="badges">' + banner + ' ' + badge('stato: ' + statusTxt, 'neutral') + (ls.updated_at ? ' ' + badge('aggiornato ' + fmtDt(ls.updated_at), 'neutral') : '') + '</p>' + kv([
      ['Previsioni registrate', fmtInt(ls.predictions_total) + ' <span class="small muted">(file predictions.jsonl: ' + fmtInt(ls.predictions_file_rows) + ' righe)</span>'],
      ['Verificate contro il target', fmtInt(ls.verified_total) + ' <span class="small muted">(file verified.jsonl: ' + fmtInt(ls.verified_file_rows) + ' righe)</span>'],
      ['In attesa (pending)', fmtInt(ls.pending_total)],
      ['Lead registrati / versioni', esc((ls.leads_recorded || []).map(function (x) { return '+' + x; }).join(', ') || 'n.d.') + ' · ' + esc((ls.model_versions || []).join(', ') || 'n.d.')],
      ['Regole', esc((ls.rules || []).slice(0, 3).join(' · ') || 'n.d.')],
      ['Nota', esc(ls.note || 'n.d.')],
      ['Lotti live di training (NON LIVE_SHADOW)', 'Legacy: ' + fmtInt(lt.legacy_batches) + ' lotti · ' + fmtInt(lt.legacy_samples) + ' campioni · Multi-lead: ' + fmtInt(lt.multilead_records) + ' record (' + esc((lt.multilead_days || []).join(', ') || 'n.d.') + ')']
    ]) + vHtml;
  }

  /* ------------------------------------------------------------------ */
  /* 6.3 Motore B extras: dataset real vs seed, conclusion warning      */
  /* ------------------------------------------------------------------ */
  function renderMotoreBExtra() {
    var warn = $('#b-conclusive-warning');
    var cards = $('#b-dataset-cards');
    var metricsBox = $('#b-metrics-table');
    var foldsBox = $('#b-folds-table');
    var clsBox = $('#b-classes-table');
    var ds = (DATA.lab && DATA.lab.datasets) || {};
    var sd = ds.structure_ml || {};
    var sLatest = (DATA.summary && DATA.summary.structure_ml && DATA.summary.structure_ml.latest) || {};
    var positives = isNum(sLatest.n_positives) ? sLatest.n_positives : sd.n_positives;
    var events = isNum(sLatest.n_events) ? sLatest.n_events : sd.n_events;
    var folds10 = isNum(sLatest.folds_ge10) ? sLatest.folds_ge10 : null;
    var insufficient = (positives != null && positives < 10) || (events != null && events < 10) || (folds10 != null && folds10 < 2);
    if (warn) {
      if (insufficient) {
        warn.hidden = false;
        warn.innerHTML = '<strong>NON CONCLUSIVO — CAMPIONI INSUFFICIENTI</strong>: ' + fmtInt(events) + ' eventi e ' + fmtInt(positives) + ' positivi nel dataset di validazione' +
          (folds10 != null ? ' (' + fmtInt(folds10) + ' fold con ≥10 positivi)' : '') +
          '. Le metriche sono una demo di pipeline, non evidenza statistica; nessuna soglia operativa, nessuna conferma di supercella.';
      } else { warn.hidden = true; warn.innerHTML = ''; }
    }
    if (cards) {
      var rec = sd.recorder || {};
      var seedTxt = (sd.n_cells != null) ? (fmtInt(sd.n_cells) + ' celle · ' + fmtInt(sd.n_positives) + ' positivi · ' + fmtInt(sd.n_events) + ' eventi') : 'n.d.';
      var recTxt = rec.available ? (fmtInt(rec.rows) + ' celle · ' + fmtInt(rec.positives) + ' positivi · ' + fmtInt(rec.events) + ' eventi (' + fmtInt((rec.files || []).length) + ' file events)') : 'n.d. (nessuna riga in data/structure_ml/events/)';
      cards.innerHTML =
        '<article class="card"><h4>Dataset etichettato (seed + recorder)</h4>' + kv([
          ['Celle / positivi / eventi', esc(seedTxt)],
          ['Giorni', esc((sd.days || []).join(', ') || 'n.d.')],
          ['Sorgenti', esc(((sLatest.dataset_sources || sd.sources || []).map ? (sd.sources || []) : []).join(', ') || (sd.sources && sd.sources[0] && sd.sources[0].path) || 'n.d.')],
          ['Etichette', badge('proxy L0 (evento mesociclone DWD, entro 5 km)', 'warn')],
          ['Usate per training/valutazione', 'sì — split LOEO per evento; ' + (insufficient ? '<strong class="warn">campioni insufficienti</strong>' : 'numerosità da verificare')]
        ]) + '</article>' +
        '<article class="card"><h4>Dati reali dal recorder DWD</h4>' + kv([
          ['Eventi registrati', rec.available ? esc(fmtInt(rec.events) + ' eventi · ' + fmtInt(rec.rows) + ' celle · ' + fmtInt(rec.positives) + ' positivi') : 'n.d.'],
          ['Intervallo', rec.available && rec.first_time ? esc(fmtDt(rec.first_time) + ' → ' + fmtDt(rec.last_time)) : 'n.d.'],
          ['File events', rec.available ? esc((rec.files || []).map(function (f) { return f.file + ' (' + f.rows + ' righe)'; }).join(', ')) : 'n.d.'],
          ['Separazione dal seed', 'I dati reali del recorder sono tenuti separati dal seed statico di 108 celle usato dal dataset; nessuna fusione automatica nel dataset di training mostrato.'],
          ['Livello etichetta', 'L0 — provenienza dwd_mesocyclone_xml_point_rule_5km; NON è rotazione misurata']
        ]) + '</article>';
    }
    if (metricsBox) {
      var pool = (((DATA.structure_ml || {}).rows || [])[0] || {});
      var r0 = (DATA.structure_ml && DATA.structure_ml.rows && DATA.structure_ml.rows[0]) || {};
      var pooled = { logistic: { roc_auc: r0.auc_logistic, pr_auc: r0.pr_auc_logistic, brier: r0.brier_logistic, ece: r0.ece_logistic },
        mlp: { roc_auc: r0.auc_mlp, pr_auc: r0.pr_auc_mlp, brier: r0.brier_mlp, ece: r0.ece_mlp },
        baseline: { roc_auc: r0.auc_baseline, pr_auc: r0.pr_auc_baseline } };
      var rawPred = DATA.structure_ml && DATA.structure_ml.predictions && DATA.structure_ml.predictions;
      var extra = (DATA.lab && DATA.lab.models && DATA.lab.models.models || []).filter(function (m) { return m.engine === 'engine_b' && m.metrics; });
      if (extra.length) {
        extra.forEach(function (m) {
          if (m.id === 'engine_b_logistic') pooled.logistic = { roc_auc: m.metrics.roc_auc, pr_auc: m.metrics.pr_auc, brier: m.metrics.brier, ece: m.metrics.ece };
          if (m.id === 'engine_b_mlp') pooled.mlp = { roc_auc: m.metrics.roc_auc, pr_auc: m.metrics.pr_auc, brier: m.metrics.brier, ece: m.metrics.ece };
          if (m.baseline) pooled.baseline = { roc_auc: m.baseline.roc_auc, pr_auc: m.baseline.pr_auc };
        });
      }
      var hasAny = isNum(pooled.logistic.roc_auc) || isNum(pooled.mlp.roc_auc) || isNum(pooled.baseline.roc_auc);
      var rows = '';
      function mrow(name, m, base) {
        return '<tr><th scope="row">' + esc(name) + '</th><td>' + fmtNum(m.roc_auc, 4) + '</td><td>' + fmtNum(m.pr_auc, 4) + '</td><td>' + fmtNum(m.brier, 4) + '</td><td>' + fmtNum(m.ece, 3) + '</td><td>' + (isNum(m.roc_auc) && isNum(pooled.baseline.roc_auc) ? fmtNum(m.roc_auc - pooled.baseline.roc_auc, 4, true) : 'n.d.') + '</td><td>n.d. (non pubblicato)</td></tr>';
      }
      if (hasAny) {
        rows += mrow('Logistic L2 (candidato)', pooled.logistic, false);
        rows += mrow('MLP 1 hidden', pooled.mlp, false);
        rows += '<tr><th scope="row">Baseline max_dbz</th><td>' + fmtNum(pooled.baseline.roc_auc, 4) + '</td><td>' + fmtNum(pooled.baseline.pr_auc, 4) + '</td><td>n.d.</td><td>n.d.</td><td>—</td><td>n.d.</td></tr>';
        metricsBox.innerHTML = tbl(['Modello (LOEO)', 'ROC-AUC', 'PR-AUC', 'Brier', 'ECE 5 bin', 'Δ ROC-AUC vs max_dbz', 'IC 95% (AUC)'], rows);
      } else {
        metricsBox.innerHTML = empty('Metriche Motore B non disponibili (n.d.).');
      }
    }
    if (foldsBox) {
      var rawHist = (DATA.lab && DATA.lab.models && DATA.lab.models.models || []).filter(function (m) { return m.id === 'engine_b_logistic'; })[0];
      var rowsF = ((DATA.structure_ml && DATA.structure_ml.rows && DATA.structure_ml.rows[0] && DATA.structure_ml.rows[0].folds) || []);
      if (!rowsF.length && r0 && r0.folds) rowsF = r0.folds;
      if (!Array.isArray(rowsF) || !rowsF.length) {
        foldsBox.innerHTML = empty('Dettaglio fold non disponibile nei dati pubblicati (n.d.). Il conteggio fold con ≥10 positivi è mostrato nella tabella metriche/gate.');
      } else {
        foldsBox.innerHTML = tbl(['Evento', 'Celle', 'Positivi', 'max_dbz evento', 'max prob logistic', 'max prob MLP'], rowsF.map(function (f) {
          return '<tr><td><code>' + esc(f.event) + '</code></td><td>' + fmtInt(f.n) + '</td><td>' + fmtInt(f.positives) + '</td><td>' + fmtNum(f.max_dbz_event, 1) + '</td><td>' + fmtNum(f.logistic_max_score_event, 4) + '</td><td>' + fmtNum(f.mlp_max_score_event, 4) + '</td></tr>';
        }).join(''));
      }
    }
    if (clsBox) {
      var ont = (DATA.lab && DATA.lab.ontology) || { classes: [] };
      var classes = ont.classes || [];
      var cov = ont.class_coverage || {};
      if (!classes.length) clsBox.innerHTML = empty('Ontologia non disponibile (n.d.).');
      else {
        clsBox.innerHTML = tbl(['#', 'Classe', 'Definizione', 'Esempi etichettati', 'Livello', 'Stato'], classes.map(function (c) {
          var cv = cov[c.id];
          var ex = cv && cv.labeled_examples != null ? fmtInt(cv.labeled_examples) : 'n.d.';
          var lvl = cv && cv.status ? esc(cv.status) : 'n.d.';
          var state = (cv && cv.labeled_examples != null && cv.labeled_examples < 10) || !cv ? '<strong class="warn">NON CONCLUSIVO — CAMPIONI INSUFFICIENTI</strong>' : badge('campioni sufficienti da verificare', 'warn');
          return '<tr><th scope="row">' + esc(c.index) + '</th><td>' + esc(c.name_it) + '<span class="stack small muted">' + esc(c.id) + '</span></td><td class="wrapcell">' + esc((c.definition || '').slice(0, 120)) + '</td><td>' + ex + '</td><td>' + lvl + '</td><td>' + state + '</td></tr>';
        }).join('') + '<tr><td colspan="6" class="small muted">Stati di astensione espliciti: ' + esc((ont.states || []).join(' · ')) + '. Livelli: L0 pattern automatico, L1 supportato da evidenza radar, L2 revisione esperta, L3 conferma indipendente. Le uscite del modello sono binarie (proxy L0) e non assegnano nessuna delle 9 classi.' + (ont.class_coverage_source ? ' Conteggi da ' + esc(ont.class_coverage_source) + '.' : '') + '</td></tr>');
      }
    }
  }

  /* ------------------------------------------------------------------ */
  /* 6.4 Parameters panel                                               */
  /* ------------------------------------------------------------------ */
  function renderParams(engine) {
    var box = document.getElementById(engine === 'engine_a' ? 'lab-params-a' : 'lab-params-b');
    if (!box || !L.getParamDefs) return;
    var defs = L.getParamDefs(engine);
    var cur = ui.params[engine] || {};
    box.innerHTML = defs.map(function (d) {
      var val = Object.prototype.hasOwnProperty.call(cur, d.id) ? cur[d.id] : d.default;
      var inputHtml;
      if (!d.editable) {
        inputHtml = '<input type="text" value="' + esc(val) + '" disabled aria-label="' + esc(d.label) + ' (bloccato)"> ' + badge('BLOCCATO', 'neutral');
      } else if (d.type === 'select') {
        inputHtml = '<select id="param-' + esc(engine) + '-' + esc(d.id) + '" data-engine="' + esc(engine) + '" data-param="' + esc(d.id) + '" aria-label="' + esc(d.label) + '">' +
          d.options.map(function (o) { return '<option value="' + esc(o) + '"' + (Number(val) === o ? ' selected' : '') + '>' + esc(o) + '</option>'; }).join('') + '</select>';
      } else {
        inputHtml = '<input type="number" id="param-' + esc(engine) + '-' + esc(d.id) + '" data-engine="' + esc(engine) + '" data-param="' + esc(d.id) + '" value="' + esc(val) + '" min="' + esc(d.min) + '" max="' + esc(d.max) + '" step="' + esc(d.step) + '" aria-label="' + esc(d.label) + '"> ' + '<span class="small muted">' + esc(d.unit || '') + ' [' + esc(d.min) + '…' + esc(d.max) + ']</span>';
      }
      return '<div class="param' + (d.editable ? '' : ' locked') + '" data-param-card="' + esc(d.id) + '">' +
        '<div class="param-head"><span class="param-name">' + esc(d.label) + '</span><span class="tag">' + esc(d.category) + '</span>' + (d.editable ? '' : '<span class="tag locked">sola lettura</span>') + '</div>' +
        '<div class="param-row">' + inputHtml + '</div>' +
        '<div class="param-err" id="param-err-' + esc(engine) + '-' + esc(d.id) + '" role="status"></div>' +
        '<div class="param-meta"><strong>Descrizione:</strong> ' + esc(d.description) + '<br><strong>Effetto:</strong> ' + esc(d.effect) + '</div>' +
        '<div class="param-code">Default: ' + esc(d.default) + (d.unit ? ' ' + esc(d.unit) : '') + ' · fonte: ' + esc(d.source) + '</div>' +
        '</div>';
    }).join('') + '<div class="small muted" style="grid-column:1/-1"><strong>Altri parametri inventariati (non esposti):</strong> ' +
      (L.LOCKED_EXTRAS[engine] || []).map(function (x) { return '<span class="tag">' + esc(x[0]) + ' = ' + esc(x[1]) + '</span>'; }).join(' ') + '</div>';
    $$('[data-param]', box).forEach(function (inp) {
      inp.addEventListener('change', function () {
        var eng = inp.getAttribute('data-engine'), id = inp.getAttribute('data-param');
        var def = L.getParamDef(eng, id);
        var r = L.validateValue(def, inp.value);
        var errEl = document.getElementById('param-err-' + eng + '-' + id);
        if (r.ok) {
          ui.params[eng][id] = r.value;
          inp.classList.remove('invalid');
          if (errEl) errEl.textContent = '';
          storeParams();
          markStale();
        } else {
          inp.classList.add('invalid');
          if (errEl) errEl.textContent = r.error;
        }
      });
    });
  }

  function storeParams() {
    if (!STORE) return;
    STORE.set(L.KEYS.params, { schema: 'meteorisknext-params-v1', saved_at: nowIso(), params: ui.params, engine_a: ui.params.engine_a, engine_b: ui.params.engine_b });
  }

  function markStale() {
    ui.appliedStale = true;
    var el = $('#lab-applied');
    if (el) el.textContent = 'Parametri modificati: premi «3. Applica i parametri correnti» per usarli nella prossima simulazione.';
  }

  /* ------------------------------------------------------------------ */
  /* 6.5 Experiment Lab                                                 */
  /* ------------------------------------------------------------------ */
  var MODEL_LABELS = {
    engine_a_legacy: 'Motore A · legacy +5 (nowcast_ml)',
    engine_a_multilead: 'Motore A · multi-lead +5…+60',
    engine_b_logistic: 'Motore B · Logistic L2',
    engine_b_mlp: 'Motore B · MLP 1 hidden'
  };

  function modelsList() { return (DATA.lab && DATA.lab.models && DATA.lab.models.models) || []; }

  function versionOptions(model) {
    var evo = (DATA.lab && DATA.lab.evolution) || {};
    var out = [];
    var src = [];
    if (model === 'engine_a_legacy') src = evo.nowcast || [];
    else if (model === 'engine_a_multilead') src = evo.multilead || [];
    else src = evo.structure || [];
    var mlModel = multileadData().model || {};
    if (model === 'engine_a_multilead' && mlModel.model_version) out.push({ version: mlModel.model_version, date: mlModel.created_at, note: 'corrente' });
    if (model === 'engine_a_legacy') {
      var m = modelsList().filter(function (x) { return x.id === 'engine_a_legacy'; })[0];
      if (m && m.version) out.push({ version: m.version, date: m.created_at, note: 'corrente' });
    }
    if (model === 'engine_b_logistic' || model === 'engine_b_mlp') {
      var b = modelsList().filter(function (x) { return x.id === model; })[0];
      if (b && b.version) out.push({ version: b.version, date: b.created_at, note: 'corrente' });
    }
    (src || []).forEach(function (r) {
      if (r && r.version && !out.some(function (x) { return x.version === r.version; })) out.push({ version: r.version, date: r.created_at, note: model.indexOf('engine_b') === 0 ? ('ROC-AUC ' + fmtNum(r.roc_auc_logistic, 4)) : ('skill ' + fmtPct(r.skill, 2)) });
    });
    return out;
  }

  function fillModelSelect() {
    var sel = $('#lab-model');
    if (!sel) return;
    var cur = sel.value;
    sel.innerHTML = Object.keys(MODEL_LABELS).map(function (k) { return '<option value="' + esc(k) + '">' + esc(MODEL_LABELS[k]) + '</option>'; }).join('');
    if (cur && MODEL_LABELS[cur]) sel.value = cur;
    fillVersionSelect();
  }
  function fillVersionSelect() {
    var sel = $('#lab-version'), model = ($('#lab-model') || {}).value;
    if (!sel) return;
    var opts = versionOptions(model);
    sel.innerHTML = '<option value="">(corrente / nessuna versione storica)</option>' + opts.map(function (o) {
      return '<option value="' + esc(o.version) + '">' + esc(o.version) + (o.date ? ' · ' + esc(fmtDt(o.date)) : '') + (o.note ? ' · ' + esc(o.note) : '') + '</option>';
    }).join('');
  }

  function paramsDiffSummary() {
    var defs = { engine_a: L.getParamDefs('engine_a'), engine_b: L.getParamDefs('engine_b') };
    var parts = [];
    ['engine_a', 'engine_b'].forEach(function (eng) {
      (defs[eng] || []).forEach(function (d) {
        if (!d.editable) return;
        var v = ui.params[eng][d.id];
        if (v !== d.default) parts.push(eng.replace('engine_', '') + '.' + d.id + '=' + v + ' (default ' + d.default + ')');
      });
    });
    return parts;
  }

  function renderLabState() {
    fillModelSelect();
    var el = $('#lab-applied');
    if (el) {
      var ap = ui.applied || {};
      var p = ap.params || ui.params;
      el.textContent = 'Modello: ' + (MODEL_LABELS[ap.model] || ap.model || 'n.d.') + (ap.version ? ' · versione ' + ap.version : '') +
        ' · parametri applicati: A lead ' + p.engine_a.lead_min + ' min, soglie ' + p.engine_a.threshold_light_mmh + '/' + p.engine_a.threshold_moderate_mmh + '/' + p.engine_a.threshold_heavy_mmh + ' mm/h, pixel_alpha ' + p.engine_a.pixel_alpha + '; B DBZH ≥ ' + p.engine_b.dbzh_min_dbz + ' dBZ, area ≥ ' + p.engine_b.cell_min_area_km2 + ' km², soglia conf. ' + p.engine_b.confidence_threshold + '.' +
        (ui.appliedStale ? ' (parametri modificati dopo l\'applicazione: premi 3 per aggiornare)' : '');
    }
    renderSavedConfigs();
  }

  function initLabControls() {
    fillModelSelect();
    var modelSel = $('#lab-model'), verSel = $('#lab-version');
    if (modelSel) modelSel.addEventListener('change', function () { fillVersionSelect(); });
    if (verSel) verSel.addEventListener('change', function () { ui.applied.version = verSel.value || null; renderLabState(); });
    var btnApply = $('#lab-apply-params');
    if (btnApply) btnApply.addEventListener('click', function () {
      var rA = L.sanitizeParams('engine_a', ui.params.engine_a);
      var rB = L.sanitizeParams('engine_b', ui.params.engine_b);
      ui.params = { engine_a: rA.params, engine_b: rB.params };
      storeParams();
      renderParams('engine_a'); renderParams('engine_b');
      ui.applied = { model: (modelSel && modelSel.value) || 'engine_a_legacy', version: (verSel && verSel.value) || null, params: clone(ui.params) };
      ui.appliedStale = false;
      renderLabState();
      setSimMessage('Parametri applicati alla simulazione locale (nessuna modifica ai modelli ufficiali).', false);
    });
    var btnRun = $('#lab-run');
    if (btnRun) btnRun.addEventListener('click', function () { runLabSimulation(); });
    var btnCompare = $('#lab-compare');
    if (btnCompare) btnCompare.addEventListener('click', function () {
      if (!ui.lastSim) { setSimMessage('Esegui prima una simulazione (azione 4).', true); return; }
      if (!ui.prevSim) { setSimMessage('Nessun risultato precedente: esegui almeno due simulazioni per confrontare.', true); return; }
      var rows = L.compareResults(ui.prevSim, ui.lastSim);
      renderCompareTable(rows);
      setSimMessage('Confronto con il risultato precedente (' + fmtDt(ui.prevSim.generated_at) + ' → ' + fmtDt(ui.lastSim.generated_at) + '): ' + rows.length + ' metriche.', false);
    });
    var btnDiff = $('#lab-diff');
    if (btnDiff) btnDiff.addEventListener('click', function () { showLabDiff(); });
    var btnSave = $('#lab-save-config');
    if (btnSave) btnSave.addEventListener('click', function () {
      var name = ($('#lab-config-name') || {}).value || ('sim-' + nowIso().slice(0, 19));
      var cfg = { model: (ui.applied && ui.applied.model) || (modelSel && modelSel.value) || 'engine_a_legacy',
        version: (ui.applied && ui.applied.version) || (verSel && verSel.value) || null, params: clone((ui.applied && ui.applied.params) || ui.params) };
      var r = L.saveConfig(STORE, name, cfg, nowIso());
      if (!r.ok) { setSimMessage('Salvataggio configurazione non riuscito: ' + (r.error || 'errore'), true); return; }
      ui.savedConfigs = r.configs;
      renderSavedConfigs();
      setSimMessage('Configurazione salvata in localStorage: «' + r.entry.name + '» (' + fmtDt(r.entry.saved_at) + ').', false);
    });
    var btnExport = $('#lab-export');
    if (btnExport) btnExport.addEventListener('click', function () {
      if (!ui.lastSim) { setSimMessage('Nessun risultato da esportare: esegui una simulazione.', true); return; }
      var pack = { schema: 'meteorisknext-simulation-export-v1', export_version: 1, exported_at: nowIso(), label: 'SIMULAZIONE',
        config: ui.applied, simulation: ui.lastSim, previous_simulation: ui.prevSim || null,
        comparison: ui.prevSim ? L.compareResults(ui.prevSim, ui.lastSim) : null };
      ui.lastExport = JSON.stringify(pack, null, 1) + '\n';
      downloadFile('mrnext-simulazione-' + nowIso().replace(/[:.]/g, '-') + '.json', ui.lastExport, 'application/json');
      setSimMessage('Risultati della simulazione esportati (JSON, ' + ui.lastExport.length + ' byte).', false);
    });
    var btnCsv = $('#lab-export-csv');
    if (btnCsv) btnCsv.addEventListener('click', function () {
      if (!ui.lastSim) { setSimMessage('Nessun risultato da esportare: esegui una simulazione.', true); return; }
      var csv = L.simulationToCSV(ui.lastSim);
      downloadFile('mrnext-simulazione-' + nowIso().replace(/[:.]/g, '-') + '.csv', csv, 'text/csv');
      setSimMessage('Risultati della simulazione esportati (CSV, ' + csv.length + ' byte).', false);
    });
    var btnReset = $('#lab-reset');
    if (btnReset) btnReset.addEventListener('click', function () { resetLab(true, true); });
    var btnRa = $('#lab-reset-a'), btnRb = $('#lab-reset-b');
    if (btnRa) btnRa.addEventListener('click', function () { resetLab('engine_a', true); });
    if (btnRb) btnRb.addEventListener('click', function () { resetLab('engine_b', true); });
    var btnPe = $('#lab-params-export');
    if (btnPe) btnPe.addEventListener('click', function () {
      var pack = { schema: 'meteorisknext-params-v1', export_version: 1, exported_at: nowIso(), params: clone(ui.params), defaults: L.allDefaults() };
      downloadFile('mrnext-parametri-' + nowIso().slice(0, 10) + '.json', JSON.stringify(pack, null, 1) + '\n', 'application/json');
      var msg = $('#lab-params-msg'); if (msg) msg.textContent = 'Parametri esportati (JSON, solo configurazione sperimentale).';
    });
    var imp = $('#lab-params-import-file');
    if (imp) imp.addEventListener('change', function () {
      var f = imp.files && imp.files[0]; if (!f) return;
      var rd = new FileReader();
      rd.onload = function () { importParamsText(String(rd.result || '')); imp.value = ''; };
      rd.readAsText(f);
    });
  }

  function importParamsText(text) {
    var msg = $('#lab-params-msg');
    var doc;
    try { doc = JSON.parse(text); } catch (e) { if (msg) msg.textContent = 'Import parametri non riuscito: JSON non valido.'; return { ok: false, error: 'json' }; }
    var src = doc && doc.params ? doc.params : doc;
    var a = L.sanitizeParams('engine_a', src && src.engine_a);
    var b = L.sanitizeParams('engine_b', src && src.engine_b);
    ui.params = { engine_a: a.params, engine_b: b.params };
    storeParams(); renderParams('engine_a'); renderParams('engine_b'); markStale();
    var errs = a.errors.concat(b.errors);
    if (msg) msg.textContent = 'Parametri importati' + (errs.length ? ' con ' + errs.length + ' valori corretti/ignorati: ' + errs.map(function (e) { return e.id + ' (' + e.message + ')'; }).join('; ') : ' (validi).');
    return { ok: true, errors: errs };
  }

  function resetLab(engineOrAll, alsoOutput) {
    if (engineOrAll === true) {
      ui.params = L.allDefaults();
    } else {
      ui.params = L.resetParams(ui.params, engineOrAll);
    }
    storeParams();
    renderParams('engine_a'); renderParams('engine_b');
    if (alsoOutput) {
      ui.lastSim = null; ui.prevSim = null; ui.lastExport = null;
      var so = $('#lab-sim-output'); if (so) so.innerHTML = '';
      var sd = $('#lab-diff-output'); if (sd) { sd.hidden = true; sd.innerHTML = ''; }
      var sb = $('#lab-sim-status'); if (sb) { sb.hidden = true; sb.textContent = ''; }
      var so2 = $('#lab-sim-status');
    }
    ui.applied = { model: (($('#lab-model') || {}).value) || 'engine_a_legacy', version: (($('#lab-version') || {}).value) || null, params: clone(ui.params) };
    ui.appliedStale = false;
    renderLabState();
    setSimMessage('RESET eseguito: parametri riportati ai valori originali del codice' + (alsoOutput ? ' e output simulazione azzerato' : '') + '. Configurazioni salvate e annotazioni non sono state toccate.', false);
  }

  function runLabSimulation() {
    ensureInit();
    if (!ui.applied || ui.appliedStale) {
      var ms = $('#lab-model'), vs = $('#lab-version');
      ui.applied = { model: (ms && ms.value) || 'engine_a_legacy', version: (vs && vs.value) || null, params: clone(ui.params) };
      ui.appliedStale = false;
    }
    var sim = L.runSimulation(DATA, { model: ui.applied.model, version: ui.applied.version, params: ui.applied.params }, nowIso());
    ui.prevSim = ui.lastSim;
    ui.lastSim = sim;
    if (STORE) { STORE.set(L.KEYS.lastSim, sim); }
    renderSimulation(sim);
    renderLabState();
    return sim;
  }

  function setSimMessage(text, isErr) {
    var el = $('#lab-sim-status');
    if (!el) return;
    el.hidden = false; el.textContent = text;
    el.className = 'sim-banner' + (isErr ? ' err' : '');
  }

  function renderSimulation(sim) {
    var box = $('#lab-sim-output');
    if (!box) return;
    setSimMessage('SIMULAZIONE completata localmente — nessun dato ufficiale modificato (modello ' + (MODEL_LABELS[sim.model] || sim.model) + ').', false);
    var changed = paramsDiffSummary();
    var html = '<div class="card"><p class="badges"><span class="tag sim">SIMULAZIONE</span>' + badge(modelLabel(sim.model), 'shadow') + (sim.version ? badge('versione ' + sim.version, 'neutral') : '') + badge('solo locale', 'neutral') + '</p>' +
      kv([
        ['Generata', esc(fmtDt(sim.generated_at))],
        ['Parametri modificati vs default', changed.length ? esc(changed.join(' · ')) : 'nessuno (configurazione predefinita)'],
        ['Errori parametri', (sim.param_errors || []).length ? esc(sim.param_errors.map(function (e) { return e.id + ': ' + e.message; }).join('; ')) : 'nessuno']
      ]) + '</div>';
    html += renderSimResults(sim);
    box.innerHTML = html;
    if (ui.prevSim) {
      renderCompareTable(L.compareResults(ui.prevSim, sim));
    }
  }

  function modelLabel(m) { return MODEL_LABELS[m] || m || 'n.d.'; }

  function renderSimResults(sim) {
    var res = sim.results || {};
    var out = '';
    if (res.engine_a) {
      var r = res.engine_a;
      if (!r.available) return empty(r.note || 'Simulazione Motore A non disponibile (n.d.).');
      var evRows = ['light', 'moderate', 'heavy'].map(function (k) {
        var e = r.events[k];
        return '<tr><td>' + esc(e.mmh) + ' mm/h (q=' + esc(e.q) + ')</td><td>' + fmtNum(e.model.csi, 3) + '</td><td>' + fmtNum(e.persistence.csi, 3) + '</td><td>' + fmtNum(e.model.pod, 3) + '</td><td>' + fmtNum(e.model.far, 3) + '</td></tr>';
      }).join('');
      out += '<div class="card"><h4>Motore A legacy +5 — simulazione su campioni reali</h4>' + kv([
        ['Campioni', fmtInt(r.n_samples) + ' · ' + fmtInt(r.n_pixels) + ' pixel · ' + esc(r.source_label || '')],
        ['Fonte', esc(r.dataset) + ' · modello ' + esc(r.model_version || 'n.d.')],
        ['MSE / MAE / Bias', fmtNum(r.mse_model_q, 2) + ' vs ' + fmtNum(r.mse_persistence_q, 2) + ' q² · MAE ' + fmtNum(r.mae_model_q, 2) + ' q · bias ' + fmtNum(r.bias_model_q, 2) + ' q'],
        ['Skill vs persistenza', pctHtml(r.skill) + ' <span class="small muted">(baseline parametri originali: ' + fmtPct(r.baseline.skill, 2, true) + ', Δ ' + fmtPctNum(r.delta.skill * 100, 2, true) + ')</span>'],
        ['Loss pesata (pixel_alpha=' + r.pixel_alpha + ', strong_q=' + r.strong_q_threshold + ')', 'MSE pesata ' + fmtNum(r.weighted_mse_model_q, 2) + ' vs ' + fmtNum(r.weighted_mse_persistence_q, 2) + ' q² · skill pesato ' + pctHtml(r.weighted_skill) + ' (Δ vs default ' + fmtPctNum((r.delta.weighted_skill || 0) * 100, 2, true) + ')']
      ]) + '<div class="table-wrap" style="margin-top:8px">' + tbl(['Soglia', 'CSI simulazione', 'CSI persistenza', 'POD simulazione', 'FAR simulazione'], evRows) + '</div>' +
        '<p class="small muted">Formula: MSE/MAE/Bias su tutti i pixel dei campioni di validazione pubblicati; confusioni a soglia q = round(255·log1p(R)/log1p(100)); loss pesata = media pesata con peso 1 + pixel_alpha sui pixel con target q ≥ strong_q_threshold.</p></div>';
    }
    if (res.engine_a_multilead) {
      var m = res.engine_a_multilead;
      if (!m.available) return out + empty(m.note || 'Simulazione multi-lead non disponibile (n.d.).');
      var leadRows = (m.leads || []).map(function (l) {
        var sel = l.lead_min === m.lead_min ? ' <strong>(selezionato)</strong>' : '';
        return '<tr><td>+' + esc(l.lead_min) + ' min' + sel + '</td><td>' + fmtNum(l.mse_model_q, 2) + '</td><td>' + fmtNum(l.mse_persistence_q, 2) + '</td><td>' + pctHtml(l.skill_vs_persistence) + '</td><td>' + fmtNum(l.mae_model_q, 2) + '</td></tr>';
      }).join('');
      out += '<div class="card"><h4>Motore A multi-lead — simulazione pesi per lead</h4>' + kv([
        ['Lead selezionato', '+' + fmtNum(m.lead_min, 0) + ' min' + (m.selected_lead ? (': skill ' + fmtPct(m.selected_lead.skill_vs_persistence, 2, true) + ', MSE ' + fmtNum(m.selected_lead.mse_model_q, 2) + ' vs ' + fmtNum(m.selected_lead.mse_persistence_q, 2) + ' q²') : ' (n.d.)')],
        ['Peso massimo lead +60', fmtNum(m.lead_weight_max, 2) + ' <span class="small muted">(pesi lineari da 1,0 a ' + fmtNum(m.lead_weight_max, 2) + ')</span>'],
        ['Skill pesato simulato', pctHtml(m.weighted_skill) + ' <span class="small muted">(baseline ' + fmtPct(m.baseline_weighted_skill, 2, true) + ', Δ ' + fmtPctNum((m.delta_weighted_skill || 0) * 100, 2, true) + ')</span>'],
        ['MSE pesata', fmtNum(m.weighted_mse_model_q, 2) + ' vs persistenza ' + fmtNum(m.weighted_mse_persistence_q, 2) + ' q²']
      ]) + '<div class="table-wrap" style="margin-top:8px">' + tbl(['Lead', 'MSE ML', 'MSE persist.', 'Skill', 'MAE ML (q)'], leadRows) + '</div>' +
        '<p class="small muted">Ricalcolo algebrico sui valori per lead pubblicati (nessun ricalcolo pixel). Pesi: 1 + (lead_weight_max − 1)·i/(n−1).</p></div>';
    }
    if (res.engine_b) {
      var b = res.engine_b;
      if (!b.available) return out + empty(b.note || 'Simulazione Motore B non disponibile (n.d.).');
      var c = b.confusion;
      out += '<div class="card"><h4>Motore B — simulazione soglie e filtri celle (' + esc(b.model) + ')</h4>' + kv([
        ['Celle', fmtInt(b.n_cells) + ' totali · ' + fmtInt(b.n_eligible) + ' eleggibili dopo filtri (DBZH ≥ ' + b.filters.dbzh_min_dbz + ' dBZ, area ≥ ' + b.filters.cell_min_area_km2 + ' km²) · ' + fmtInt(b.n_positives_eligible) + ' positivi'],
        ['Confusione @ soglia ' + fmtNum(b.threshold, 2), 'TP ' + c.tp + ' · FP ' + c.fp + ' · FN ' + c.fn + ' · TN ' + c.tn],
        ['Precision / Recall / F1', fmtNum(b.precision, 3) + ' / ' + fmtNum(b.recall, 3) + ' / ' + fmtNum(b.f1, 3) + ' · FPR ' + fmtNum(b.fpr, 3)],
        ['ROC-AUC ' + b.model + ' / baseline max_dbz', fmtNum(b.roc_auc, 4) + ' / ' + fmtNum(b.roc_auc_baseline_max_dbz, 4) + ' <span class="small muted">(Δ ' + fmtNum(b.delta_auc_vs_max_dbz, 4, true) + '; default: ' + fmtNum(b.baseline.roc_auc, 4) + ')</span>'],
        ['Associazione (proxy L0)', fmtInt(b.association.cells_within) + ' celle entro ' + fmtNum(b.association.radius_km, 1) + ' km dal punto evento (' + fmtInt(b.association.positives_within) + ' positive)'],
        ['Tracking simulato', 'Eventi distinti: ' + fmtInt(b.event_groups.n_events) + ' · gruppi temporali con link ≤ ' + fmtNum(b.event_groups.link_min, 0) + ' min: ' + fmtInt(b.event_groups.temporal_groups) + ' · cluster spaziali celle con link ≤ ' + fmtNum(b.event_groups.link_km, 0) + ' km: ' + fmtInt(b.event_groups.spatial_clusters)],
        ['Doppler', 'n.d. — ' + esc(b.doppler.note)]
      ]) + '<p class="small muted">Formula: filtri su max_dbz e area_km2; probabilità out-of-fold pubblicate; ROC-AUC Mann-Whitney con pareggi 0,5; cluster single-link Haversine. Etichette originali invariate (proxy L0).</p></div>';
    }
    return out || empty('Nessun risultato (n.d.).');
  }

  function renderCompareTable(rows) {
    var box = $('#lab-diff-output');
    if (!box) return;
    box.hidden = false;
    var body = rows.slice(0, 200).map(function (r) {
      return '<tr><td><code>' + esc(r.metric) + '</code></td><td>' + fmtNum(r.prev, 4) + '</td><td>' + fmtNum(r.cur, 4) + '</td><td>' + (isNum(r.delta) ? fmtNum(r.delta, 4, true) : 'n.d.') + '</td></tr>';
    }).join('');
    box.innerHTML = '<h4>Confronto / differenze — risultato precedente vs simulazione corrente</h4>' + (rows.length ? tbl(['Metrica', 'Precedente', 'Corrente', 'Differenza'], body) : empty('Nessuna metrica confrontabile (n.d.).'));
  }

  function showLabDiff() {
    if (!ui.lastSim) { setSimMessage('Esegui prima una simulazione (azione 4).', true); return; }
    var box = $('#lab-diff-output');
    if (!box) return;
    box.hidden = false;
    var parts = [];
    var res = ui.lastSim.results || {};
    Object.keys(res).forEach(function (k) {
      var d = res[k] && res[k].delta;
      if (!d) return;
      var rows = Object.keys(d).map(function (mk) { return '<tr><td><code>' + esc(mk) + '</code></td><td>' + fmtNum(d[mk], 6, true) + '</td></tr>'; }).join('');
      if (rows) parts.push('<h4>Differenze vs parametri originali — ' + esc(k) + '</h4>' + tbl(['Metrica', 'Δ (simulazione − default)'], rows));
    });
    if (ui.prevSim) {
      var cmp = L.compareResults(ui.prevSim, ui.lastSim);
      parts.push('<h4>Differenze vs risultato precedente (' + esc(fmtDt(ui.prevSim.generated_at)) + ')</h4>' + tbl(['Metrica', 'Precedente', 'Corrente', 'Δ'], cmp.slice(0, 120).map(function (r) {
        return '<tr><td><code>' + esc(r.metric) + '</code></td><td>' + fmtNum(r.prev, 4) + '</td><td>' + fmtNum(r.cur, 4) + '</td><td>' + (isNum(r.delta) ? fmtNum(r.delta, 4, true) : 'n.d.') + '</td></tr>';
      }).join('')));
    }
    box.innerHTML = parts.join('') || empty('Nessuna differenza numerica disponibile (n.d.).');
    setSimMessage('Differenze mostrate: ' + parts.length + ' sezioni.', false);
  }

  function renderSavedConfigs() {
    var box = $('#lab-saved-configs');
    if (!box) return;
    var list = ui.savedConfigs || [];
    if (!list.length) { box.innerHTML = '<p class="small muted">Nessuna configurazione salvata nel browser (n.d.). Usa l\'azione 7 per salvarne una.</p>'; return; }
    box.innerHTML = tbl(['Nome', 'Salvata', 'Modello', 'Versione', 'Azioni'], list.map(function (c) {
      return '<tr><td>' + esc(c.name) + '</td><td>' + esc(fmtDt(c.saved_at)) + '</td><td>' + esc(modelLabel(c.config && c.config.model)) + '</td><td><code>' + esc((c.config && c.config.version) || 'n.d.') + '</code></td><td><button type="button" class="btn ghost" data-cfg-load="' + esc(c.id) + '">Carica</button> <button type="button" class="btn ghost" data-cfg-del="' + esc(c.id) + '">Elimina</button></td></tr>';
    }).join(''));
    $$('[data-cfg-load]', box).forEach(function (b) {
      b.addEventListener('click', function () {
        var id = b.getAttribute('data-cfg-load');
        var c = list.filter(function (x) { return x.id === id; })[0];
        if (!c) return;
        var a = L.sanitizeParams('engine_a', c.config.params && c.config.params.engine_a);
        var bb = L.sanitizeParams('engine_b', c.config.params && c.config.params.engine_b);
        ui.params = { engine_a: a.params, engine_b: bb.params };
        storeParams(); renderParams('engine_a'); renderParams('engine_b');
        ui.applied = { model: c.config.model, version: c.config.version || null, params: clone(ui.params) };
        ui.appliedStale = false;
        var ms = $('#lab-model'); if (ms) { ms.value = c.config.model; fillVersionSelect(); }
        renderLabState();
        setSimMessage('Configurazione «' + c.name + '» caricata nei parametri di simulazione (non applicata ai modelli ufficiali).', false);
      });
    });
    $$('[data-cfg-del]', box).forEach(function (b) {
      b.addEventListener('click', function () {
        ui.savedConfigs = L.deleteSavedConfig(STORE, b.getAttribute('data-cfg-del'));
        renderSavedConfigs();
      });
    });
  }

  /* ------------------------------------------------------------------ */
  /* 6.6 Manual review                                                  */
  /* ------------------------------------------------------------------ */
  function drawSmallGrid(canvas, arr) {
    if (!canvas || !arr) return;
    var ctx = canvas.getContext('2d'); if (!ctx) return;
    var S = 16, N = canvas.width / S;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (var r = 0; r < S; r++) for (var c = 0; c < S; c++) {
      var q = arr[r * S + c];
      ctx.fillStyle = rainColor(q);
      ctx.fillRect(c * N, r * N, N, N);
    }
  }
  function rainColor(q) {
    var M = window.__MNET__;
    if (M && M.rainColor) return M.rainColor(q);
    var t = Math.max(0, Math.min(1, q / 255));
    var r = Math.round(15 + t * 230), g = Math.round(23 + (1 - Math.abs(t - 0.5) * 2) * 170), b = Math.round(42 + (1 - t) * 190);
    return 'rgb(' + r + ',' + g + ',' + b + ')';
  }
  function gridMean(arr) { var s = 0; for (var i = 0; i < arr.length; i++) s += Math.expm1(arr[i] / 255 * Math.log1p(100)); return s / arr.length; }
  function gridMax(arr) { var m = 0; for (var i = 0; i < arr.length; i++) m = Math.max(m, arr[i]); return Math.expm1(m / 255 * Math.log1p(100)); }

  function reviewSamples() {
    var doc = (DATA.nowcast_ml && DATA.nowcast_ml.samples) || {};
    var samples = doc.samples || [];
    var days = {};
    samples.forEach(function (s) { if (s && s.day) days[s.day] = true; });
    var keys = Object.keys(days).sort();
    return { doc: doc, samples: samples, days: keys };
  }

  function initRevAData() {
    var r = reviewSamples();
    var daySel = $('#rev-a-day'), sSel = $('#rev-a-sample');
    if (!daySel || !sSel) return;
    if (!r.samples.length) {
      daySel.innerHTML = '<option value="">n.d.</option>'; sSel.innerHTML = '<option value="">n.d.</option>';
      var info0 = $('#rev-a-info'); if (info0) info0.textContent = 'Campioni Motore A non disponibili (predictions/nowcast_ml/samples.json assente): n.d.';
      $('#rev-a-panels') && ($('#rev-a-panels').hidden = true);
      return;
    }
    if (!ui.revA.day || !r.days.some(function (d) { return d === ui.revA.day; })) ui.revA.day = r.days[r.days.length - 1];
    daySel.innerHTML = r.days.map(function (d) { return '<option value="' + esc(d) + '"' + (d === ui.revA.day ? ' selected' : '') + '>' + esc(d) + '</option>'; }).join('');
    if (!daySel.__wired) {
      daySel.__wired = true;
      daySel.addEventListener('change', function () { ui.revA.day = daySel.value; ui.revA.idx = 0; renderRevA(); });
      sSel.addEventListener('change', function () { ui.revA.idx = Number(sSel.value) || 0; renderRevA(); });
    }
    renderRevA();
  }

  function revASamplesForDay() {
    var r = reviewSamples();
    return r.samples.filter(function (s) { return s && s.day === ui.revA.day; });
  }

  function renderRevA() {
    var r = reviewSamples();
    var list = revASamplesForDay();
    var sSel = $('#rev-a-sample');
    if (!list.length) { if (sSel) sSel.innerHTML = '<option value="">n.d.</option>'; return; }
    if (ui.revA.idx >= list.length) ui.revA.idx = 0;
    if (sSel) {
      sSel.innerHTML = list.map(function (x, i) {
        var blk = x.block ? 'blocco ' + x.block.join(',') : x.id;
        return '<option value="' + i + '"' + (i === ui.revA.idx ? ' selected' : '') + '>' + (i + 1) + ' · ' + esc(blk) + (x.target_time_iso ? ' · ' + esc(fmtDt(x.target_time_iso)) : '') + '</option>';
      }).join('');
      sSel.value = String(ui.revA.idx);
    }
    var s = list[ui.revA.idx];
    var doc = r.doc;
    var grids = { input: L.decodeGrid(s.input_q_b64), pred: L.decodeGrid(s.pred_q_b64), obs: L.decodeGrid(s.obs_q_b64), persist: L.decodeGrid(s.persist_q_b64) };
    ['input', 'pred', 'obs', 'persist'].forEach(function (k) {
      var cv = document.getElementById('rev-a-' + k), meta = document.getElementById('rev-a-' + k + '-meta');
      if (!cv) return;
      if (grids[k]) { drawSmallGrid(cv, grids[k]); if (meta) meta.innerHTML = '<strong>' + fmtNum(gridMean(grids[k]), 2) + '</strong> mm/h media · max ' + fmtNum(gridMax(grids[k]), 2); }
      else if (meta) meta.textContent = 'n.d.';
    });
    var info = $('#rev-a-info');
    if (info) info.innerHTML = 'Giorno <strong>' + esc(s.day) + '</strong> · campione ' + (ui.revA.idx + 1) + '/' + list.length + ' · target ' + esc(fmtDt(s.target_time_iso)) + ' · modello <code>' + esc(doc.model_version || 'n.d.') + '</code> · MSE ' + fmtNum(s.mse_model_q, 2) + ' vs persistenza ' + fmtNum(s.mse_persist_q, 2) + ' q² · skill ' + (isNum(s.skill_vs_persistence) ? fmtPct(s.skill_vs_persistence, 2, true) : 'n.d.');
  }

  function revAObservationId(s) {
    return 'A:' + (s.id || ((s.day || '') + '|' + (s.target_time_iso || '') + '|' + (s.block ? s.block.join(',') : '')));
  }

  function saveReviewA() {
    var r = reviewSamples();
    var list = revASamplesForDay();
    var s = list[ui.revA.idx];
    if (!s) { setRevMsg('rev-a-msg', 'Nessun campione selezionato (n.d.).', true); return { ok: false }; }
    var outcome = ($('#rev-a-outcome') || {}).value;
    var note = (($('#rev-a-note') || {}).value || '').trim();
    var doc = r.doc;
    var draft = {
      engine: 'engine_a', observation_id: revAObservationId(s), model_version: doc.model_version || null,
      observation: { timestamp: s.target_time_iso || null, day: s.day || null, block: s.block || null, source: s.source || null, split: s.split || null },
      original_output: { pred_mean_q: s.pred_mean_q, obs_mean_q: s.obs_mean_q, persist_mean_q: s.persist_mean_q, mse_model_q: s.mse_model_q, mse_persist_q: s.mse_persist_q, skill_vs_persistence: s.skill_vs_persistence, lead_min: doc.lead_min || 5 },
      outcome: outcome, correction: null, note: note, motivation: note
    };
    var res = L.addAnnotationToStore(STORE, draft, nowIso());
    if (!res.ok) { setRevMsg('rev-a-msg', 'Salvataggio non riuscito: ' + res.error, true); return res; }
    ui.annotations = L.loadAnnotations(STORE);
    setRevMsg('rev-a-msg', 'Annotazione v' + res.annotation.version + ' salvata nel browser (locale, ' + res.annotation.annotation_id + '). Non è L3; il dato originale resta invariato.', false);
    renderRecentAnnotations();
    return res;
  }

  function initRevBData() {
    var pred = (DATA.structure_ml && DATA.structure_ml.predictions) || {};
    var cells = pred.cells || [];
    var evSel = $('#rev-b-event'), cSel = $('#rev-b-cell');
    if (!evSel || !cSel) return;
    if (!cells.length) {
      evSel.innerHTML = '<option value="">n.d.</option>'; cSel.innerHTML = '<option value="">n.d.</option>';
      var d0 = $('#rev-b-detail'); if (d0) d0.innerHTML = empty('Celle Motore B non disponibili (predictions/structure_ml/latest.json assente): n.d.');
      return;
    }
    var events = [];
    cells.forEach(function (c) { if (c.event && events.indexOf(c.event) < 0) events.push(c.event); });
    events.sort();
    if (!evSel.__wired) {
      evSel.__wired = true;
      evSel.addEventListener('change', function () { ui.revB.event = evSel.value; ui.revB.cellId = null; renderRevB(); });
      cSel.addEventListener('change', function () { ui.revB.cellId = cSel.value; renderRevB(); });
    }
    var opts = ['<option value="all">tutti gli eventi (' + events.length + ')</option>'].concat(events.map(function (e) { return '<option value="' + esc(e) + '">' + esc(e) + '</option>'; }));
    evSel.innerHTML = opts.join('');
    evSel.value = events.indexOf(ui.revB.event) >= 0 ? ui.revB.event : 'all';
    ui.revB.event = evSel.value;
    renderRevB();
  }

  function renderRevB() {
    var pred = (DATA.structure_ml && DATA.structure_ml.predictions) || {};
    var cells = (pred.cells || []).filter(function (c) { return ui.revB.event === 'all' || c.event === ui.revB.event; });
    var cSel = $('#rev-b-cell');
    if (!cells.length) {
      if (cSel) cSel.innerHTML = '<option value="">n.d.</option>';
      var d0 = $('#rev-b-detail'); if (d0) d0.innerHTML = empty('Nessuna cella per l\'evento selezionato (n.d.).');
      return;
    }
    if (!ui.revB.cellId || !cells.some(function (c) { return c.id === ui.revB.cellId; })) ui.revB.cellId = cells[0].id;
    if (cSel) {
      cSel.innerHTML = cells.map(function (c) {
        return '<option value="' + esc(c.id) + '"' + (c.id === ui.revB.cellId ? ' selected' : '') + '>' + esc(c.id) + ' · ' + esc(c.event) + ' · label ' + esc(c.label) + ' · p=' + fmtNum(c.prob_logistic, 3) + '</option>';
      }).join('');
      cSel.value = ui.revB.cellId;
    }
    var c = cells.filter(function (x) { return x.id === ui.revB.cellId; })[0];
    var box = $('#rev-b-detail');
    if (!box || !c) return;
    box.innerHTML = '<p class="small muted">Etichetta del dataset: <strong>' + esc(c.label === 1 ? 'positiva (proxy L0: vicino a evento mesociclone DWD)' : 'negativa') + '</strong> — NON è una conferma di supercella né una verità indipendente.</p>' +
      kv([
        ['Cella / evento', '<code>' + esc(c.id) + '</code> · ' + esc(c.event) + ' · sito ' + esc(c.site || 'n.d.') + ' · ' + esc(fmtDt(c.event_time || c.day))],
        ['Output modello', 'logistic ' + fmtNum(c.prob_logistic, 4) + ' · MLP ' + fmtNum(c.prob_mlp, 4) + ' <span class="small muted">(probabilità out-of-fold LOEO)</span>'],
        ['Feature radar', 'max_dbz ' + fmtNum(c.max_dbz, 1) + ' dBZ · p95 ' + fmtNum(c.p95_dbz, 1) + ' · media ' + fmtNum(c.mean_dbz, 1) + ' · area ' + fmtNum(c.area_km2, 1) + ' km²'],
        ['Morfologia / geometria', 'grad ' + fmtNum(c.grad95_dbz_km, 2) + ' dBZ/km · texture ' + fmtNum(c.texture_dbz, 2) + ' · compattezza ' + fmtNum(c.compactness, 3) + ' · eccentricità ' + fmtNum(c.eccentricity, 3)],
        ['Distanza', 'range ' + fmtNum(c.range_km, 1) + ' km · dmin ' + fmtNum(c.dmin_km, 1) + ' km · centdist ' + fmtNum(c.centdist_km, 1) + ' km'],
        ['Posizione', fmtNum(c.lat, 3) + ', ' + fmtNum(c.lon, 3) + ' · giorno ' + esc(c.day || 'n.d.')]
      ]);
  }

  function revBObservationId(c) { return 'B:' + (c.event || '') + ':' + (c.id || ''); }

  function saveReviewB() {
    var pred = (DATA.structure_ml && DATA.structure_ml.predictions) || {};
    var cells = pred.cells || [];
    var c = cells.filter(function (x) { return x.id === ui.revB.cellId && (ui.revB.event === 'all' || x.event === ui.revB.event); })[0];
    if (!c) { setRevMsg('rev-b-msg', 'Nessuna cella selezionata (n.d.).', true); return { ok: false }; }
    var outcome = ($('#rev-b-outcome') || {}).value;
    var cls = (($('#rev-b-class') || {}).value || '');
    var note = (($('#rev-b-note') || {}).value || '').trim();
    var correction = cls ? { class_label: cls, ontology: (DATA.lab && DATA.lab.ontology && DATA.lab.ontology.version) || null } : null;
    var draft = {
      engine: 'engine_b', observation_id: revBObservationId(c), model_version: pred.model_version || null,
      observation: { timestamp: c.event_time || null, event: c.event || null, day: c.day || null, site: c.site || null, cell_id: c.id },
      original_output: { label: c.label, prob_logistic: c.prob_logistic, prob_mlp: c.prob_mlp, max_dbz: c.max_dbz, area_km2: c.area_km2, dmin_km: c.dmin_km, event: c.event, event_time: c.event_time },
      outcome: outcome, correction: correction, note: note, motivation: note
    };
    var res = L.addAnnotationToStore(STORE, draft, nowIso());
    if (!res.ok) { setRevMsg('rev-b-msg', 'Salvataggio non riuscito: ' + res.error, true); return res; }
    ui.annotations = L.loadAnnotations(STORE);
    setRevMsg('rev-b-msg', 'Annotazione v' + res.annotation.version + ' salvata nel browser (locale, ' + res.annotation.annotation_id + '). Non è L3; il dato originale resta invariato.', false);
    renderRecentAnnotations();
    return res;
  }

  function setRevMsg(id, text, isErr) {
    var el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.className = 'small ' + (isErr ? 'bad' : 'good');
  }

  function initRevisioneControls() {
    var ba = $('#rev-a-save'); if (ba) ba.addEventListener('click', saveReviewA);
    var bb = $('#rev-b-save'); if (bb) bb.addEventListener('click', saveReviewB);
  }

  function annotationRows(list, limit) {
    var arr = (list || []).slice().sort(function (a, b) { return String(b.created_at).localeCompare(String(a.created_at)); });
    if (limit) arr = arr.slice(0, limit);
    return arr.map(function (a) {
      var corr = a.correction && a.correction.class_label ? a.correction.class_label : (a.correction ? JSON.stringify(a.correction) : '—');
      return '<tr><td>' + esc(fmtDt(a.created_at)) + '</td><td>' + esc(a.engine.replace('engine_', '')) + '</td><td><code>' + esc(a.observation_id) + '</code></td><td>' + esc((a.observation && (a.observation.event || a.observation.day)) || 'n.d.') + '</td><td>v' + esc(a.version) + '</td><td>' + esc(a.outcome) + '</td><td>' + esc(corr) + '</td><td>' + badge(a.status === 'open' ? 'aperta' : 'risolta', a.status === 'open' ? 'warn' : 'ok') + '</td><td>' + esc(a.label_level) + ' / L3:' + (a.is_independent_L3 === true ? 'sì' : 'no') + '</td><td class="wrapcell">' + esc(a.note || '') + '</td></tr>';
    }).join('');
  }

  function renderRecentAnnotations() {
    var box = $('#rev-recent');
    if (!box) return;
    var list = L.loadAnnotations(STORE);
    ui.annotations = list;
    if (!list.length) { box.innerHTML = '<p class="small muted">Nessuna annotazione salvata nel browser (n.d.). Le revisioni restano locali finché non le esporti.</p>'; return; }
    box.innerHTML = tbl(['Data', 'Motore', 'Osservazione', 'Evento/giorno', 'Ver.', 'Esito', 'Correzione', 'Stato', 'Livello', 'Note'], annotationRows(list, 8));
  }

  /* ------------------------------------------------------------------ */
  /* 6.7 Archive                                                        */
  /* ------------------------------------------------------------------ */
  function initArchivioControls() {
    var ej = $('#arc-export-json'), ec = $('#arc-export-csv'), rf = $('#arc-refresh'), flt = $('#arc-filter'), imp = $('#arc-import-file');
    if (ej) ej.addEventListener('click', function () {
      var list = L.loadAnnotations(STORE);
      var json = L.exportAnnotationsJSON(list, nowIso());
      ui.lastAnnotationsExport = json;
      downloadFile('mrnext-revisioni-' + nowIso().slice(0, 10) + '.json', json, 'application/json');
      setArcMsg('Esportate ' + list.length + ' annotazioni in JSON (export_version 1).', false);
    });
    if (ec) ec.addEventListener('click', function () {
      var list = L.loadAnnotations(STORE);
      var csv = L.exportAnnotationsCSV(list);
      ui.lastAnnotationsCsv = csv;
      downloadFile('mrnext-revisioni-' + nowIso().slice(0, 10) + '.csv', csv, 'text/csv');
      setArcMsg('Esportate ' + list.length + ' annotazioni in CSV.', false);
    });
    if (rf) rf.addEventListener('click', function () { ui.annotations = L.loadAnnotations(STORE); renderArchivio(); });
    if (flt) flt.addEventListener('change', function () { ui.arcFilter = flt.value; renderArchivio(); });
    if (imp) imp.addEventListener('change', function () {
      var f = imp.files && imp.files[0]; if (!f) return;
      var rd = new FileReader();
      rd.onload = function () { importAnnotationsText(String(rd.result || '')); imp.value = ''; };
      rd.readAsText(f);
    });
  }

  function setArcMsg(text, isErr) {
    var el = $('#arc-import-msg');
    if (!el) return;
    el.textContent = text;
    el.className = 'small ' + (isErr ? 'bad' : 'good');
  }

  function importAnnotationsText(text) {
    var r = L.importAnnotationsToStore(STORE, text, nowIso());
    ui.annotations = L.loadAnnotations(STORE);
    if (!r.ok) {
      setArcMsg('Import non riuscito: ' + (r.error || (r.errors || []).join('; ') || 'nessuna annotazione valida') + (r.errors && r.errors.length ? ' — ' + r.errors.slice(0, 4).join('; ') : ''), true);
    } else {
      setArcMsg('Import ' + (r.format || '') + ': ' + r.imported + ' importate, ' + r.duplicates + ' duplicate ignorate, ' + r.invalid + ' non valide (totale archivio: ' + r.total + ').' + (r.errors && r.errors.length ? ' Dettagli: ' + r.errors.slice(0, 4).join('; ') : ''), r.imported === 0 && r.invalid > 0);
    }
    renderArchivio();
    renderRecentAnnotations();
    return r;
  }

  function renderArchivio() {
    var list = L.loadAnnotations(STORE);
    ui.annotations = list;
    var st = L.archiveStats(list);
    var cards = $('#arc-stats');
    if (cards) {
      cards.innerHTML =
        '<article class="card"><h4>Revisioni totali</h4><p class="big">' + fmtInt(st.total) + '</p><p class="small muted">' + fmtInt(st.observations) + ' osservazioni · ' + fmtInt(st.versions) + ' versioni successive</p></article>' +
        '<article class="card"><h4>Ancora aperte</h4><p class="big">' + fmtInt(st.open) + '</p><p class="small muted">esiti UNKNOWN / UNCERTAIN / Osservazione insufficiente</p></article>' +
        '<article class="card"><h4>Con correzione</h4><p class="big">' + fmtInt(st.corrections) + '</p><p class="small muted">classe errata/aggiuntiva/mancante o correzione esplicita</p></article>' +
        '<article class="card"><h4>Accordo modello–revisione</h4><p class="big">' + fmtPct(st.agreement.rate, 1) + '</p><p class="small muted">' + fmtInt(st.agreement.correct) + '/' + fmtInt(st.agreement.resolved_observations) + ' osservazioni risolte · descrittivo, non metrica di modello</p></article>';
    }
    var filter = ui.arcFilter || 'all';
    var latestByObs = {};
    list.forEach(function (a) { if (!a) return; latestByObs[a.observation_id] = a; });
    var rowsArr = Object.keys(latestByObs).map(function (k) { return latestByObs[k]; }).sort(function (a, b) { return String(b.created_at).localeCompare(String(a.created_at)); });
    if (filter === 'open') rowsArr = rowsArr.filter(function (a) { return a.status === 'open'; });
    else if (filter === 'resolved') rowsArr = rowsArr.filter(function (a) { return a.status !== 'open'; });
    else if (filter === 'corrected') rowsArr = rowsArr.filter(function (a) { return L.isCorrection(a); });
    var box = $('#arc-list');
    if (box) {
      if (!rowsArr.length) box.innerHTML = empty('Nessuna revisione nell\'archivio per il filtro selezionato (n.d.). Salva una revisione dalla scheda Revisione manuale oppure importa un file JSON/CSV.');
      else box.innerHTML = tbl(['Data', 'Motore', 'Osservazione', 'Evento/giorno', 'Ver.', 'Esito', 'Correzione', 'Stato', 'Livello', 'Note'], rowsArr.map(function (a) {
        return annotationRows([a], 1);
      }).join(''));
    }
    var evo = $('#arc-evolution');
    if (evo) {
      if (!list.length) evo.innerHTML = empty('Nessuna annotazione: sintesi non disponibile (n.d.).');
      else {
        var byEng = { engine_a: { n: 0, open: 0, corr: 0, correct: 0, resolved: 0 }, engine_b: { n: 0, open: 0, corr: 0, correct: 0, resolved: 0 } };
        list.forEach(function (a) {
          var e = byEng[a.engine] || (byEng[a.engine] = { n: 0, open: 0, corr: 0, correct: 0, resolved: 0 });
          e.n++; if (a.status === 'open') e.open++; if (L.isCorrection(a)) e.corr++;
          var d = L.outcomeDef(a.engine, a.outcome);
          if (a.status !== 'open') { e.resolved++; if (d && d.correct === true) e.correct++; }
        });
        var rows = Object.keys(byEng).map(function (k) {
          var e = byEng[k];
          return '<tr><td>' + esc(k.replace('engine_', '')) + '</td><td>' + fmtInt(e.n) + '</td><td>' + fmtInt(e.open) + '</td><td>' + fmtInt(e.corr) + '</td><td>' + fmtInt(e.correct) + '/' + fmtInt(e.resolved) + ' (' + (e.resolved ? fmtPctNum(e.correct / e.resolved * 100, 1) : 'n.d.') + ')</td></tr>';
        }).join('');
        var outcomes = Object.keys(st.by_outcome).sort().map(function (k) { return '<tr><td>' + esc(k) + '</td><td>' + fmtInt(st.by_outcome[k]) + '</td></tr>'; }).join('');
        var events = Object.keys(st.by_event).sort().map(function (k) { return '<tr><td>' + esc(k) + '</td><td>' + fmtInt(st.by_event[k]) + '</td></tr>'; }).join('');
        evo.innerHTML = '<div class="two-col"><div><h4>Per motore</h4>' + tbl(['Motore', 'Annotazioni', 'Aperte', 'Con correzione', 'Accordo'], rows) + '</div><div><h4>Per esito</h4>' + tbl(['Esito', 'N'], outcomes) + '</div></div><div class="two-col" style="margin-top:8px"><div><h4>Per evento / giorno</h4>' + tbl(['Evento/giorno', 'N'], events) + '</div><div><h4>Differenze modello vs revisione (ultime)</h4>' + tbl(['Osservazione', 'Output originale (sintesi)', 'Revisione'], list.slice().sort(function (a, b) { return String(b.created_at).localeCompare(String(a.created_at)); }).slice(0, 8).map(function (a) {
          var oo = a.original_output;
          var oTxt = oo && oo.prob_logistic != null ? ('label ' + oo.label + ' · logistic ' + fmtNum(oo.prob_logistic, 3) + ' · MLP ' + fmtNum(oo.prob_mlp, 3)) : (oo && oo.pred_mean_q != null ? ('MSE ' + fmtNum(oo.mse_model_q, 2) + ' vs pers ' + fmtNum(oo.mse_persist_q, 2) + ' · skill ' + fmtPct(oo.skill_vs_persistence, 2, true)) : 'n.d.');
          return '<tr><td><code>' + esc(a.observation_id) + '</code></td><td>' + esc(oTxt) + '</td><td>' + esc(a.outcome) + (a.correction && a.correction.class_label ? ' → ' + esc(a.correction.class_label) : '') + '</td></tr>';
        }).join('')) + '</div></div><p class="small muted">«Evoluzione dopo le correzioni»: le annotazioni non modificano il modello né i dataset; l\'accordo descrive solo le osservazioni revisionate localmente. Per usare le revisioni nel dataset servirà un controllo e un workflow esplicito autorizzato.</p>';
      }
    }
    var hist = $('#arc-history');
    if (hist) {
      if (!list.length) hist.innerHTML = empty('Nessuna versione precedente (n.d.).');
      else {
        var sorted = list.slice().sort(function (a, b) { return String(a.created_at).localeCompare(String(b.created_at)); });
        hist.innerHTML = tbl(['Annotazione', 'Osservazione', 'Versione', 'Sostituisce', 'Creata', 'Esito', 'Stato', 'Importata da'], sorted.map(function (a) {
          return '<tr><td><code>' + esc(a.annotation_id) + '</code></td><td><code>' + esc(a.observation_id) + '</code></td><td>v' + esc(a.version) + '</td><td>' + esc(a.supersedes || '—') + '</td><td>' + esc(fmtDt(a.created_at)) + '</td><td>' + esc(a.outcome) + '</td><td>' + esc(a.status) + '</td><td>' + (a.imported_from_version != null ? 'import v' + esc(a.imported_from_version) + ' (' + esc(fmtDt(a.imported_at)) + ')' : '—') + '</td></tr>';
        }).join(''));
      }
    }
  }

  /* ------------------------------------------------------------------ */
  /* 6.8 Machine Learning tab                                           */
  /* ------------------------------------------------------------------ */
  var GLOSSARY = [
    ['Modello ML', 'Funzione con parametri appresi dai dati (pesi). Non è una regola scritta a mano.'],
    ['Checkpoint', 'File con i pesi di una versione del modello; versionato e mai sovrascritto dalla dashboard.'],
    ['EXPERIMENTAL', 'Livello 1: addestrabile e valutabile in modo esplorativo; non dichiarabile affidabile.'],
    ['SHADOW VALIDATED', 'Livello 2: valutato su dati successivi non usati nel training, migliore delle baseline; separato dalla produzione.'],
    ['OPERATIONAL CANDIDATE', 'Livello 3: validazione indipendente robusta; può essere sottoposto a decisione manuale di promozione.'],
    ['MSE / MAE / Bias', 'Errore quadratico medio / assoluto medio / scostamento medio tra previsione e osservato (unità q², q, q).'],
    ['Skill vs persistenza', '1 − MSE_modello / MSE_persistenza: positivo = meglio della persistenza.'],
    ['Persistenza', 'Baseline che ripete l\'ultimo frame di input a tutti i lead.'],
    ['CSI / POD / FAR', 'Critical Success Index, Probability of Detection, False Alarm Ratio a una soglia di intensità.'],
    ['FSS', 'Fractions Skill Score: abilità spaziale a una scala (px).'],
    ['ROC-AUC / PR-AUC', 'Area sotto la curva ROC / Precision-Recall: capacità di ordinare positivi e negativi. 0,5 = caso.'],
    ['Brier / ECE', 'Brier score = errore quadratico sulle probabilità (più basso è meglio); ECE = errore di calibrazione.'],
    ['LOEO', 'Leave-One-Event-Out: si valuta su un evento tenendolo fuori dal training (nessun leakage tra eventi).'],
    ['CI / bootstrap', 'Intervallo di confidenza da ricampionamento; se include 0 il risultato non è conclusivo.'],
    ['L0 / L1 / L2 / L3', 'Livelli di etichetta: pattern automatico / evidenza radar / revisione esperta / conferma indipendente.'],
    ['LIVE_SHADOW', 'Previsioni registrate prima del target e verificate quando il target osservato arriva.'],
    ['PROXY L0', 'Etichetta indiretta (vicinanza a evento mesociclone DWD), non verità meteorologica.'],
    ['SIMULAZIONE', 'Ricalcolo locale nel browser con parametri modificati: non cambia modelli, checkpoint o dati ufficiali.']
  ];

  function statusBadge(text, kind) { return badge(text || 'n.d.', kind || 'neutral'); }

  function renderML() {
    var lab = DATA.lab || {};
    var models = (lab.models && lab.models.models) || [];
    var box = $('#ml-models');
    if (box) {
      if (!models.length) box.innerHTML = empty('Nessun modello pubblicato in metrics/ o models/ (n.d.).');
      else box.innerHTML = models.map(function (m) {
        var tr = m.training || {};
        var val = m.validation || {};
        var rows = [
          ['Versione', '<code>' + esc(m.version || 'n.d.') + '</code>'],
          ['Ultimo training', esc(fmtDt(m.created_at))],
          ['Stato', statusBadge(m.status, m.engine === 'engine_b' ? 'shadow' : 'shadow') + ' ' + badge(m.active === true ? 'active: true' : 'active: false', m.active === true ? 'warn' : 'neutral') + (m.gate_passed === true ? ' ' + badge('gate superato (non attivo)', 'warn') : (m.gate_passed === false ? ' ' + badge('gate non superato: ' + (m.gate_reasons || []).join(', '), 'bad') : ''))],
          ['Dataset', m.dataset ? esc('seed ' + fmtInt(m.dataset.seed_n) + ' campioni · train ' + fmtInt(m.dataset.seed_n_train) + ' · val ' + fmtInt(m.dataset.seed_n_val) + (m.dataset.n_cells != null ? ' · ' + fmtInt(m.dataset.n_cells) + ' celle / ' + fmtInt(m.dataset.n_positives) + ' positivi / ' + fmtInt(m.dataset.n_events) + ' eventi' : '') + (m.dataset.live_samples != null ? ' · live ' + fmtInt(m.dataset.live_samples) + ' campioni' : '')) : 'n.d.'],
          ['Training', m.engine === 'engine_a' ? esc('n_params ' + fmtInt(m.n_params) + ' · epochs ' + (tr.epochs != null ? tr.epochs : ((tr.seed_epochs != null ? tr.seed_epochs + ' seed + ' + tr.incremental_epochs + ' incr.' : 'n.d.'))) + ' · lr ' + (tr.lr != null ? tr.lr : 'n.d.') + ' · batch ' + (tr.batch_size != null ? tr.batch_size : (tr.batch != null ? tr.batch : 'n.d.'))) : esc('lambda ' + (tr.lambda != null ? tr.lambda : 'n.d.') + ' · hidden ' + (tr.hidden != null ? tr.hidden : 'n.d.') + ' · seed ' + (tr.seed != null ? tr.seed : 'n.d.'))],
          ['Loss', m.engine === 'engine_a' ? esc(lossSummary(tr)) : 'n.d.'],
          ['Validazione', m.engine === 'engine_a' ? esc('n ' + fmtInt(val.n) + ' / ' + fmtInt(val.n_days) + ' gg · MSE ' + fmtNum(val.mse_model_q, 2) + ' vs ' + fmtNum(val.mse_persistence_q, 2) + ' q² · skill ' + fmtPct(val.skill, 2, true)) : (m.metrics ? esc('ROC-AUC ' + fmtNum(m.metrics.roc_auc, 4) + ' · PR-AUC ' + fmtNum(m.metrics.pr_auc, 4) + ' · Brier ' + fmtNum(m.metrics.brier, 4) + ' · ECE ' + fmtNum(m.metrics.ece, 3)) : 'n.d.')],
          ['Baseline', m.engine === 'engine_b' && m.baseline ? esc('max_dbz ROC-AUC ' + fmtNum(m.baseline.roc_auc, 4) + ' · PR-AUC ' + fmtNum(m.baseline.pr_auc, 4)) : (m.engine === 'engine_a' ? 'persistenza / rollout legacy +5' : 'n.d.')],
          ['Checkpoint', m.checkpoint ? '<code>' + esc(m.checkpoint) + '</code>' + (m.checkpoint_sha256 ? ' <span class="small muted">sha256 ' + esc(String(m.checkpoint_sha256).slice(0, 16)) + '…</span>' : '') : 'n.d.'],
          ['Note', esc(m.note || m.label || 'n.d.')]
        ];
        return '<article class="card" data-model="' + esc(m.id) + '"><h4>' + esc(m.name) + '</h4>' + kv(rows) + '</article>';
      }).join('');
    }
    renderRealExperiments();
    renderMLCharts();
    renderMLTables();
    renderMLDatasets();
    renderMLExtra();
    renderGlossary();
  }

  function lossSummary(tr) {
    var inc = tr.incremental_loss_history || [], seed = tr.seed_loss_history || [], tail = tr.losses_tail || [];
    var parts = [];
    if (seed.length) parts.push('seed ' + seed.length + ' ep (ultima ' + fmtNum(seed[seed.length - 1], 5) + ')');
    if (inc.length) parts.push('incremental ' + inc.length + ' ep (ultima ' + fmtNum(inc[inc.length - 1], 5) + ')');
    if (tail.length) parts.push('ultime ' + tail.length + ' epoche ' + tail.map(function (x) { return fmtNum(x, 5); }).join(', '));
    return parts.length ? parts.join(' · ') : 'n.d. (storico loss non pubblicato)';
  }

  function renderMLCharts() {
    var M = window.__MNET__;
    var lab = DATA.lab || {};
    var models = (lab.models && lab.models.models) || [];
    var lossBox = $('#ml-loss-chart');
    if (lossBox) {
      if (!M || !M.renderLineChart) lossBox.innerHTML = empty('n.d.');
      else {
        var series = [];
        var maxLen = 0;
        models.forEach(function (m) {
          var tr = m.training || {};
          var arr = (tr.incremental_loss_history && tr.incremental_loss_history.length) ? tr.incremental_loss_history : (tr.losses_tail || []);
          if (arr && arr.length) {
            maxLen = Math.max(maxLen, arr.length);
            series.push({ key: m.id, label: m.name + (arr === tr.losses_tail ? ' (ultime 5 epoche)' : ' (incremental)'), color: m.engine === 'engine_a' ? '#5eead4' : '#c4b5fd',
              get: (function (a) { return function (pt) { return pt.i < a.length ? a[pt.i] : null; }; })(arr),
              fmt: function (v) { return fmtNum(v, 5); } });
          }
        });
        if (!series.length) { lossBox.innerHTML = empty('Storico loss non pubblicato nei JSON (n.d.).'); var ln = $('#ml-loss-note'); if (ln) ln.textContent = 'n.d.: training.loss_history vuoto o assente.'; }
        else {
          var pts = [];
          for (var i = 0; i < maxLen; i++) pts.push({ i: i, x: i + 1 });
          M.renderLineChart(lossBox, { points: pts, series: series, hidden: ui.mlHidden, xLabel: function (p) { return 'ep ' + p.x; }, emptyText: 'n.d.', ariaLabel: 'Loss training per epoca' });
          var ln2 = $('#ml-loss-note');
          if (ln2) ln2.textContent = 'Epoche pubblicate nei campi training.*loss_history / losses_tail (la loss non è confrontabile tra modelli con scale diverse).';
        }
      }
    }
    var evoBox = $('#ml-evo-chart');
    if (evoBox) {
      var evo = lab.evolution || {};
      if (!M || !M.renderLineChart) evoBox.innerHTML = empty('n.d.');
      else {
        evoBox.innerHTML = '';
        var mk = function (id) { var d = document.createElement('div'); d.id = id; d.className = 'chart-box'; d.setAttribute('tabindex', '0'); d.setAttribute('role', 'img'); evoBox.appendChild(d); return d; };
        var aBox = mk('ml-evo-a'), bBox = mk('ml-evo-b');
        var ptsA = (evo.nowcast || []).map(function (r) { return { date: r.created_at || '', version: r.version, skill_pct: isNum(r.skill) ? r.skill * 100 : null }; });
        if (!ptsA.length) aBox.innerHTML = empty('Storico Motore A non disponibile (n.d.).');
        else M.renderLineChart(aBox, { points: ptsA, hidden: ui.mlHiddenEvo, xLabel: function (p) { return String(p.date).slice(5, 16).replace('T', ' '); }, ariaLabel: 'Evoluzione skill Motore A per versione',
          series: [{ key: 'skill', label: 'Motore A legacy · skill %', color: '#5eead4', get: function (p) { return p.skill_pct; }, fmt: function (v) { return fmtNum(v, 2, true) + '%'; } }] });
        var ptsB = (evo.structure || []).map(function (r) { return { date: r.created_at || '', version: r.version, logistic: r.roc_auc_logistic, baseline: r.roc_auc_baseline }; });
        if (!ptsB.length) bBox.innerHTML = empty('Storico Motore B non disponibile (n.d.).');
        else M.renderLineChart(bBox, { points: ptsB, hidden: ui.mlHiddenEvo, xLabel: function (p) { return String(p.date).slice(5, 16).replace('T', ' '); }, ariaLabel: 'Evoluzione ROC-AUC Motore B per versione',
          series: [{ key: 'logistic', label: 'Motore B logistic ROC-AUC', color: '#c4b5fd', get: function (p) { return p.logistic; }, fmt: function (v) { return fmtNum(v, 4); } },
                   { key: 'baseline', label: 'Baseline max_dbz ROC-AUC', color: '#fbbf24', dash: true, get: function (p) { return p.baseline; }, fmt: function (v) { return fmtNum(v, 4); } }] });
        var leg = $('#ml-evo-legend');
        if (leg && M.renderLegend) M.renderLegend(leg, [{ key: 'skill', label: 'A legacy skill %', color: '#5eead4' }, { key: 'logistic', label: 'B logistic ROC-AUC', color: '#c4b5fd' }, { key: 'baseline', label: 'B baseline max_dbz', color: '#fbbf24', dash: true }], ui.mlHiddenEvo, function (k) { ui.mlHiddenEvo[k] = !ui.mlHiddenEvo[k]; renderMLCharts(); });
      }
    }
  }

  function renderMLTables() {
    var lab = DATA.lab || {};
    var ck = $('#ml-checkpoints');
    if (ck) {
      var list = (lab.models && lab.models.checkpoints) || [];
      var promos = (lab.models && lab.models.promotions) || [];
      var rows = list.map(function (c) {
        return '<tr><td><code>' + esc(c.path) + '</code></td><td>' + esc(c.family) + '</td><td>' + fmtBytes(c.bytes) + '</td><td>' + (c.current ? badge('corrente', 'ok') : badge('storico', 'neutral')) + '</td><td>' + esc(c.version) + '</td></tr>';
      }).join('');
      var pRows = promos.map(function (p) {
        return '<tr><td>' + esc(fmtDt(p.generated_at)) + '</td><td>' + esc(p.family || 'n.d.') + '</td><td><code>' + esc(p.version || 'n.d.') + '</code></td><td>' + (p.promoted ? badge('promosso (checkpoint corrente)', 'ok') : badge('non promosso', 'warn')) + '</td><td>' + esc(p.reason || 'n.d.') + '</td></tr>';
      }).join('');
      ck.innerHTML = (list.length ? tbl(['Checkpoint', 'Famiglia', 'Byte', 'Stato', 'Versione'], rows) : empty('Checkpoint .npz non trovati (n.d.).')) +
        '<h4 style="margin-top:10px">Registro promozioni (non-regressione, mai attivazione)</h4>' + (promos.length ? tbl(['Data', 'Famiglia', 'Versione', 'Esito', 'Motivo'], pRows) : empty('Nessuna promozione registrata (n.d.).'));
    }
    var leadsBox = $('#ml-leads');
    if (leadsBox) {
      var leads = ((lab.multilead && lab.multilead.leads) || []);
      if (!leads.length) leadsBox.innerHTML = empty('Metriche per lead non disponibili (n.d.).');
      else leadsBox.innerHTML = tbl(['Lead', 'n', 'MSE ML', 'MSE persist.', 'Skill', 'IC90 ΔMSE', 'CSI@0,5 ML/pers', 'CSI@2 ML/pers', 'CSI@5 ML/pers'], leads.map(function (l) {
        function csi(k) { var t = (l.thresholds || {})[k]; return t ? (fmtNum((t.model || {}).csi, 3) + ' / ' + fmtNum((t.persistence || {}).csi, 3)) : 'n.d.'; }
        return '<tr><th scope="row">+' + esc(l.lead_min) + ' min</th><td>' + fmtInt(l.n) + '</td><td>' + fmtNum(l.mse_model_q, 2) + '</td><td>' + fmtNum(l.mse_persistence_q, 2) + '</td><td>' + pctHtml(l.skill_vs_persistence) + '</td><td>' + fmtNum((l.ci90 || [])[0], 2) + '; ' + fmtNum((l.ci90 || [])[1], 2) + '</td><td>' + csi('0.5') + '</td><td>' + csi('2.0') + '</td><td>' + csi('5.0') + '</td></tr>';
      }).join(''));
    }
    var clsBox = $('#ml-classes');
    if (clsBox) {
      var classes = ((lab.ontology && lab.ontology.classes) || []);
      var cov = (lab.ontology && lab.ontology.class_coverage) || {};
      if (!classes.length) clsBox.innerHTML = empty('Ontologia non disponibile (n.d.).');
      else clsBox.innerHTML = tbl(['#', 'Classe', 'Nome EN', 'Esempi', 'Livello etichetta', 'ROC-AUC / PR-AUC / F1 per classe', 'Stato'], classes.map(function (c) {
        var cv = cov[c.id];
        var ex = cv && cv.labeled_examples != null ? fmtInt(cv.labeled_examples) : 'n.d.';
        var lvl = cv && cv.status ? esc(cv.status) : 'n.d.';
        return '<tr><th scope="row">' + esc(c.index) + '</th><td>' + esc(c.name_it) + '</td><td>' + esc(c.name_en) + '</td><td>' + ex + '</td><td>' + lvl + '</td><td>n.d.</td><td><strong class="warn">NON CONCLUSIVO — CAMPIONI INSUFFICIENTI</strong></td></tr>';
      }).join('') + '<tr><td colspan="7" class="small muted">Stati: ' + esc((lab.ontology.states || []).join(' · ')) + '. Classi popolate: ' + (lab.ontology.classes_populated != null ? esc(fmtInt(lab.ontology.classes_populated)) : 'n.d.') + '. Le metriche per classe restano n.d. dove non ci sono esempi etichettati: non vengono inventate.</td></tr>');
    }
  }

  function renderMLDatasets() {
    var box = $('#ml-datasets');
    if (!box) return;
    var ds = (DATA.lab && DATA.lab.datasets) || {};
    var rr = ds.real_radar || {};
    var seed = ds.seed || {};
    var sb = ds.structure_ml || {};
    var ls = ds.live_shadow || {};
    var parts = [];
    if (rr.available) {
      var splitRows = Object.keys(rr.splits || {}).map(function (k) {
        var s = rr.splits[k] || {};
        return '<tr><td>' + esc(k) + '</td><td>' + fmtInt(s.n_samples) + '</td><td>' + fmtInt(s.n_days) + '</td><td>' + (s.n_events != null ? fmtInt(s.n_events) : 'n.d.') + '</td></tr>';
      }).join('');
      var leadRows = (rr.leads || []).map(function (l) {
        return '<tr><td>+' + esc(l.lead_min) + ' min</td><td>' + fmtInt(l.observed_samples) + '</td><td>' + fmtInt(l.missing_samples) + '</td><td>' + fmtInt(l.valid_px_observed) + '</td></tr>';
      }).join('');
      parts.push('<h4>REAL_RADAR (Motore A) — ' + esc(fmtInt(rr.n_frames)) + ' frame · ' + esc(fmtInt(rr.n_days)) + ' giorni · ' + esc(fmtDt(rr.first_slot)) + ' → ' + esc(fmtDt(rr.last_slot)) + '</h4>' +
        '<div class="two-col"><div>' + tbl(['Split', 'Campioni', 'Giorni', 'Eventi'], splitRows || '<tr><td colspan="4">n.d.</td></tr>') + '<p class="small muted">Leakage: ' + (rr.leakage === false ? 'no' : (rr.leakage === true ? 'SÌ' : 'n.d.')) + ' · giorni condivisi ' + fmtInt(rr.n_days_shared) + ' · coppie identiche cross-split ' + fmtInt(rr.n_identical_pairs_cross_split) + ' · ' + esc(rr.split_method || 'n.d.') + ' · ' + esc(JSON.stringify(rr.split_params || {})) + '</p></div>' +
        '<div>' + tbl(['Lead', 'Target osservati', 'Target mancanti (mai zero)', 'Pixel validi'], leadRows || '<tr><td colspan="4">n.d.</td></tr>') + '<p class="small muted">Copertura target: ' + fmtPct(rr.target_coverage, 1) + ' · regola: ' + esc(rr.missing_target_rule || 'n.d.') + '</p></div></div>');
    } else parts.push('<h4>REAL_RADAR</h4>' + empty('Manifest REAL_RADAR non disponibile (n.d.).'));
    if (seed.legacy && seed.legacy.available || seed.multilead && seed.multilead.available) {
      parts.push('<h4 style="margin-top:10px">Seed congelato (separato da REAL_RADAR)</h4>' + tbl(['Seed', 'Campioni', 'Train', 'Val', 'Giorni', 'Note'], [
        seed.legacy && seed.legacy.available ? '<tr><td>legacy +5</td><td>' + fmtInt(seed.legacy.n_samples) + '</td><td>' + fmtInt(seed.legacy.n_train) + '</td><td>' + fmtInt(seed.legacy.n_val) + '</td><td>' + fmtInt(seed.legacy.source_days) + '</td><td>' + esc(seed.legacy.note || '') + '</td></tr>' : '',
        seed.multilead && seed.multilead.available ? '<tr><td>multi-lead +5…+60</td><td>' + fmtInt(seed.multilead.n_samples) + '</td><td>' + fmtInt(seed.multilead.n_train) + '</td><td>' + fmtInt(seed.multilead.n_val) + '</td><td>' + fmtInt(seed.multilead.n_days) + '</td><td>' + esc(seed.multilead.nwp || '') + '</td></tr>' : ''
      ].join('')) + '<p class="small muted">' + esc((seed.manifest && seed.manifest.role) || '') + ' — ' + esc((seed.manifest && seed.manifest.provenance) || '') + '</p>');
    }
    parts.push('<h4 style="margin-top:10px">Motore B — seed vs recorder reale</h4>' + tbl(['Fonte', 'Celle', 'Positivi', 'Eventi', 'Note'], [
      '<tr><td>Dataset di valutazione (seed + recorder)</td><td>' + fmtInt(sb.n_cells) + '</td><td>' + fmtInt(sb.n_positives) + '</td><td>' + fmtInt(sb.n_events) + '</td><td>usato dal modello corrente; etichette proxy L0</td></tr>',
      '<tr><td>Recorder DWD reale (events/*.jsonl)</td><td>' + fmtInt((sb.recorder || {}).rows) + '</td><td>' + fmtInt((sb.recorder || {}).positives) + '</td><td>' + fmtInt((sb.recorder || {}).events) + '</td><td>' + ((sb.recorder || {}).available ? 'tenuto separato dal seed' : 'n.d. (nessun evento registrato)') + '</td></tr>'
    ].join('')));
    parts.push('<h4 style="margin-top:10px">LIVE_SHADOW</h4>' + kv([
      ['Previsioni / verificate / pending', fmtInt(ls.predictions_total) + ' / ' + fmtInt(ls.verified_total) + ' / ' + fmtInt(ls.pending_total)],
      ['Stato', esc(ls.status || 'n.d.')],
      ['Lotti live di training', 'legacy ' + fmtInt((ds.live_training || {}).legacy_batches) + ' lotti / ' + fmtInt((ds.live_training || {}).legacy_samples) + ' campioni · multi-lead ' + fmtInt((ds.live_training || {}).multilead_records) + ' record']
    ]));
    box.innerHTML = parts.join('');
  }

  function renderMLExtra() {
    var box = $('#ml-extra');
    if (!box) return;
    var files = (DATA.lab && DATA.lab.extra_files) || [];
    if (!files.length) { box.innerHTML = empty('Nessun file aggiuntivo delle famiglie metrics/nowcast_ml*, metrics/structure_ml*, models/*/manifest*, predictions/* trovato (n.d.).'); return; }
    var rows = files.map(function (f, i) {
      var sc = (f.scalars || []).slice(0, 6).map(function (s) { return esc(s.key) + '=' + esc(typeof s.value === 'number' ? fmtNum(s.value, 4) : s.value); }).join(' · ');
      return '<tr><td><code>' + esc(f.path) + '</code></td><td>' + esc(f.role) + '</td><td>' + fmtBytes(f.bytes) + '</td><td>' + (f.generated_at ? esc(fmtDt(f.generated_at)) : 'n.d.') + '</td><td>' + esc(f.model_version || 'n.d.') + '</td><td>' + esc(f.status || 'n.d.') + '</td><td class="wrapcell">' + (f.available ? (sc || 'n.d.') : 'non leggibile/malformato (n.d.)') + '</td></tr>';
    }).join('');
    box.innerHTML = tbl(['File', 'Ruolo', 'Byte', 'Generato', 'Versione', 'Stato', 'Metriche lette (estratto)'], rows);
  }

  function renderGlossary() {
    var box = $('#ml-glossary');
    if (!box) return;
    box.innerHTML = GLOSSARY.map(function (g) { return '<div class="gloss-item"><b>' + esc(g[0]) + '</b> — ' + esc(g[1]) + '</div>'; }).join('');
  }

  /* ------------------------------------------------------------------ */
  /* downloads                                                          */
  /* ------------------------------------------------------------------ */
  function downloadFile(name, content, mime) {
    try {
      var blob = new Blob([content], { type: mime || 'application/octet-stream' });
      var url = URL.createObjectURL(blob);
      var a = document.createElement('a');
      a.href = url; a.download = name; a.style.display = 'none';
      document.body.appendChild(a); a.click();
      setTimeout(function () { try { document.body.removeChild(a); URL.revokeObjectURL(url); } catch (e) {} }, 500);
      return true;
    } catch (e) { return false; }
  }

  /* ------------------------------------------------------------------ */
  /* boot                                                               */
  /* ------------------------------------------------------------------ */
  function bootLab() {
    ensureInit();
    renderStatus();
    // render Motore A/B extras once (tabs may be hidden: charts re-render on tab hook)
    renderMultileadPanel();
    renderRealExperiments();
    renderLiveShadow();
    renderMotoreBExtra();
    renderML();
    renderRecentAnnotations();
    renderArchivio();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bootLab); else bootLab();

  window.__MNET_LAB__ = {
    state: ui, store: function () { return STORE; }, renderStatus: renderStatus, renderML: renderML,
    renderMotoreAExtra: renderMotoreAExtra, renderMotoreBExtra: renderMotoreBExtra,
    runSimulation: runLabSimulation, applyParams: function () { var b = $('#lab-apply-params'); if (b) b.click(); },
    reset: resetLab, importParamsText: importParamsText,
    saveReviewA: saveReviewA, saveReviewB: saveReviewB,
    importAnnotationsText: importAnnotationsText,
    exportAnnotationsJSON: function () { return L.exportAnnotationsJSON(L.loadAnnotations(STORE), nowIso()); },
    exportAnnotationsCSV: function () { return L.exportAnnotationsCSV(L.loadAnnotations(STORE)); },
    setMode: function (m) { applyMode(m, true); }, getLastExport: function () { return ui.lastExport; },
    renderArchivio: renderArchivio
  };
})();
