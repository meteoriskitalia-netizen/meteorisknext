/* MeteoRisk Next - interactive dashboard (vanilla JS, no external requests). */
(function () {
  'use strict';

  var DATA = {};
  try {
    DATA = JSON.parse((document.getElementById('site-data') || {}).textContent || '{}') || {};
  } catch (e) { DATA = {}; }

  var GATE_LABELS = {
    n_val_ge_100: 'n >= 100',
    skill_ge_0: 'skill >= 0',
    relative_skill_ge_2pct: 'skill >= 2%',
    delta_ci90_low_gt_0: 'IC90 delta MSE > 0',
    folds_with_ge10_positives_ge_2: '>=2 fold con >=10 positivi',
    candidate_roc_auc_gt_max_dbz: 'ROC-AUC > max_dbz',
    candidate_pr_auc_gt_max_dbz: 'PR-AUC > max_dbz',
    'calibration_ece_le_0.10': 'ECE <= 0,10'
  };
  var COLORS = {
    model: '#5eead4', persist: '#fbbf24', logistic: '#5eead4', mlp: '#c4b5fd',
    base: '#fbbf24', baseline: '#7f90ad', neg: '#7c8ba8', pos: '#fb7185',
    rv: '#8ab4ff', dwd: '#5eead4', dwdPos: '#34d399', seed: '#fbbf24', seedPos: '#fb7185'
  };

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $$(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }
  function esc(v) {
    return String(v == null ? '' : v).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function isNum(v) { return typeof v === 'number' && isFinite(v); }
  function asNum(v) { if (isNum(v)) return v; if (typeof v === 'string' && v.trim() !== '') { var n = Number(v); return isFinite(n) ? n : null; } return null; }
  function fmtNum(v, nd, sign) {
    nd = nd == null ? 2 : nd;
    if (!isNum(v)) return 'n.d.';
    var f = v;
    if (Math.abs(f) < 0.5 * Math.pow(10, -nd)) f = 0;
    var s = Math.abs(f).toFixed(nd).replace('.', ',');
    if (f < 0) s = '-' + s; else if (sign && f > 0) s = '+' + s;
    return s;
  }
  function fmtInt(v) {
    if (!isNum(v)) return 'n.d.';
    return Math.round(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  }
  function fmtPct(v, nd, sign) { return isNum(v) ? fmtNum(v * 100, nd == null ? 2 : nd, sign !== false) + '%' : 'n.d.'; }
  function fmtPctNum(v, nd, sign) { return isNum(v) ? fmtNum(v, nd == null ? 1 : nd, sign) + '%' : 'n.d.'; }
  function fmtBytes(v) {
    if (!isNum(v)) return 'n.d.';
    if (v < 1024) return Math.round(v) + ' B';
    if (v < 1048576) return fmtNum(v / 1024, 1) + ' KB';
    return fmtNum(v / 1048576, 2) + ' MB';
  }
  function parseDate(iso) {
    if (!iso) return null;
    var d = new Date(iso);
    return isNaN(d.getTime()) ? null : d;
  }
  function fmtDt(iso, withTime) {
    if (!iso) return 'n.d.';
    var d = parseDate(iso);
    if (!d) return String(iso);
    var p = function (n) { return String(n).padStart(2, '0'); };
    var s = d.getUTCFullYear() + '-' + p(d.getUTCMonth() + 1) + '-' + p(d.getUTCDate());
    if (withTime !== false) s += ' ' + p(d.getUTCHours()) + ':' + p(d.getUTCMinutes()) + ' UTC';
    return s;
  }
  function shortDate(iso) {
    if (!iso) return 'n.d.';
    var m = String(iso).match(/^(\d{4})-(\d{2})-(\d{2})/);
    return m ? m[3] + '/' + m[2] : String(iso);
  }
  function hm(iso) {
    if (!iso) return '';
    var m = String(iso).match(/T(\d{2}):(\d{2})/);
    return m ? m[1] + ':' + m[2] : shortDate(iso);
  }
  function badge(text, kind) { return '<span class="badge ' + (kind || 'neutral') + '">' + esc(text) + '</span>'; }
  function gateBadge(passed, reasons, checks) {
    if (passed === true) {
      var ok = checks && typeof checks === 'object' ? Object.keys(checks).filter(function (k) { return checks[k] === true; }).length : null;
      return badge('Gate superato', 'ok') + (ok != null ? ' <span class="small muted">' + ok + '/' + Object.keys(checks).length + ' check</span>' : '');
    }
    if (passed === false) {
      var rr = (reasons && reasons.length) ? reasons : (checks ? Object.keys(checks).filter(function (k) { return checks[k] === false; }) : []);
      var labels = rr.slice(0, 4).map(function (r) { return GATE_LABELS[r] || r; }).join(', ');
      return badge('Gate non superato', 'bad') + (labels ? '<span class="stack small muted">' + esc(labels) + '</span>' : '');
    }
    return badge('Gate n.d.', 'neutral');
  }
  function statusBadge(status, active) {
    var st = String(status == null ? 'n.d.' : status);
    var cls = active === true ? 'warn' : (st.indexOf('shadow') >= 0 ? 'shadow' : 'neutral');
    return badge(st, cls) + ' ' + badge(active === true ? 'active: true' : 'active: false', active === true ? 'warn' : 'neutral');
  }
  function skillHtml(skill) {
    if (!isNum(skill)) return '<span class="muted">n.d.</span>';
    return '<strong class="' + (skill >= 0 ? 'good' : 'bad') + '">' + esc(fmtPct(skill, 2, true)) + '</strong>';
  }
  function kv(rows) {
    return '<dl class="kv">' + rows.map(function (r) { return '<dt>' + esc(r[0]) + '</dt><dd>' + r[1] + '</dd>'; }).join('') + '</dl>';
  }
  function emptyHtml(msg) { return '<div class="empty">' + esc(msg) + '</div>'; }

  var state = {
    tab: 'panoramica',
    a: {
      source: null, window: 'all', zoom: null, hiddenSkill: {}, hiddenMse: {},
      pinnedSkill: null, pinnedMse: null, tableSort: { key: 'date', dir: 'desc' },
      tableFilter: '', tableGate: 'all', sampleDay: null, sampleIdx: 0
    },
    b: {
      model: 'logistic', threshold: 0.5, hiddenRoc: {}, rocPinned: null,
      hiddenCal: {}, cellSort: { key: 'prob_logistic', dir: 'desc' },
      cellFilter: '', cellEvent: 'all', cellLabel: 'all', cellOutcome: 'all',
      tableSort: { key: 'date', dir: 'desc' }, tableFilter: '', tableGate: 'all'
    },
    rec: {
      window: 'all', zoom: null, hiddenEcho: {}, pinnedEcho: null,
      hiddenFrames: {}, hiddenCells: {}, tableSort: { key: 'date', dir: 'desc' }, tableFilter: ''
    },
    it: {
      model: null, period: null, lead: 30, hiddenSkill: {}, hiddenMse: {}, zoom: null,
      pinnedSkill: null, pinnedMse: null, dayFilter: '', dayScope: 'period',
      pinnedTile: null, _tiles: null, _tilesRef: null, _mapCenters: null, _caseCenters: null
    }
  };

  /* ------------------------------------------------------------------ */
  /* small utilities for sorting/filtering                              */
  /* ------------------------------------------------------------------ */
  function cmpVals(a, b) {
    if (a == null && b == null) return 0;
    if (a == null) return 1;
    if (b == null) return -1;
    if (typeof a === 'number' && typeof b === 'number') return a - b;
    return String(a).localeCompare(String(b), 'it');
  }
  function sortBy(rows, sort, getters) {
    var g = getters[sort.key] || function (r) { return r[sort.key]; };
    return rows.slice().sort(function (a, b) {
      var c = cmpVals(g(a), g(b));
      return sort.dir === 'asc' ? c : -c;
    });
  }
  function sortHeader(label, key, sort, extraClass) {
    var active = sort.key === key;
    var dir = active ? sort.dir : null;
    var aria = active ? (dir === 'asc' ? 'ascending' : 'descending') : 'none';
    var arrow = active ? (dir === 'asc' ? '▲' : '▼') : '↕';
    return '<th scope="col" aria-sort="' + aria + '"' + (extraClass ? ' class="' + extraClass + '"' : '') + '><button type="button" class="th-sort" data-key="' + esc(key) + '">' + esc(label) + ' <span class="arrow" aria-hidden="true">' + arrow + '</span></button></th>';
  }
  function attachSort(container, sortObj, rerender) {
    if (!container || container.__sortBound) return;
    container.__sortBound = true;
    container.addEventListener('click', function (ev) {
      var btn = ev.target.closest ? ev.target.closest('.th-sort') : null;
      if (!btn) return;
      var key = btn.getAttribute('data-key');
      if (sortObj.key === key) sortObj.dir = sortObj.dir === 'asc' ? 'desc' : 'asc';
      else { sortObj.key = key; sortObj.dir = 'desc'; }
      rerender();
    });
  }
  function filterByWindow(points, win) {
    if (!points || !points.length || !win || win === 'all') return (points || []).slice();
    var days = win === '7d' ? 7 : (win === '30d' ? 30 : null);
    if (!days) return points.slice();
    var times = points.map(function (p) { var d = parseDate(p.date); return d ? d.getTime() : NaN; }).filter(isFinite);
    if (!times.length) return points.slice();
    var maxT = Math.max.apply(null, times);
    var cutoff = maxT - (days - 1) * 86400000;
    return points.filter(function (p) { var d = parseDate(p.date); return d && d.getTime() >= cutoff; });
  }
  function filterByHours(points, win) {
    if (!points || !points.length || !win || win === 'all') return (points || []).slice();
    var hours = win === '6h' ? 6 : (win === '24h' ? 24 : null);
    if (!hours) return points.slice();
    var times = points.map(function (p) { var d = parseDate(p.date); return d ? d.getTime() : NaN; }).filter(isFinite);
    if (!times.length) return points.slice();
    var maxT = Math.max.apply(null, times);
    var cutoff = maxT - hours * 3600000;
    return points.filter(function (p) { var d = parseDate(p.date); return d && d.getTime() >= cutoff; });
  }

  /* ------------------------------------------------------------------ */
  /* SVG helpers                                                        */
  /* ------------------------------------------------------------------ */
  var SVGNS = 'http://www.w3.org/2000/svg';
  function svgEl(tag, attrs, text) {
    var el = document.createElementNS(SVGNS, tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { if (attrs[k] != null) el.setAttribute(k, attrs[k]); });
    if (text != null) el.textContent = text;
    return el;
  }
  function niceMax(v) {
    if (!isNum(v) || v <= 0) return 1;
    var p = Math.pow(10, Math.floor(Math.log(v) / Math.LN10));
    var n = v / p;
    var m = n <= 1 ? 1 : (n <= 2 ? 2 : (n <= 5 ? 5 : 10));
    return m * p;
  }
  function renderLegend(el, series, hidden, onToggle) {
    if (!el) return;
    el.innerHTML = '';
    series.forEach(function (s) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'leg-btn';
      b.setAttribute('aria-pressed', hidden[s.key] ? 'false' : 'true');
      b.setAttribute('data-series', s.key);
      b.innerHTML = '<span class="sw' + (s.dash ? ' dash' : '') + '" style="' + (s.dash ? 'color:' + s.color : 'background:' + s.color) + '"></span>' + esc(s.label);
      b.addEventListener('click', function () { onToggle(s.key); });
      el.appendChild(b);
    });
  }

  /* ------------------------------------------------------------------ */
  /* generic line chart: hover tooltip, pin, legend, drag zoom, keyboard */
  /* ------------------------------------------------------------------ */
  function renderLineChart(box, cfg) {
    if (!box) return;
    box.innerHTML = '';
    box.onkeydown = null; box.onfocus = null; box.onblur = null;
    var points = cfg.points || [];
    var series = cfg.series || [];
    var hidden = cfg.hidden || {};
    if (!points.length || !series.length) {
      box.innerHTML = emptyHtml(cfg.emptyText || 'Nessun dato disponibile.');
      box.setAttribute('aria-label', cfg.ariaLabel || 'Grafico senza dati');
      return;
    }
    var nAll = points.length;
    var zoom = cfg.zoom && cfg.zoom.length === 2 ? [Math.max(0, Math.min(nAll - 1, cfg.zoom[0])), Math.max(0, Math.min(nAll - 1, cfg.zoom[1]))] : null;
    if (zoom && zoom[1] <= zoom[0]) zoom = null;
    var i0 = zoom ? zoom[0] : 0, i1 = zoom ? zoom[1] : nAll - 1;
    var visibleIdx = [];
    for (var ii = i0; ii <= i1; ii++) visibleIdx.push(ii);
    var visLen = visibleIdx.length;
    var visSeries = series.filter(function (s) { return !hidden[s.key]; });
    if (!visSeries.length) {
      box.innerHTML = emptyHtml('Tutte le serie sono nascoste: riattivale dalla legenda.');
      box.setAttribute('aria-label', cfg.ariaLabel || 'Grafico');
      return;
    }
    var W = Math.max(260, Math.floor(box.clientWidth || (box.parentElement && box.parentElement.clientWidth) || 320));
    var H = W < 430 ? 250 : 300;
    var m = { l: W < 430 ? 42 : 52, r: 14, t: 16, b: 36 };
    var pw = Math.max(40, W - m.l - m.r), ph = Math.max(40, H - m.t - m.b);

    var vals = [];
    visibleIdx.forEach(function (idx) {
      visSeries.forEach(function (s) { var v = s.get(points[idx]); if (isNum(v)) vals.push(v); });
    });
    if (!vals.length) {
      box.innerHTML = emptyHtml('Nessun valore numerico per le serie visibili.');
      return;
    }
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    if (cfg.includeZero !== false) { lo = Math.min(0, lo); hi = Math.max(0, hi); }
    if (lo === hi) { hi = lo + 1; }
    var pad = (hi - lo) * 0.08;
    hi += pad; if (cfg.includeZero === false) lo -= pad; else if (lo < 0) lo -= pad;
    var yMin = lo, yMax = hi;
    function xPos(j) { return visLen === 1 ? m.l + pw / 2 : m.l + (j / (visLen - 1)) * pw; }
    function yPos(v) { return m.t + ph - ((v - yMin) / (yMax - yMin)) * ph; }

    var svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'presentation', 'aria-hidden': 'true' });
    // grid + y ticks
    var ticks = 4;
    for (var t = 0; t <= ticks; t++) {
      var tv = yMin + (yMax - yMin) * (t / ticks);
      var yy = yPos(tv);
      svg.appendChild(svgEl('line', { x1: m.l, y1: yy, x2: m.l + pw, y2: yy, stroke: t === 0 ? '#33456b' : '#1e2b47', 'stroke-width': 1 }));
      svg.appendChild(svgEl('text', { x: m.l - 6, y: yy + 3.5, 'text-anchor': 'end', class: 'tick-label' }, cfg.yTickFmt ? cfg.yTickFmt(tv) : fmtNum(tv, 1)));
    }
    if (yMin < 0 && yMax > 0) {
      svg.appendChild(svgEl('line', { x1: m.l, y1: yPos(0), x2: m.l + pw, y2: yPos(0), stroke: '#5b6b8c', 'stroke-width': 1, 'stroke-dasharray': '4 4' }));
    }
    // x ticks
    var maxX = W < 430 ? 4 : 6;
    var tickIdx = [];
    if (visLen <= maxX) { for (var a = 0; a < visLen; a++) tickIdx.push(a); }
    else {
      for (var b = 0; b < maxX; b++) {
        var jj = Math.round(b * (visLen - 1) / (maxX - 1));
        if (tickIdx.indexOf(jj) < 0) tickIdx.push(jj);
      }
    }
    tickIdx.forEach(function (j) {
      var px = xPos(j), idx = visibleIdx[j];
      svg.appendChild(svgEl('line', { x1: px, y1: m.t + ph, x2: px, y2: m.t + ph + 4, stroke: '#33456b', 'stroke-width': 1 }));
      svg.appendChild(svgEl('text', { x: px, y: m.t + ph + 17, 'text-anchor': 'middle', class: 'tick-label' }, cfg.xLabel ? cfg.xLabel(points[idx]) : String(points[idx].date || '')));
    });
    // series
    visSeries.forEach(function (s) {
      var coords = [];
      visibleIdx.forEach(function (idx, j) {
        var v = s.get(points[idx]);
        if (isNum(v)) coords.push([xPos(j), yPos(v), idx]);
      });
      if (!coords.length) return;
      if (coords.length > 1) {
        svg.appendChild(svgEl('polyline', {
          points: coords.map(function (c) { return c[0].toFixed(1) + ',' + c[1].toFixed(1); }).join(' '),
          fill: 'none', stroke: s.color, 'stroke-width': 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
          'stroke-dasharray': s.dash ? '5 4' : null
        }));
      }
      coords.forEach(function (c) {
        svg.appendChild(svgEl('circle', { cx: c[0], cy: c[1], r: visLen === 1 ? 5 : 3, fill: s.color, stroke: '#0b1020', 'stroke-width': 1.2 }));
        if (visLen === 1 && cfg.showSingleLabel !== false) {
          svg.appendChild(svgEl('text', { x: c[0], y: Math.max(12, c[1] - 10), 'text-anchor': 'middle', class: 'series-label' }, s.fmt(s.get(points[c[2]]))));
        }
      });
    });
    // hover / pinned markers
    var hoverLine = svgEl('line', { x1: 0, y1: m.t, x2: 0, y2: m.t + ph, stroke: '#e7eefc', 'stroke-width': 1, 'stroke-dasharray': '3 3', opacity: 0 });
    svg.appendChild(hoverLine);
    var pinLine = svgEl('line', { x1: 0, y1: m.t, x2: 0, y2: m.t + ph, stroke: '#5eead4', 'stroke-width': 1.4, 'stroke-dasharray': '5 4', opacity: 0 });
    svg.appendChild(pinLine);
    var brush = svgEl('rect', { x: 0, y: m.t, width: 0, height: ph, fill: 'rgba(94,234,212,.16)', stroke: '#5eead4', 'stroke-width': 1, opacity: 0, 'pointer-events': 'none' });
    svg.appendChild(brush);
    var overlay = svgEl('rect', { x: m.l, y: m.t, width: pw, height: ph, fill: 'transparent', style: 'cursor:crosshair' });
    svg.appendChild(overlay);
    box.appendChild(svg);
    var tip = document.createElement('div');
    tip.className = 'chart-tip';
    tip.setAttribute('role', 'status');
    tip.setAttribute('aria-live', 'polite');
    box.appendChild(tip);

    function xFromClient(clientX) {
      var r = svg.getBoundingClientRect();
      return (clientX - r.left) * (W / Math.max(1, r.width));
    }
    function jFromClient(clientX) {
      var x = xFromClient(clientX);
      if (visLen === 1) return 0;
      return Math.max(0, Math.min(visLen - 1, Math.round((x - m.l) / pw * (visLen - 1))));
    }
    function tipHtml(idx) {
      var title = cfg.xTitle ? cfg.xTitle(points[idx]) : String(points[idx].date || '');
      var rows = visSeries.map(function (s) {
        var v = s.get(points[idx]);
        return '<div class="tt-row"><span class="sw" style="background:' + s.color + '"></span><span>' + esc(s.label) + '</span><b>' + esc(isNum(v) ? s.fmt(v) : 'n.d.') + '</b></div>';
      }).join('');
      var extra = cfg.tipExtra ? cfg.tipExtra(points[idx]) : '';
      return '<div class="tt-title">' + esc(title) + '</div>' + rows + (extra ? '<div class="tt-note">' + extra + '</div>' : '');
    }
    function showTip(idx, pinned) {
      if (idx == null || visibleIdx.indexOf(idx) < 0) return;
      var j = visibleIdx.indexOf(idx), px = xPos(j);
      tip.innerHTML = tipHtml(idx);
      tip.classList.add('show');
      tip.classList.toggle('pinned', !!pinned);
      hoverLine.setAttribute('x1', px); hoverLine.setAttribute('x2', px); hoverLine.setAttribute('opacity', 0.55);
      if (pinned) { pinLine.setAttribute('x1', px); pinLine.setAttribute('x2', px); pinLine.setAttribute('opacity', 0.9); }
      else { pinLine.setAttribute('opacity', 0); }
      var tw = tip.offsetWidth || 180;
      var left = px + 12;
      if (left + tw > W - 6) left = px - tw - 12;
      left = Math.max(4, Math.min(W - tw - 4, left));
      tip.style.left = left + 'px';
      tip.style.top = '8px';
      var txt = (cfg.xTitle ? cfg.xTitle(points[idx]) : String(points[idx].date || '')) + ': ' + visSeries.map(function (s) { var v = s.get(points[idx]); return s.label + ' ' + (isNum(v) ? s.fmt(v) : 'n.d.'); }).join(', ');
      box.setAttribute('aria-label', (cfg.ariaLabel || 'Grafico') + '. ' + txt);
    }
    function hideTip() {
      tip.classList.remove('show', 'pinned');
      hoverLine.setAttribute('opacity', 0);
      if (!(cfg.pinnedIdx != null && visibleIdx.indexOf(cfg.pinnedIdx) >= 0)) pinLine.setAttribute('opacity', 0);
    }
    function showPinned() {
      if (cfg.pinnedIdx != null && visibleIdx.indexOf(cfg.pinnedIdx) >= 0) showTip(cfg.pinnedIdx, true);
      else { pinLine.setAttribute('opacity', 0); tip.classList.remove('show', 'pinned'); hoverLine.setAttribute('opacity', 0); }
    }

    var dragging = false, moved = false, startX = 0, startJ = 0, activeIdx = null;
    overlay.addEventListener('pointerdown', function (e) {
      if (e.button != null && e.button !== 0) return;
      dragging = true; moved = false; startX = e.clientX; startJ = jFromClient(e.clientX);
      try { overlay.setPointerCapture(e.pointerId); } catch (err) {}
      e.preventDefault();
    });
    overlay.addEventListener('pointermove', function (e) {
      var j = jFromClient(e.clientX);
      if (dragging) {
        if (Math.abs(e.clientX - startX) > 8) moved = true;
        if (moved) {
          var j2 = j, a = Math.min(startJ, j2), b = Math.max(startJ, j2);
          var xa = xPos(a), xb = xPos(b);
          brush.setAttribute('x', xa); brush.setAttribute('width', Math.max(1, xb - xa)); brush.setAttribute('opacity', 1);
          tip.classList.remove('show');
          return;
        }
      }
      activeIdx = visibleIdx[j];
      showTip(activeIdx, false);
    });
    overlay.addEventListener('pointerup', function (e) {
      if (!dragging) return;
      dragging = false;
      try { overlay.releasePointerCapture(e.pointerId); } catch (err) {}
      brush.setAttribute('opacity', 0);
      if (moved) {
        var j1 = startJ, j2 = jFromClient(e.clientX);
        var lo2 = Math.min(j1, j2), hi2 = Math.max(j1, j2);
        if (hi2 - lo2 >= 1) {
          if (cfg.onZoom) cfg.onZoom([visibleIdx[lo2], visibleIdx[hi2]]);
          return;
        }
      }
      var idx = visibleIdx[jFromClient(e.clientX)];
      if (cfg.onPin) cfg.onPin(cfg.pinnedIdx === idx ? null : idx);
    });
    overlay.addEventListener('pointercancel', function () { dragging = false; brush.setAttribute('opacity', 0); });
    overlay.addEventListener('pointerleave', function () {
      if (dragging) return;
      if (cfg.pinnedIdx != null && visibleIdx.indexOf(cfg.pinnedIdx) >= 0) showTip(cfg.pinnedIdx, true);
      else hideTip();
    });

    box.onfocus = function () {
      if (cfg.pinnedIdx != null && visibleIdx.indexOf(cfg.pinnedIdx) >= 0) showTip(cfg.pinnedIdx, true);
      else { activeIdx = visibleIdx[Math.floor(visibleIdx.length / 2)]; showTip(activeIdx, false); }
    };
    box.onblur = function () { showPinned(); };
    box.onkeydown = function (e) {
      var cur = (activeIdx != null && visibleIdx.indexOf(activeIdx) >= 0) ? activeIdx : ((cfg.pinnedIdx != null && visibleIdx.indexOf(cfg.pinnedIdx) >= 0) ? cfg.pinnedIdx : visibleIdx[Math.floor(visibleIdx.length / 2)]);
      var pos = visibleIdx.indexOf(cur), handled = true;
      if (e.key === 'ArrowLeft') { activeIdx = visibleIdx[Math.max(0, pos - 1)]; showTip(activeIdx, false); }
      else if (e.key === 'ArrowRight') { activeIdx = visibleIdx[Math.min(visibleIdx.length - 1, pos + 1)]; showTip(activeIdx, false); }
      else if (e.key === 'Home') { activeIdx = visibleIdx[0]; showTip(activeIdx, false); }
      else if (e.key === 'End') { activeIdx = visibleIdx[visibleIdx.length - 1]; showTip(activeIdx, false); }
      else if (e.key === 'Enter' || e.key === ' ') { if (cfg.onPin) cfg.onPin(cfg.pinnedIdx === cur ? null : cur); }
      else if (e.key === 'Escape') { if (cfg.pinnedIdx != null && cfg.onPin) cfg.onPin(null); else if (zoom && cfg.onZoom) cfg.onZoom(null); }
      else handled = false;
      if (handled) e.preventDefault();
    };
    showPinned();
  }

  /* ------------------------------------------------------------------ */
  /* generic grouped bar chart: hover tooltip, pin, keyboard            */
  /* ------------------------------------------------------------------ */
  function renderBars(box, cfg) {
    if (!box) return;
    box.innerHTML = '';
    box.onkeydown = null; box.onfocus = null; box.onblur = null;
    var groups = cfg.groups || [], series = cfg.series || [], hidden = cfg.hidden || {};
    var visSeries = series.filter(function (s) { return !hidden[s.key]; });
    if (!groups.length || !series.length) {
      box.innerHTML = emptyHtml(cfg.emptyText || 'Nessun dato disponibile.');
      box.setAttribute('aria-label', cfg.ariaLabel || 'Grafico senza dati');
      return;
    }
    if (!visSeries.length) {
      box.innerHTML = emptyHtml('Tutte le serie sono nascoste: riattivale dalla legenda.');
      box.setAttribute('aria-label', cfg.ariaLabel || 'Grafico');
      return;
    }
    var W = Math.max(260, Math.floor(box.clientWidth || (box.parentElement && box.parentElement.clientWidth) || 320));
    var H = cfg.height || (W < 430 ? 240 : 270);
    var m = { l: W < 430 ? 40 : 48, r: 12, t: 22, b: 40 };
    var pw = Math.max(40, W - m.l - m.r), ph = Math.max(40, H - m.t - m.b);
    var maxV = 0, minV = 0;
    groups.forEach(function (g) {
      visSeries.forEach(function (s) {
        var v = g.values ? g.values[s.key] : null;
        if (isNum(v)) { if (v > maxV) maxV = v; if (v < minV) minV = v; }
      });
    });
    if (maxV === 0 && minV === 0) maxV = 1;
    var yMax = cfg.yMax != null ? cfg.yMax : niceMax(maxV * 1.12);
    var yMin = cfg.yMin != null ? cfg.yMin : (minV < 0 ? -niceMax(-minV * 1.12) : 0);
    function yPos(v) { return m.t + ph - ((v - yMin) / (yMax - yMin)) * ph; }
    var svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'presentation', 'aria-hidden': 'true' });
    for (var t = 0; t <= 4; t++) {
      var tv = yMin + (yMax - yMin) * (t / 4), yy = yPos(tv);
      svg.appendChild(svgEl('line', { x1: m.l, y1: yy, x2: m.l + pw, y2: yy, stroke: t === 0 ? '#33456b' : '#1e2b47', 'stroke-width': 1 }));
      svg.appendChild(svgEl('text', { x: m.l - 6, y: yy + 3.5, 'text-anchor': 'end', class: 'tick-label' }, cfg.yTickFmt ? cfg.yTickFmt(tv) : fmtNum(tv, 1)));
    }
    if (yMin < 0 && yMax > 0) svg.appendChild(svgEl('line', { x1: m.l, y1: yPos(0), x2: m.l + pw, y2: yPos(0), stroke: '#5b6b8c', 'stroke-width': 1 }));
    var band = pw / groups.length;
    var inner = band * 0.72, bw = Math.max(5, Math.min(44, inner / visSeries.length));
    var bars = [];
    groups.forEach(function (g, gi) {
      var cx = m.l + band * (gi + 0.5);
      var start = cx - (bw * visSeries.length) / 2;
      visSeries.forEach(function (s, si) {
        var v = g.values ? g.values[s.key] : null;
        if (!isNum(v)) return;
        var x = start + si * bw + Math.max(1, bw * 0.06) / 2;
        var w = Math.max(3, bw - Math.max(1, bw * 0.06));
        var y0 = yPos(Math.max(0, v)), y1 = yPos(Math.min(0, v));
        var h = Math.max(1, Math.abs(y1 - y0));
        var top = Math.min(y0, y1);
        var rect = svgEl('rect', { x: x, y: top, width: w, height: h, rx: Math.min(3, w / 2), fill: s.color, opacity: 0.9 });
        svg.appendChild(rect);
        if (cfg.showValues !== false && bw >= 13) {
          svg.appendChild(svgEl('text', { x: x + w / 2, y: Math.max(11, top - 4), 'text-anchor': 'middle', class: 'series-label' }, cfg.valueFmt ? cfg.valueFmt(v) : fmtNum(v, 2)));
        }
        bars.push({ g: gi, s: s, v: v, x: x, y: top, w: w, h: h, cx: x + w / 2, group: g });
      });
      svg.appendChild(svgEl('text', { x: cx, y: m.t + ph + 18, 'text-anchor': 'middle', class: 'tick-label' }, g.label));
    });
    var hit = svgEl('rect', { x: m.l, y: m.t, width: pw, height: ph, fill: 'transparent', style: 'cursor:pointer' });
    svg.appendChild(hit);
    var highlight = svgEl('rect', { x: 0, y: 0, width: 0, height: 0, fill: 'none', stroke: '#e7eefc', 'stroke-width': 1.6, rx: 3, opacity: 0, 'pointer-events': 'none' });
    svg.appendChild(highlight);
    box.appendChild(svg);
    var tip = document.createElement('div');
    tip.className = 'chart-tip'; tip.setAttribute('role', 'status'); tip.setAttribute('aria-live', 'polite');
    box.appendChild(tip);

    function tipHtml(bar) {
      var extra = bar.group.tip ? '<div class="tt-note">' + bar.group.tip + '</div>' : '';
      return '<div class="tt-title">' + esc(bar.group.title || bar.group.label) + '</div><div class="tt-row"><span class="sw" style="background:' + bar.s.color + '"></span><span>' + esc(bar.s.label) + '</span><b>' + esc(cfg.tooltipFmt ? cfg.tooltipFmt(bar.v) : (cfg.valueFmt ? cfg.valueFmt(bar.v) : fmtNum(bar.v, 2))) + '</b></div>' + extra;
    }
    function placeTip(bar, pinned) {
      if (!bar) return;
      tip.innerHTML = tipHtml(bar);
      tip.classList.add('show'); tip.classList.toggle('pinned', !!pinned);
      highlight.setAttribute('x', bar.x - 2); highlight.setAttribute('y', bar.y - 2);
      highlight.setAttribute('width', bar.w + 4); highlight.setAttribute('height', bar.h + 4); highlight.setAttribute('opacity', pinned ? 1 : 0.7);
      var tw = tip.offsetWidth || 180;
      var left = bar.cx + 10; if (left + tw > W - 6) left = bar.cx - tw - 10;
      left = Math.max(4, Math.min(W - tw - 4, left));
      tip.style.left = left + 'px'; tip.style.top = '6px';
      box.setAttribute('aria-label', (cfg.ariaLabel || 'Grafico') + '. ' + (bar.group.title || bar.group.label) + ', ' + bar.s.label + ' ' + (cfg.tooltipFmt ? cfg.tooltipFmt(bar.v) : fmtNum(bar.v, 2)));
    }
    function hideTip() { tip.classList.remove('show', 'pinned'); highlight.setAttribute('opacity', 0); }
    var active = null, pinned = null;
    function barFromClient(clientX) {
      var r = svg.getBoundingClientRect();
      var x = (clientX - r.left) * (W / Math.max(1, r.width));
      var best = null, bd = 1e9;
      bars.forEach(function (b) { var d = Math.abs(x - b.cx); if (d < bd) { bd = d; best = b; } });
      return best;
    }
    hit.addEventListener('pointermove', function (e) { active = barFromClient(e.clientX); if (active) placeTip(active, false); });
    hit.addEventListener('pointerleave', function () { if (pinned) placeTip(pinned, true); else hideTip(); });
    hit.addEventListener('click', function (e) {
      var b = barFromClient(e.clientX);
      if (!b) return;
      if (pinned && pinned.g === b.g && pinned.s.key === b.s.key) { pinned = null; hideTip(); }
      else { pinned = b; placeTip(b, true); }
    });
    box.onfocus = function () { if (pinned) placeTip(pinned, true); else if (bars.length) { active = bars[0]; placeTip(active, false); } };
    box.onblur = function () { if (pinned) placeTip(pinned, true); else hideTip(); };
    box.onkeydown = function (e) {
      var cur = pinned || active || bars[0];
      if (!cur) return;
      var idx = bars.indexOf(cur), handled = true;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { active = bars[(idx + 1) % bars.length]; placeTip(active, false); }
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { active = bars[(idx - 1 + bars.length) % bars.length]; placeTip(active, false); }
      else if (e.key === 'Enter' || e.key === ' ') { pinned = (pinned && pinned === cur) ? null : cur; if (pinned) placeTip(pinned, true); else hideTip(); }
      else if (e.key === 'Escape') { pinned = null; hideTip(); }
      else handled = false;
      if (handled) e.preventDefault();
    };
    if (pinned) placeTip(pinned, true);
  }

  /* ------------------------------------------------------------------ */
  /* continuous learning cycle (Engine A)                               */
  /* ------------------------------------------------------------------ */
  function continuousData() {
    return (DATA.summary && DATA.summary.continuous) || DATA.continuous || {};
  }
  function continuousLine() {
    var c = continuousData();
    if (!c.available) return '';
    var cand = c.latest_candidate || {}, tn = c.train_nowcast || {};
    var when = cand.created_at || tn.last_run_at;
    if (!when && !tn.error) return '';
    var s = when ? ('Ciclo continuo: ultimo train A ' + esc(fmtDt(when))) : 'Ciclo continuo';
    var bits = [];
    if (cand.decision) bits.push(esc(cand.decision) + (cand.decision_reason ? ' (' + esc(cand.decision_reason) + ')' : ''));
    if (isNum(cand.candidate_skill)) bits.push('skill ' + esc(fmtPct(cand.candidate_skill, 2, true)));
    if (cand.model_version) bits.push('<code>' + esc(cand.model_version) + '</code>');
    if (bits.length) s += ' (' + bits.join(', ') + ')';
    if (tn.error) s += '<span class="stack small muted">errore: ' + esc(tn.error) + '</span>';
    return s;
  }
  function renderContinuous() {
    var box = $('#a-continuous');
    if (!box) return;
    var c = continuousData();
    if (!c.available) {
      box.innerHTML = emptyHtml('Nessun dato del ciclo continuo (metrics/continuous/ assente).');
      return;
    }
    var cand = c.latest_candidate || {}, tn = c.train_nowcast || {}, cyc = c.last_cycle || {}, sh = c.shadow || {}, ch = c.champion || {};
    var rows = [];
    rows.push(['Ultimo ciclo', (cyc.generated_at ? esc(fmtDt(cyc.generated_at)) : 'n.d.') +
      (cyc.run_id ? ' · <code>' + esc(cyc.run_id) + '</code>' : '') +
      (cyc.status ? ' · ' + esc(cyc.status) : '') +
      (isNum(cyc.elapsed_s) ? ' · ' + esc(fmtNum(cyc.elapsed_s, 2)) + ' s' : '')]);
    rows.push(['Ultimo train A', (tn.last_run_at ? esc(fmtDt(tn.last_run_at)) : 'n.d.') +
      (tn.last_status ? ' · ' + esc(tn.last_status) : '') +
      (tn.version ? ' · <code>' + esc(tn.version) + '</code>' : '') +
      (tn.decision ? ' · decisione ' + esc(tn.decision) : '') +
      (tn.error ? '<span class="stack small muted">errore: ' + esc(tn.error) + '</span>' : '')]);
    if (cand.model_version) {
      rows.push(['Ultimo candidato', '<code>' + esc(cand.model_version) + '</code> · ' + esc(fmtDt(cand.created_at)) +
        (cand.status ? ' · ' + esc(cand.status) : '') + ' · active: ' + (cand.active ? 'true' : 'false') +
        ' · promoted: ' + (cand.promoted ? 'true' : 'false')]);
      var decTxt = esc(cand.decision || 'n.d.') + (cand.decision_reason ? ' (' + esc(cand.decision_reason) + ')' : '');
      if (cand.decision_reasons && cand.decision_reasons.length) decTxt += '<span class="stack small muted">' + esc(cand.decision_reasons.join(', ')) + '</span>';
      decTxt += '<span class="stack small muted">champion sperimentale: ' + (cand.selected_as_experimental_champion ? 'sì' : 'no') +
        ' · guard validation: ' + (cand.validation_guard_passed === true ? 'superato' : (cand.validation_guard_passed === false ? 'non superato' : 'n.d.')) + '</span>';
      rows.push(['Decisione', decTxt]);
      var valTxt = 'skill ' + (isNum(cand.candidate_skill) ? esc(fmtPct(cand.candidate_skill, 2, true)) : 'n.d.') +
        ' vs champion ' + (isNum(cand.current_skill) ? esc(fmtPct(cand.current_skill, 2, true)) : 'n.d.');
      if (isNum(cand.candidate_mse)) valTxt += '<span class="stack small muted">MSE ' + esc(fmtNum(cand.candidate_mse, 2)) + ' vs champion ' +
        esc(fmtNum(cand.current_mse, 2)) + ' q² · Δ ' + esc(fmtNum(cand.delta_mse_candidate_minus_current, 2, true)) +
        (isNum(cand.relative_delta) ? ' (' + esc(fmtNum(cand.relative_delta * 100, 2, true)) + '%)' : '') + '</span>';
      if (cand.ci95_current_minus_candidate) valTxt += '<span class="stack small muted">IC95 ΔMSE (champion−candidato) [' +
        esc(fmtNum(cand.ci95_current_minus_candidate[0], 2)) + '; ' + esc(fmtNum(cand.ci95_current_minus_candidate[1], 2)) + '] q²</span>';
      if (cand.n_leads_usable != null) valTxt += '<span class="stack small muted">' + esc(fmtInt(cand.n_leads_usable)) + ' lead utilizzabili · validazione congelata n=' +
        esc(fmtInt(cand.n_validation)) + ' campioni</span>';
      rows.push(['Validazione (congelata)', valTxt]);
      var trTxt = '';
      if (cand.epochs != null) trTxt += esc(fmtInt(cand.epochs)) + ' epoche';
      if (isNum(cand.lr)) trTxt += ' · lr ' + esc(fmtNum(cand.lr, 4));
      if (cand.batch_size != null) trTxt += ' · batch ' + esc(fmtInt(cand.batch_size));
      if (cand.n_params != null) trTxt += ' · ' + esc(fmtInt(cand.n_params)) + ' parametri';
      if (cand.n_train_combined != null) trTxt += '<span class="stack small muted">training combinato: ' + esc(fmtInt(cand.n_train_combined)) +
        ' campioni / ' + esc(fmtInt(cand.n_train_days)) + ' giorni (recenti ' + esc(fmtInt(cand.n_recent_samples)) +
        ' + replay ' + esc(fmtInt(cand.n_replay_samples)) + ')</span>';
      if (isNum(cand.loss_first)) trTxt += '<span class="stack small muted">loss q²: ' + esc(fmtNum(cand.loss_first, 2)) + ' → ' + esc(fmtNum(cand.loss_last, 2)) + '</span>';
      rows.push(['Training', trTxt || 'n.d.']);
      if (cand.test_evaluated) {
        rows.push(['Test congelato (solo diagnostica)', 'ΔMSE candidato−champion ' + (isNum(cand.test_delta_mse) ? esc(fmtNum(cand.test_delta_mse, 2, true)) : 'n.d.') +
          ' q² · mai usato per la decisione']);
      }
    }
    if (ch.version) {
      rows.push(['Champion sperimentale (warm start)', '<code>' + esc(ch.version) + '</code>' + (ch.source ? ' · ' + esc(ch.source) : '') +
        (ch.selected_at ? ' · selezionato ' + esc(fmtDt(ch.selected_at)) : '')]);
    }
    if (sh.counts && sh.counts.predictions_total != null) {
      var shTxt = esc(fmtInt(sh.counts.verified_total)) + ' verificate / ' + esc(fmtInt(sh.counts.predictions_total)) + ' previsioni · ' +
        esc(fmtInt(sh.counts.pending_total)) + ' pending';
      if (isNum(sh.skill_vs_persistence)) shTxt += ' · skill vs persistenza ' + esc(fmtPct(sh.skill_vs_persistence, 2, true)) +
        (isNum(sh.mse_model_mean_q2) ? ' (MSE ' + esc(fmtNum(sh.mse_model_mean_q2, 2)) + ' vs ' + esc(fmtNum(sh.mse_persistence_mean_q2, 2)) + ' q²)' : '');
      if (sh.n_distinct_issues != null) shTxt += ' · ' + esc(fmtInt(sh.n_distinct_issues)) + ' issue distinte';
      rows.push(['LIVE_SHADOW (sola lettura)', shTxt]);
    }
    box.innerHTML = kv(rows);
  }

  /* ------------------------------------------------------------------ */
  /* status cards + overview                                            */
  /* ------------------------------------------------------------------ */
  function renderOverview() {
    var cardsEl = $('#status-cards');
    if (!cardsEl) return;
    var aSum = (DATA.summary && DATA.summary.nowcast_ml) || {};
    var bSum = (DATA.summary && DATA.summary.structure_ml) || {};
    var rec = (DATA.summary && DATA.summary.recorder) || {};
    var a = aSum.latest || {}, b = bSum.latest || {};
    var seed = rec.seed || {}, stateInfo = rec.state || {};
    var cards = [];

    if (aSum.available && a.model_version) {
      var valTxt = fmtInt(a.val_n) + ' patch · ' + fmtInt(a.val_days) + ' giorni';
      var mseHtml = '<span class="big">' + fmtNum(a.mse_model, 2) + '</span> <span class="muted">vs persistenza</span> ' + fmtNum(a.mse_persist, 2) + ' <span class="muted">(q²)</span>';
      if (isNum(a.delta_ci90_low) || isNum(a.delta_ci90_high)) mseHtml += '<span class="stack small muted">ΔMSE IC90 [' + fmtNum(a.delta_ci90_low, 2) + '; ' + fmtNum(a.delta_ci90_high, 2) + ']</span>';
      var liveTxt = 'n.d.';
      if (isNum(a.live_n)) {
        liveTxt = fmtInt(a.live_n) + ' campioni' + (isNum(a.live_days) ? ' · ' + fmtInt(a.live_days) + ' g' : '') + (isNum(a.live_skill) ? ' · skill ' + fmtPct(a.live_skill) + ' dopo update' : '');
      }
      var gateTxt = a.gate_passed === true ? 'superato — candidato revisionabile, non attivo' : (a.gate_passed === false ? 'non superato' + (a.gate_reasons && a.gate_reasons.length ? '<span class="stack small muted">' + esc(a.gate_reasons.map(function (r) { return GATE_LABELS[r] || r; }).join(', ')) + '</span>' : '') : 'n.d.');
      cards.push('<article class="card"><h3>Motore A · nowcast_ml</h3><div class="badges">' + statusBadge(a.status, a.active) + ' ' + gateBadge(a.gate_passed, a.gate_reasons, a.gate_checks) + '</div>' +
        kv([
          ['Modello', '<code>' + esc(a.model_version) + '</code>'],
          ['Validazione seed', esc(valTxt)],
          ['MSE', mseHtml],
          ['Skill', skillHtml(a.skill) + ' <span class="muted">vs persistenza</span>'],
          ['Live (ultima run)', esc(liveTxt)],
          ['Campioni viewer', aSum.samples_available ? fmtInt(aSum.samples_n) + ' patch reali' : '<span class="muted">n.d. (file samples assente)</span>'],
          ['Ciclo continuo', continuousLine() || '<span class="muted">n.d.</span>'],
          ['Gate', gateTxt]
        ]) + '</article>');
    } else {
      cards.push('<article class="card"><h3>Motore A · nowcast_ml</h3><div class="badges">' + badge('nessun dato', 'neutral') + '</div>' + emptyHtml('Nessuna metrica di nowcast_ml trovata in metrics/ o models/.') + '</article>');
    }

    if (bSum.available && b.model_version) {
      var dataTxt = fmtInt(b.n_cells) + ' celle · ' + fmtInt(b.n_positives) + ' positivi · ' + fmtInt(b.n_events) + ' eventi';
      var aucHtml = '<span class="big">' + fmtNum(b.auc_logistic, 4) + '</span> <span class="muted">logistic vs</span> ' + fmtNum(b.auc_baseline, 4) + ' <span class="muted">baseline max_dbz</span><span class="stack small muted">PR-AUC ' + fmtNum(b.pr_auc_logistic, 4) + ' vs ' + fmtNum(b.pr_auc_baseline, 4) + ' · MLP ROC-AUC ' + fmtNum(b.auc_mlp, 4) + '</span>';
      var gateTxtB = b.gate_passed === true ? 'superato' : (b.gate_passed === false ? 'non superato' + (b.gate_reasons && b.gate_reasons.length ? '<span class="stack small muted">mancano: ' + esc(b.gate_reasons.map(function (r) { return GATE_LABELS[r] || r; }).join(', ')) + '</span>' : '') : 'n.d.');
      cards.push('<article class="card"><h3>Motore B · structure_ml</h3><div class="badges">' + statusBadge(b.state, b.active) + ' ' + gateBadge(b.gate_passed, b.gate_reasons, b.gate_checks) + '</div>' +
        kv([
          ['Modello', '<code>' + esc(b.model_version) + '</code>'],
          ['Dati (seed+recorder)', esc(dataTxt)],
          ['LOEO ROC-AUC', aucHtml],
          ['Probabilità per cella', bSum.predictions_available ? fmtInt(bSum.predictions_n) + ' celle OOF' : '<span class="muted">n.d. (file predictions assente)</span>'],
          ['Gate', gateTxtB],
          ['Teacher', '<code>' + esc(b.teacher_state || 'n.d.') + '</code>']
        ]) + '</article>');
    } else {
      cards.push('<article class="card"><h3>Motore B · structure_ml</h3><div class="badges">' + badge('nessun dato', 'neutral') + '</div>' + emptyHtml('Nessuna metrica di structure_ml trovata in metrics/ o models/.') + '</article>');
    }

    var rvTxt = fmtInt(rec.rv_frames_total) + ' frame · ' + fmtInt(rec.rv_files_total) + ' file · ' + fmtInt(rec.rv_days) + ' giorni';
    var rvRange = (rec.rv_first || rec.rv_last) ? (fmtDt(rec.rv_first) + ' → ' + fmtDt(rec.rv_last)) : 'n.d.';
    cards.push('<article class="card"><h3>Recorder · RainViewer</h3><div class="badges">' + badge('contesto di ricerca', 'neutral') + ' ' + badge('non commerciale', 'neutral') + '</div>' +
      kv([
        ['Archivio', esc(rvTxt)],
        ['Primo → ultimo frame', esc(rvRange)],
        ['Ultimo aggiornamento', esc(fmtDt(rec.rv_last))],
        ['Attribuzione', '<a href="' + esc((DATA.links && DATA.links.rainviewer) || 'https://www.rainviewer.com/') + '" rel="noopener">Weather data by RainViewer</a>']
      ]) + '</article>');

    var seedTxt = 'n.d.';
    if (seed.n_cells) {
      var sdays = seed.days || [];
      var dtxt = sdays.length >= 2 ? ' (' + shortDate(sdays[0]) + '–' + shortDate(sdays[sdays.length - 1]) + ')' : (sdays.length === 1 ? ' (' + shortDate(sdays[0]) + ')' : '');
      seedTxt = fmtInt(seed.n_cells) + ' celle · ' + fmtInt(seed.n_positives) + ' positivi · ' + fmtInt(seed.n_events) + ' eventi' + dtxt;
    }
    cards.push('<article class="card"><h3>Recorder · DWD</h3><div class="badges">' + badge('recorder DWD', 'neutral') + ' ' + badge('ORD 24 h: non implementato', 'warn') + '</div>' +
      kv([
        ['Ultimo XML meso', '<code>' + esc(stateInfo.last_meso_file || 'n.d.') + '</code> · ' + esc(fmtDt(stateInfo.updated_at))],
        ['Celle da recorder', fmtInt(rec.dwd_recorded_cells) + ' celle · ' + fmtInt(rec.dwd_recorded_positives) + ' positivi · ' + fmtInt((rec.dwd_event_files || []).length) + ' file events'],
        ['Seed statico', esc(seedTxt)],
        ['Teacher', '<code>' + esc(bSum.teacher_state || 'n.d.') + '</code>']
      ]) + '</article>');
    cardsEl.innerHTML = cards.join('');

    var cmp = $('#overview-compare');
    if (!cmp) return;
    var rows = [];
    if (aSum.available && a.model_version) {
      rows.push('<tr><th scope="row">Motore A · nowcast_ml</th><td>Skill vs persistenza: ' + skillHtml(a.skill) + '<span class="stack small muted">MSE ' + fmtNum(a.mse_model, 2) + ' vs persistenza ' + fmtNum(a.mse_persist, 2) + ' q² · n=' + fmtInt(a.val_n) + ' / ' + fmtInt(a.val_days) + ' gg</span></td><td>' + gateBadge(a.gate_passed, a.gate_reasons, a.gate_checks) + '</td><td>' + statusBadge(a.status, a.active) + '</td></tr>');
    }
    if (bSum.available && b.model_version) {
      rows.push('<tr><th scope="row">Motore B · structure_ml</th><td>ROC-AUC logistic ' + fmtNum(b.auc_logistic, 4) + ' vs baseline max_dbz ' + fmtNum(b.auc_baseline, 4) + ' <span class="muted">(Δ ' + fmtNum(b.delta_vs_max_dbz, 4, true) + ')</span><span class="stack small muted">PR-AUC ' + fmtNum(b.pr_auc_logistic, 4) + ' vs ' + fmtNum(b.pr_auc_baseline, 4) + ' · MLP ' + fmtNum(b.auc_mlp, 4) + ' · n=' + fmtInt(b.n_cells) + ' / ' + fmtInt(b.n_positives) + ' positivi</span></td><td>' + gateBadge(b.gate_passed, b.gate_reasons, b.gate_checks) + '</td><td>' + statusBadge(b.state, b.active) + '</td></tr>');
    }
    var gateBoxes = gateBoxesHtml(DATA.gate || {});
    cmp.innerHTML = '<h3>Confronto rapido e gate</h3><p class="small muted">Confronto affiancato dei due motori con baseline e check pre-registrati. Dettagli e grafici nelle schede Motore A / Motore B.</p>' +
      (rows.length ? '<div class="table-wrap"><table class="plain compare-table"><thead><tr><th scope="col">Motore</th><th scope="col">Metrica / baseline</th><th scope="col">Gate</th><th scope="col">Stato</th></tr></thead><tbody>' + rows.join('') + '</tbody></table></div>' : emptyHtml('Nessun confronto disponibile.')) +
      (gateBoxes ? '<div class="gate-checks">' + gateBoxes + '</div>' : '');
  }

  function gateBoxesHtml(gate) {
    var out = [];
    [['nowcast_ml', 'Motore A · nowcast_ml'], ['structure_ml', 'Motore B · structure_ml']].forEach(function (pair) {
      var g = gate && gate[pair[0]];
      if (!g || typeof g !== 'object' || !g.checks) return;
      var items = Object.keys(g.checks).map(function (k) {
        var v = g.checks[k];
        return '<li class="' + (v === true ? 'ok' : (v === false ? 'no' : '')) + '"><span class="mark" aria-hidden="true">' + (v === true ? '✓' : (v === false ? '✗' : '·')) + '</span><span>' + esc(GATE_LABELS[k] || k) + ' <span class="muted">(' + (v === true ? 'superato' : (v === false ? 'non superato' : 'n.d.')) + ')</span></span></li>';
      }).join('');
      out.push('<div class="gate-box"><h4>' + esc(pair[1]) + ' ' + gateBadge(g.passed, g.reasons, g.checks) + '</h4><ul class="gate-list">' + items + '</ul>' + (g.spec ? '<p class="small muted" style="margin:6px 0 0">' + esc(g.spec) + '</p>' : '') + '</div>');
    });
    return out.join('');
  }

  /* ------------------------------------------------------------------ */
  /* Engine A                                                           */
  /* ------------------------------------------------------------------ */
  function nowcastValPoints() {
    var days = (DATA.nowcast_ml && DATA.nowcast_ml.samples && DATA.nowcast_ml.samples.val_days) || [];
    return days.filter(function (d) { return isNum(d.skill_vs_persistence); }).map(function (d) {
      return { date: d.day, skill: d.skill_vs_persistence * 100, mse_model: d.mse_model_q, mse_persist: d.mse_persist_q, n: d.n, n_selected: d.n_selected };
    }).sort(function (a, b) { return String(a.date).localeCompare(String(b.date)); });
  }
  function nowcastRunPoints() {
    var rows = (DATA.nowcast_ml && DATA.nowcast_ml.rows) || [];
    return rows.filter(function (r) { return isNum(r.skill) && r.date !== 'n.d.'; }).map(function (r) {
      return { date: r.date, skill: r.skill * 100, mse_model: r.mse_model, mse_persist: r.mse_persist, n: r.val_n };
    }).sort(function (a, b) { return String(a.date).localeCompare(String(b.date)); });
  }
  function nowcastBasePoints() {
    var val = nowcastValPoints(), runs = nowcastRunPoints();
    if (!state.a.source) state.a.source = val.length ? 'val' : (runs.length ? 'runs' : 'val');
    return state.a.source === 'runs' ? runs : val;
  }
  function initNowcastControls() {
    var sel = $('#a-chart-source');
    if (sel) {
      var val = nowcastValPoints(), runs = nowcastRunPoints();
      var opts = [];
      if (val.length) opts.push('<option value="val">Validazione seed (' + val.length + ' giorni)</option>');
      if (runs.length) opts.push('<option value="runs">Run registrate (' + runs.length + ' giorni)</option>');
      if (!opts.length) opts.push('<option value="">Nessun dato</option>');
      sel.innerHTML = opts.join('');
      if (!state.a.source) state.a.source = val.length ? 'val' : (runs.length ? 'runs' : '');
      sel.value = state.a.source;
      sel.disabled = !opts.length || opts.length === 1 && !val.length && !runs.length;
      sel.onchange = function () { state.a.source = sel.value; state.a.zoom = null; state.a.pinnedSkill = null; state.a.pinnedMse = null; renderNowcastCharts(); };
    }
    $$('[data-a-window]').forEach(function (b) {
      b.addEventListener('click', function () {
        state.a.window = b.getAttribute('data-a-window'); state.a.zoom = null; state.a.pinnedSkill = null; state.a.pinnedMse = null; renderNowcastCharts();
      });
    });
    var rz = $('#a-reset-zoom');
    if (rz) rz.addEventListener('click', function () { state.a.zoom = null; state.a.pinnedSkill = null; state.a.pinnedMse = null; renderNowcastCharts(); });
    var f = $('#a-table-filter');
    if (f) f.addEventListener('input', function () { state.a.tableFilter = f.value; renderNowcastTable(); });
    var g = $('#a-table-gate');
    if (g) g.addEventListener('change', function () { state.a.tableGate = g.value; renderNowcastTable(); });
    attachSort($('#a-table'), state.a.tableSort, renderNowcastTable);
    var daySel = $('#a-sample-day');
    if (daySel) daySel.addEventListener('change', function () { state.a.sampleDay = daySel.value; state.a.sampleIdx = 0; renderSampleViewer(); });
    var sSel = $('#a-sample-select');
    if (sSel) sSel.addEventListener('change', function () { state.a.sampleIdx = parseInt(sSel.value, 10) || 0; renderSampleViewer(); });
    var prev = $('#a-sample-prev'), next = $('#a-sample-next');
    if (prev) prev.addEventListener('click', function () { stepSample(-1); });
    if (next) next.addEventListener('click', function () { stepSample(1); });
  }
  function renderNowcastCharts() {
    var base = nowcastBasePoints();
    var pts = filterByWindow(base, state.a.window);
    var note = $('#a-chart-note');
    $$('[data-a-window]').forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-a-window') === state.a.window ? 'true' : 'false'); });
    var rz = $('#a-reset-zoom'); if (rz) rz.disabled = !state.a.zoom;
    var samples = (DATA.nowcast_ml && DATA.nowcast_ml.samples) || {};
    if (!base.length) {
      if (note) note.textContent = 'Nessun dato giornaliero disponibile per il Motore A.';
      renderLineChart($('#a-chart-skill'), { points: [], series: [], emptyText: 'Nessun dato di skill disponibile.', ariaLabel: 'Skill Motore A' });
      renderLineChart($('#a-chart-mse'), { points: [], series: [], emptyText: 'Nessun dato MSE disponibile.', ariaLabel: 'MSE Motore A' });
      renderLegend($('#a-legend-skill'), [], {}, function () {});
      renderLegend($('#a-legend-mse'), [], {}, function () {});
      return;
    }
    if (note) {
      if (state.a.source === 'val') {
        var totN = pts.reduce(function (a, p) { return a + (p.n || 0); }, 0);
        note.textContent = 'Fonte: predictions/nowcast_ml/samples.json — validazione seed (' + pts.length + ' giorni, ' + fmtInt(totN) + ' patch nel periodo). Skill e MSE giornalieri sono calcolati su tutte le patch del giorno (n nel tooltip); il viewer mostra 4 campioni/giorno.' + (state.a.zoom ? ' Zoom attivo: ' + (state.a.zoom[1] - state.a.zoom[0] + 1) + ' giorni (Reset zoom per tornare).' : '');
      } else {
        note.textContent = 'Fonte: metrics/nowcast_ml/history — una run al giorno (' + pts.length + ' giorni). Il grafico usa la run più recente di ogni giorno.' + (state.a.zoom ? ' Zoom attivo: ' + (state.a.zoom[1] - state.a.zoom[0] + 1) + ' giorni.' : '');
      }
    }
    var skillSeries = [
      { key: 'skill', label: 'Skill modello vs persistenza', color: COLORS.model, get: function (p) { return p.skill; }, fmt: function (v) { return fmtNum(v, 2, true) + '%'; } },
      { key: 'baseline', label: 'Baseline persistenza (0%)', color: COLORS.baseline, dash: true, get: function () { return 0; }, fmt: function (v) { return fmtNum(v, 2, false) + '%'; } }
    ];
    var mseSeries = [
      { key: 'model', label: 'MSE modello', color: COLORS.model, get: function (p) { return p.mse_model; }, fmt: function (v) { return fmtNum(v, 2) + ' q²'; } },
      { key: 'persist', label: 'MSE persistenza (baseline)', color: COLORS.persist, get: function (p) { return p.mse_persist; }, fmt: function (v) { return fmtNum(v, 2) + ' q²'; } }
    ];
    renderLegend($('#a-legend-skill'), skillSeries, state.a.hiddenSkill, function (k) { state.a.hiddenSkill[k] = !state.a.hiddenSkill[k]; renderNowcastCharts(); });
    renderLegend($('#a-legend-mse'), mseSeries, state.a.hiddenMse, function (k) { state.a.hiddenMse[k] = !state.a.hiddenMse[k]; renderNowcastCharts(); });
    renderLineChart($('#a-chart-skill'), {
      points: pts, series: skillSeries, hidden: state.a.hiddenSkill, zoom: state.a.zoom, pinnedIdx: state.a.pinnedSkill,
      yTickFmt: function (v) { return fmtNum(v, 0) + '%'; }, xLabel: function (p) { return shortDate(p.date); },
      xTitle: function (p) { return fmtDt(p.date, false) + (p.n ? ' · n=' + p.n + ' patch' : ''); },
      tipExtra: function (p) { return p.n ? 'MSE ' + fmtNum(p.mse_model, 2) + ' vs persistenza ' + fmtNum(p.mse_persist, 2) + ' q² · n=' + fmtInt(p.n) : ''; },
      ariaLabel: 'Skill vs persistenza per giorno', includeZero: true,
      onPin: function (i) { state.a.pinnedSkill = i; renderNowcastCharts(); },
      onZoom: function (z) { state.a.zoom = z; state.a.pinnedSkill = null; state.a.pinnedMse = null; renderNowcastCharts(); }
    });
    renderLineChart($('#a-chart-mse'), {
      points: pts, series: mseSeries, hidden: state.a.hiddenMse, zoom: state.a.zoom, pinnedIdx: state.a.pinnedMse,
      yTickFmt: function (v) { return fmtNum(v, 0); }, xLabel: function (p) { return shortDate(p.date); },
      xTitle: function (p) { return fmtDt(p.date, false) + (p.n ? ' · n=' + p.n + ' patch' : ''); },
      tipExtra: function (p) { return isNum(p.skill) ? 'Skill ' + fmtNum(p.skill, 2, true) + '%' : ''; },
      ariaLabel: 'MSE modello vs persistenza per giorno', includeZero: true,
      onPin: function (i) { state.a.pinnedMse = i; renderNowcastCharts(); },
      onZoom: function (z) { state.a.zoom = z; state.a.pinnedSkill = null; state.a.pinnedMse = null; renderNowcastCharts(); }
    });
  }

  function renderNowcastTable() {
    var box = $('#a-table');
    if (!box) return;
    var rows = (DATA.nowcast_ml && DATA.nowcast_ml.rows) || [];
    var f = (state.a.tableFilter || '').toLowerCase();
    var gate = state.a.tableGate || 'all';
    rows = rows.filter(function (r) {
      if (gate === 'passed' && r.gate_passed !== true) return false;
      if (gate === 'failed' && r.gate_passed !== false) return false;
      if (!f) return true;
      var hay = [r.date, r.time_hm, r.model_version, r.status, r.gate_status, r.gate_passed ? 'superato' : 'non superato', (r.gate_reasons || []).map(function (x) { return GATE_LABELS[x] || x; }).join(' '), r.training_mode].join(' ').toLowerCase();
      return hay.indexOf(f) >= 0;
    });
    var getters = {
      date: function (r) { return r.date; }, time_hm: function (r) { return r.time_hm; }, val_n: function (r) { return r.val_n; },
      live: function (r) { return r.live_n; }, mse_model: function (r) { return r.mse_model; }, skill: function (r) { return r.skill; },
      gate_passed: function (r) { return r.gate_passed === true ? 1 : (r.gate_passed === false ? 0 : -1); }, status: function (r) { return r.status; }
    };
    rows = sortBy(rows, state.a.tableSort, getters);
    var head = '<thead><tr>' +
      sortHeader('Data (UTC)', 'date', state.a.tableSort) + sortHeader('Ultima run', 'time_hm', state.a.tableSort) +
      sortHeader('Patch val. (n · gg)', 'val_n', state.a.tableSort) + sortHeader('Lotto live (lotti · patch)', 'live', state.a.tableSort) +
      sortHeader('MSE modello / persistenza (q²)', 'mse_model', state.a.tableSort) + sortHeader('Skill vs persistenza', 'skill', state.a.tableSort) +
      sortHeader('Gate', 'gate_passed', state.a.tableSort) + sortHeader('Stato', 'status', state.a.tableSort) + '</tr></thead>';
    var body = rows.map(function (r) {
      var runsTxt = esc(r.time_hm || 'n.d.') + ' UTC' + (r.runs_that_day ? ' <span class="small muted">· ' + fmtInt(r.runs_that_day) + ' run</span>' : '') + '<span class="stack small muted"><code>' + esc(r.model_version) + '</code></span>';
      var valTxt = (r.val_n != null || r.val_days != null) ? fmtInt(r.val_n) + ' · ' + fmtInt(r.val_days) + ' gg' : 'n.d.';
      var liveTxt = r.live_batches_day != null ? fmtInt(r.live_batches_day) + ' · ' + fmtInt(r.live_patches_day) + (isNum(r.live_skill) ? '<span class="stack small muted">skill live ' + esc(fmtPct(r.live_skill)) + '</span>' : '') : '<span class="muted">n.d.</span>';
      var mseTxt = fmtNum(r.mse_model, 2) + ' / ' + fmtNum(r.mse_persist, 2);
      var sk = skillHtml(r.skill) + ((isNum(r.delta_ci90_low) || isNum(r.delta_ci90_high)) ? '<span class="stack small muted">ΔMSE IC90 [' + fmtNum(r.delta_ci90_low, 2) + '; ' + fmtNum(r.delta_ci90_high, 2) + ']</span>' : '');
      return '<tr><th scope="row">' + esc(r.date) + '</th><td>' + runsTxt + '</td><td>' + esc(valTxt) + '</td><td>' + liveTxt + '</td><td>' + esc(mseTxt) + '</td><td>' + sk + '</td><td class="wrapcell">' + gateBadge(r.gate_passed, r.gate_reasons, r.gate_checks) + '</td><td class="wrapcell">' + statusBadge(r.status, r.active) + '</td></tr>';
    }).join('');
    if (!rows.length) body = '<tr class="row-empty"><td colspan="8">Nessuna run di nowcast_ml corrisponde ai filtri.</td></tr>';
    box.innerHTML = '<table><caption>Motore A — nowcast_ml: una riga per giorno UTC (ultima run del giorno; ' + fmtInt((DATA.summary.nowcast_ml || {}).runs_total) + ' run in totale, ' + fmtInt((DATA.summary.nowcast_ml || {}).days) + ' giorni). Fonte: metrics/nowcast_ml/history/.</caption>' + head + '<tbody>' + body + '</tbody></table>';
  }

  /* Engine A sample viewer */
  function decodeGrid(b64) {
    try {
      var bin = atob(b64);
      if (bin.length !== 256) return null;
      var arr = new Uint8Array(256);
      for (var i = 0; i < 256; i++) arr[i] = bin.charCodeAt(i);
      return arr;
    } catch (e) { return null; }
  }
  function qToRain(q) { return Math.expm1(q / 255 * Math.log1p(100)); }
  var RAIN_STOPS = [[0, [15, 23, 42]], [30, [14, 116, 144]], [70, [34, 197, 94]], [120, [250, 204, 21]], [170, [249, 115, 22]], [215, [239, 68, 68]], [255, [244, 114, 182]]];
  function rainColor(q) {
    var a = RAIN_STOPS[0], b = RAIN_STOPS[RAIN_STOPS.length - 1];
    for (var i = 0; i < RAIN_STOPS.length - 1; i++) {
      if (q >= RAIN_STOPS[i][0] && q <= RAIN_STOPS[i + 1][0]) { a = RAIN_STOPS[i]; b = RAIN_STOPS[i + 1]; break; }
    }
    var t = b[0] === a[0] ? 0 : (q - a[0]) / (b[0] - a[0]);
    t = Math.max(0, Math.min(1, t));
    var r = Math.round(a[1][0] + (b[1][0] - a[1][0]) * t), g = Math.round(a[1][1] + (b[1][1] - a[1][1]) * t), bl = Math.round(a[1][2] + (b[1][2] - a[1][2]) * t);
    return 'rgb(' + r + ',' + g + ',' + bl + ')';
  }
  function gridStats(arr) {
    var s = 0, mx = 0, sr = 0, mr = 0;
    for (var i = 0; i < 256; i++) { var q = arr[i]; s += q; if (q > mx) mx = q; var r = qToRain(q); sr += r; if (r > mr) mr = r; }
    return { meanQ: s / 256, maxQ: mx, meanR: sr / 256, maxR: mr };
  }
  function drawGrid(canvas, arr) {
    if (!canvas || !arr) return;
    var ctx = canvas.getContext('2d');
    if (!ctx) return;
    var S = 16, N = canvas.width / S;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (var r = 0; r < S; r++) for (var c = 0; c < S; c++) {
      ctx.fillStyle = rainColor(arr[r * S + c]);
      ctx.fillRect(c * N, r * N, N, N);
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.07)'; ctx.lineWidth = 1;
    for (var k = 1; k < S; k++) { ctx.beginPath(); ctx.moveTo(k * N + 0.5, 0); ctx.lineTo(k * N + 0.5, canvas.height); ctx.stroke(); ctx.beginPath(); ctx.moveTo(0, k * N + 0.5); ctx.lineTo(canvas.width, k * N + 0.5); ctx.stroke(); }
  }
  function diffColor(d) {
    var a = Math.min(1, Math.abs(d) / 128);
    if (d > 0) return 'rgba(251,113,133,' + (0.15 + 0.85 * a).toFixed(2) + ')';
    if (d < 0) return 'rgba(96,165,250,' + (0.15 + 0.85 * a).toFixed(2) + ')';
    return 'rgb(15,23,42)';
  }
  function drawDiff(canvas, pred, obs) {
    if (!canvas || !pred || !obs) return;
    var ctx = canvas.getContext('2d');
    if (!ctx) return;
    var S = 16, N = canvas.width / S;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (var r = 0; r < S; r++) for (var c = 0; c < S; c++) {
      var i = r * S + c;
      ctx.fillStyle = diffColor(pred[i] - obs[i]);
      ctx.fillRect(c * N, r * N, N, N);
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.07)'; ctx.lineWidth = 1;
    for (var k = 1; k < S; k++) {
      ctx.beginPath(); ctx.moveTo(k * N + 0.5, 0); ctx.lineTo(k * N + 0.5, canvas.height); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, k * N + 0.5); ctx.lineTo(canvas.width, k * N + 0.5); ctx.stroke();
    }
  }
  function sampleGroups() {
    var doc = (DATA.nowcast_ml && DATA.nowcast_ml.samples) || {};
    var samples = doc.samples || [];
    var map = {};
    samples.forEach(function (s) {
      if (!s || !s.day) return;
      if (!map[s.day]) map[s.day] = { day: s.day, source: s.source || s.split || '', samples: [] };
      map[s.day].samples.push(s);
    });
    var days = Object.keys(map).sort();
    days.forEach(function (d) { map[d].samples.sort(function (a, b) { return String(a.target_time_iso || a.id).localeCompare(String(b.target_time_iso || b.id)); }); });
    return days.map(function (d) { return map[d]; });
  }
  function currentSampleGroup() {
    var groups = sampleGroups();
    if (!groups.length) return null;
    if (!state.a.sampleDay || !groups.some(function (g) { return g.day === state.a.sampleDay; })) {
      var live = groups.filter(function (g) { return g.source === 'live'; });
      state.a.sampleDay = (live.length ? live[live.length - 1] : groups[groups.length - 1]).day;
      state.a.sampleIdx = 0;
    }
    var g = groups.filter(function (x) { return x.day === state.a.sampleDay; })[0];
    if (!g) return null;
    if (state.a.sampleIdx >= g.samples.length) state.a.sampleIdx = 0;
    if (state.a.sampleIdx < 0) state.a.sampleIdx = g.samples.length - 1;
    return g;
  }
  function stepSample(delta) {
    var g = currentSampleGroup();
    if (!g || g.samples.length < 2) return;
    state.a.sampleIdx = (state.a.sampleIdx + delta + g.samples.length) % g.samples.length;
    renderSampleViewer();
  }
  function renderSampleViewer() {
    var doc = (DATA.nowcast_ml && DATA.nowcast_ml.samples) || {};
    var daySel = $('#a-sample-day'), sSel = $('#a-sample-select');
    var info = $('#a-sample-info'), empty = $('#a-sample-empty');
    var panels = $('#a-panels');
    var groups = sampleGroups();
    var has = !!(doc.available && groups.length);
    var controls = $('#a-sample-controls');
    if (!has) {
      if (daySel) daySel.innerHTML = '';
      if (sSel) sSel.innerHTML = '';
      if (info) info.textContent = '';
      if (empty) { empty.hidden = false; empty.textContent = 'Campioni non ancora esportati: predictions/nowcast_ml/samples.json assente o vuoto. Il trainer li rigenera a ogni run.'; }
      if (panels) panels.hidden = true;
      $$('.scale-row').forEach(function (x) { x.hidden = true; });
      return;
    }
    if (empty) empty.hidden = true;
    if (panels) panels.hidden = false;
    $$('.scale-row').forEach(function (x) { x.hidden = false; });
    var g = currentSampleGroup();
    if (daySel) {
      daySel.innerHTML = groups.map(function (x) {
        return '<option value="' + esc(x.day) + '">' + esc(x.day) + ' · ' + (x.source === 'live' ? 'live' : 'validazione seed') + ' (' + x.samples.length + ')</option>';
      }).join('');
      daySel.value = g.day;
    }
    var s = g.samples[state.a.sampleIdx];
    if (sSel) {
      sSel.innerHTML = g.samples.map(function (x, i) {
        var blk = x.block ? 'blocco ' + x.block[0] + ',' + x.block[1] : x.id;
        return '<option value="' + i + '">' + (i + 1) + ' · ' + esc(blk) + (x.target_time_iso ? ' · ' + esc(hm(x.target_time_iso)) : '') + '</option>';
      }).join('');
      sSel.value = String(state.a.sampleIdx);
    }
    var prev = $('#a-sample-prev'), next = $('#a-sample-next');
    if (prev) prev.disabled = g.samples.length < 2;
    if (next) next.disabled = g.samples.length < 2;
    if (info) {
      var skill = s.skill_vs_persistence;
      var skillTxt = isNum(skill) ? '<strong class="' + (skill >= 0 ? 'good' : 'bad') + '">' + esc(fmtPct(skill, 2, true)) + '</strong>' : 'n.d.';
      var blk = s.block ? '[' + s.block[0] + ', ' + s.block[1] + ']' : 'n.d.';
      info.innerHTML = '<strong>' + esc(g.day) + '</strong> · ' + (g.source === 'live' ? 'lotto live' : 'validazione seed') + ' · campione ' + (state.a.sampleIdx + 1) + '/' + g.samples.length +
        ' · target ' + esc(fmtDt(s.target_time_iso)) + ' · blocco ' + esc(blk) + ' · modello <code>' + esc(doc.model_version || 'n.d.') + '</code><br>' +
        'MSE modello <strong>' + fmtNum(s.mse_model_q, 2) + ' q²</strong> vs persistenza <strong>' + fmtNum(s.mse_persist_q, 2) + ' q²</strong> · skill ' + skillTxt;
    }
    var grids = {
      input: decodeGrid(s.input_q_b64), pred: decodeGrid(s.pred_q_b64), obs: decodeGrid(s.obs_q_b64), persist: decodeGrid(s.persist_q_b64)
    };
    var titles = { input: 'Input (ultimo frame)', pred: 'Predizione +5 min', obs: 'Osservato +5 min', persist: 'Persistenza (baseline)' };
    ['input', 'pred', 'obs', 'persist'].forEach(function (key) {
      var cv = document.getElementById('cv-' + key);
      var meta = document.getElementById('meta-' + key);
      var arr = grids[key];
      if (!arr) {
        if (meta) meta.textContent = 'griglia non valida';
        if (cv) cv.setAttribute('aria-label', titles[key] + ': griglia non disponibile');
        return;
      }
      drawGrid(cv, arr);
      var st = gridStats(arr);
      if (meta) meta.innerHTML = '<strong>' + fmtNum(st.meanR, 2) + '</strong> mm/h media · <strong>' + fmtNum(st.maxR, 2) + '</strong> max<br>q medio ' + fmtNum(st.meanQ, 1) + ' · q max ' + fmtNum(st.maxQ, 0);
      if (cv) cv.setAttribute('aria-label', titles[key] + ': media ' + fmtNum(st.meanR, 2) + ' mm/h, massimo ' + fmtNum(st.maxR, 2) + ' mm/h');
    });
    var diffCv = document.getElementById('cv-diff'), diffMeta = document.getElementById('meta-diff');
    if (diffCv && diffMeta) {
      if (grids.pred && grids.obs) {
        drawDiff(diffCv, grids.pred, grids.obs);
        var sdiff = 0, mdiff = 0, madiff = 0;
        for (var di = 0; di < 256; di++) { var dv = grids.pred[di] - grids.obs[di]; sdiff += dv; madiff += Math.abs(dv); if (Math.abs(dv) > Math.abs(mdiff)) mdiff = dv; }
        diffMeta.innerHTML = '<strong>' + fmtNum(sdiff / 256, 2) + '</strong> q medio (pred − obs) · MAE ' + fmtNum(madiff / 256, 2) + ' q<br>max |diff| ' + fmtNum(Math.abs(mdiff), 0) + ' q';
        diffCv.setAttribute('aria-label', 'Differenza predizione meno osservato: media ' + fmtNum(sdiff / 256, 2) + ' q');
      } else {
        diffMeta.textContent = 'griglia non valida';
      }
    }
  }
  function renderLiveInference() {
    var box = $('#a-live-inference');
    if (!box) return;
    var lp = (DATA.nowcast_ml && DATA.nowcast_ml.latest_prediction) || {};
    if (!lp.available || !(lp.blocks || []).length) {
      box.innerHTML = emptyHtml('Nessuna inferenza shadow disponibile (predictions/nowcast_ml/latest.json assente, senza modello o senza input).');
      return;
    }
    var meta = '<p class="small muted">Stato <code>' + esc(lp.status || 'n.d.') + '</code> · modello <code>' + esc(lp.model_version || 'n.d.') + '</code> · input ' + esc(fmtDt(lp.latest_input_iso)) + ' → valido ' + esc(fmtDt(lp.valid_time_iso)) + '</p>';
    var rows = lp.blocks.map(function (b) {
      var blk = b.block ? '[' + b.block.join(', ') + ']' : 'n.d.';
      var ctr = b.block_center_px ? '[' + b.block_center_px.join(', ') + ']' : 'n.d.';
      return '<tr><td>' + esc(blk) + '</td><td>' + esc(ctr) + '</td><td>' + fmtNum(b.pred_mean_mmh_approx, 3) + ' / ' + fmtNum(b.pred_max_mmh_approx, 3) + '</td><td>' + fmtNum(b.persistence_mean_mmh_approx, 3) + ' / ' + fmtNum(b.persistence_max_mmh_approx, 3) + '</td><td>' + fmtNum(b.mae_vs_persistence_q, 2) + '</td></tr>';
    }).join('');
    box.innerHTML = meta + '<div class="table-wrap"><table class="compact"><thead><tr><th scope="col">Blocco [by, bx]</th><th scope="col">Centro px</th><th scope="col">Pred media / max (mm/h)</th><th scope="col">Persistenza media / max (mm/h)</th><th scope="col">MAE vs persistenza (q)</th></tr></thead><tbody>' + rows + '</tbody></table></div><p class="small muted">' + esc(lp.grid_note || '') + '</p>';
  }
  function renderNowcastTab() {
    renderContinuous();
    renderNowcastCharts();
    renderNowcastTable();
    renderSampleViewer();
    renderLiveInference();
  }

  /* ------------------------------------------------------------------ */
  /* Engine B                                                           */
  /* ------------------------------------------------------------------ */
  function structureCells() { return (DATA.structure_ml && DATA.structure_ml.predictions && DATA.structure_ml.predictions.cells) || []; }
  function scoreOf(c, model) { return model === 'mlp' ? c.prob_mlp : c.prob_logistic; }
  function outcomeOf(c, model, thr) {
    var p = scoreOf(c, model);
    if (c.label === 1) return p >= thr ? 'TP' : 'FN';
    return p >= thr ? 'FP' : 'TN';
  }
  function rocPoints(cells, scoreFn) {
    var items = cells.map(function (c) { return { s: scoreFn(c), y: c.label }; }).filter(function (x) { return isNum(x.s); });
    items.sort(function (a, b) { return (b.s - a.s) || (a.y - b.y); });
    var P = items.reduce(function (a, x) { return a + (x.y === 1 ? 1 : 0); }, 0);
    var N = items.length - P;
    var pts = [{ fpr: 0, tpr: 0, thr: null, tp: 0, fp: 0, n: 0 }];
    if (!P || !N) return pts;
    var tp = 0, fp = 0, i = 0;
    while (i < items.length) {
      var s = items[i].s;
      while (i < items.length && items[i].s === s) { if (items[i].y === 1) tp++; else fp++; i++; }
      pts.push({ fpr: fp / N, tpr: tp / P, thr: s, tp: tp, fp: fp, n: i });
    }
    return pts;
  }
  function aucOf(pts) {
    var a = 0;
    for (var i = 1; i < pts.length; i++) a += (pts[i].fpr - pts[i - 1].fpr) * (pts[i].tpr + pts[i - 1].tpr) / 2;
    return a;
  }
  function renderRocChart() {
    var box = $('#b-chart-roc');
    if (!box) return;
    box.innerHTML = ''; box.onkeydown = null; box.onfocus = null; box.onblur = null;
    var cells = structureCells();
    if (!cells.length) {
      box.innerHTML = emptyHtml('Probabilità per cella non disponibili: predictions/structure_ml/latest.json assente.');
      renderLegend($('#b-legend-roc'), [], {}, function () {});
      return;
    }
    var curves = [
      { key: 'logistic', label: 'logistic (candidato)', color: COLORS.logistic, pts: rocPoints(cells, function (c) { return c.prob_logistic; }), clickable: true },
      { key: 'mlp', label: 'MLP', color: COLORS.mlp, pts: rocPoints(cells, function (c) { return c.prob_mlp; }), clickable: true },
      { key: 'baseline', label: 'baseline max_dbz', color: COLORS.base, pts: rocPoints(cells, function (c) { return c.max_dbz; }), clickable: false }
    ];
    var hidden = state.b.hiddenRoc;
    renderLegend($('#b-legend-roc'), curves.map(function (c) { return { key: c.key, label: c.label, color: c.color }; }), hidden, function (k) {
      state.b.hiddenRoc[k] = !state.b.hiddenRoc[k];
      if (state.b.rocPinned && state.b.rocPinned.key === k) state.b.rocPinned = null;
      renderRocChart();
    });
    var vis = curves.filter(function (c) { return !hidden[c.key]; });
    if (!vis.length) { box.innerHTML = emptyHtml('Tutte le curve sono nascoste: riattivale dalla legenda.'); return; }
    var W = Math.max(260, Math.floor(box.clientWidth || 320));
    var H = W < 430 ? 300 : 340;
    var m = { l: 48, r: 14, t: 14, b: 42 };
    var pw = Math.max(40, W - m.l - m.r), ph = Math.max(40, H - m.t - m.b);
    function X(v) { return m.l + v * pw; }
    function Y(v) { return m.t + ph - v * ph; }
    var svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'presentation', 'aria-hidden': 'true' });
    for (var t = 0; t <= 4; t++) {
      var tv = t / 4;
      svg.appendChild(svgEl('line', { x1: m.l, y1: Y(tv), x2: m.l + pw, y2: Y(tv), stroke: t === 0 ? '#33456b' : '#1e2b47', 'stroke-width': 1 }));
      svg.appendChild(svgEl('line', { x1: X(tv), y1: m.t, x2: X(tv), y2: m.t + ph, stroke: t === 0 ? '#33456b' : '#1e2b47', 'stroke-width': 1 }));
      svg.appendChild(svgEl('text', { x: m.l - 6, y: Y(tv) + 3.5, 'text-anchor': 'end', class: 'tick-label' }, tv.toFixed(2).replace('.', ',')));
      svg.appendChild(svgEl('text', { x: X(tv), y: m.t + ph + 16, 'text-anchor': 'middle', class: 'tick-label' }, tv.toFixed(2).replace('.', ',')));
    }
    svg.appendChild(svgEl('line', { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: '#5b6b8c', 'stroke-width': 1.2, 'stroke-dasharray': '5 4' }));
    svg.appendChild(svgEl('text', { x: m.l + pw / 2, y: H - 8, 'text-anchor': 'middle', class: 'axis-label' }, 'FPR = 1 − specificità'));
    svg.appendChild(svgEl('text', { x: 13, y: m.t + ph / 2, 'text-anchor': 'middle', class: 'axis-label', transform: 'rotate(-90 13 ' + (m.t + ph / 2) + ')' }, 'TPR = sensibilità'));
    vis.forEach(function (c) {
      var str = c.pts.map(function (p) { return X(p.fpr).toFixed(1) + ',' + Y(p.tpr).toFixed(1); }).join(' ');
      svg.appendChild(svgEl('polyline', { points: str, fill: 'none', stroke: c.color, 'stroke-width': c.key === 'baseline' ? 2.6 : 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', opacity: 0.95 }));
    });
    var hoverDot = svgEl('circle', { r: 4.5, fill: 'none', stroke: '#fff', 'stroke-width': 2, opacity: 0 });
    var pinDot = svgEl('circle', { r: 5.5, fill: 'none', stroke: '#5eead4', 'stroke-width': 2.4, opacity: 0 });
    svg.appendChild(hoverDot); svg.appendChild(pinDot);
    var overlay = svgEl('rect', { x: m.l, y: m.t, width: pw, height: ph, fill: 'transparent', style: 'cursor:pointer' });
    svg.appendChild(overlay);
    box.appendChild(svg);
    var tip = document.createElement('div'); tip.className = 'chart-tip'; tip.setAttribute('role', 'status'); tip.setAttribute('aria-live', 'polite'); box.appendChild(tip);

    function nearest(clientX, clientY) {
      var r = svg.getBoundingClientRect();
      var x = (clientX - r.left) * (W / Math.max(1, r.width)), y = (clientY - r.top) * (H / Math.max(1, r.height));
      var best = null, bd = 1e12;
      vis.forEach(function (c) {
        c.pts.forEach(function (p, idx) {
          var dx = X(p.fpr) - x, dy = Y(p.tpr) - y, d = dx * dx + dy * dy;
          if (d < bd) { bd = d; best = { curve: c, idx: idx, p: p }; }
        });
      });
      return best;
    }
    function tipHtml(hit, pinned) {
      var p = hit.p.thr;
      var thrTxt = p == null ? '—' : (hit.curve.key === 'baseline' ? fmtNum(p, 2) + ' dBZ' : fmtNum(p, 4));
      var note = hit.curve.clickable ? 'Clic per impostare la soglia a ' + fmtNum(p, 2) : 'Baseline: clic per fissare il punto';
      return '<div class="tt-title" style="color:' + hit.curve.color + '">' + esc(hit.curve.label) + '</div>' +
        '<div class="tt-row"><span>Soglia</span><b>' + esc(thrTxt) + '</b></div>' +
        '<div class="tt-row"><span>FPR</span><b>' + fmtNum(hit.p.fpr, 3) + '</b></div>' +
        '<div class="tt-row"><span>TPR</span><b>' + fmtNum(hit.p.tpr, 3) + '</b></div>' +
        '<div class="tt-row"><span>TP / FP</span><b>' + hit.p.tp + ' / ' + hit.p.fp + '</b></div>' +
        '<div class="tt-note">' + esc(note) + '</div>';
    }
    function showHit(hit, pinned) {
      if (!hit) return;
      var px = X(hit.p.fpr), py = Y(hit.p.tpr);
      tip.innerHTML = tipHtml(hit, pinned);
      tip.classList.add('show'); tip.classList.toggle('pinned', !!pinned);
      hoverDot.setAttribute('cx', px); hoverDot.setAttribute('cy', py); hoverDot.setAttribute('opacity', 1); hoverDot.setAttribute('stroke', hit.curve.color);
      if (pinned) { pinDot.setAttribute('cx', px); pinDot.setAttribute('cy', py); pinDot.setAttribute('opacity', 1); } else pinDot.setAttribute('opacity', 0);
      var tw = tip.offsetWidth || 180, left = px + 12; if (left + tw > W - 6) left = px - tw - 12;
      left = Math.max(4, Math.min(W - tw - 4, left));
      tip.style.left = left + 'px'; tip.style.top = Math.max(4, Math.min(H - 120, py - 20)) + 'px';
      box.setAttribute('aria-label', 'Curva ROC. ' + hit.curve.label + ': soglia ' + (hit.p.thr == null ? '—' : fmtNum(hit.p.thr, 4)) + ', FPR ' + fmtNum(hit.p.fpr, 3) + ', TPR ' + fmtNum(hit.p.tpr, 3));
    }
    function showPinned() {
      if (!state.b.rocPinned) { tip.classList.remove('show', 'pinned'); hoverDot.setAttribute('opacity', 0); pinDot.setAttribute('opacity', 0); return; }
      var pin = state.b.rocPinned;
      var c = vis.filter(function (x) { return x.key === pin.key; })[0];
      if (!c) { state.b.rocPinned = null; showPinned(); return; }
      var p = c.pts[pin.idx] || c.pts[0];
      showHit({ curve: c, idx: pin.idx, p: p }, true);
    }
    var activeHit = null;
    overlay.addEventListener('pointermove', function (e) { activeHit = nearest(e.clientX, e.clientY); if (activeHit) showHit(activeHit, false); });
    overlay.addEventListener('pointerleave', function () { if (state.b.rocPinned) showPinned(); else { tip.classList.remove('show', 'pinned'); hoverDot.setAttribute('opacity', 0); } });
    overlay.addEventListener('click', function (e) {
      var hit = nearest(e.clientX, e.clientY);
      if (!hit) return;
      var pin = state.b.rocPinned;
      var same = pin && pin.key === hit.curve.key && pin.idx === hit.idx;
      if (same) { state.b.rocPinned = null; showPinned(); return; }
      state.b.rocPinned = { key: hit.curve.key, idx: hit.idx };
      showHit(hit, true);
      if (hit.curve.clickable && hit.p.thr != null) {
        state.b.model = hit.curve.key;
        state.b.threshold = Math.max(0, Math.min(1, hit.p.thr));
        syncStructureControls();
        renderThreshold(); renderCalibration(); renderCellsTable();
      }
    });
    var kbCurve = null, kbIdx = 0;
    box.onfocus = function () {
      if (state.b.rocPinned) { showPinned(); kbCurve = state.b.rocPinned.key; kbIdx = state.b.rocPinned.idx; return; }
      kbCurve = vis[0].key; kbIdx = Math.floor(vis[0].pts.length * 0.6);
      var c = vis[0]; showHit({ curve: c, idx: kbIdx, p: c.pts[kbIdx] }, false);
    };
    box.onblur = function () { if (state.b.rocPinned) showPinned(); else { tip.classList.remove('show', 'pinned'); hoverDot.setAttribute('opacity', 0); pinDot.setAttribute('opacity', 0); } };
    box.onkeydown = function (e) {
      var ci = vis.findIndex(function (c) { return c.key === kbCurve; }); if (ci < 0) ci = 0;
      var c = vis[ci], handled = true;
      if (e.key === 'ArrowRight') { kbIdx = Math.min(c.pts.length - 1, kbIdx + 1); }
      else if (e.key === 'ArrowLeft') { kbIdx = Math.max(0, kbIdx - 1); }
      else if (e.key === 'ArrowDown') { ci = (ci + 1) % vis.length; c = vis[ci]; kbCurve = c.key; kbIdx = Math.min(kbIdx, c.pts.length - 1); }
      else if (e.key === 'ArrowUp') { ci = (ci - 1 + vis.length) % vis.length; c = vis[ci]; kbCurve = c.key; kbIdx = Math.min(kbIdx, c.pts.length - 1); }
      else if (e.key === 'Enter' || e.key === ' ') {
        var p = c.pts[kbIdx]; state.b.rocPinned = { key: c.key, idx: kbIdx }; showHit({ curve: c, idx: kbIdx, p: p }, true);
        if (c.clickable && p.thr != null) { state.b.model = c.key; state.b.threshold = Math.max(0, Math.min(1, p.thr)); syncStructureControls(); renderThreshold(); renderCalibration(); renderCellsTable(); }
      } else if (e.key === 'Escape') { state.b.rocPinned = null; showPinned(); }
      else handled = false;
      if (handled) {
        e.preventDefault();
        if (['ArrowRight', 'ArrowLeft', 'ArrowDown', 'ArrowUp'].indexOf(e.key) >= 0) showHit({ curve: c, idx: kbIdx, p: c.pts[kbIdx] }, false);
      }
    };
    showPinned();
  }

  function renderStructureAuc() {
    var box = $('#b-chart-auc');
    if (!box) return;
    var cells = structureCells();
    if (!cells.length) { box.innerHTML = emptyHtml('AUC non disponibile senza predictions/structure_ml/latest.json.'); return; }
    var logPts = rocPoints(cells, function (c) { return c.prob_logistic; });
    var mlpPts = rocPoints(cells, function (c) { return c.prob_mlp; });
    var basePts = rocPoints(cells, function (c) { return c.max_dbz; });
    var b = (DATA.summary.structure_ml && DATA.summary.structure_ml.latest) || {};
    var groups = [
      { label: 'logistic', title: 'Logistic L2 (candidato)', values: { auc: isNum(b.auc_logistic) ? b.auc_logistic : aucOf(logPts) } },
      { label: 'MLP', title: 'MLP 1 hidden layer', values: { auc: isNum(b.auc_mlp) ? b.auc_mlp : aucOf(mlpPts) } },
      { label: 'max_dbz', title: 'Baseline max_dbz', values: { auc: isNum(b.auc_baseline) ? b.auc_baseline : aucOf(basePts) } }
    ];
    var series = [{ key: 'auc', label: 'ROC-AUC', color: COLORS.model }];
    // colour each bar per model: use separate series? simpler: custom colors by group via cfg not supported; render one series and overlay values.
    renderBars(box, {
      groups: groups, series: series, hidden: {}, yMax: 1, yMin: 0, height: box.clientWidth < 430 ? 230 : 260,
      yTickFmt: function (v) { return fmtNum(v, 1); }, valueFmt: function (v) { return fmtNum(v, 4); }, tooltipFmt: function (v) { return fmtNum(v, 4); },
      ariaLabel: 'Confronto ROC-AUC logistic, MLP e baseline max_dbz'
    });
    // recolour bars: logistic teal, MLP violet, baseline amber (first, second, third rect in each group)
    var rects = $$('svg rect[fill]:not([fill="transparent"])', box).filter(function (r) { return r.getAttribute('rx'); });
    if (rects.length >= 3) { rects[0].setAttribute('fill', COLORS.logistic); rects[1].setAttribute('fill', COLORS.mlp); rects[2].setAttribute('fill', COLORS.base); }
  }

  function renderCalibration() {
    var box = $('#b-chart-cal'), rel = $('#b-reliability');
    if (!box) return;
    var cells = structureCells();
    if (!cells.length) {
      box.innerHTML = emptyHtml('Calibrazione non disponibile senza predictions/structure_ml/latest.json.');
      if (rel) rel.innerHTML = '';
      renderLegend($('#b-legend-cal'), [], {}, function () {});
      return;
    }
    var model = state.b.model;
    var bins = [];
    for (var i = 0; i < 10; i++) bins.push({ lo: i / 10, hi: (i + 1) / 10, neg: 0, pos: 0 });
    cells.forEach(function (c) {
      var p = scoreOf(c, model);
      var bi = Math.min(9, Math.max(0, Math.floor(p * 10)));
      if (c.label === 1) bins[bi].pos++; else bins[bi].neg++;
    });
    var groups = bins.map(function (b) {
      var n = b.neg + b.pos;
      var lbl = fmtNum(b.lo, 1) + '–' + fmtNum(b.hi, 1);
      return { label: lbl, title: 'Probabilità ' + lbl, values: { neg: b.neg, pos: b.pos }, tip: 'n=' + n + ' · positivi ' + b.pos + ' · freq osservata ' + (n ? fmtNum(b.pos / n * 100, 1) + '%' : 'n.d.') };
    });
    var series = [
      { key: 'neg', label: 'negative (label 0)', color: COLORS.neg },
      { key: 'pos', label: 'positive (label 1)', color: COLORS.pos }
    ];
    renderLegend($('#b-legend-cal'), series, state.b.hiddenCal, function (k) { state.b.hiddenCal[k] = !state.b.hiddenCal[k]; renderCalibration(); });
    renderBars(box, {
      groups: groups, series: series, hidden: state.b.hiddenCal, height: box.clientWidth < 430 ? 240 : 260,
      yTickFmt: function (v) { return fmtInt(v); }, valueFmt: function (v) { return fmtInt(v); }, tooltipFmt: function (v) { return fmtInt(v) + ' celle'; },
      ariaLabel: 'Istogramma probabilità predette ed etichette, modello ' + model
    });
    if (rel) {
      var r5 = [];
      for (var k = 0; k < 5; k++) r5.push({ lo: k * 0.2, hi: (k + 1) * 0.2, n: 0, pos: 0, sum: 0 });
      cells.forEach(function (c) {
        var p = scoreOf(c, model); var bi = Math.min(4, Math.floor(p * 5));
        r5[bi].n++; r5[bi].sum += p; if (c.label === 1) r5[bi].pos++;
      });
      var rows = r5.map(function (b) {
        var lo = fmtNum(b.lo, 1), hi = fmtNum(b.hi, 1);
        return '<tr><td>' + lo + '–' + hi + '</td><td>' + b.n + '</td><td>' + (b.n ? fmtNum(b.sum / b.n, 4) : 'n.d.') + '</td><td>' + (b.n ? fmtNum(b.pos / b.n, 4) : 'n.d.') + '</td><td>' + b.pos + '</td></tr>';
      }).join('');
      rel.innerHTML = '<table class="compact"><caption>Reliability 5 bin (calcolata dalle celle OOF, modello ' + esc(model) + '): n, probabilità media, frequenza osservata, positivi.</caption><thead><tr><th scope="col">Bin</th><th scope="col">n</th><th scope="col">p media</th><th scope="col">freq. osservata</th><th scope="col">positivi</th></tr></thead><tbody>' + rows + '</tbody></table>';
    }
  }

  function renderThreshold() {
    var conf = $('#b-confusion'), met = $('#b-thr-metrics'), out = $('#b-threshold-val');
    if (!conf || !met) return;
    var cells = structureCells();
    if (!cells.length) {
      conf.innerHTML = emptyHtml('Nessuna cella disponibile per la matrice di confusione.');
      met.innerHTML = '';
      if (out) out.textContent = fmtNum(state.b.threshold, 2);
      return;
    }
    var model = state.b.model, thr = state.b.threshold;
    var tp = 0, fp = 0, fn = 0, tn = 0;
    cells.forEach(function (c) { var o = outcomeOf(c, model, thr); if (o === 'TP') tp++; else if (o === 'FP') fp++; else if (o === 'FN') fn++; else tn++; });
    if (out) out.textContent = fmtNum(thr, 2);
    conf.innerHTML = '<div class="conf-cell tp"><div class="k">TP · positivi corretti</div><div class="v">' + tp + '</div></div>' +
      '<div class="conf-cell fn"><div class="k">FN · positivi mancati</div><div class="v">' + fn + '</div></div>' +
      '<div class="conf-cell fp"><div class="k">FP · falsi allarmi</div><div class="v">' + fp + '</div></div>' +
      '<div class="conf-cell tn"><div class="k">TN · negativi corretti</div><div class="v">' + tn + '</div></div>';
    var prec = (tp + fp) ? tp / (tp + fp) : null, rec = (tp + fn) ? tp / (tp + fn) : null, spec = (tn + fp) ? tn / (tn + fp) : null;
    var f1 = (prec != null && rec != null && (prec + rec) > 0) ? 2 * prec * rec / (prec + rec) : null;
    var acc = cells.length ? (tp + tn) / cells.length : null, tss = (rec != null && spec != null) ? rec + spec - 1 : null;
    var items = [
      ['Precision', fmtNum(prec, 3)], ['Recall / sensibilità', fmtNum(rec, 3)], ['Specificità', fmtNum(spec, 3)],
      ['F1', fmtNum(f1, 3)], ['Accuracy', fmtNum(acc, 3)], ['TSS', fmtNum(tss, 3, true)],
      ['Positivi predetti', (tp + fp) + ' / ' + cells.length], ['Soglia', fmtNum(thr, 2) + ' · ' + model]
    ];
    met.innerHTML = items.map(function (x) { return '<div><span>' + esc(x[0]) + '</span><span>' + esc(x[1]) + '</span></div>'; }).join('');
  }

  function renderCellsTable() {
    var box = $('#b-cell-table'), count = $('#b-cell-count');
    if (!box) return;
    var cells = structureCells();
    if (!cells.length) {
      box.innerHTML = emptyHtml('Nessuna cella disponibile: predictions/structure_ml/latest.json assente.');
      if (count) count.textContent = '';
      return;
    }
    var model = state.b.model, thr = state.b.threshold;
    var f = (state.b.cellFilter || '').toLowerCase();
    var ev = state.b.cellEvent || 'all', lab = state.b.cellLabel || 'all', oc = state.b.cellOutcome || 'all';
    var rows = cells.map(function (c) { return Object.assign({}, c, { _outcome: outcomeOf(c, model, thr) }); });
    rows = rows.filter(function (c) {
      if (ev !== 'all' && c.event !== ev) return false;
      if (lab !== 'all' && String(c.label) !== String(lab)) return false;
      if (oc !== 'all' && c._outcome !== oc) return false;
      if (!f) return true;
      return [c.id, c.event, c.site, c.day, c.event_time, c._outcome, c.label].join(' ').toLowerCase().indexOf(f) >= 0;
    });
    var getters = {
      id: function (c) { return c.id; }, event_time: function (c) { return c.event_time; }, event: function (c) { return c.event; },
      label: function (c) { return c.label; }, prob_logistic: function (c) { return c.prob_logistic; }, prob_mlp: function (c) { return c.prob_mlp; },
      max_dbz: function (c) { return c.max_dbz; }, area_km2: function (c) { return c.area_km2; }, p95_dbz: function (c) { return c.p95_dbz; },
      frac45: function (c) { return c.frac45; }, outcome: function (c) { return c._outcome; }
    };
    rows = sortBy(rows, state.b.cellSort, getters);
    var s = state.b.cellSort;
    var head = '<thead><tr>' +
      sortHeader('Cella', 'id', s) + sortHeader('Evento / ora', 'event_time', s) + sortHeader('Label', 'label', s) +
      sortHeader('Prob logistic', 'prob_logistic', s) + sortHeader('Prob MLP', 'prob_mlp', s) + sortHeader('max_dbz', 'max_dbz', s) +
      sortHeader('Area km²', 'area_km2', s) + sortHeader('p95 dBZ', 'p95_dbz', s) + sortHeader('frac45', 'frac45', s) + sortHeader('Esito', 'outcome', s) + '</tr></thead>';
    var body = rows.map(function (c) {
      var labBadge = c.label === 1 ? badge('1 · positiva', 'fp') : badge('0 · negativa', 'tn');
      var o = c._outcome;
      var oCls = o.toLowerCase();
      return '<tr data-cell="' + esc(c.id) + '" data-outcome="' + o + '"><td><code>' + esc(c.id) + '</code></td><td>' + esc(c.day || '') + ' ' + esc(hm(c.event_time)) + '<span class="stack small muted">' + esc(c.event) + ' · ' + esc(c.site || '') + '</span></td><td>' + labBadge + '</td><td>' + fmtNum(c.prob_logistic, 4) + '</td><td>' + fmtNum(c.prob_mlp, 4) + '</td><td>' + fmtNum(c.max_dbz, 1) + '</td><td>' + fmtNum(c.area_km2, 1) + '</td><td>' + fmtNum(c.p95_dbz, 1) + '</td><td>' + fmtNum(c.frac45, 3) + '</td><td><span class="badge ' + oCls + '">' + o + '</span></td></tr>';
    }).join('');
    if (!rows.length) body = '<tr class="row-empty"><td colspan="10">Nessuna cella corrisponde ai filtri.</td></tr>';
    box.innerHTML = '<table><caption>Motore B — structure_ml: ' + fmtInt(cells.length) + ' celle etichettate, probabilità out-of-fold LOEO; modello per esito: <strong>' + esc(model) + '</strong>, soglia ' + fmtNum(thr, 2) + '.</caption>' + head + '<tbody>' + body + '</tbody></table>';
    if (count) {
      var tp = rows.filter(function (c) { return c._outcome === 'TP'; }).length, fp = rows.filter(function (c) { return c._outcome === 'FP'; }).length, fn = rows.filter(function (c) { return c._outcome === 'FN'; }).length, tn = rows.filter(function (c) { return c._outcome === 'TN'; }).length;
      count.textContent = 'Mostrate ' + rows.length + ' di ' + cells.length + ' celle · ' + model + ' · soglia ' + fmtNum(thr, 2) + ' · TP ' + tp + ' · FP ' + fp + ' · FN ' + fn + ' · TN ' + tn;
    }
  }

  function renderStructureRunsTable() {
    var box = $('#b-table');
    if (!box) return;
    var rows = (DATA.structure_ml && DATA.structure_ml.rows) || [];
    var f = (state.b.tableFilter || '').toLowerCase(), gate = state.b.tableGate || 'all';
    rows = rows.filter(function (r) {
      if (gate === 'passed' && r.gate_passed !== true) return false;
      if (gate === 'failed' && r.gate_passed !== false) return false;
      if (!f) return true;
      return [r.date, r.time_hm, r.model_version, r.state, r.gate_status, r.gate_passed ? 'superato' : 'non superato', (r.gate_reasons || []).map(function (x) { return GATE_LABELS[x] || x; }).join(' '), r.teacher_state].join(' ').toLowerCase().indexOf(f) >= 0;
    });
    var getters = {
      date: function (r) { return r.date; }, time_hm: function (r) { return r.time_hm; }, n_cells: function (r) { return r.n_cells; },
      n_positives: function (r) { return r.n_positives; }, auc_logistic: function (r) { return r.auc_logistic; }, pr_auc_logistic: function (r) { return r.pr_auc_logistic; },
      auc_mlp: function (r) { return r.auc_mlp; }, gate_passed: function (r) { return r.gate_passed === true ? 1 : (r.gate_passed === false ? 0 : -1); }, state: function (r) { return r.state; }
    };
    rows = sortBy(rows, state.b.tableSort, getters);
    var s = state.b.tableSort;
    var head = '<thead><tr>' + sortHeader('Data (UTC)', 'date', s) + sortHeader('Ultima run', 'time_hm', s) + sortHeader('Celle', 'n_cells', s) +
      sortHeader('Positivi (eventi)', 'n_positives', s) + sortHeader('ROC-AUC logistic / max_dbz', 'auc_logistic', s) + sortHeader('PR-AUC logistic / max_dbz', 'pr_auc_logistic', s) +
      sortHeader('MLP ROC-AUC', 'auc_mlp', s) + sortHeader('Gate', 'gate_passed', s) + sortHeader('Stato', 'state', s) + '</tr></thead>';
    var body = rows.map(function (r) {
      var runsTxt = esc(r.time_hm || 'n.d.') + ' UTC' + (r.runs_that_day ? ' <span class="small muted">· ' + fmtInt(r.runs_that_day) + ' run</span>' : '') + '<span class="stack small muted"><code>' + esc(r.model_version) + '</code></span>';
      var posTxt = fmtInt(r.n_positives) + (r.n_events != null ? ' (' + fmtInt(r.n_events) + ' eventi)' : '');
      var aucTxt = fmtNum(r.auc_logistic, 4) + ' / ' + fmtNum(r.auc_baseline, 4) + (isNum(r.delta_vs_max_dbz) ? '<span class="stack small muted">Δ ' + fmtNum(r.delta_vs_max_dbz, 4, true) + '</span>' : '');
      var prTxt = fmtNum(r.pr_auc_logistic, 4) + ' / ' + fmtNum(r.pr_auc_baseline, 4);
      var stateTxt = statusBadge(r.state, r.active) + (r.teacher_state ? '<span class="stack small muted">teacher: <code>' + esc(r.teacher_state) + '</code></span>' : '');
      return '<tr><th scope="row">' + esc(r.date) + '</th><td>' + runsTxt + '</td><td>' + fmtInt(r.n_cells) + '</td><td>' + esc(posTxt) + '</td><td>' + aucTxt + '</td><td>' + esc(prTxt) + '</td><td>' + fmtNum(r.auc_mlp, 4) + '</td><td class="wrapcell">' + gateBadge(r.gate_passed, r.gate_reasons, r.gate_checks) + '</td><td class="wrapcell">' + stateTxt + '</td></tr>';
    }).join('');
    if (!rows.length) body = '<tr class="row-empty"><td colspan="9">Nessuna run di structure_ml corrisponde ai filtri.</td></tr>';
    box.innerHTML = '<table><caption>Motore B — structure_ml: una riga per giorno UTC (ultima run del giorno; ' + fmtInt((DATA.summary.structure_ml || {}).runs_total) + ' run in totale, ' + fmtInt((DATA.summary.structure_ml || {}).days) + ' giorni). Valutazione leave-one-event-out (LOEO); baseline obbligatorio max_dbz. Fonte: metrics/structure_ml/history/.</caption>' + head + '<tbody>' + body + '</tbody></table>';
  }

  function syncStructureControls() {
    var sel = $('#b-model-select'), thr = $('#b-threshold'), out = $('#b-threshold-val');
    if (sel) sel.value = state.b.model;
    if (thr) thr.value = String(state.b.threshold);
    if (out) out.textContent = fmtNum(state.b.threshold, 2);
  }
  function initStructureControls() {
    var cells = structureCells();
    var evSel = $('#b-cell-event');
    if (evSel) {
      var evs = (DATA.structure_ml && DATA.structure_ml.predictions && DATA.structure_ml.predictions.events) || [];
      evSel.innerHTML = '<option value="all">tutti</option>' + evs.map(function (e) { return '<option value="' + esc(e.event) + '">' + esc(e.event) + ' (' + (e.positives || 0) + '/' + (e.n || 0) + ')</option>'; }).join('');
      evSel.onchange = function () { state.b.cellEvent = evSel.value; renderCellsTable(); };
    }
    var sel = $('#b-model-select');
    if (sel) sel.onchange = function () { state.b.model = sel.value; syncStructureControls(); renderRocChart(); renderCalibration(); renderThreshold(); renderCellsTable(); };
    var thr = $('#b-threshold');
    if (thr) thr.oninput = function () { state.b.threshold = Math.max(0, Math.min(1, parseFloat(thr.value) || 0)); syncStructureControls(); renderThreshold(); renderCellsTable(); };
    var cf = $('#b-cell-filter'); if (cf) cf.oninput = function () { state.b.cellFilter = cf.value; renderCellsTable(); };
    var cl = $('#b-cell-label'); if (cl) cl.onchange = function () { state.b.cellLabel = cl.value; renderCellsTable(); };
    var co = $('#b-cell-outcome'); if (co) co.onchange = function () { state.b.cellOutcome = co.value; renderCellsTable(); };
    attachSort($('#b-cell-table'), state.b.cellSort, renderCellsTable);
    var tf = $('#b-table-filter'); if (tf) tf.oninput = function () { state.b.tableFilter = tf.value; renderStructureRunsTable(); };
    var tg = $('#b-table-gate'); if (tg) tg.onchange = function () { state.b.tableGate = tg.value; renderStructureRunsTable(); };
    attachSort($('#b-table'), state.b.tableSort, renderStructureRunsTable);
    var dis = !cells.length;
    ['b-model-select', 'b-threshold', 'b-cell-filter', 'b-cell-event', 'b-cell-label', 'b-cell-outcome'].forEach(function (id) { var el = document.getElementById(id); if (el) el.disabled = dis; });
  }
  function renderStructureTab() {
    syncStructureControls();
    renderRocChart();
    renderStructureAuc();
    renderCalibration();
    renderThreshold();
    renderCellsTable();
    renderStructureRunsTable();
  }

  /* ------------------------------------------------------------------ */
  /* Recorder & confronti                                               */
  /* ------------------------------------------------------------------ */
  function recRowsAsc() {
    var rows = (DATA.recorder && DATA.recorder.rows) || [];
    return rows.slice().sort(function (a, b) { return String(a.date).localeCompare(String(b.date)); });
  }
  function renderRecorderCharts() {
    var rows = recRowsAsc();
    var fbox = $('#rec-chart-frames'), cbox = $('#rec-chart-cells');
    var frameSeries = [{ key: 'rv_frames', label: 'RainViewer frame', color: COLORS.rv }];
    renderLegend($('#rec-legend-frames'), frameSeries, state.rec.hiddenFrames, function (k) { state.rec.hiddenFrames[k] = !state.rec.hiddenFrames[k]; renderRecorderCharts(); });
    renderBars(fbox, {
      groups: rows.map(function (r) { return { label: shortDate(r.date), title: fmtDt(r.date, false), values: { rv_frames: isNum(r.rv_frames) ? r.rv_frames : 0 }, tip: (r.rv_files || []).join(', ') || 'nessun file RainViewer' }; }),
      series: frameSeries, hidden: state.rec.hiddenFrames, yTickFmt: function (v) { return fmtInt(v); }, valueFmt: function (v) { return fmtInt(v); }, tooltipFmt: function (v) { return fmtInt(v) + ' frame'; },
      ariaLabel: 'Frame RainViewer archiviati per giorno', emptyText: 'Nessun frame RainViewer registrato.'
    });
    var cellSeries = [
      { key: 'dwd_cells', label: 'DWD recorder celle', color: COLORS.dwd },
      { key: 'dwd_positives', label: 'DWD positivi', color: COLORS.dwdPos },
      { key: 'seed_cells', label: 'Seed celle', color: COLORS.seed },
      { key: 'seed_positives', label: 'Seed positivi', color: COLORS.seedPos }
    ];
    renderLegend($('#rec-legend-cells'), cellSeries, state.rec.hiddenCells, function (k) { state.rec.hiddenCells[k] = !state.rec.hiddenCells[k]; renderRecorderCharts(); });
    renderBars(cbox, {
      groups: rows.map(function (r) { return { label: shortDate(r.date), title: fmtDt(r.date, false), values: { dwd_cells: r.dwd_cells || 0, dwd_positives: r.dwd_positives || 0, seed_cells: r.seed_cells || 0, seed_positives: r.seed_positives || 0 } }; }),
      series: cellSeries, hidden: state.rec.hiddenCells, yTickFmt: function (v) { return fmtInt(v); }, valueFmt: function (v) { return fmtInt(v); }, tooltipFmt: function (v) { return fmtInt(v) + ' celle'; },
      ariaLabel: 'Celle etichettate per giorno', emptyText: 'Nessun conteggio celle disponibile.'
    });

    var ebox = $('#rec-chart-echo');
    var frames = (DATA.recorder && DATA.recorder.frames) || [];
    var pts = frames.filter(function (f) { return f && f.frame_iso && isNum(f.echo_frac); }).map(function (f) {
      return { date: f.frame_iso, hm: hm(f.frame_iso), echo: f.echo_frac * 100, tiles: f.tiles_bytes, n_tiles: f.n_tiles };
    });
    $$('[data-rec-window]').forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-rec-window') === state.rec.window ? 'true' : 'false'); });
    var rz = $('#rec-reset-zoom'); if (rz) rz.disabled = !state.rec.zoom;
    var winPts = filterByHours(pts, state.rec.window);
    var echoSeries = [{ key: 'echo', label: 'Echo medio RainViewer (%)', color: COLORS.rv, get: function (p) { return p.echo; }, fmt: function (v) { return fmtNum(v, 2, false) + '%'; } }];
    renderLegend($('#rec-legend-echo'), echoSeries, state.rec.hiddenEcho, function (k) { state.rec.hiddenEcho[k] = !state.rec.hiddenEcho[k]; renderRecorderCharts(); });
    renderLineChart(ebox, {
      points: winPts, series: echoSeries, hidden: state.rec.hiddenEcho, zoom: state.rec.zoom, pinnedIdx: state.rec.pinnedEcho,
      yTickFmt: function (v) { return fmtNum(v, 1) + '%'; }, xLabel: function (p) { return p.hm; },
      xTitle: function (p) { return fmtDt(p.date) + ' · ' + fmtInt(p.n_tiles) + ' tile'; },
      tipExtra: function (p) { return 'tile bytes ' + fmtBytes(p.tiles); },
      ariaLabel: 'Frazione di echo RainViewer nel tempo', includeZero: true,
      emptyText: 'Nessun frame RainViewer con echo_frac disponibile.',
      onPin: function (i) { state.rec.pinnedEcho = i; renderRecorderCharts(); },
      onZoom: function (z) { state.rec.zoom = z; state.rec.pinnedEcho = null; renderRecorderCharts(); }
    });
  }

  function renderComparePanel() {
    var box = $('#rec-compare');
    if (!box) return;
    var a = (DATA.summary.nowcast_ml && DATA.summary.nowcast_ml.latest) || {};
    var b = (DATA.summary.structure_ml && DATA.summary.structure_ml.latest) || {};
    var rows = [];
    if (DATA.summary.nowcast_ml && DATA.summary.nowcast_ml.available) {
      rows.push('<tr><th scope="row">Motore A · nowcast_ml</th><td>Skill vs persistenza</td><td>' + skillHtml(a.skill) + '</td><td>persistenza (0%)</td><td>ΔMSE IC90 [' + fmtNum(a.delta_ci90_low, 2) + '; ' + fmtNum(a.delta_ci90_high, 2) + '] q²</td><td>' + gateBadge(a.gate_passed, a.gate_reasons, a.gate_checks) + '</td><td>' + statusBadge(a.status, a.active) + '</td></tr>');
    }
    if (DATA.summary.structure_ml && DATA.summary.structure_ml.available) {
      rows.push('<tr><th scope="row">Motore B · structure_ml</th><td>ROC-AUC logistic</td><td><strong>' + fmtNum(b.auc_logistic, 4) + '</strong></td><td>max_dbz ' + fmtNum(b.auc_baseline, 4) + '</td><td>Δ ' + fmtNum(b.delta_vs_max_dbz, 4, true) + ' · MLP ' + fmtNum(b.auc_mlp, 4) + ' · PR-AUC ' + fmtNum(b.pr_auc_logistic, 4) + ' vs ' + fmtNum(b.pr_auc_baseline, 4) + '</td><td>' + gateBadge(b.gate_passed, b.gate_reasons, b.gate_checks) + '</td><td>' + statusBadge(b.state, b.active) + '</td></tr>');
    }
    var bars = '';
    if (DATA.summary.structure_ml && DATA.summary.structure_ml.available) {
      var items = [
        ['ROC-AUC logistic (candidato)', b.auc_logistic, 1, COLORS.logistic],
        ['ROC-AUC MLP', b.auc_mlp, 1, COLORS.mlp],
        ['ROC-AUC baseline max_dbz', b.auc_baseline, 1, COLORS.base]
      ];
      bars = '<div class="bar-compare" aria-label="Confronto ROC-AUC">' + items.map(function (it) {
        var pct = isNum(it[1]) ? Math.max(0, Math.min(100, it[1] / it[2] * 100)) : 0;
        return '<div class="bar-row"><span>' + esc(it[0]) + '</span><span class="bar-track"><span class="bar-fill" style="display:block;width:' + pct.toFixed(1) + '%;background:' + it[3] + '"></span></span><span class="bar-val">' + fmtNum(it[1], 4) + '</span></div>';
      }).join('') + '</div>';
    }
    box.innerHTML = '<h3>Confronto motori e baseline</h3><p class="small muted">Confronto affiancato di gate, metriche e baseline obbligatori. Le barre ROC-AUC sono su scala 0–1.</p>' +
      (rows.length ? '<div class="table-wrap"><table class="plain compare-table"><thead><tr><th scope="col">Motore</th><th scope="col">Metrica</th><th scope="col">Valore</th><th scope="col">Baseline</th><th scope="col">Dettaglio</th><th scope="col">Gate</th><th scope="col">Stato</th></tr></thead><tbody>' + rows.join('') + '</tbody></table></div>' : emptyHtml('Nessun confronto disponibile.')) +
      bars + '<div class="gate-checks">' + gateBoxesHtml(DATA.gate || {}) + '</div>';
  }

  function renderRecorderTable() {
    var box = $('#rec-table');
    if (!box) return;
    var rows = (DATA.recorder && DATA.recorder.rows) || [];
    var f = (state.rec.tableFilter || '').toLowerCase();
    rows = rows.filter(function (r) {
      if (!f) return true;
      return [r.date, (r.rv_files || []).join(' '), (r.dwd_files || []).join(' '), r.rv_frames, r.dwd_cells, r.seed_cells].join(' ').toLowerCase().indexOf(f) >= 0;
    });
    var getters = {
      date: function (r) { return r.date; }, rv_frames: function (r) { return r.rv_frames; }, rv_echo_pct: function (r) { return r.rv_echo_pct; },
      dwd_cells: function (r) { return r.dwd_cells; }, dwd_positives: function (r) { return r.dwd_positives; }, dwd_events: function (r) { return r.dwd_events; }, seed_cells: function (r) { return r.seed_cells; }, seed_positives: function (r) { return r.seed_positives; }
    };
    rows = sortBy(rows, state.rec.tableSort, getters);
    var s = state.rec.tableSort;
    var head = '<thead><tr>' + sortHeader('Data (UTC)', 'date', s) + sortHeader('RainViewer frame (file · byte)', 'rv_frames', s) + '<th scope="col">Primo → ultimo frame</th>' +
      sortHeader('Echo medio', 'rv_echo_pct', s) + sortHeader('DWD celle (positive)', 'dwd_cells', s) + sortHeader('DWD eventi', 'dwd_events', s) + sortHeader('Seed celle (positive)', 'seed_cells', s) + '<th scope="col">File DWD (events/*.jsonl)</th></tr></thead>';
    var body = rows.map(function (r) {
      var rvTxt = (r.rv_frames != null ? fmtInt(r.rv_frames) : 'n.d.') + ((r.rv_files || []).length || r.rv_bytes != null ? '<span class="stack small muted">' + esc((r.rv_files || []).join(', ') || 'n.d.') + ' · ' + esc(fmtBytes(r.rv_bytes)) + '</span>' : '');
      var rng = 'n.d.';
      if (r.rv_first && r.rv_last) {
        var f1 = parseDate(r.rv_first), l1 = parseDate(r.rv_last);
        if (f1 && l1) rng = (fmtDt(r.rv_first).slice(0, 10) === fmtDt(r.rv_last).slice(0, 10)) ? (hm(r.rv_first) + '–' + hm(r.rv_last) + ' UTC') : (fmtDt(r.rv_first).slice(0, 16) + ' → ' + fmtDt(r.rv_last).slice(0, 16));
      }
      var echo = isNum(r.rv_echo_pct) ? fmtNum(r.rv_echo_pct, 1, false) + '%' : 'n.d.';
      var dwdTxt = fmtInt(r.dwd_cells) + ' (' + fmtInt(r.dwd_positives) + ')';
      var seedTxt = fmtInt(r.seed_cells) + ' (' + fmtInt(r.seed_positives) + ')';
      return '<tr><th scope="row">' + esc(r.date) + '</th><td>' + rvTxt + '</td><td>' + esc(rng) + '</td><td>' + esc(echo) + '</td><td>' + esc(dwdTxt) + '</td><td>' + fmtInt(r.dwd_events) + '</td><td>' + esc(seedTxt) + '</td><td>' + esc((r.dwd_files || []).join(', ') || '—') + '</td></tr>';
    }).join('');
    if (!rows.length) body = '<tr class="row-empty"><td colspan="8">Nessun dato di recorder corrisponde ai filtri.</td></tr>';
    var rec = (DATA.summary && DATA.summary.recorder) || {};
    var seed = rec.seed || {}, st = rec.state || {};
    var notes = '<p class="small muted">Recorder DWD: ultimo XML mesociclone controllato <code>' + esc(st.last_meso_file || 'n.d.') + '</code> (stato aggiornato ' + esc(fmtDt(st.updated_at)) + '); celle registrate dal recorder: ' + fmtInt(rec.dwd_recorded_cells) + ' (positive ' + fmtInt(rec.dwd_recorded_positives) + ') in ' + fmtInt((rec.dwd_event_files || []).length) + ' file <code>events/*.jsonl</code>. Seed statico separato: ' + fmtInt(seed.n_cells) + ' celle, ' + fmtInt(seed.n_positives) + ' positivi, ' + fmtInt(seed.n_events) + ' eventi. ORD 24 h non implementato.</p>' +
      '<p class="small muted">RainViewer: ' + fmtInt(rec.rv_frames_total) + ' frame totali in ' + fmtInt(rec.rv_files_total) + ' file (' + esc(fmtBytes(rec.rv_bytes_total)) + '); primo frame ' + esc(fmtDt(rec.rv_first)) + ', ultimo ' + esc(fmtDt(rec.rv_last)) + '. Dati usati solo come contesto di ricerca non commerciale.</p>';
    box.innerHTML = '<table><caption>Recorder: una riga per giorno UTC con dati registrati o celle del seed. RainViewer = frame JSONL in data/rainviewer/; DWD = celle etichettate in data/structure_ml/events/*.jsonl (i volumi HDF5 non sono committati); seed = data/structure_ml/seed_cells_108.json.</caption>' + head + '<tbody>' + body + '</tbody></table>' + notes;
  }
  function initRecorderControls() {
    $$('[data-rec-window]').forEach(function (b) { b.addEventListener('click', function () { state.rec.window = b.getAttribute('data-rec-window'); state.rec.zoom = null; state.rec.pinnedEcho = null; renderRecorderCharts(); }); });
    var rz = $('#rec-reset-zoom'); if (rz) rz.addEventListener('click', function () { state.rec.zoom = null; state.rec.pinnedEcho = null; renderRecorderCharts(); });
    var f = $('#rec-table-filter'); if (f) f.addEventListener('input', function () { state.rec.tableFilter = f.value; renderRecorderTable(); });
    attachSort($('#rec-table'), state.rec.tableSort, renderRecorderTable);
  }
  function renderRecorderTab() {
    renderRecorderCharts();
    renderComparePanel();
    renderRecorderTable();
  }

  function renderMethodTab() {
    var el = $('#gate-method');
    if (!el) return;
    var boxes = gateBoxesHtml(DATA.gate || {});
    el.innerHTML = boxes || emptyHtml('Nessun gate disponibile in metrics/gate.json.');
  }

  /* ------------------------------------------------------------------ */
  /* Italia — multi-lead national evaluation (Engine A)                 */
  /* ------------------------------------------------------------------ */
  var IT_LEADS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60];
  var IT_LEAD_NAMES = {};
  IT_LEADS.forEach(function (l) { IT_LEAD_NAMES[l] = '+' + l + ' min'; });

  function itModels() {
    var it = (DATA && DATA.italia) || {};
    if (Array.isArray(it.models) && it.models.length) return it.models;
    return it.available === false ? [] : [it];
  }
  function itData() {
    var it = (DATA && DATA.italia) || {};
    var models = itModels();
    if (!models.length) return it;
    var found = null, first = null, def = null;
    models.forEach(function (m) {
      if (!m || !m.available) return;
      if (!first) first = m;
      if (m.key === state.it.model) found = m;
      if (m.key === it.default_model) def = m;
    });
    if (!found) found = def || first || models[0];
    if (found && found.key) state.it.model = found.key;
    return found || it;
  }
  function itExcluded(it) { return (it && it.excluded_leads) || []; }
  function itSnapLead(lead, it) {
    var ex = itExcluded(it), v = parseInt(lead, 10) || 30;
    var l = Math.max(5, Math.min(60, Math.round(v / 5) * 5));
    while (l >= 5 && ex.indexOf(l) >= 0) l -= 5;
    if (l < 5) { l = 5; while (l <= 60 && ex.indexOf(l) >= 0) l += 5; }
    return Math.min(60, l);
  }
  function itB64Bytes(b64) {
    try {
      var bin = atob(b64 || '');
      var a = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
      return a;
    } catch (e) { return null; }
  }
  function itTiles(it) {
    if (state.it._tiles && state.it._tilesRef === it) return state.it._tiles;
    var g = it.grid || {};
    var bytes = itB64Bytes(g.tiles_latlon_b64 || '');
    if (!bytes || !bytes.length) { state.it._tiles = []; return []; }
    var dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    var n = Math.floor(bytes.length / 4), sc = g.latlon_scale || 100, out = [];
    for (var i = 0; i < n; i++) out.push({ lat: dv.getUint16(i * 4, true) / sc, lon: dv.getUint16(i * 4 + 2, true) / sc });
    state.it._tiles = out; state.it._tilesRef = it;
    return out;
  }
  function itPeriodKeys(it) {
    var keys = ['val', 'prod', 'live', 'all81'], out = [];
    keys.forEach(function (k) { if (it.periods && it.periods[k]) out.push(k); });
    Object.keys(it.periods || {}).forEach(function (k) { if (out.indexOf(k) < 0) out.push(k); });
    return out;
  }
  function itPeriodLabel(it, k) { return ((it.labels && it.labels[k]) || (it.periods && it.periods[k] && it.periods[k].label) || k); }
  function itLeadRec(periodDoc, lead) {
    var ls = (periodDoc && periodDoc.leads) || [];
    for (var i = 0; i < ls.length; i++) if (ls[i].lead_min === lead) return ls[i];
    return null;
  }
  function itDayInPeriod(d, period) {
    if (period === 'all81') return d.period === 'val' || d.period === 'train' || d.period === 'all81';
    return d.period === period;
  }
  function itSkillPctFromByte(b) { return b === 255 ? null : (b * 2 - 100); }
  function itSkillColor(pct) {
    if (pct == null || !isFinite(pct)) return 'rgb(22,33,58)';
    var t = Math.max(-1, Math.min(1, pct / 50));
    var c0 = [38, 52, 82], cpos = [52, 211, 153], cneg = [251, 113, 133];
    var c1 = t >= 0 ? cpos : cneg, f = Math.abs(t);
    var r = Math.round(c0[0] + (c1[0] - c0[0]) * f), g = Math.round(c0[1] + (c1[1] - c0[1]) * f), b = Math.round(c0[2] + (c1[2] - c0[2]) * f);
    return 'rgb(' + r + ',' + g + ',' + b + ')';
  }
  function itMapBounds(tiles) {
    var lonMin = 99, lonMax = -99, latMin = 99, latMax = -99;
    tiles.forEach(function (t) { if (t.lon < lonMin) lonMin = t.lon; if (t.lon > lonMax) lonMax = t.lon; if (t.lat < latMin) latMin = t.lat; if (t.lat > latMax) latMax = t.lat; });
    return { lonMin: lonMin - 0.25, lonMax: lonMax + 0.25, latMin: latMin - 0.25, latMax: latMax + 0.25 };
  }
  function itProject(lat, lon, b, W, H, pad) {
    var x = pad + (lon - b.lonMin) / (b.lonMax - b.lonMin) * (W - 2 * pad);
    var y = pad + (b.latMax - lat) / (b.latMax - b.latMin) * (H - 2 * pad);
    return [x, y];
  }
  function itPointer(el, ev, W, H) {
    var r = el.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    return { x: (ev.clientX - r.left) * W / r.width, y: (ev.clientY - r.top) * H / r.height, cx: ev.clientX, cy: ev.clientY };
  }
  function itPlaceTip(tip, wrap, cx, cy, html) {
    if (!tip || !wrap) return;
    var wr = wrap.getBoundingClientRect();
    tip.innerHTML = html;
    tip.classList.add('show');
    var tw = tip.offsetWidth || 200, th = tip.offsetHeight || 60;
    var x = cx - wr.left + 12, y = cy - wr.top + 12;
    if (x + tw > wr.width - 4) x = Math.max(4, cx - wr.left - tw - 12);
    if (y + th > wr.height - 4) y = Math.max(4, cy - wr.top - th - 12);
    tip.style.left = Math.round(x) + 'px';
    tip.style.top = Math.round(y) + 'px';
  }
  function itHideTip(tip) { if (tip) tip.classList.remove('show'); }

  function itState() {
    var it = itData();
    if (!it.available) return it;
    var keys = itPeriodKeys(it);
    if (!state.it.period || keys.indexOf(state.it.period) < 0) state.it.period = keys.indexOf('val') >= 0 ? 'val' : keys[0];
    if (IT_LEADS.indexOf(state.it.lead) < 0 || itExcluded(it).indexOf(state.it.lead) >= 0) state.it.lead = itSnapLead(30, it);
    if (!state.it._tiles || state.it._tilesRef !== it) itTiles(it);
    return it;
  }

  function itInitPeriodOptions(it) {
    var sel = $('#it-period');
    if (!sel) return;
    sel.innerHTML = itPeriodKeys(it).map(function (k) { return '<option value="' + esc(k) + '">' + esc(itPeriodLabel(it, k)) + '</option>'; }).join('');
    sel.value = state.it.period;
    sel.onchange = function () {
      state.it.period = sel.value; state.it.zoom = null; state.it.pinnedSkill = null; state.it.pinnedMse = null; state.it.pinnedTile = null;
      state.it.dayScope = 'period';
      var dscope = $('#it-day-scope'); if (dscope) dscope.value = 'period';
      renderItaliaDynamic();
    };
  }

  function itInitLeadSlider(it) {
    var lead = $('#it-lead');
    if (!lead) return;
    state.it.lead = IT_LEADS.indexOf(state.it.lead) < 0 || itExcluded(it).indexOf(state.it.lead) >= 0 ? itSnapLead(state.it.lead, it) : state.it.lead;
    lead.value = String(state.it.lead);
    var out = $('#it-lead-val'); if (out) out.textContent = IT_LEAD_NAMES[state.it.lead];
    var timer = null;
    lead.oninput = function () {
      var snapped = itSnapLead(lead.value, it);
      if (String(snapped) !== String(lead.value)) lead.value = String(snapped);
      state.it.lead = snapped;
      if (out) out.textContent = IT_LEAD_NAMES[state.it.lead];
      if (timer) clearTimeout(timer);
      timer = setTimeout(renderItaliaDynamic, 35);
    };
  }

  function itInitModelNote(it) {
    var line = $('#it-model-line'), note = $('#it-model-note');
    var m = it.model || {};
    if (line) {
      var ex = itExcluded(it);
      line.innerHTML = 'Modello valutato: <strong>' + esc(it.label || m.model_version || 'n.d.') + '</strong> · <code>' + esc(m.model_version || 'n.d.') + '</code> · file <code>' + esc(it.metrics_file || 'n.d.') + '</code> · generato ' + esc(fmtDt(it.generated_at)) + (ex.length ? ' · lead non addestrati esclusi: ' + esc(ex.map(function (l) { return '+' + l; }).join(', ')) : '');
    }
    if (note) {
      var top = (DATA && DATA.italia) || {};
      if (top.real_available) note.textContent = (it.key === 'real') ? 'Stai vedendo il modello SPERIMENTALE reale 3A (REAL_RADAR): il periodo «val» è il test indipendente 1-16 dic.' : 'Stai vedendo il modello seed multi-lead; il modello reale 3A è disponibile in questo selettore.';
      else note.textContent = 'Valutazione del solo modello seed multi-lead — il modello reale 3A non è ancora stato valutato su tutta l\'Italia.';
    }
  }

  function initItaliaControls() {
    var it = itData();
    if (!it.available) return;
    itState();
    var msel = $('#it-model-select');
    if (msel) {
      var models = itModels();
      msel.innerHTML = models.map(function (m) {
        var ok = m.available === true;
        return '<option value="' + esc(m.key || '') + '"' + (ok ? '' : ' disabled') + '>' +
          esc((m.label || m.key || 'n.d.') + (ok ? '' : ' — non disponibile')) + '</option>';
      }).join('');
      msel.value = it.key || '';
      msel.onchange = function () {
        state.it.model = msel.value; state.it.period = null; state.it.lead = 30; state.it.zoom = null;
        state.it.pinnedSkill = null; state.it.pinnedMse = null; state.it.pinnedTile = null;
        state.it.dayScope = 'period'; state.it.dayFilter = '';
        var df = $('#it-day-filter'); if (df) df.value = '';
        var dscope = $('#it-day-scope'); if (dscope) dscope.value = 'period';
        var nit = itState();
        itInitModelNote(nit); itInitPeriodOptions(nit); itInitLeadSlider(nit);
        renderItaliaTab();
      };
    }
    itInitModelNote(it);
    itInitPeriodOptions(it);
    itInitLeadSlider(it);
    var df = $('#it-day-filter');
    if (df) df.addEventListener('input', function () { state.it.dayFilter = df.value; renderItDayTable(); });
    var ds = $('#it-day-scope');
    if (ds) ds.addEventListener('change', function () { state.it.dayScope = ds.value; renderItDayTable(); });
    var map = $('#it-map-canvas');
    if (map) {
      map.addEventListener('pointermove', function (ev) { itMapHover(ev, false); });
      map.addEventListener('pointerleave', function () { if (state.it.pinnedTile == null) itHideTip($('#it-map-tip')); });
      map.addEventListener('click', function (ev) {
        var hit = itMapHit(ev);
        if (hit) { state.it.pinnedTile = (state.it.pinnedTile === hit.idx) ? null : hit.idx; if (state.it.pinnedTile == null) itHideTip($('#it-map-tip')); else itMapHover(ev, true); }
      });
    }
    ['pred', 'obs', 'pers'].forEach(function (k) {
      var cv = $('#it-case-' + k);
      if (!cv) return;
      cv.addEventListener('pointermove', function (ev) { itCaseHover(ev); });
      cv.addEventListener('pointerleave', function () { itHideTip($('#it-case-tip')); });
      cv.addEventListener('pointerdown', function (ev) { itCaseHover(ev); });
    });
  }

  function itMapHit(ev) {
    var map = $('#it-map-canvas');
    var centers = state.it._mapCenters;
    if (!map || !centers || !centers.length) return null;
    var p = itPointer(map, ev, map.width, map.height);
    if (!p) return null;
    var best = null, bd = 1e9;
    for (var i = 0; i < centers.length; i++) {
      var c = centers[i];
      var d = (p.x - c.x) * (p.x - c.x) + (p.y - c.y) * (p.y - c.y);
      if (d < bd) { bd = d; best = c; }
    }
    var lim = (best && best.r ? best.r + 2 : 9) * (best && best.r ? best.r + 2 : 9);
    var acc = Math.max(lim, 64);
    return bd <= acc ? best : null;
  }
  function itMapHover(ev, pinned) {
    var it = itState();
    if (!it.available) return;
    var tip = $('#it-map-tip'), wrap = $('#it-map-wrap');
    var hit = itMapHit(ev);
    if (!hit) { if (!pinned) itHideTip(tip); return; }
    var pct = itSkillPctFromByte(hit.byte);
    var p = state.it.period, lead = state.it.lead;
    var html = '<div class="tt-title">Tile #' + hit.idx + ' · ' + fmtNum(hit.tile.lat, 2) + '°N, ' + fmtNum(hit.tile.lon, 2) + '°E</div>' +
      '<div class="tt-row"><span class="sw" style="background:' + itSkillColor(pct) + '"></span><span>Skill ' + esc(IT_LEAD_NAMES[lead]) + '</span><b>' + (pct == null ? 'n.d. (SSE pers. 0)' : fmtNum(pct, 1, true) + '%') + '</b></div>' +
      '<div class="tt-note">' + esc(itPeriodLabel(it, p)) + ' · 16×16 km (passo 12 km) · pixel di terra del tile</div>';
    itPlaceTip(tip, wrap, ev.clientX, ev.clientY, html);
  }

  function itCaseHit(canvas, ev) {
    var centers = state.it._caseCenters;
    if (!canvas || !centers) return null;
    var p = itPointer(canvas, ev, canvas.width, canvas.height);
    if (!p) return null;
    var best = null, bd = 1e9;
    for (var i = 0; i < centers.length; i++) {
      var c = centers[i];
      var d = (p.x - c.x) * (p.x - c.x) + (p.y - c.y) * (p.y - c.y);
      if (d < bd) { bd = d; best = c; }
    }
    var r = best ? best.r + 2 : 10;
    return bd <= r * r ? best : null;
  }
  function itCaseHover(ev) {
    var it = itState();
    if (!it.available || !it.case) return;
    var canvas = ev.currentTarget;
    var hit = itCaseHit(canvas, ev);
    var tip = $('#it-case-tip'), wrap = $('#it-case-wrap');
    if (!hit) { itHideTip(tip); return; }
    var li = Math.round((state.it.lead - 5) / 5);
    var cs = it.case, pred = itB64Bytes((cs.pred_b64 || [])[li]), obs = itB64Bytes((cs.obs_b64 || [])[li]), pers = itB64Bytes((cs.pers_b64 || [])[li]);
    if (!pred || !obs || !pers) return;
    var tile = itTiles(it)[hit.idx] || {};
    var html = '<div class="tt-title">Tile #' + hit.idx + ' · ' + fmtNum(tile.lat, 2) + '°N, ' + fmtNum(tile.lon, 2) + '°E · ' + esc(IT_LEAD_NAMES[state.it.lead]) + '</div>' +
      '<div class="tt-row"><span class="sw" style="background:' + rainColor(pred[hit.idx]) + '"></span><span>ML</span><b>' + fmtNum(qToRain(pred[hit.idx]), 2) + ' mm/h</b></div>' +
      '<div class="tt-row"><span class="sw" style="background:' + rainColor(obs[hit.idx]) + '"></span><span>Osservato</span><b>' + fmtNum(qToRain(obs[hit.idx]), 2) + ' mm/h</b></div>' +
      '<div class="tt-row"><span class="sw" style="background:' + rainColor(pers[hit.idx]) + '"></span><span>Persistenza</span><b>' + fmtNum(qToRain(pers[hit.idx]), 2) + ' mm/h</b></div>' +
      '<div class="tt-note">valore = media q sul tile (log1p), convertito in mm/h</div>';
    itPlaceTip(tip, wrap, ev.clientX, ev.clientY, html);
  }

  function renderItCards(it) {
    var box = $('#it-cards');
    if (!box) return;
    var p = state.it.period, lead = state.it.lead;
    var pd = (it.periods || {})[p] || {};
    var lr = itLeadRec(pd, lead) || {};
    var m = it.model || {}, g = it.grid || {};
    var cards = [];
    var isReal = it.key === 'real' || !!m.selected_variant || !!(m.dataset && m.dataset.n_train);
    var modelRows;
    if (isReal) {
      var ds = m.dataset || {};
      modelRows = [
        ['Versione valutata', '<code>' + esc(m.model_version || 'n.d.') + '</code>'],
        ['Stato', 'SPERIMENTALE (livello ' + esc(String(m.level != null ? m.level : 1)) + '), <strong>non attivo</strong> · variante <code>' + esc(m.selected_variant || 'n.d.') + '</code>'],
        ['Contesto', 'radar 3 frame 16×16 + orografia + ora; RainViewer/NWP assenti (maschera 0), come nel training'],
        ['Dataset training', 'REAL_RADAR: ' + fmtInt(ds.n_days_train) + ' gg train / ' + fmtInt(ds.n_days_validation) + ' val / ' + fmtInt(ds.n_days_test) + ' test · 1-16 dic = test indipendente'],
        ['Lead', fmtInt((m.leads_min || IT_LEADS).length - itExcluded(it).length) + ' addestrati' + (itExcluded(it).length ? ' (+' + itExcluded(it).join(', +') + ' esclusi: n.d., nessun target in train/validation)' : '')],
        ['File metriche', '<code>' + esc(it.metrics_file || 'n.d.') + '</code> · generato ' + esc(fmtDt(it.generated_at))],
        ['Checkpoint', '<code>' + esc(m.checkpoint || 'n.d.') + '</code> · sha <code>' + esc(String(m.checkpoint_sha256 || '').slice(0, 12)) + '…</code>']
      ];
    } else {
      modelRows = [
        ['Versione valutata', '<code>' + esc(m.model_version || 'n.d.') + '</code>'],
        ['Checkpoint corrente', (it.current_model_version && it.current_model_version !== m.model_version) ? ('<code>' + esc(it.current_model_version) + '</code> <span class="small muted">(più recente; le metriche storiche restano quelle del modello valutato)</span>') : '<span class="muted">coincide</span>'],
        ['Creato', esc(fmtDt(m.created_at))],
        ['Feature input', fmtInt((m.features || {}).in_dim) + ' dim (' + fmtInt(((m.features || {}).blocks || []).length) + ' blocchi)'],
        ['Lead', fmtInt((m.leads_min || IT_LEADS).length) + ' · +5 → +60 min'],
        ['File metriche', '<code>' + esc(it.metrics_file || 'n.d.') + '</code> · generato ' + esc(fmtDt(it.generated_at))],
        ['Stato', 'candidato shadow, <strong>non attivo</strong>']
      ];
    }
    cards.push('<article class="card"><h3>Modello valutato · nowcast_ml multi-lead</h3><div class="badges">' + (isReal ? badge('EXPERIMENTAL', 'warn') + ' ' + badge('Real 3A · ' + (m.selected_variant || 'seed'), 'shadow') : statusBadge(m.status || 'shadow_candidate', false) + ' ' + badge('lead +5…+60', 'shadow')) + '</div>' +
      kv(modelRows) + '</article>');
    var best = null, worst = null;
    (pd.leads || []).forEach(function (l) { if (!isNum(l.skill_vs_persistence)) return; if (!best || l.skill_vs_persistence > best.skill_vs_persistence) best = l; if (!worst || l.skill_vs_persistence < worst.skill_vs_persistence) worst = l; });
    cards.push('<article class="card"><h3>Copertura nazionale</h3><div class="badges">' + badge(fmtInt(g.n_tiles) + ' tile', 'neutral') + ' ' + badge(fmtInt(g.land_pixels) + ' px terra', 'neutral') + '</div>' +
      kv([
        ['Area valutata', fmtNum((g.land_area_km2 || 0) / 1000, 1) + ' mila km² · 100% terra'],
        ['Tile', '16×16 km · passo 12 km'],
        ['Giorni totali', fmtInt((it.days || []).length) + ' (seed 81 + live/prod)'],
        ['Periodo scelto', esc(itPeriodLabel(it, p)) + ' · ' + fmtInt(pd.n_days) + ' gg · ' + fmtInt(pd.n_issues) + ' slot' + ((pd.model_versions || []).length ? '<span class="stack small muted">modello: ' + esc(pd.model_versions.join(', ')) + '</span>' : '')],
        ['Lead migliori / peggiori', best ? ('+' + best.lead_min + ' (' + fmtPct(best.skill_vs_persistence, 1, true) + ') / +' + worst.lead_min + ' (' + fmtPct(worst.skill_vs_persistence, 1, true) + ')') : 'n.d.']
      ]) + '</article>');
    var ci = lr.delta_mse_q_bootstrap || {};
    var th = lr.thresholds || {};
    var thTxt = ['0.5', '2.0', '5.0'].map(function (t) {
      var x = th[t] || {}; var ml = x.ml || {}, pe = x.persistence || {};
      return '<span class="stack small">CSI@' + esc(t) + ' mm/h: ML ' + fmtNum(ml.csi, 3) + ' vs pers ' + fmtNum(pe.csi, 3) + '</span>';
    }).join('');
    cards.push('<article class="card"><h3>Lead ' + esc(IT_LEAD_NAMES[lead]) + ' · periodo scelto</h3>' +
      kv([
        ['Stato lead', lr.excluded ? '<strong>non addestrato</strong> (escluso dal modello; metriche n.d.)' : 'valutato'],
        ['MSE ML / persistenza', '<span class="big">' + fmtNum(lr.mse_model_q, 2) + '</span> vs ' + fmtNum(lr.mse_persistence_q, 2) + ' q²'],
        ['Skill vs persistenza', skillHtml(lr.skill_vs_persistence)],
        ['ΔMSE IC90', '[' + fmtNum((ci.ci90 || [])[0], 2) + '; ' + fmtNum((ci.ci90 || [])[1], 2) + '] q²'],
        ['ΔMSE IC95', '[' + fmtNum((ci.ci95 || [])[0], 2) + '; ' + fmtNum((ci.ci95 || [])[1], 2) + '] q²'],
        ['Soglie (pixel terra)', thTxt]
      ]) + '</article>');
    var pc = it.production_comparison;
    if (pc && pc.mean_csi_9cells) {
      var mc = pc.mean_csi_9cells;
      var verdict = (isNum(mc.ml_italia) && isNum(mc.v2_orog)) ? (mc.ml_italia >= mc.v2_orog ? 'ML ≥ v2 sul CSI medio (9 celle)' : 'ML < v2 sul CSI medio: il ML non batte la produzione') : 'confronto non disponibile';
      cards.push('<article class="card"><h3>Confronto produzione v2</h3><div class="badges">' + badge(fmtInt(pc.n_slots_matched_orog_verified) + ' slot comuni', 'neutral') + '</div>' +
        kv([
          ['CSI medio (lead 15/30/60 × soglie)', '<strong>' + fmtNum(mc.ml_italia, 3) + '</strong> ML Italia<br>' + fmtNum(mc.v2_orog, 3) + ' v2 (orog) · ' + fmtNum(mc.v2_no_orog, 3) + ' v2 (no_orog)'],
          ['Persistenza', fmtNum(mc.persistence_italia, 3) + ' Italia · ' + fmtNum(mc.v2_persistenza_orog, 3) + ' v2'],
          ['Verdetto onesto', esc(verdict)],
          ['Limite', 'domini diversi (terra 305k px vs dominio nowcast ~0,89M px); solo CSI/POD/FAR, niente MSE v2']
        ]) + '</article>');
    } else {
      cards.push('<article class="card"><h3>Confronto produzione v2</h3><div class="badges">' + badge('non disponibile', 'warn') + '</div>' + emptyHtml('Serie ufficiale nowcast_verification.json non inclusa in questa build.') + '</article>');
    }
    box.innerHTML = cards.join('');
  }

  function renderItMap(it) {
    var cv = $('#it-map-canvas'), note = $('#it-map-note'), tip = $('#it-map-tip');
    if (!cv) return;
    var p = state.it.period, lead = state.it.lead;
    var maps = it.maps || {};
    var m = maps[p];
    var ctx = cv.getContext && cv.getContext('2d');
    var tiles = itTiles(it);
    var W = cv.width, H = cv.height, pad = 16;
    if (ctx) { ctx.clearRect(0, 0, W, H); ctx.fillStyle = '#0b1020'; ctx.fillRect(0, 0, W, H); }
    state.it._mapCenters = null;
    if (itExcluded(it).indexOf(lead) >= 0) {
      if (note) note.textContent = 'Lead ' + IT_LEAD_NAMES[lead] + ' non addestrato (escluso dal modello ' + ((it.model || {}).model_version || '') + '): nessuna mappa né metrica. Scegli un altro lead.';
      if (ctx) { ctx.fillStyle = '#9fb0cc'; ctx.font = '16px system-ui,sans-serif'; ctx.fillText('Lead ' + IT_LEAD_NAMES[lead] + ' escluso (non addestrato)', 30, H / 2); }
      itHideTip(tip);
      return;
    }
    if (!m || !m[String(lead)]) {
      if (note) note.textContent = 'Mappa di skill non disponibile per il periodo «' + itPeriodLabel(it, p) + '» (disponibile per validazione, produzione e live). La tabella per lead e i grafici giornalieri restano disponibili.';
      if (ctx) { ctx.fillStyle = '#9fb0cc'; ctx.font = '16px system-ui,sans-serif'; ctx.fillText('Mappa non disponibile per questo periodo', 30, H / 2); }
      itHideTip(tip);
      return;
    }
    var bytes = itB64Bytes(m[String(lead)]);
    if (!bytes || !tiles.length) { if (note) note.textContent = 'Dati mappa assenti.'; return; }
    var b = itMapBounds(tiles);
    var sx = (16 / (111.0 * Math.cos(42 * Math.PI / 180))) / (b.lonMax - b.lonMin) * (W - 2 * pad);
    var sy = (16 / 111.0) / (b.latMax - b.latMin) * (H - 2 * pad);
    var s = Math.max(3, Math.min(sx, sy, 14));
    var centers = [];
    for (var i = 0; i < tiles.length; i++) {
      var t = tiles[i];
      var c = itProject(t.lat, t.lon, b, W, H, pad);
      centers.push({ x: c[0], y: c[1], idx: i, r: s / 2, byte: bytes[i], tile: t });
    }
    if (ctx) {
      for (var j = 0; j < centers.length; j++) {
        var cc = centers[j];
        ctx.fillStyle = itSkillColor(itSkillPctFromByte(cc.byte));
        ctx.fillRect(cc.x - s / 2, cc.y - s / 2, s, s);
      }
    }
    state.it._mapCenters = centers;
    if (note) {
      var pd = (it.periods || {})[p] || {};
      var lr = itLeadRec(pd, lead) || {};
      var ci = lr.delta_mse_q_bootstrap || {};
      note.textContent = 'Lead ' + IT_LEAD_NAMES[lead] + ' · ' + itPeriodLabel(it, p) + ' (' + fmtInt(pd.n_days) + ' gg). Skill aggregata ' + fmtPct(lr.skill_vs_persistence, 2, true) + ' · MSE ' + fmtNum(lr.mse_model_q, 2) + ' vs persistenza ' + fmtNum(lr.mse_persistence_q, 2) + ' q² · IC90 ΔMSE [' + fmtNum((ci.ci90 || [])[0], 2) + '; ' + fmtNum((ci.ci90 || [])[1], 2) + ']. Passa il mouse/tocca un tile per i valori; clic per fissare.';
    }
  }

  function renderItCharts(it) {
    var p = state.it.period, lead = state.it.lead;
    var days = (it.days || []).filter(function (d) { return itDayInPeriod(d, p); });
    var pts = days.map(function (d) {
      var lr = itLeadRec({ leads: d.leads || [] }, lead) || {};
      return {
        date: d.date, skill: isNum(lr.skill_vs_persistence) ? lr.skill_vs_persistence * 100 : null,
        mse_model: lr.mse_model_q, mse_persist: lr.mse_persistence_q, n: d.n_pixels, n_issues: d.n_issues,
        period: d.period, slots: (d.issue_times_utc || []).join(',')
      };
    }).sort(function (a, b) { return String(a.date).localeCompare(String(b.date)); });
    var skillSeries = [
      { key: 'skill', label: 'Skill ML vs persistenza', color: COLORS.model, get: function (x) { return x.skill; }, fmt: function (v) { return fmtNum(v, 2, true) + '%'; } },
      { key: 'baseline', label: 'Baseline persistenza (0%)', color: COLORS.baseline, dash: true, get: function () { return 0; }, fmt: function (v) { return fmtNum(v, 2, false) + '%'; } }
    ];
    var mseSeries = [
      { key: 'model', label: 'MSE modello', color: COLORS.model, get: function (x) { return x.mse_model; }, fmt: function (v) { return fmtNum(v, 2) + ' q²'; } },
      { key: 'persist', label: 'MSE persistenza', color: COLORS.persist, get: function (x) { return x.mse_persist; }, fmt: function (v) { return fmtNum(v, 2) + ' q²'; } }
    ];
    var common = {
      points: pts, zoom: state.it.zoom,
      yTickFmt: function (v) { return fmtNum(v, 0); }, xLabel: function (x) { return shortDate(x.date); },
      xTitle: function (x) { return fmtDt(x.date, false) + ' · ' + (x.n_issues || 0) + ' slot'; },
      includeZero: true,
      onZoom: function (z) { state.it.zoom = z; state.it.pinnedSkill = null; state.it.pinnedMse = null; renderItCharts(it); }
    };
    renderLineChart($('#it-chart-skill'), Object.assign({}, common, {
      series: skillSeries, hidden: state.it.hiddenSkill, pinnedIdx: state.it.pinnedSkill,
      yTickFmt: function (v) { return fmtNum(v, 0) + '%'; },
      tipExtra: function (x) { return 'MSE ' + fmtNum(x.mse_model, 2) + ' vs persistenza ' + fmtNum(x.mse_persist, 2) + ' q² · ' + (x.n_issues || 0) + ' slot'; },
      ariaLabel: 'Skill giornaliera Italia ' + IT_LEAD_NAMES[lead], emptyText: 'Nessun giorno per il periodo selezionato.',
      onPin: function (i) { state.it.pinnedSkill = i; renderItCharts(it); }
    }));
    renderLineChart($('#it-chart-mse'), Object.assign({}, common, {
      series: mseSeries, hidden: state.it.hiddenMse, pinnedIdx: state.it.pinnedMse,
      tipExtra: function (x) { return isNum(x.skill) ? 'Skill ' + fmtNum(x.skill, 2, true) + '%' : ''; },
      ariaLabel: 'MSE giornaliero Italia ' + IT_LEAD_NAMES[lead], emptyText: 'Nessun giorno per il periodo selezionato.',
      onPin: function (i) { state.it.pinnedMse = i; renderItCharts(it); }
    }));
  }

  function renderItLeadTable(it) {
    var box = $('#it-lead-table');
    if (!box) return;
    var p = state.it.period, pd = (it.periods || {})[p] || {};
    var rows = pd.leads || [];
    var ex = itExcluded(it);
    if (!rows.length) { box.innerHTML = emptyHtml('Nessun lead disponibile per il periodo.'); return; }
    var body = rows.map(function (l) {
      var sel = l.lead_min === state.it.lead;
      if (l.excluded || ex.indexOf(l.lead_min) >= 0) {
        return '<tr class="it-excluded"><th scope="row"><button type="button" class="btn ghost it-lead-pick" data-lead="' + l.lead_min + '" aria-pressed="false" disabled>' + esc(IT_LEAD_NAMES[l.lead_min]) + '</button></th>' +
          '<td colspan="8" class="muted">non addestrato / escluso dal modello: nessun target osservato in train/validation → metriche n.d.</td></tr>';
      }
      var ci = l.delta_mse_q_bootstrap || {}, th = l.thresholds || {};
      function csiCell(t) {
        var x = th[t] || {}, ml = x.ml || {}, pe = x.persistence || {};
        return fmtNum(ml.csi, 3) + ' <span class="muted">/ ' + fmtNum(pe.csi, 3) + '</span>';
      }
      return '<tr' + (sel ? ' class="it-sel"' : '') + '><th scope="row"><button type="button" class="btn ghost it-lead-pick" data-lead="' + l.lead_min + '" aria-pressed="' + (sel ? 'true' : 'false') + '">' + esc(IT_LEAD_NAMES[l.lead_min]) + '</button></th>' +
        '<td>' + fmtNum(l.mse_model_q, 2) + '</td><td>' + fmtNum(l.mse_persistence_q, 2) + '</td>' +
        '<td>' + skillHtml(l.skill_vs_persistence) + '</td>' +
        '<td>[' + fmtNum((ci.ci90 || [])[0], 2) + '; ' + fmtNum((ci.ci90 || [])[1], 2) + ']</td>' +
        '<td>[' + fmtNum((ci.ci95 || [])[0], 2) + '; ' + fmtNum((ci.ci95 || [])[1], 2) + ']</td>' +
        '<td>' + csiCell('0.5') + '</td><td>' + csiCell('2.0') + '</td><td>' + csiCell('5.0') + '</td></tr>';
    }).join('');
    var exTxt = ex.length ? ' Lead esclusi (non addestrati): ' + ex.map(function (l) { return '+' + l; }).join(', ') + '.' : '';
    box.innerHTML = '<table><caption>Italia · ' + esc(it.label || '') + ' · ' + esc(itPeriodLabel(it, p)) + ' · ' + fmtInt(pd.n_days) + ' giorni · ' + fmtInt(pd.n_pixels) + ' pixel-giorno di terra · ' + fmtInt(pd.n_issues) + ' slot. CSI = ML / persistenza (stesse soglie).' + esc(exTxt) + ' Fonte: ' + esc(it.metrics_file || '') + '.</caption>' +
      '<thead><tr><th scope="col">Lead</th><th scope="col">MSE ML (q²)</th><th scope="col">MSE pers. (q²)</th><th scope="col">Skill</th><th scope="col">ΔMSE IC90</th><th scope="col">ΔMSE IC95</th><th scope="col">CSI 0,5 mm/h ML / pers</th><th scope="col">CSI 2 mm/h ML / pers</th><th scope="col">CSI 5 mm/h ML / pers</th></tr></thead><tbody>' + body + '</tbody></table>';
    $$('.it-lead-pick', box).forEach(function (b) {
      if (b.disabled) return;
      b.addEventListener('click', function () {
        state.it.lead = parseInt(b.getAttribute('data-lead'), 10);
        var lead = $('#it-lead'); if (lead) lead.value = String(state.it.lead);
        var out = $('#it-lead-val'); if (out) out.textContent = IT_LEAD_NAMES[state.it.lead];
        renderItaliaDynamic();
      });
    });
  }

  function renderItProdTable(it) {
    var box = $('#it-prod-table'), note = $('#it-prod-note');
    if (!box) return;
    var pc = it.production_comparison;
    if (!pc || !pc.table || !pc.table.length) {
      box.innerHTML = emptyHtml('Confronto con la produzione v2 non disponibile (serie nowcast_verification.json non passata all\'eval).');
      if (note) note.textContent = '';
      return;
    }
    var mc = pc.mean_csi_9cells || {};
    var rows = pc.table.map(function (r) {
      function cell(v) { return (v && isNum(v.csi)) ? (fmtNum(v.csi, 3) + '<span class="stack small muted">POD ' + fmtNum(v.pod, 2) + ' · FAR ' + fmtNum(v.far, 2) + '</span>') : 'n.d.'; }
      return '<tr><td>+' + r.lead_min + ' min</td><td>' + esc(String(r.threshold_mmh).replace('.', ',')) + ' mm/h</td>' +
        '<td>' + cell(r.ml_italia) + '</td><td>' + cell(r.persistence_italia) + '</td><td>' + cell(r.v2_orog) + '</td><td>' + cell(r.v2_no_orog) + '</td><td>' + cell(r.v2_persistenza_orog) + '</td></tr>';
    }).join('');
    box.innerHTML = '<div class="metrics-grid">' +
      '<div><span>CSI medio 9 celle · ML Italia</span><span>' + fmtNum(mc.ml_italia, 4) + '</span></div>' +
      '<div><span>CSI medio · persistenza Italia</span><span>' + fmtNum(mc.persistence_italia, 4) + '</span></div>' +
      '<div><span>CSI medio · v2 (orog)</span><span>' + fmtNum(mc.v2_orog, 4) + '</span></div>' +
      '<div><span>CSI medio · v2 (no_orog)</span><span>' + fmtNum(mc.v2_no_orog, 4) + '</span></div>' +
      '<div><span>Slot comuni verificati</span><span>' + fmtInt(pc.n_slots_matched_orog_verified) + ' / ' + fmtInt(pc.n_slots_requested) + '</span></div>' +
      '<div><span>Righe serie v2 usate</span><span>' + fmtInt(pc.n_rows_used) + '</span></div>' +
      '</div>' +
      '<div class="table-wrap"><table><caption>Confronto su slot corrispondenti (finestra 08-13 UTC dei giorni di produzione). CSI/POD/FAR alle soglie 0,5 / 2 / 5 mm/h; la serie v2 non pubblica MSE.</caption><thead><tr><th scope="col">Lead</th><th scope="col">Soglia</th><th scope="col">ML Italia (CSI)</th><th scope="col">Persistenza Italia (CSI)</th><th scope="col">v2 produzione orog (CSI)</th><th scope="col">v2 produzione no_orog (CSI)</th><th scope="col">v2 persistenza (CSI)</th></tr></thead><tbody>' + rows + '</tbody></table></div>';
    if (note) note.innerHTML = (pc.caveats || []).map(function (c) { return '• ' + esc(c); }).join('<br>');
  }

  function renderItDayTable(it) {
    it = it || itState();
    var box = $('#it-day-table');
    if (!box) return;
    var p = state.it.period, lead = state.it.lead;
    var scope = state.it.dayScope || 'period';
    var f = (state.it.dayFilter || '').toLowerCase();
    var rows = (it.days || []).filter(function (d) {
      if (scope !== 'all' && !itDayInPeriod(d, p)) return false;
      if (!f) return true;
      var hay = [d.date, d.period, (d.issue_times_utc || []).join(' ')].join(' ').toLowerCase();
      return hay.indexOf(f) >= 0;
    }).sort(function (a, b) { return String(b.date).localeCompare(String(a.date)); });
    var body = rows.map(function (d) {
      var lr = itLeadRec({ leads: d.leads || [] }, lead) || {};
      var perTxt;
      if (d.period === 'prod') perTxt = 'produzione v2';
      else if (d.period === 'live') perTxt = 'live';
      else if (d.period === 'val') perTxt = (it.key === 'real' ? 'REAL_RADAR test (fuori training)' : 'seed validazione (fuori training)');
      else if (d.period === 'train') {
        if (it.key === 'real' && d.training_split === 'validation') perTxt = 'REAL_RADAR validation (fuori training)';
        else if (it.key === 'real') perTxt = 'REAL_RADAR train (in training)';
        else perTxt = 'seed (in training)';
      } else perTxt = d.period || 'n.d.';
      return '<tr><th scope="row">' + esc(d.date) + '</th><td>' + esc(perTxt) + '</td><td>' + esc((d.issue_times_utc || []).join(', ')) + '</td><td>' + fmtInt(d.n_pixels) + '</td>' +
        '<td>' + fmtNum(lr.mse_model_q, 2) + '</td><td>' + fmtNum(lr.mse_persistence_q, 2) + '</td><td>' + skillHtml(lr.skill_vs_persistence) + '</td></tr>';
    }).join('');
    if (!rows.length) body = '<tr class="row-empty"><td colspan="7">Nessun giorno corrisponde ai filtri.</td></tr>';
    box.innerHTML = '<table><caption>Dettaglio giornaliero Italia · ' + esc(it.label || '') + ' · ' + esc(IT_LEAD_NAMES[lead]) + ' · ' + fmtInt(rows.length) + ' giorni mostrati (' + (scope === 'all' ? 'tutti i giorni valutati' : 'periodo: ' + itPeriodLabel(it, p)) + '). Fonte: ' + esc(it.metrics_file || 'metrics/nowcast_ml_italia.json') + '.</caption>' +
      '<thead><tr><th scope="col">Data (UTC)</th><th scope="col">Periodo</th><th scope="col">Slot (UTC)</th><th scope="col">Pixel-giorno</th><th scope="col">MSE ML (q²)</th><th scope="col">MSE pers. (q²)</th><th scope="col">Skill</th></tr></thead><tbody>' + body + '</tbody></table>';
  }

  function renderItCase(it) {
    var info = $('#it-case-info');
    var c = it.case;
    var tiles = itTiles(it);
    if (!info) return;
    var lead = state.it.lead;
    if (itExcluded(it).indexOf(lead) >= 0) {
      info.textContent = 'Lead ' + IT_LEAD_NAMES[lead] + ' non addestrato (escluso dal modello): nessun caso esemplare da mostrare.';
      state.it._caseCenters = null;
      ['pred', 'obs', 'pers'].forEach(function (k) {
        var cv = $('#it-case-' + k), meta = $('#it-case-' + k + '-meta');
        if (cv && cv.getContext) { var g = cv.getContext('2d'); if (g) { g.clearRect(0, 0, cv.width, cv.height); g.fillStyle = '#0b1020'; g.fillRect(0, 0, cv.width, cv.height); } }
        if (meta) meta.textContent = 'lead escluso: n.d.';
      });
      return;
    }
    if (!c || !c.pred_b64) {
      info.textContent = 'Nessun caso esemplare disponibile (' + (it.case_file || 'predictions/nowcast_ml/italia_case.json') + ' assente).';
      state.it._caseCenters = null;
      return;
    }
    var li = Math.round((lead - 5) / 5);
    var W = 640, H = 560, pad = 10;
    var b = itMapBounds(tiles);
    var sx = (16 / (111.0 * Math.cos(42 * Math.PI / 180))) / (b.lonMax - b.lonMin) * (W - 2 * pad);
    var sy = (16 / 111.0) / (b.latMax - b.latMin) * (H - 2 * pad);
    var s = Math.max(3, Math.min(sx, sy, 14));
    var centers = [];
    for (var i = 0; i < tiles.length; i++) {
      var t = tiles[i], pos = itProject(t.lat, t.lon, b, W, H, pad);
      centers.push({ x: pos[0], y: pos[1], idx: i, r: s / 2 });
    }
    state.it._caseCenters = centers;
    ['pred', 'obs', 'pers'].forEach(function (k) {
      var cv = $('#it-case-' + k), meta = $('#it-case-' + k + '-meta');
      var arr = itB64Bytes((c[k + '_b64'] || [])[li]);
      if (!cv) return;
      var ctx = cv.getContext && cv.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, W, H); ctx.fillStyle = '#0b1020'; ctx.fillRect(0, 0, W, H);
      if (!arr) { if (meta) meta.textContent = 'dati assenti per il lead selezionato'; return; }
      var sum = 0, mx = 0, n = 0;
      for (var j = 0; j < centers.length; j++) {
        var q = arr[j]; if (q == null) continue;
        ctx.fillStyle = rainColor(q);
        ctx.fillRect(centers[j].x - s / 2, centers[j].y - s / 2, s, s);
        var r = qToRain(q); sum += r; if (r > mx) mx = r; n++;
      }
      if (meta) meta.innerHTML = 'media <strong>' + fmtNum(n ? sum / n : null, 2) + '</strong> mm/h · max <strong>' + fmtNum(mx, 2) + '</strong> mm/h · ' + fmtInt(n) + ' tile';
    });
    var vt = (c.valid_times_utc || [])[li] || '';
    info.innerHTML = 'Giorno <strong>' + esc(c.day || 'n.d.') + '</strong> · emissione <strong>' + esc(fmtDt(c.issue_time_utc)) + '</strong> · lead <strong>' + esc(IT_LEAD_NAMES[lead]) + '</strong> → valido <strong>' + esc(fmtDt(vt)) + '</strong> · modello <code>' + esc(c.model_version || 'n.d.') + '</code>';
  }

  function renderItLimits(it) {
    var el = $('#it-limits');
    if (!el) return;
    var lim = it.limits || [];
    el.innerHTML = lim.length ? lim.map(function (x) { return '<li>' + esc(x) + '</li>'; }).join('') : '<li>Nessun limite dichiarato.</li>';
  }

  function renderItaliaDynamic() {
    var it = itState();
    if (!it.available) return;
    renderItCards(it);
    renderItMap(it);
    renderItCharts(it);
    renderItLeadTable(it);
    renderItProdTable(it);
    renderItDayTable(it);
    renderItCase(it);
  }

  function renderItaliaTab() {
    var it = itData();
    var empty = $('#it-empty'), body = $('#it-body');
    if (!it.available) {
      if (empty) empty.hidden = false;
      if (body) body.hidden = true;
      return;
    }
    if (empty) empty.hidden = true;
    if (body) body.hidden = false;
    var msel = $('#it-model-select');
    if (msel) msel.value = it.key || '';
    itInitModelNote(it);
    renderItaliaDynamic();
    renderItLimits(it);
  }

  /* ------------------------------------------------------------------ */
  /* tabs + boot                                                        */
  /* ------------------------------------------------------------------ */
  var activateTab = null;
  function initTabs() {
    var tabs = $$('.tab');
    function activate(id, focus) {
      if (typeof window.__MNET_TAB_GUARD__ === 'function') {
        try { var gid = window.__MNET_TAB_GUARD__(id); if (gid) id = gid; } catch (e) {}
      }
      if (!tabs.some(function (b) { return b.getAttribute('data-tab') === id; })) id = 'stato';
      tabs.forEach(function (btn) {
        var on = btn.getAttribute('data-tab') === id;
        btn.setAttribute('aria-selected', on ? 'true' : 'false');
        btn.tabIndex = on ? 0 : -1;
        var panel = document.getElementById('panel-' + btn.getAttribute('data-tab'));
        if (panel) panel.hidden = !on;
      });
      state.tab = id;
      if (focus) { var fb = tabs.filter(function (b) { return b.getAttribute('data-tab') === id; })[0]; if (fb) fb.focus(); }
      if (id === 'panoramica') renderOverview();
      else if (id === 'motore-a') renderNowcastTab();
      else if (id === 'italia') renderItaliaTab();
      else if (id === 'motore-b') renderStructureTab();
      else if (id === 'recorder') renderRecorderTab();
      else if (id === 'metodo') renderMethodTab();
      if (typeof window.__MNET_TAB_HOOK__ === 'function') {
        try { window.__MNET_TAB_HOOK__(id); } catch (e) { if (window.console && console.warn) console.warn(e); }
      }
      try { history.replaceState(null, '', '#' + id); } catch (e) {}
    }
    tabs.forEach(function (btn, idx) {
      btn.addEventListener('click', function () { activate(btn.getAttribute('data-tab')); });
      btn.addEventListener('keydown', function (e) {
        var ni = null;
        if (e.key === 'ArrowRight') ni = (idx + 1) % tabs.length;
        else if (e.key === 'ArrowLeft') ni = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === 'Home') ni = 0;
        else if (e.key === 'End') ni = tabs.length - 1;
        if (ni != null) { e.preventDefault(); activate(tabs[ni].getAttribute('data-tab'), true); }
      });
    });
    $$('[data-goto]').forEach(function (b) {
      b.addEventListener('click', function () { activate(b.getAttribute('data-goto')); var nav = $('.tabs'); if (nav && nav.scrollIntoView) nav.scrollIntoView({ block: 'start' }); });
    });
    return activate;
  }

  var resizeTimer = null;
  function onResize() {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      if (state.tab === 'panoramica') renderOverview();
      else if (state.tab === 'motore-a') renderNowcastCharts();
      else if (state.tab === 'italia') {
        itHideTip($('#it-map-tip')); itHideTip($('#it-case-tip'));
        if ($('#panel-italia')) $$('#panel-italia .chart-tip.show').forEach(function (t) { t.classList.remove('show'); });
        renderItMap(itState()); renderItCharts(itState()); renderItCase(itState());
      }
      else if (state.tab === 'motore-b') { renderRocChart(); renderStructureAuc(); renderCalibration(); }
      else if (state.tab === 'recorder') renderRecorderCharts();
      if (typeof window.__MNET_RESIZE_HOOK__ === 'function') { try { window.__MNET_RESIZE_HOOK__(); } catch (e) {} }
    }, 150);
  }

  function boot() {
    initNowcastControls();
    initStructureControls();
    initRecorderControls();
    initItaliaControls();
    activateTab = initTabs();
    window.addEventListener('resize', onResize);
    var hash = (location.hash || '').replace(/^#/, '');
    activateTab(hash || 'stato');
    window.__MNET__ = {
      DATA: DATA, state: state, activateTab: activateTab,
      renderOverview: renderOverview, renderNowcastTab: renderNowcastTab, renderItaliaTab: renderItaliaTab,
      renderStructureTab: renderStructureTab, renderRecorderTab: renderRecorderTab, renderMethodTab: renderMethodTab,
      renderLineChart: renderLineChart, renderBars: renderBars, renderLegend: renderLegend,
      decodeGrid: decodeGrid, drawGrid: drawGrid, drawDiff: drawDiff, qToRain: qToRain, rainColor: rainColor, gridStats: gridStats,
      fmtNum: fmtNum, fmtInt: fmtInt, fmtPct: fmtPct, fmtPctNum: fmtPctNum, fmtDt: fmtDt, fmtBytes: fmtBytes,
      esc: esc, badge: badge, isNum: isNum, asNum: asNum, hm: hm, shortDate: shortDate, emptyHtml: emptyHtml,
      sampleGroups: sampleGroups, currentSampleGroup: currentSampleGroup, renderSampleViewer: renderSampleViewer
    };
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
