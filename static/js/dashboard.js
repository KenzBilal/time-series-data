/**
 * Time Series Data — Dashboard
 * ============================
 * Three tabs: Opinion | Time Series | History, driven by a shared
 * instrument-search box over the 2,248-stock NSE universe.
 */

'use strict';

const Dashboard = (function () {

  // ── Plotly config ────────────────────────────────────────────────────
  const PLOTLY_CONFIG = {
    displayModeBar: true,
    modeBarButtonsToRemove: ['sendDataToCloud', 'editInChartStudio'],
    displaylogo: false,
    responsive: true,
  };

  // ── State ────────────────────────────────────────────────────────────
  let currentTicker = 'RELIANCE';
  let currentName = '';
  let currentHorizon = 30;
  let busy = false;
  let searchTimer = null;
  let activeResultIdx = -1;

  // ── Utilities ────────────────────────────────────────────────────────
  const money = v => (v == null || isNaN(v)) ? '—'
    : '₹' + Number(v).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  const pct = v => (v == null || isNaN(v)) ? '—'
    : (v >= 0 ? '+' : '') + Number(v).toFixed(2) + '%';

  const esc = s => String(s ?? '').replace(/[&<>"']/g, c =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const el = id => document.getElementById(id);
  const setText = (id, t) => { const e = el(id); if (e) e.textContent = t; };
  const setHTML = (id, h) => { const e = el(id); if (e) e.innerHTML = h; };

  function showAlert(msg, type = 'error') {
    const b = el('alert-banner'), t = el('alert-text');
    if (!b || !t) return;
    t.textContent = msg;
    b.className = 'alert-banner' + (type === 'success' ? ' success' : (type === 'info' ? ' info' : ''));
    b.style.display = 'flex';
    if (type === 'success') setTimeout(() => { b.style.display = 'none'; }, 5500);
  }
  const hideAlert = () => { const b = el('alert-banner'); if (b) b.style.display = 'none'; };

  function setButtonLoading(id, loading, label = null) {
    const btn = el(id);
    if (!btn) return;
    btn.disabled = loading;
    if (loading) {
      if (!btn.dataset.origText) btn.dataset.origText = btn.innerHTML;
      btn.innerHTML = '<span class="btn-spinner" aria-hidden="true"></span><span>' + esc(label || 'Working') + '</span>';
    } else if (btn.dataset.origText) {
      btn.innerHTML = btn.dataset.origText;
      delete btn.dataset.origText;
    }
  }

  function showChartPlaceholder(message) {
    const c = el('chart-main');
    if (!c) return;
    try { Plotly.purge(c); } catch (e) {}
    let ph = el('placeholder-main');
    if (!ph) {
      ph = document.createElement('div');
      ph.id = 'placeholder-main';
      ph.className = 'chart-placeholder';
      ph.innerHTML = '<svg class="empty-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg><p></p>';
      c.appendChild(ph);
    }
    ph.style.display = 'flex';
    const p = ph.querySelector('p');
    if (p) p.textContent = message;
  }

  async function api(url, opts = null) {
    const res = await fetch(url, opts);
    let body = null;
    try { body = await res.json(); } catch (e) { body = null; }
    if (!res.ok || !body || body.success === false) {
      const err = new Error((body && body.error) || `Request failed (${res.status})`);
      err.status = res.status;
      throw err;
    }
    return body;
  }

  // Deep-merge graphite theme defaults WITHOUT clobbering axis titles or ₹ prefixes.
  function mergeLayout(figLayout, height = 400) {
    const src = figLayout || {};
    return {
      ...src,
      paper_bgcolor: '#19191b',
      plot_bgcolor: '#19191b',
      font: { family: 'IBM Plex Sans, system-ui, sans-serif', color: '#ededed', size: 12, ...(src.font || {}) },
      xaxis: {
        gridcolor: 'rgba(237,237,237,0.06)',
        linecolor: 'rgba(237,237,237,0.12)',
        zerolinecolor: 'rgba(237,237,237,0.12)',
        tickfont: { family: 'IBM Plex Mono, monospace', color: '#85858b', size: 11 },
        ...(src.xaxis || {}),
      },
      yaxis: {
        gridcolor: 'rgba(237,237,237,0.06)',
        linecolor: 'rgba(237,237,237,0.12)',
        zerolinecolor: 'rgba(237,237,237,0.12)',
        tickfont: { family: 'IBM Plex Mono, monospace', color: '#85858b', size: 11 },
        ...(src.yaxis || {}),
      },
      legend: {
        bgcolor: 'rgba(25,25,27,0.9)',
        bordercolor: 'rgba(237,237,237,0.08)',
        borderwidth: 1,
        font: { family: 'IBM Plex Mono, monospace', color: '#a1a1a6', size: 11 },
        ...(src.legend || {}),
      },
      margin: { l: 64, r: 24, t: 48, b: 48, ...(src.margin || {}) },
      height,
      autosize: true,
    };
  }

  function paint(fig, height = 400) {
    const c = el('chart-main');
    if (!c) return;
    const ph = el('placeholder-main');
    if (ph) ph.style.display = 'none';
    Plotly.react(c, fig.data || [], mergeLayout(fig.layout, height), PLOTLY_CONFIG);
  }

  // ── Tabs ─────────────────────────────────────────────────────────────
  function switchTab(name) {
    document.querySelectorAll('.tab-btn').forEach(b =>
      b.classList.toggle('active', b.dataset.tab === name));
    document.querySelectorAll('.tab-panel').forEach(p =>
      p.classList.toggle('active', p.id === 'panel-' + name));
    if (name === 'history') loadHistory();
    if (name === 'series') renderActiveChart();
  }

  // ── Quick chips ──────────────────────────────────────────────────────
  function syncQuickChips() {
    document.querySelectorAll('.chip-btn').forEach(btn =>
      btn.classList.toggle('active', btn.dataset.symbol === currentTicker));
  }

  // ── Instrument search (typeahead + keyboard navigation) ──────────────
  function bindSearch() {
    const input = el('symbol-search');
    const list = el('search-results');
    if (!input || !list) return;

    const close = () => {
      list.hidden = true;
      activeResultIdx = -1;
      input.setAttribute('aria-expanded', 'false');
    };

    const highlight = idx => {
      const items = [...list.querySelectorAll('.search-item')];
      items.forEach((it, i) => it.classList.toggle('highlighted', i === idx));
      if (items[idx]) items[idx].scrollIntoView({ block: 'nearest' });
    };

    input.addEventListener('input', function () {
      clearTimeout(searchTimer);
      const q = this.value.trim();
      if (!q) return close();
      searchTimer = setTimeout(async () => {
        try {
          const res = await api(`/api/search?q=${encodeURIComponent(q)}&limit=12`);
          if (!res.results.length) {
            list.innerHTML = '<li class="search-empty">No matching NSE stocks found</li>';
            list.hidden = false;
            input.setAttribute('aria-expanded', 'true');
            activeResultIdx = -1;
            return;
          }
          list.innerHTML = res.results.map(r => `
            <li class="search-item" role="option" data-symbol="${esc(r.s)}" data-name="${esc(r.n)}">
              <strong>${esc(r.s)}</strong><span>${esc(r.n)}</span>
            </li>`).join('');
          list.hidden = false;
          activeResultIdx = 0;
          highlight(0);
          input.setAttribute('aria-expanded', 'true');
        } catch (e) { close(); }
      }, 150);
    });

    list.addEventListener('mousedown', e => {
      const item = e.target.closest('.search-item');
      if (!item) return;
      e.preventDefault();
      selectInstrument(item.dataset.symbol, item.dataset.name);
      input.value = '';
      close();
    });

    input.addEventListener('blur', () => setTimeout(close, 150));
    input.addEventListener('keydown', e => {
      const items = [...list.querySelectorAll('.search-item')];
      if (e.key === 'Escape') { close(); return; }
      if (!items.length || list.hidden) return;
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        activeResultIdx = (activeResultIdx + 1) % items.length;
        highlight(activeResultIdx);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        activeResultIdx = (activeResultIdx - 1 + items.length) % items.length;
        highlight(activeResultIdx);
      } else if (e.key === 'Enter') {
        e.preventDefault();
        const chosen = items[activeResultIdx >= 0 ? activeResultIdx : 0];
        if (chosen) {
          selectInstrument(chosen.dataset.symbol, chosen.dataset.name);
          input.value = '';
          close();
        }
      }
    });
  }

  function selectInstrument(symbol, name, { resetOpinion = true } = {}) {
    currentTicker = symbol;
    currentName = name || symbol;
    setText('current-symbol', symbol);
    setText('current-name', currentName);
    syncQuickChips();

    // Keep browser URL in sync so reload preserves stock selection
    try {
      const u = new URL(window.location.href);
      u.searchParams.set('ticker', symbol);
      window.history.replaceState({}, '', u);
    } catch (e) {}

    if (resetOpinion) {
      el('opinion-empty').style.display = 'flex';
      el('opinion-card').style.display = 'none';
    }
    ['val-last-close', 'val-forecast-price', 'val-change', 'val-mape',
     'sub-last-date', 'sub-forecast-horizon', 'sub-direction'].forEach(id => setText(id, '—'));
    setText('sub-mape', 'vs naive baseline');
    setHTML('metrics-tbody', '<tr><td colspan="4" class="table-empty">Train the model to see metrics</td></tr>');
    showChartPlaceholder('Collect data to render charts');

    loadDataStatus();
    loadEval();
    if (el('panel-series')?.classList.contains('active')) renderActiveChart();
  }

  // ── Data status + pills ──────────────────────────────────────────────
  async function loadDataStatus() {
    try {
      const d = await api(`/api/data-status?ticker=${encodeURIComponent(currentTicker)}`);
      const pd = el('pill-data');
      const pm = el('pill-model');
      if (pd) {
        if (d.has_proc_data) {
          pd.textContent = `Data: ${d.rows.toLocaleString('en-IN')} days`;
          pd.className = 'pill pill-ok';
        } else {
          pd.textContent = 'Data: Missing';
          pd.className = 'pill pill-warn';
        }
      }
      if (pm) {
        if (d.has_model) {
          pm.textContent = 'Model: Ready';
          pm.className = 'pill pill-ok';
        } else {
          pm.textContent = 'Model: Not trained';
          pm.className = 'pill pill-muted';
        }
      }
      if (d.last_close != null) setText('val-last-close', money(d.last_close));
      if (d.last_date) setText('sub-last-date', d.last_date);
      return d;
    } catch (e) {
      return null;
    }
  }

  // ── Opinion (zero duplicate saves) ───────────────────────────────────
  async function runOpinion() {
    if (busy) return;
    hideAlert();
    const wantForecast = Boolean(el('use-forecast')?.checked);
    setButtonLoading('btn-analyze', true, 'Checking…');
    busy = true;
    try {
      const status = await loadDataStatus();

      if (!status || !status.has_proc_data) {
        setButtonLoading('btn-analyze', true, 'Fetching data…');
        showAlert(`Downloading historical data for ${currentTicker} from Upstox…`, 'info');
        await api('/api/collect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ticker: currentTicker }),
        });
      }

      if (wantForecast && (!status || !status.has_model)) {
        setButtonLoading('btn-analyze', true, 'Training LSTM…');
        showAlert(`Training LSTM model for ${currentTicker} (takes ~1–2 min)…`, 'info');
        await api('/api/train', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ticker: currentTicker }),
        });
      }

      setButtonLoading('btn-analyze', true, 'Analyzing…');
      const flag = wantForecast ? '&forecast=1' : '';
      const res = await api(`/api/opinion?symbol=${encodeURIComponent(currentTicker)}${flag}`);
      renderOpinion(res);
      loadHistory();
      loadDataStatus();
      if (wantForecast) loadEval();
      showAlert(`${res.symbol} — ${res.opinion.verdict} (${res.opinion.confidence}% confidence) saved`, 'success');
    } catch (e) {
      showAlert(e.message);
    } finally {
      setButtonLoading('btn-analyze', false);
      busy = false;
    }
  }

  function renderOpinion(res) {
    const o = res.opinion;
    el('opinion-empty').style.display = 'none';
    el('opinion-card').style.display = 'block';

    const badge = el('verdict-badge');
    badge.textContent = o.verdict;
    badge.className = 'verdict-badge ' + o.verdict.toLowerCase();

    const fill = el('confidence-bar');
    fill.style.width = o.confidence + '%';
    fill.className = 'conf-fill ' + o.verdict.toLowerCase();
    setText('confidence-pct', o.confidence);
    setText('opinion-score', (o.score >= 0 ? '+' : '') + Number(o.score).toFixed(2));
    setText('opinion-summary', o.summary);
    setText('opinion-stored',
      `Saved as #${res.stored_id ?? '—'} · ${res.name} · ${(res.created_at || '').replace('T', ' ')}`
      + (res.model_trained ? ` · LSTM (${res.forecast_horizon || 7}d) included` : ' · indicators only'));

    setHTML('rationale-list', (o.rationale || []).map(r => `<li>${esc(r)}</li>`).join(''));

    const ind = o.indicators || {};
    const volPct = ind.volatility_pct != null ? `${ind.volatility_pct}%` : '—';
    const IND = [
      ['Close', money(ind.close)],
      ['20-day MA', money(ind.ma20)],
      ['50-day MA', money(ind.ma50)],
      ['RSI (14)', ind.rsi14 ?? '—'],
      ['MACD Histogram', ind.macd_hist ?? '—'],
      ['ATR (14)', money(ind.atr14)],
      ['Volatility (ATR %)', volPct],
      ['20-day Avg Volume', ind.vol_ma20 != null ? Number(ind.vol_ma20).toLocaleString('en-IN') : '—'],
    ];
    setHTML('indicators-tbody', IND.map(([k, v]) =>
      `<tr><td>${esc(k)}</td><td class="num">${esc(v)}</td></tr>`).join(''));

    const SYM = { 1: ['Bullish', 'td-good'], '-1': ['Bearish', 'td-bad'], 0: ['Neutral', 'td-mute'] };
    setHTML('signals-tbody', (o.signals || []).map(s => {
      const [label, cls] = SYM[s.signal] || SYM[0];
      const name = s.name ? s.name.charAt(0).toUpperCase() + s.name.slice(1) : '—';
      return `<tr><td class="row-sym">${esc(name)}</td><td class="num">${esc(s.value ?? '—')}</td>
              <td class="${cls}">${label}</td><td>${esc(s.note)}</td></tr>`;
    }).join(''));
  }

  async function loadOpinionFor(id) {
    try {
      const res = await api(`/api/analysis/${id}`);
      const a = res.analysis;
      selectInstrument(a.symbol, a.name, { resetOpinion: false });
      renderOpinion({
        opinion: {
          verdict: a.verdict, confidence: a.confidence, score: a.score,
          summary: a.summary, rationale: a.rationale || [],
          indicators: a.indicators || {}, signals: a.signals || [],
        },
        stored_id: a.id, name: a.name || a.symbol, created_at: a.created_at,
        model_trained: Boolean(a.forecast && a.forecast.predictions),
        forecast_horizon: a.forecast?.predictions?.length || 7,
      });
      switchTab('opinion');
    } catch (e) { showAlert(e.message); }
  }

  // ── History ──────────────────────────────────────────────────────────
  async function loadHistory() {
    try {
      const res = await api('/api/history?limit=100');
      setText('history-count', res.count);
      const tb = el('history-tbody');
      if (!tb) return;
      if (!res.analyses.length) {
        tb.innerHTML = '<tr><td colspan="7" class="table-empty">No analyses stored yet</td></tr>';
        return;
      }
      tb.innerHTML = res.analyses.map(a => `
        <tr class="row-link" data-id="${a.id}" title="Click to reload this analysis">
          <td class="mono-meta">${esc((a.created_at || '').replace('T', ' '))}</td>
          <td class="row-sym">${esc(a.symbol)}</td>
          <td><span class="verdict-badge mini ${esc((a.verdict || '').toLowerCase())}">${esc(a.verdict)}</span></td>
          <td class="num">${a.confidence}%</td>
          <td class="num">${a.score >= 0 ? '+' : ''}${Number(a.score).toFixed(2)}</td>
          <td class="muted summary-cell">${esc(a.summary || '')}</td>
          <td class="num"><button type="button" class="btn-icon-danger" data-delete-id="${a.id}" title="Delete entry" aria-label="Delete analysis #${a.id}"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg></button></td>
        </tr>`).join('');
    } catch (e) {
      const tb = el('history-tbody');
      if (tb) tb.innerHTML = `<tr><td colspan="7" class="table-empty">${esc(e.message)}</td></tr>`;
    }
  }

  async function deleteHistoryRow(id) {
    try {
      await api(`/api/analysis/${id}`, { method: 'DELETE' });
      loadHistory();
      showAlert(`Deleted analysis #${id}`, 'success');
    } catch (e) { showAlert(e.message); }
  }

  // ── Collect / Train / Forecast ───────────────────────────────────────
  async function collectData() {
    if (busy) return;
    hideAlert(); busy = true;
    setButtonLoading('btn-collect', true, 'Fetching…');
    try {
      const res = await api('/api/collect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ticker: currentTicker }),
      });
      showAlert(`Collected ${res.rows} candles for ${res.ticker} (${res.date_range?.from} to ${res.date_range?.to})`, 'success');
      if (res.last_close != null) setText('val-last-close', money(res.last_close));
      await loadDataStatus();
      renderActiveChart();
    } catch (e) { showAlert(e.message); }
    finally { setButtonLoading('btn-collect', false); busy = false; }
  }

  async function trainModel() {
    if (busy) return;
    hideAlert(); busy = true;
    setButtonLoading('btn-train', true, 'Training…');
    showAlert(`Training Keras LSTM for ${currentTicker} — this can take 1–2 minutes…`, 'info');
    try {
      const res = await api('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ticker: currentTicker }),
      });
      showAlert(`Trained ${res.epochs_run} epochs · MAE ₹${res.test_mae?.toFixed(2)} · MAPE ${res.test_mape?.toFixed(2)}%`, 'success');
      await loadDataStatus();
      await loadEval();
      renderActiveChart();
    } catch (e) { showAlert(e.message); }
    finally { setButtonLoading('btn-train', false); busy = false; }
  }

  async function generateForecast() {
    if (busy) return;
    hideAlert(); busy = true;
    setButtonLoading('btn-forecast', true, 'Forecasting…');
    try {
      const res = await api(`/api/forecast?ticker=${encodeURIComponent(currentTicker)}&days=${currentHorizon}`);
      renderForecastChart(res);
      updateCards(res);
      showAlert(`Generated ${res.days}-session forecast for ${res.ticker}`, 'success');
    } catch (e) { showAlert(e.message); }
    finally { setButtonLoading('btn-forecast', false); busy = false; }
  }

  async function loadEval() {
    try {
      const res = await api(`/api/evaluate?ticker=${encodeURIComponent(currentTicker)}`);
      renderMetricsTable(res);
    } catch (e) {
      // Model not trained yet — keep friendly empty row without error banner
      setHTML('metrics-tbody', '<tr><td colspan="4" class="table-empty">Train the model to see evaluation metrics</td></tr>');
      setText('val-mape', '—');
    }
  }

  // ── Chart rendering ──────────────────────────────────────────────────
  const activeChart = () => document.querySelector('.eda-tab.active')?.dataset.chart || 'close';

  function renderActiveChart() { loadEdaChart(activeChart()); }

  async function loadEdaChart(type) {
    try {
      const res = await api(`/api/eda?ticker=${encodeURIComponent(currentTicker)}&chart=${encodeURIComponent(type)}`);
      setText('chart-title', 'Price and evaluation');
      paint(res.chart, 400);
    } catch (e) {
      showChartPlaceholder(e.message);
    }
  }

  function renderForecastChart(res) {
    const f = res.forecast || [];
    const h = res.history || [];
    if (!f.length) return;

    const traces = [];
    if (h.length) {
      traces.push({
        x: h.map(p => p.date),
        y: h.map(p => p.close),
        type: 'scatter',
        mode: 'lines',
        name: 'Recent close',
        line: { color: '#4cc38a', width: 2 },
        hovertemplate: '<b>%{x}</b><br>₹%{y:,.2f}<extra></extra>',
      });
    }
    traces.push({
      x: [res.last_known_date, ...f.map(p => p.date)],
      y: [res.last_known_close, ...f.map(p => p.predicted_close)],
      type: 'scatter',
      mode: 'lines+markers',
      name: `LSTM forecast (${res.days}d)`,
      line: { color: '#a1a1a6', width: 2, dash: 'dash' },
      marker: { size: 4, color: '#a1a1a6' },
      hovertemplate: '<b>%{x}</b><br>Forecast ₹%{y:,.2f}<extra></extra>',
    });

    setText('chart-title', `${res.ticker} — ${res.days}-session forecast`);
    paint({
      data: traces,
      layout: {
        title: { text: `${res.company} (${res.ticker}) — ${res.days}-session LSTM forecast`, font: { size: 13, color: '#ededed', family: 'IBM Plex Sans, sans-serif' } },
        xaxis: { title: 'Date' },
        yaxis: { title: 'Close price (₹)', tickprefix: '₹' },
        shapes: [{
          type: 'line',
          x0: res.last_known_date, x1: res.last_known_date,
          y0: 0, y1: 1, yref: 'paper',
          line: { color: '#85858b', width: 1, dash: 'dot' },
        }],
      },
    }, 400);
  }

  function updateCards(res) {
    setText('val-last-close', money(res.last_known_close));
    setText('sub-last-date', res.last_known_date || '—');
    const last = res.forecast[res.forecast.length - 1]?.predicted_close;
    setText('val-forecast-price', money(last));
    setText('sub-forecast-horizon', `In ${res.days} trading sessions`);
    const c = el('val-change');
    if (c) {
      c.textContent = pct(res.change_pct);
      c.className = 'metric-value ' + (res.change_pct >= 0 ? 'positive' : 'negative');
    }
    setText('sub-direction', res.direction === 'up' ? 'Upward projection vs last close' : 'Downward projection vs last close');
  }

  function renderMetricsTable(res) {
    const tb = el('metrics-tbody');
    if (!tb) return;
    const l = res.lstm || {}, b = res.baseline || {};
    const imp = (lv, bv) => {
      if (lv == null || bv == null || !bv) return '—';
      const d = (bv - lv) / bv * 100;
      return `<span class="${d >= 0 ? 'td-good' : 'td-bad'}">${d >= 0 ? Math.abs(d).toFixed(1) + '% lower' : Math.abs(d).toFixed(1) + '% higher'}</span>`;
    };
    const cls = (lv, bv) => (lv != null && bv != null && lv <= bv) ? 'td-good' : 'td-bad';
    tb.innerHTML = `
      <tr><td class="row-sym">MAE <span class="muted">(₹ avg error)</span></td>
          <td class="num ${cls(l.mae, b.mae)}">₹${(l.mae ?? 0).toFixed(2)}</td>
          <td class="num">₹${(b.mae ?? 0).toFixed(2)}</td><td class="num">${imp(l.mae, b.mae)}</td></tr>
      <tr><td class="row-sym">RMSE <span class="muted">(₹ large errors)</span></td>
          <td class="num ${cls(l.rmse, b.rmse)}">₹${(l.rmse ?? 0).toFixed(2)}</td>
          <td class="num">₹${(b.rmse ?? 0).toFixed(2)}</td><td class="num">${imp(l.rmse, b.rmse)}</td></tr>
      <tr><td class="row-sym">MAPE <span class="muted">(% scale-free)</span></td>
          <td class="num ${cls(l.mape, b.mape)}">${(l.mape ?? 0).toFixed(2)}%</td>
          <td class="num">${(b.mape ?? 0).toFixed(2)}%</td><td class="num">${imp(l.mape, b.mape)}</td></tr>`;
    setText('val-mape', `${(l.mape ?? 0).toFixed(2)}%`);
    setText('sub-mape', l.mape <= b.mape ? 'Lower than naive baseline' : 'Higher than naive baseline');
  }

  // ── Events ───────────────────────────────────────────────────────────
  function bindEvents() {
    document.querySelectorAll('.tab-btn').forEach(b =>
      b.addEventListener('click', () => switchTab(b.dataset.tab)));

    document.querySelectorAll('.chip-btn').forEach(btn =>
      btn.addEventListener('click', () => selectInstrument(btn.dataset.symbol, btn.dataset.name)));

    el('horizon-select')?.addEventListener('change', function () {
      currentHorizon = parseInt(this.value, 10) || 30;
    });

    el('btn-analyze')?.addEventListener('click', runOpinion);
    el('btn-collect')?.addEventListener('click', collectData);
    el('btn-train')?.addEventListener('click', trainModel);
    el('btn-forecast')?.addEventListener('click', generateForecast);
    el('btn-refresh-history')?.addEventListener('click', loadHistory);
    el('alert-close')?.addEventListener('click', hideAlert);

    document.querySelectorAll('.eda-tab').forEach(t =>
      t.addEventListener('click', function () {
        document.querySelectorAll('.eda-tab').forEach(x => x.classList.remove('active'));
        this.classList.add('active');
        loadEdaChart(this.dataset.chart);
      }));

    el('history-tbody')?.addEventListener('click', e => {
      const del = e.target.closest('[data-delete-id]');
      if (del) {
        e.stopPropagation();
        deleteHistoryRow(del.dataset.deleteId);
        return;
      }
      const row = e.target.closest('.row-link');
      if (row) loadOpinionFor(row.dataset.id);
    });

    // `/` focuses the instrument search box (signature shortcut)
    document.addEventListener('keydown', e => {
      if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (document.activeElement?.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
      e.preventDefault();
      el('symbol-search')?.focus();
    });
  }

  // ── OAuth query feedback ─────────────────────────────────────────────
  function checkOAuthFeedback() {
    const params = new URLSearchParams(window.location.search);
    if (params.get('auth_success') === '1') {
      showAlert('Connected to Upstox', 'success');
    } else if (params.get('auth_error') === 'csrf') {
      showAlert('Upstox login rejected (security check failed). Please try again.');
    } else if (params.get('auth_error')) {
      showAlert('Upstox login failed. Check your API credentials and try again.');
    }
    if (params.has('auth_success') || params.has('auth_error')) {
      params.delete('auth_success');
      params.delete('auth_error');
      const next = window.location.pathname + (params.toString() ? '?' + params : '');
      window.history.replaceState({}, '', next);
    }
  }

  // ── Init ─────────────────────────────────────────────────────────────
  async function init(ticker) {
    currentTicker = ticker || 'RELIANCE';
    currentName = window.INITIAL_NAME || '';
    currentHorizon = parseInt(el('horizon-select')?.value || '30', 10) || 30;
    setText('current-symbol', currentTicker);
    setText('current-name', currentName);
    syncQuickChips();
    bindSearch();
    bindEvents();
    checkOAuthFeedback();
    if (window.location.hash === '#series') switchTab('series');
    loadHistory();
    loadDataStatus();
    loadEval();
  }

  return { init, runOpinion, collectData, trainModel, generateForecast, loadHistory };
})();

if (typeof module !== 'undefined') module.exports = Dashboard;
