let priceChart = null;
let batchPollInterval = null;

const SIGNAL_COLORS = {
  BUY:  '#4ade80',
  SELL: '#f87171',
  HOLD: '#94a3b8',
};

const DO_NOT_TRADE_STATES = new Set([
  'INSUFFICIENT_DATA', 'TOO_VOLATILE', 'EARNINGS_RISK',
  'LOW_MODEL_AGREEMENT', 'STALE_DATA', 'CONFLICTING_SIGNALS',
]);

const DNT_LABELS = {
  INSUFFICIENT_DATA:   'Insufficient Data',
  TOO_VOLATILE:        'Too Volatile',
  EARNINGS_RISK:       'Earnings Risk',
  LOW_MODEL_AGREEMENT: 'Low Model Agreement',
  STALE_DATA:          'Stale Data',
  CONFLICTING_SIGNALS: 'Conflicting Signals',
};

const REGIME_LABELS = {
  bull_trend:      { label: 'Bull Trend',      color: '#4ade80' },
  bear_trend:      { label: 'Bear Trend',      color: '#f87171' },
  high_volatility: { label: 'High Volatility', color: '#fbbf24' },
  low_volatility:  { label: 'Low Volatility',  color: '#60a5fa' },
  sideways:        { label: 'Sideways',         color: '#94a3b8' },
  rate_shock:      { label: 'Rate Shock',       color: '#fb923c' },
  earnings_week:   { label: 'Earnings Week',    color: '#e879f9' },
};

// ── Tab navigation ────────────────────────────────────────────────────────────

function showTab(name) {
  document.querySelectorAll('.tab-content').forEach(el => el.classList.add('hidden'));
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.getElementById(`tab-${name}`).classList.remove('hidden');
  ['dashboard','single','portfolio','market','paper','backtest','intelligence'].forEach((t, i) => {
    if (t === name) document.querySelectorAll('.tab')[i].classList.add('active');
  });
  if (name === 'dashboard')    loadWatchlistSummary();
  if (name === 'portfolio')    checkEtradeStatus();
  if (name === 'market')       initMarketTab();
  if (name === 'paper')        loadPaperTab();
  if (name === 'backtest')     loadBacktestTab();
  if (name === 'intelligence') loadIntelligenceTab();
}

// ── Watchlist Dashboard ───────────────────────────────────────────────────────

async function addToWatchlist() {
  const sym = document.getElementById('watchSymbol').value.trim().toUpperCase();
  if (!sym) return;
  await fetch('/api/watchlist/', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ symbol: sym }) });
  document.getElementById('watchSymbol').value = '';
  loadWatchlistSummary();
}

async function removeFromWatchlist(symbol) {
  await fetch(`/api/watchlist/${symbol}`, { method: 'DELETE' });
  loadWatchlistSummary();
}

async function fetchAllWatchlist() {
  setBatchStatus('Fetching data for all watchlist symbols...', 'info');
  setLoading('fetchAllBtn', true);
  const res = await fetch('/api/watchlist/fetch-all', { method: 'POST' });
  const data = await res.json();
  if (data.job_id) pollBatch(data.job_id, data.symbols.length, 'fetchAllBtn', 'Data refresh');
}

async function analyzeAllWatchlist() {
  setBatchStatus('Running predictions for all watchlist symbols...', 'info');
  setLoading('analyzeAllBtn', true);
  const res = await fetch('/api/watchlist/analyze-all', { method: 'POST' });
  const data = await res.json();
  if (data.job_id) pollBatch(data.job_id, data.symbols.length, 'analyzeAllBtn', 'Analysis');
}

function pollBatch(jobId, total, btnId, label) {
  if (batchPollInterval) clearInterval(batchPollInterval);
  batchPollInterval = setInterval(async () => {
    try {
      const res = await fetch(`/api/watchlist/batch-status/${jobId}`);
      if (!res.ok) return;
      const status = await res.json();
      const done    = status.done?.length ?? 0;
      const current = status.current ? ` — processing ${status.current}` : '';
      setBatchStatus(`${label}: ${done}/${total} complete${current}...`, 'info');
      if (status.status === 'complete') {
        clearInterval(batchPollInterval);
        const errs      = status.errors?.length ?? 0;
        const errDetail = errs ? ` (failed: ${status.errors.map(e => e.symbol).join(', ')})` : '';
        setBatchStatus(`${label} complete. ${done} succeeded, ${errs} failed.${errDetail}`, errs ? 'error' : 'success');
        setLoading(btnId, false);
        loadWatchlistSummary();
      }
    } catch (_) {}
  }, 2000);
}

async function loadWatchlistSummary() {
  const res = await fetch('/api/watchlist/summary');
  const rows = await res.json();
  const tbody = document.getElementById('summaryBody');

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="12" class="empty-row">Add tickers to your watchlist to get started.</td></tr>';
    return;
  }

  tbody.innerHTML = rows.map(row => {
    if (row.status === 'no data') {
      return `<tr>
        <td><strong>${row.symbol}</strong></td>
        <td colspan="10" style="color:#475569">No data — click Refresh All Data first</td>
        <td><button class="remove-btn" onclick="removeFromWatchlist('${row.symbol}')">✕</button></td>
      </tr>`;
    }

    const sig      = row.signal;
    const sent     = row.sentiment || {};
    const sentLabel = sent.label || 'neutral';
    const close    = row.last_close != null ? `$${row.last_close.toFixed(2)}` : '—';

    let sigBadge = '—', scoreCell = '—', targetCell = '—', stopCell = '—', rrCell = '—', timingCell = '—', regimeCell = '—';
    if (sig) {
      const isDnt = DO_NOT_TRADE_STATES.has(sig.signal);
      const col   = isDnt ? '#94a3b8' : (SIGNAL_COLORS[sig.signal] || '#94a3b8');

      if (isDnt) {
        sigBadge  = `<span class="sig-badge sig-DNT" title="${sig.timing}">${DNT_LABELS[sig.signal] || sig.signal}</span>`;
        scoreCell = sig.score != null ? `<span style="color:#64748b">${Math.round(sig.score)}/139</span>` : '—';
      } else {
        sigBadge  = `<span class="sig-badge sig-${sig.signal}">${sig.signal}</span>`;
        scoreCell = sig.score != null ? `<span style="color:${col}">${Math.round(sig.score)}/139</span>` : '—';
        targetCell = sig.target_price ? `$${sig.target_price.toFixed(2)}` : '—';
        stopCell   = sig.stop_loss ? `<span class="down">$${sig.stop_loss.toFixed(2)}</span>` : '—';
        rrCell     = sig.risk_reward ? `${sig.risk_reward.toFixed(2)}x` : '—';
      }

      timingCell = `<span style="font-size:0.8rem;color:#94a3b8">${sig.timing}</span>`;
      if (sig.earnings_warning) timingCell += ' ⚠️';

      const regime = sig.market_regime;
      if (regime && REGIME_LABELS[regime]) {
        const r = REGIME_LABELS[regime];
        regimeCell = `<span style="font-size:0.75rem;color:${r.color}">${r.label}</span>`;
      }

      // Quality dot
      const qScore = sig.data_quality_score;
      if (qScore != null) {
        const qColor = qScore >= 0.8 ? '#4ade80' : qScore >= 0.5 ? '#fbbf24' : '#f87171';
        scoreCell += ` <span title="Data quality: ${(qScore*100).toFixed(0)}%" style="color:${qColor};font-size:0.9rem">●</span>`;
      }
    }

    return `<tr>
      <td><strong style="color:#60a5fa;cursor:pointer" onclick="goToSingle('${row.symbol}')">${row.symbol}</strong></td>
      <td style="color:#94a3b8;font-size:0.8rem">${row.company || '—'}</td>
      <td>${close}</td>
      <td>${sigBadge}</td>
      <td>${scoreCell}</td>
      <td>${targetCell}</td>
      <td>${stopCell}</td>
      <td>${rrCell}</td>
      <td>${timingCell}</td>
      <td>${regimeCell}</td>
      <td><span class="badge ${sentLabel}">${sentLabel}</span></td>
      <td><button class="remove-btn" onclick="removeFromWatchlist('${row.symbol}')">✕</button></td>
    </tr>`;
  }).join('');
}

function setBatchStatus(msg, type) {
  const el = document.getElementById('batchStatus');
  el.textContent = msg;
  el.className = `status ${type}`;
}

async function goToSingle(symbol) {
  document.getElementById('symbolInput').value = symbol;
  showTab('single');
  // Clear stale results from any previously viewed stock
  document.getElementById('resultsSection').classList.add('hidden');
  try {
    const res = await fetch(`/api/predictions/${symbol}/latest`);
    if (res.ok) {
      const data = await res.json();
      const dateStr = data.cached_date ? ` (run ${data.cached_date})` : '';
      setStatus(`Loaded stored analysis for ${symbol}${dateStr}. Click Analyze to refresh.`, 'info');
      renderSignalCard(data.signal, null, null);
      renderSentiment(data.sentiment);
      renderPredictionCards(data.predictions);
      document.getElementById('resultsSection').classList.remove('hidden');
      await loadPriceChart(symbol, data);
    } else {
      await loadPriceChart(symbol);
    }
  } catch (e) {
    await loadPriceChart(symbol);
  }
}

// ── Single Stock ──────────────────────────────────────────────────────────────

function getSymbol() { return document.getElementById('symbolInput').value.trim().toUpperCase(); }

function setStatus(msg, type = 'info') {
  const el = document.getElementById('status');
  el.textContent = msg;
  el.className = `status ${type}`;
}

function setLoading(btnId, loading) {
  const el = document.getElementById(btnId);
  if (el) el.disabled = loading;
}

async function fetchData() {
  const symbol = getSymbol();
  if (!symbol) return setStatus('Enter a ticker symbol first.', 'error');
  setLoading('fetchBtn', true);
  setStatus(`Fetching data for ${symbol}...`, 'info');
  try {
    const res = await fetch(`/api/stocks/${symbol}/fetch`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Fetch failed');
    const src    = data.sentiment_by_source || {};
    const srcStr = Object.entries(src).filter(([,v]) => v > 0).map(([k,v]) => `${k}:${v}`).join(', ');
    setStatus(`${symbol}: ${data.price_rows} price rows, ${data.indicator_rows} indicators, ${data.sentiment_total} sentiment records (${srcStr || 'none'}).`, 'success');
    await loadPriceChart(symbol);
  } catch (e) {
    setStatus(`Error: ${e.message}`, 'error');
  } finally {
    setLoading('fetchBtn', false);
  }
}

async function analyze() {
  const symbol = getSymbol();
  if (!symbol) return setStatus('Enter a ticker symbol first.', 'error');
  const models   = [...document.querySelectorAll('.model-cb:checked')].map(c => c.value);
  const horizons = [...document.querySelectorAll('.horizon-cb:checked')].map(c => c.value);
  if (!models.length || !horizons.length) return setStatus('Select at least one model and horizon.', 'error');

  setLoading('analyzeBtn', true);
  setStatus(`Running ${models.length} model(s) × ${horizons.length} horizon(s) for ${symbol}… Deep learning models train on your 4090 — first full run takes 3–5 min.`, 'info');
  try {
    const res = await fetch('/api/predictions/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, models, horizons }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Analysis failed');

    const dq = data.data_quality || {};
    const dqMsg = dq.flags && dq.flags.length ? ` | Quality flags: ${dq.flags.join(', ')}` : '';
    setStatus(`Analysis complete for ${symbol}. Data quality: ${dq.score != null ? (dq.score * 100).toFixed(0) + '%' : '?'}${dqMsg}`, 'success');

    renderSignalCard(data.signal, data.model_weights, data.meta_model);
    renderSentiment(data.sentiment);
    renderPredictionCards(data.predictions);
    await loadPriceChart(symbol, data);
    document.getElementById('resultsSection').classList.remove('hidden');
  } catch (e) {
    setStatus(`Error: ${e.message}`, 'error');
  } finally {
    setLoading('analyzeBtn', false);
  }
}

// ── Signal Card ───────────────────────────────────────────────────────────────

function renderSignalCard(sig, modelWeights, metaModel) {
  const card = document.getElementById('signalCard');
  if (!sig || sig.error) { card.classList.add('hidden'); return; }

  const isDnt = DO_NOT_TRADE_STATES.has(sig.signal);

  if (isDnt) {
    _renderDntCard(card, sig);
    return;
  }

  const s        = sig.signal;
  const col      = SIGNAL_COLORS[s] || '#94a3b8';
  const pctSign  = sig.pct_change >= 0 ? '+' : '';
  const pctClass = sig.pct_change >= 0 ? 'up' : 'down';
  const cs       = sig.component_scores || {};

  const scoreRows = [
    ['Price Magnitude',  cs.price_magnitude, 35],
    ['Model Agreement',  cs.model_agreement, 15],
    ['Sentiment',        cs.sentiment,       20],
    ['Technical',        cs.technical,       25],
    ['Fundamental',      cs.fundamental,      5],
    ['Macro (FRED)',     cs.macro,           10],
    ['Insider (EDGAR)',  cs.insider,          8],
    ['Market Intel',     cs.market_intel,    15],
  ].map(([label, val, max]) => `
    <div class="score-bar-label"><span>${label}</span><span>${(val||0).toFixed(1)} / ${max}</span></div>
    <div class="score-bar"><div class="score-fill" style="width:${Math.min(100,((val||0)/max)*100).toFixed(1)}%"></div></div>
  `).join('');

  // Four confidence bars
  const confDims = [
    ['Model',       sig.model_confidence],
    ['Data',        sig.data_confidence],
    ['Signal',      sig.signal_confidence],
    ['Trade Setup', sig.trade_setup_confidence],
  ].map(([label, val]) => {
    if (val == null) return '';
    const pct = (val * 100).toFixed(0);
    const color = val >= 0.7 ? '#4ade80' : val >= 0.5 ? '#fbbf24' : '#f87171';
    return `
      <div class="score-bar-label"><span>${label} Confidence</span><span style="color:${color}">${pct}%</span></div>
      <div class="score-bar"><div class="score-fill" style="width:${pct}%;background:${color}"></div></div>
    `;
  }).join('');

  // Regime badge
  const regime = sig.market_regime;
  const regimeBadge = regime && REGIME_LABELS[regime]
    ? `<span class="regime-badge" style="background:${REGIME_LABELS[regime].color}20;color:${REGIME_LABELS[regime].color};border:1px solid ${REGIME_LABELS[regime].color}40">${REGIME_LABELS[regime].label}</span>`
    : '';

  // Data quality indicator
  const dqs = sig.data_quality_score;
  const dqColor = dqs == null ? '#94a3b8' : dqs >= 0.8 ? '#4ade80' : dqs >= 0.5 ? '#fbbf24' : '#f87171';
  const dqLabel = dqs != null ? `${(dqs * 100).toFixed(0)}%` : '?';
  const dqFlags = (sig.data_quality_flags || []).length ? `<div style="font-size:0.75rem;color:#64748b;margin-top:4px">Flags: ${sig.data_quality_flags.join(', ')}</div>` : '';

  // Model weights table (sorted by weight)
  const weightsHtml = modelWeights && modelWeights.length
    ? `<div class="signal-section"><h4>Model Weights (this run)</h4>` +
      modelWeights.map(w => `
        <div class="score-bar-label"><span>${w.model}</span><span>${w.weight.toFixed(1)}%</span></div>
        <div class="score-bar"><div class="score-fill" style="width:${Math.min(100, w.weight * 5).toFixed(1)}%"></div></div>
      `).join('') + `</div>`
    : '';

  card.className = `signal-card ${s}`;
  card.innerHTML = `
    <div class="signal-main">
      <div class="signal-badge">${s}</div>
      <div class="signal-score">${sig.score != null ? sig.score.toFixed(0) : '—'} / 139</div>
      <div class="signal-confidence conf-${sig.confidence}">
        <span class="conf-pip"></span>${sig.confidence} Confidence
      </div>
      ${regimeBadge}
    </div>

    <div class="signal-section">
      <h4>Levels</h4>
      <div class="signal-row"><span class="label">Current</span><span class="value">$${sig.current_price?.toFixed(2)}</span></div>
      <div class="signal-row"><span class="label">Entry Zone</span><span class="value">$${sig.entry_low?.toFixed(2)} – $${sig.entry_high?.toFixed(2)}</span></div>
      <div class="signal-row"><span class="label">Target</span><span class="value up">$${sig.target_price?.toFixed(2)}</span></div>
      ${sig.stop_loss ? `<div class="signal-row"><span class="label">Stop Loss</span><span class="value down">$${sig.stop_loss?.toFixed(2)}</span></div>` : ''}
      ${sig.risk_reward ? `<div class="signal-row"><span class="label">Risk / Reward</span><span class="value" style="color:${col}">${sig.risk_reward?.toFixed(2)}x</span></div>` : ''}
      <div class="signal-row"><span class="label">Expected Move</span><span class="value ${pctClass}">${pctSign}${sig.pct_change?.toFixed(2)}%</span></div>
    </div>

    <div class="signal-section">
      <h4>Score Breakdown</h4>
      <div class="score-bar-wrap">${scoreRows}</div>
    </div>

    <div class="signal-section">
      <h4>Confidence Breakdown</h4>
      <div class="score-bar-wrap">${confDims}</div>
    </div>

    <div class="signal-section">
      <h4>Data Quality</h4>
      <div class="signal-row">
        <span class="label">Quality Score</span>
        <span class="value" style="color:${dqColor}">${dqLabel}</span>
      </div>
      ${dqFlags}
    </div>

    <div class="signal-section">
      <h4>Target Date</h4>
      <div class="signal-row"><span class="label">Date</span><span class="value">${sig.target_date}</span></div>
      ${sig.next_earnings_date ? `<div class="signal-row"><span class="label">Earnings</span><span class="value" style="color:#fbbf24">${sig.next_earnings_date}</span></div>` : ''}
    </div>

    ${weightsHtml}

    ${metaModel ? `
    <div class="signal-section">
      <h4>Meta-Model (Stacked Ensemble)</h4>
      <div class="signal-row">
        <span class="label">Expected Return</span>
        <span class="value" style="color:${metaModel.predicted_return_pct >= 0 ? '#4ade80' : '#f87171'};font-weight:600">
          ${metaModel.predicted_return_pct >= 0 ? '+' : ''}${metaModel.predicted_return_pct?.toFixed(2)}%
        </span>
      </div>
      <div class="signal-row">
        <span class="label">Meta Direction</span>
        <span class="value" style="color:${metaModel.meta_direction === 'UP' ? '#4ade80' : '#f87171'}">${metaModel.meta_direction}</span>
      </div>
    </div>` : ''}

    ${sig.explanation ? `
    <div class="signal-section">
      <h4>Why This Signal</h4>
      <div class="signal-explanation">${sig.explanation}</div>
    </div>` : ''}

    ${sig.high_volatility_warning ? `
    <div class="signal-volatility-warn">
      ⚡ High volatility — ATR ${sig.atr_ratio?.toFixed(1)}% of price. Wider stops required; reduce position size.
    </div>` : ''}

    <div class="signal-timing ${sig.earnings_warning ? 'earnings-warn' : ''}">
      ${sig.earnings_warning ? '⚠️ ' : ''}${sig.timing}
    </div>
  `;
  card.classList.remove('hidden');
}

function _renderDntCard(card, sig) {
  const label = DNT_LABELS[sig.signal] || sig.signal;
  const dqs   = sig.data_quality_score;
  const dqPct = dqs != null ? `${(dqs * 100).toFixed(0)}%` : '?';
  const dqFlags = (sig.data_quality_flags || []).length
    ? `<div style="color:#64748b;font-size:0.8rem;margin-top:6px">Flags: ${sig.data_quality_flags.join(', ')}</div>`
    : '';

  card.className = 'signal-card DNT';
  card.innerHTML = `
    <div class="signal-main">
      <div class="signal-badge" style="background:#374151;color:#94a3b8;font-size:0.9rem">${label}</div>
      ${sig.score != null ? `<div class="signal-score" style="color:#64748b">${sig.score.toFixed(0)} / 139</div>` : ''}
    </div>
    <div class="signal-section">
      <div style="color:#fbbf24;font-size:1rem;margin-bottom:8px">⚠ Do Not Trade</div>
      <div style="color:#94a3b8">${sig.timing || 'Stand aside until conditions improve.'}</div>
      ${dqs != null ? `
        <div class="signal-row" style="margin-top:12px">
          <span class="label">Data Quality</span>
          <span class="value" style="color:${dqs >= 0.5 ? '#fbbf24' : '#f87171'}">${dqPct}</span>
        </div>
      ` : ''}
      ${dqFlags}
    </div>
    ${sig.explanation ? `
    <div class="signal-section">
      <h4>Why This Signal</h4>
      <div class="signal-explanation">${sig.explanation}</div>
    </div>` : ''}
  `;
  card.classList.remove('hidden');
}

// ── Chart ─────────────────────────────────────────────────────────────────────

async function loadPriceChart(symbol, analysisData = null) {
  const res = await fetch(`/api/stocks/${symbol}/prices?limit=180`);
  if (!res.ok) return;
  const prices = await res.json();
  if (!prices.length) return;

  const ctx = document.getElementById('priceChart').getContext('2d');
  if (priceChart) priceChart.destroy();

  const histData  = prices.map(p => ({ x: p.date, y: p.close }));
  const lastPoint = histData[histData.length - 1];

  let datasets = [{
    label: `${symbol} — Historical`,
    data: histData,
    borderColor: '#60a5fa',
    backgroundColor: 'rgba(96,165,250,0.06)',
    borderWidth: 1.5,
    pointRadius: 0,
    fill: true,
    tension: 0.2,
  }];

  const sig = analysisData?.signal;

  // For DNT states: draw a muted model forecast line so you can still see where models point
  if (sig && !sig.error && DO_NOT_TRADE_STATES.has(sig.signal)) {
    const shortPreds = Object.values(analysisData.predictions?.short || {}).filter(p => !p.error && p.predicted_price);
    if (shortPreds.length) {
      const avgPred = shortPreds.reduce((s, p) => s + p.predicted_price, 0) / shortPreds.length;
      const targetDate = new Date(lastPoint.x);
      targetDate.setDate(targetDate.getDate() + 7);  // ~5 trading days
      const targetDateStr = targetDate.toISOString().split('T')[0];
      datasets.push({
        label: `${symbol} — Model Forecast (Do Not Trade)`,
        data: [{ x: lastPoint.x, y: lastPoint.y }, { x: targetDateStr, y: avgPred }],
        borderColor: '#64748b',
        backgroundColor: 'transparent',
        borderWidth: 1.5,
        borderDash: [4, 4],
        pointRadius: [0, 4],
        pointBackgroundColor: '#64748b',
        fill: false,
        tension: 0,
      });
    }
  }

  if (sig && !sig.error && !DO_NOT_TRADE_STATES.has(sig.signal)) {
    const futureColor = SIGNAL_COLORS[sig.signal] || '#60a5fa';

    datasets.push({
      label: `${symbol} — Predicted (${sig.signal})`,
      data: [
        { x: lastPoint.x, y: lastPoint.y },
        { x: sig.target_date, y: sig.target_price },
      ],
      borderColor: futureColor,
      backgroundColor: 'transparent',
      borderWidth: 2.5,
      borderDash: [6, 4],
      pointRadius: [0, 6],
      pointBackgroundColor: futureColor,
      fill: false,
      tension: 0,
    });

    if (analysisData.predictions?.short) {
      const shortPreds = Object.values(analysisData.predictions.short).filter(p => !p.error);
      if (shortPreds.length) {
        const upperAvg = shortPreds.reduce((s, p) => s + (p.upper_bound || p.predicted_price), 0) / shortPreds.length;
        const lowerAvg = shortPreds.reduce((s, p) => s + (p.lower_bound || p.predicted_price), 0) / shortPreds.length;
        datasets.push({
          label: 'Upper Bound',
          data: [{ x: lastPoint.x, y: lastPoint.y }, { x: sig.target_date, y: upperAvg }],
          borderColor: futureColor + '40',
          backgroundColor: futureColor + '15',
          borderWidth: 1,
          borderDash: [3, 4],
          pointRadius: 0,
          fill: '+1',
          tension: 0,
        });
        datasets.push({
          label: 'Lower Bound',
          data: [{ x: lastPoint.x, y: lastPoint.y }, { x: sig.target_date, y: lowerAvg }],
          borderColor: futureColor + '40',
          backgroundColor: 'transparent',
          borderWidth: 1,
          borderDash: [3, 4],
          pointRadius: 0,
          fill: false,
          tension: 0,
        });
      }
    }
  }

  priceChart = new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: {
            color: '#64748b',
            filter: item => !['Upper Bound', 'Lower Bound'].includes(item.text),
          },
        },
        tooltip: {
          mode: 'nearest',
          intersect: false,
          callbacks: {
            title: items => {
              if (!items.length) return '';
              const raw = items[0].raw;
              if (!raw?.x) return '';
              return new Date(raw.x).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
            },
          },
        },
      },
      scales: {
        x: {
          type: 'time',
          time: { unit: 'month', tooltipFormat: 'MMM d, yyyy' },
          ticks: { color: '#475569', maxTicksLimit: 10 },
          grid: { color: '#1e2130' },
        },
        y: {
          ticks: { color: '#475569', callback: v => '$' + v.toFixed(0) },
          grid: { color: '#2d3748' },
        },
      },
    },
  });

  document.getElementById('resultsSection').classList.remove('hidden');
}

// ── Sentiment bar & prediction cards ─────────────────────────────────────────

function renderSentiment(sentiment) {
  const label = sentiment?.label || 'neutral';
  const bar   = document.getElementById('sentimentBar');
  bar.className   = `sentiment-bar ${label}`;
  bar.textContent = `Sentiment (7d): ${label.toUpperCase()}  |  Score: ${sentiment?.score ?? 'N/A'}  |  Posts/Articles: ${sentiment?.count ?? 0}`;
}

function renderPredictionCards(predictions) {
  const grid = document.getElementById('predictionsGrid');
  grid.innerHTML = '';
  const horizonLabels = { nextday: 'Next Day (1d)', short: 'Short-Term (5d)', medium: 'Medium-Term (21d)', long: 'Long-Term (126d)' };
  const modelLabels   = {
    linear:           'Linear Regression',
    lstm:             'LSTM (CUDA)',
    xgboost:          'XGBoost',
    transformer:      'Transformer (Attention)',
    cnn_lstm:         'CNN-LSTM (Hybrid)',
    lightgbm:         'LightGBM',
    naive_last_close: 'Baseline: Last Close',
    naive_ma_20:      'Baseline: 20d MA',
  };

  for (const [horizon, modelMap] of Object.entries(predictions || {})) {
    // Direction classifier card (one per horizon)
    const dir = modelMap['_direction'];
    if (dir && !dir.error) {
      const dirCard = document.createElement('div');
      dirCard.className = 'pred-card';
      dirCard.style.borderColor = '#7c3aed';
      const dirColor = dir.direction === 'UP' ? '#4ade80' : dir.direction === 'DOWN' ? '#f87171' : '#94a3b8';
      const calBadge = dir.is_calibrated ? `<span style="color:#4ade80;font-size:0.75rem">Platt-calibrated</span>` : `<span style="color:#fbbf24;font-size:0.75rem">Uncalibrated</span>`;
      dirCard.innerHTML = `
        <h3 style="color:#a78bfa">Direction Classifier — ${horizonLabels[horizon] || horizon}</h3>
        <div class="pred-price" style="color:${dirColor}">${dir.direction}</div>
        <div style="font-size:0.85rem;color:#94a3b8;margin:6px 0">Confidence: ${(dir.direction_confidence * 100).toFixed(1)}%</div>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px;font-size:0.8rem;margin-top:8px">
          <div style="text-align:center"><div style="color:#4ade80">UP</div><div>${(dir.up_prob * 100).toFixed(1)}%</div></div>
          <div style="text-align:center"><div style="color:#94a3b8">FLAT</div><div>${(dir.flat_prob * 100).toFixed(1)}%</div></div>
          <div style="text-align:center"><div style="color:#f87171">DOWN</div><div>${(dir.down_prob * 100).toFixed(1)}%</div></div>
        </div>
        <div style="margin-top:8px">${calBadge}</div>`;
      grid.appendChild(dirCard);
    }

    for (const [model, result] of Object.entries(modelMap)) {
      if (model === '_direction') continue;
      const card = document.createElement('div');
      card.className = 'pred-card';

      const isBaseline = model.startsWith('naive_');
      if (isBaseline) card.style.opacity = '0.75';

      if (result.error) {
        card.innerHTML = `<h3>${modelLabels[model] || model} — ${horizonLabels[horizon] || horizon}</h3><div class="error-card">Error: ${result.error}</div>`;
      } else {
        const conf  = result.confidence ?? 0;
        const m     = result.metrics || {};
        const wt    = result.weight != null ? `<div class="pred-meta" style="color:#60a5fa">Weight: ${result.weight.toFixed(1)}%</div>` : '';
        const cal   = result.cal_scale != null && result.cal_scale !== 1.0
          ? `<div class="pred-meta" style="color:#94a3b8">Bounds cal: ×${result.cal_scale.toFixed(2)}</div>` : '';

        card.innerHTML = `
          <h3>${modelLabels[model] || model} — ${horizonLabels[horizon] || horizon}${isBaseline ? ' <span style="color:#64748b;font-size:0.7rem">(baseline)</span>' : ''}</h3>
          <div class="pred-price">$${result.predicted_price?.toFixed(2)}</div>
          <div class="pred-range">Range: $${result.lower_bound?.toFixed(2)} – $${result.upper_bound?.toFixed(2)}</div>
          <div class="pred-confidence">
            <div class="confidence-label">Confidence: ${(conf * 100).toFixed(1)}%</div>
            <div class="confidence-bar"><div class="confidence-fill" style="width:${(conf*100).toFixed(1)}%"></div></div>
          </div>
          <div class="pred-meta">Target: ${result.target_date}</div>
          ${wt}${cal}
          <div class="pred-metrics">MAE: ${m.mae?.toFixed(3) ?? '—'} &nbsp; RMSE: ${m.rmse?.toFixed(3) ?? '—'} &nbsp; R²: ${m.r2?.toFixed(3) ?? '—'}</div>`;
      }
      grid.appendChild(card);
    }
  }
}

// ── E*TRADE Portfolio ─────────────────────────────────────────────────────────

async function checkEtradeStatus() {
  const res  = await fetch('/api/etrade/status');
  const data = await res.json();
  document.getElementById('etradeStatus').textContent = data.message || '';
  document.getElementById('authorizeBtn').style.display    = (data.configured && !data.authorized) ? '' : 'none';
  document.getElementById('loadPortfolioBtn').style.display = data.authorized ? '' : 'none';
}

async function authorizeEtrade() {
  const res = await fetch('/api/etrade/authorize');
  if (!res.ok) { const err = await res.json(); document.getElementById('etradeStatus').textContent = err.detail; return; }
  const data = await res.json();
  window.open(data.auth_url, '_blank');
  document.getElementById('verifierRow').style.display   = '';
  document.getElementById('etradeStatus').textContent    = 'Log into E*TRADE in the new tab, then paste the verifier code below.';
}

async function submitVerifier() {
  const code = document.getElementById('verifierInput').value.trim();
  if (!code) return;
  const res = await fetch('/api/etrade/verify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ code }) });
  if (!res.ok) { const err = await res.json(); document.getElementById('etradeStatus').textContent = `Error: ${err.detail}`; return; }
  document.getElementById('verifierRow').style.display = 'none';
  document.getElementById('verifierInput').value       = '';
  await checkEtradeStatus();
  loadPortfolio();
}

async function loadPortfolio() {
  const res   = await fetch('/api/etrade/portfolio');
  const tbody = document.getElementById('portfolioBody');
  if (!res.ok) {
    const err = await res.json();
    tbody.innerHTML = `<tr><td colspan="6" class="empty-row" style="color:#fca5a5">${err.detail}</td></tr>`;
    return;
  }
  const positions = await res.json();
  if (!positions.length) { tbody.innerHTML = `<tr><td colspan="10" class="empty-row">No positions found.</td></tr>`; return; }
  tbody.innerHTML = positions.map(p => {
    const gl   = p.gain_loss  ?? 0;
    const dgl  = p.days_gain  ?? 0;
    const chg  = p.change_pct ?? 0;
    const glCls  = gl  >= 0 ? 'up' : 'down';
    const dglCls = dgl >= 0 ? 'up' : 'down';
    const chgCls = chg >= 0 ? 'up' : 'down';
    const fmt    = v => v != null ? '$' + Number(v).toFixed(2) : '—';
    const pct    = v => v != null ? Number(v).toFixed(2) + '%' : '—';
    return `<tr>
      <td><strong style="color:#60a5fa;cursor:pointer" onclick="goToSingle('${p.symbol}')">${p.symbol}</strong></td>
      <td>${p.quantity ?? '—'}</td>
      <td>${fmt(p.price_paid)}</td>
      <td>${fmt(p.cost_basis)}</td>
      <td class="${chgCls}">${fmt(p.last_price)} <span style="font-size:0.8rem">(${chg >= 0 ? '+' : ''}${pct(p.change_pct)})</span></td>
      <td>${fmt(p.market_value)}</td>
      <td class="${glCls}">${gl >= 0 ? '+' : ''}${fmt(gl)}</td>
      <td class="${glCls}">${gl >= 0 ? '+' : ''}${pct(p.gain_loss_pct)}</td>
      <td class="${dglCls}">${dgl >= 0 ? '+' : ''}${fmt(dgl)}</td>
      <td style="color:#64748b">${p.pct_of_portfolio != null ? Number(p.pct_of_portfolio).toFixed(2)+'%' : '—'}</td>
    </tr>`;
  }).join('');
}

// ── Market Overview ───────────────────────────────────────────────────────────

let _trackerSlots    = [];    // current slot config [{slot_position, ticker, display_name}]
let _trackerCharts   = {};    // Chart.js instances keyed by slot_position
let _editingSlot     = null;  // slot_position being edited
let _marketLoaded    = false;
let _quoteInterval   = null;  // setInterval handle for 60s quote refresh
let _sectorInterval  = null;  // setInterval handle for 5m sector/movers refresh

async function initMarketTab() {
  if (_marketLoaded) return;
  _marketLoaded = true;
  await loadTrackerSlots();
  loadMarketSections();
  _startMarketAutoRefresh();
}

function _startMarketAutoRefresh() {
  // Quotes refresh every 60 seconds (server caches 5 min, so this stays cheap)
  if (_quoteInterval) clearInterval(_quoteInterval);
  _quoteInterval = setInterval(() => {
    if (document.getElementById('tab-market').classList.contains('hidden')) return;
    _refreshAllQuotes();
  }, 60_000);

  // Sectors + movers refresh every 5 minutes
  if (_sectorInterval) clearInterval(_sectorInterval);
  _sectorInterval = setInterval(() => {
    if (document.getElementById('tab-market').classList.contains('hidden')) return;
    loadSectors();
    loadMovers();
  }, 5 * 60_000);
}

async function _refreshAllQuotes() {
  for (const slot of _trackerSlots) {
    if (slot.ticker) loadSlotQuote(slot.slot_position, slot.ticker);
  }
  _updateMarketClock();
}

function _updateMarketClock() {
  const el = document.getElementById('marketLastUpdated');
  if (el) el.textContent = 'Updated ' + new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}

async function refreshMarketTab() {
  await _refreshAllQuotes();
  loadSectors();
  loadMovers();
}

// ── Slot config ───────────────────────────────────────────────────────────────

async function loadTrackerSlots() {
  const res  = await fetch('/api/market/slots');
  _trackerSlots = await res.json();
  renderTrackerGrid();
}

function renderTrackerGrid() {
  const grid = document.getElementById('trackerGrid');
  grid.innerHTML = '';
  _trackerSlots.forEach(slot => {
    const el = document.createElement('div');
    if (!slot.ticker) {
      el.className = 'tracker-slot empty';
      el.title     = 'Click to configure this slot';
      el.textContent = '+';
      el.onclick = () => openSlotModal(slot.slot_position);
    } else {
      el.className = 'tracker-slot';
      el.id        = `slot-${slot.slot_position}`;
      el.innerHTML = `
        <div class="slot-top">
          <div>
            <div class="slot-ticker">${slot.ticker}</div>
            <div class="slot-name">${slot.display_name || ''}</div>
          </div>
          <button class="slot-edit-btn" title="Edit slot" onclick="openSlotModal(${slot.slot_position})">✏</button>
        </div>
        <div class="slot-price" id="slot-price-${slot.slot_position}">—</div>
        <div class="slot-change" id="slot-change-${slot.slot_position}"></div>
        <div class="slot-chart"><canvas id="slot-canvas-${slot.slot_position}"></canvas></div>
      `;
    }
    grid.appendChild(el);
    if (slot.ticker) loadSlotQuote(slot);
  });
}

async function loadSlotQuote(slot) {
  try {
    const res  = await fetch(`/api/market/quote/${encodeURIComponent(slot.ticker)}`);
    const data = await res.json();
    if (!data || !data.current_price) return;

    const isUp  = data.day_change_pct >= 0;
    const sign  = isUp ? '+' : '';
    const card  = document.getElementById(`slot-${slot.slot_position}`);
    if (card) {
      card.classList.add(isUp ? 'up' : 'down');
      card.classList.remove(isUp ? 'down' : 'up');
    }

    const priceEl  = document.getElementById(`slot-price-${slot.slot_position}`);
    const changeEl = document.getElementById(`slot-change-${slot.slot_position}`);
    if (priceEl)  priceEl.textContent  = `$${data.current_price.toLocaleString()}`;
    if (changeEl) {
      changeEl.textContent  = `${sign}${data.day_change_pct.toFixed(2)}%`;
      changeEl.className    = `slot-change ${isUp ? 'up' : 'down'}`;
    }

    renderMiniChart(slot.slot_position, data, isUp);
  } catch (e) {
    console.warn('Quote failed for', slot.ticker, e);
  }
}

function renderMiniChart(pos, data, isUp) {
  const canvas = document.getElementById(`slot-canvas-${pos}`);
  if (!canvas) return;
  if (_trackerCharts[pos]) { _trackerCharts[pos].destroy(); delete _trackerCharts[pos]; }

  const color  = isUp ? '#22c55e' : '#ef4444';
  const labels = data.intraday.map(p => p.time);
  const values = data.intraday.map(p => p.price);

  _trackerCharts[pos] = new Chart(canvas, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        data: values,
        borderColor: color,
        backgroundColor: isUp ? 'rgba(34,197,94,0.08)' : 'rgba(239,68,68,0.08)',
        borderWidth: 1.5,
        pointRadius: 0,
        fill: true,
        tension: 0.2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: {
        x: { display: false },
        y: { display: false },
      },
    },
  });
}

// ── Slot modal ────────────────────────────────────────────────────────────────

function openSlotModal(pos) {
  _editingSlot = pos;
  const slot   = _trackerSlots.find(s => s.slot_position === pos) || {};
  document.getElementById('slotTickerInput').value = slot.ticker || '';
  document.getElementById('slotNameInput').value   = slot.display_name || '';
  document.getElementById('slotModal').classList.remove('hidden');
  document.getElementById('slotTickerInput').focus();
}

function cancelSlotEdit() {
  _editingSlot = null;
  document.getElementById('slotModal').classList.add('hidden');
}

function clearTrackerSlot() {
  if (_editingSlot === null) return;
  const slot = _trackerSlots.find(s => s.slot_position === _editingSlot);
  if (slot) { slot.ticker = null; slot.display_name = null; }
  document.getElementById('slotModal').classList.add('hidden');
  renderTrackerGrid();
  _editingSlot = null;
}

function confirmSlotEdit() {
  if (_editingSlot === null) return;
  const ticker  = document.getElementById('slotTickerInput').value.trim().toUpperCase();
  const display = document.getElementById('slotNameInput').value.trim();
  if (!ticker) { clearTrackerSlot(); return; }

  const slot = _trackerSlots.find(s => s.slot_position === _editingSlot);
  if (slot) {
    slot.ticker       = ticker;
    slot.display_name = display || ticker;
  }
  document.getElementById('slotModal').classList.add('hidden');
  renderTrackerGrid();
  _editingSlot = null;
}

async function saveTrackerSlots() {
  const res = await fetch('/api/market/slots', {
    method:  'PUT',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify(_trackerSlots),
  });
  const statusEl = document.getElementById('trackerSaveStatus');
  if (res.ok) {
    statusEl.textContent = 'Saved ✓';
    setTimeout(() => { statusEl.textContent = ''; }, 2500);
  } else {
    statusEl.textContent = 'Save failed';
  }
}

// ── Sectors & movers ──────────────────────────────────────────────────────────

async function loadMarketSections() {
  loadSectors();
  loadMovers();
}

async function loadSectors() {
  const container = document.getElementById('sectorBars');
  try {
    const res     = await fetch('/api/market/sectors');
    const sectors = await res.json();
    if (!sectors.length) { container.innerHTML = '<div class="market-loading">No sector data available.</div>'; return; }

    const maxAbs = Math.max(...sectors.map(s => Math.abs(s.change_pct)), 0.1);
    container.innerHTML = sectors.map(s => {
      const isUp  = s.change_pct >= 0;
      const color = isUp ? '#22c55e' : '#ef4444';
      const pct   = (Math.abs(s.change_pct) / maxAbs * 100).toFixed(1);
      const sign  = isUp ? '+' : '';
      return `
        <div class="sector-row">
          <div class="sector-label">${s.name}</div>
          <div class="sector-bar-track">
            <div class="sector-bar-fill" style="width:${pct}%;background:${color}"></div>
          </div>
          <div class="sector-pct" style="color:${color}">${sign}${s.change_pct.toFixed(2)}%</div>
        </div>`;
    }).join('');
  } catch (e) {
    container.innerHTML = '<div class="market-loading">Sector data unavailable.</div>';
  }
}

async function loadMovers() {
  try {
    const res  = await fetch('/api/market/movers');
    const data = await res.json();
    renderMoversTable('gainersBody', data.gainers || [], true);
    renderMoversTable('losersBody',  data.losers  || [], false);
  } catch (e) {
    document.getElementById('gainersBody').innerHTML = '<tr><td colspan="4" class="empty-row">Unavailable</td></tr>';
    document.getElementById('losersBody').innerHTML  = '<tr><td colspan="4" class="empty-row">Unavailable</td></tr>';
  }
}

function renderMoversTable(tbodyId, rows, isGain) {
  const tbody = document.getElementById(tbodyId);
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="empty-row">No data (market may be closed)</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map(r => {
    const color = isGain ? '#4ade80' : '#f87171';
    const sign  = isGain ? '+' : '';
    const vol   = r.volume >= 1e6 ? (r.volume / 1e6).toFixed(1) + 'M'
                : r.volume >= 1e3 ? (r.volume / 1e3).toFixed(0) + 'K' : r.volume;
    return `<tr>
      <td style="font-weight:700;color:#60a5fa">${r.ticker}</td>
      <td>$${r.price.toFixed(2)}</td>
      <td style="color:${color};font-weight:600">${sign}${r.change_pct.toFixed(2)}%</td>
      <td style="color:#64748b">${vol}</td>
    </tr>`;
  }).join('');
}

// Close modal on backdrop click
document.addEventListener('click', e => {
  if (e.target.id === 'slotModal') cancelSlotEdit();
});

// ── Paper Trading ─────────────────────────────────────────────────────────────

async function loadPaperTab() {
  await Promise.all([loadPaperStats(), loadPaperPositions(), loadPaperHistory()]);
}

async function loadPaperStats() {
  try {
    const res = await fetch('/api/paper/stats');
    if (!res.ok) return;
    const s = await res.json();
    document.getElementById('ptTotalTrades').textContent = s.total_trades ?? '—';
    document.getElementById('ptOpenTrades').textContent  = s.open_trades  ?? '—';
    document.getElementById('ptWinRate').textContent     = s.win_rate != null ? (s.win_rate * 100).toFixed(1) + '%' : '—';
    const avgPnl = s.avg_pnl_pct;
    const avgEl  = document.getElementById('ptAvgPnl');
    avgEl.textContent = avgPnl != null ? (avgPnl >= 0 ? '+' : '') + avgPnl.toFixed(2) + '%' : '—';
    avgEl.style.color = avgPnl == null ? '' : avgPnl >= 0 ? '#4ade80' : '#f87171';
    const totEl  = document.getElementById('ptTotalPnl');
    totEl.textContent = s.total_pnl_dollars != null ? '$' + s.total_pnl_dollars.toFixed(2) : '—';
    totEl.style.color = s.total_pnl_dollars == null ? '' : s.total_pnl_dollars >= 0 ? '#4ade80' : '#f87171';
  } catch(e) { console.error('paper stats', e); }
}

async function loadPaperPositions() {
  const body = document.getElementById('paperOpenBody');
  try {
    const res = await fetch('/api/paper/positions');
    if (!res.ok) { body.innerHTML = `<tr><td colspan="9" class="empty-row">Error loading positions.</td></tr>`; return; }
    const trades = await res.json();
    if (!trades.length) { body.innerHTML = `<tr><td colspan="9" class="empty-row">No open positions.</td></tr>`; return; }
    body.innerHTML = trades.map(t => {
      const opened = t.opened_at ? t.opened_at.slice(0, 10) : '—';
      const dir    = t.direction === 'BUY'
        ? `<span style="color:#4ade80;font-weight:700">BUY</span>`
        : `<span style="color:#f87171;font-weight:700">SELL</span>`;
      return `<tr>
        <td style="font-weight:700;color:#60a5fa">${t.symbol}</td>
        <td>${dir}</td>
        <td style="color:#64748b;font-size:0.85rem">${opened}</td>
        <td>$${t.entry_price?.toFixed(2) ?? '—'}</td>
        <td>$${t.position_size?.toFixed(0) ?? '—'}</td>
        <td>${t.shares?.toFixed(4) ?? '—'}</td>
        <td style="color:#f87171">${t.stop_loss ? '$' + t.stop_loss.toFixed(2) : '—'}</td>
        <td style="color:#4ade80">${t.target_price ? '$' + t.target_price.toFixed(2) : '—'}</td>
        <td><button class="btn-sm btn-danger" onclick="closePaperTrade(${t.id})">Close</button></td>
      </tr>`;
    }).join('');
  } catch(e) { body.innerHTML = `<tr><td colspan="9" class="empty-row">Error: ${e.message}</td></tr>`; }
}

async function loadPaperHistory() {
  const body = document.getElementById('paperHistoryBody');
  try {
    const res = await fetch('/api/paper/history?limit=50');
    if (!res.ok) { body.innerHTML = `<tr><td colspan="9" class="empty-row">Error loading history.</td></tr>`; return; }
    const trades = await res.json();
    if (!trades.length) { body.innerHTML = `<tr><td colspan="9" class="empty-row">No closed trades yet.</td></tr>`; return; }
    body.innerHTML = trades.map(t => {
      const opened = t.opened_at ? t.opened_at.slice(0, 10) : '—';
      const closed = t.closed_at ? t.closed_at.slice(0, 10) : '—';
      const dir    = t.direction === 'BUY'
        ? `<span style="color:#4ade80;font-weight:700">BUY</span>`
        : `<span style="color:#f87171;font-weight:700">SELL</span>`;
      const pnlPct = t.pnl_pct;
      const pnlDol = t.pnl_dollars;
      const pctStr = pnlPct != null ? (pnlPct >= 0 ? '+' : '') + pnlPct.toFixed(2) + '%' : '—';
      const dolStr = pnlDol != null ? (pnlDol >= 0 ? '+$' : '-$') + Math.abs(pnlDol).toFixed(2) : '—';
      const pColor = pnlPct == null ? '' : pnlPct >= 0 ? '#4ade80' : '#f87171';
      const reasonColor = {'STOP_HIT':'#f87171','TARGET_HIT':'#4ade80','EXPIRED':'#64748b','MANUAL':'#94a3b8','SIGNAL_REVERSED':'#fbbf24'};
      const rColor = reasonColor[t.exit_reason] || '#94a3b8';
      return `<tr>
        <td style="font-weight:700;color:#60a5fa">${t.symbol}</td>
        <td>${dir}</td>
        <td style="color:#64748b;font-size:0.85rem">${opened}</td>
        <td style="color:#64748b;font-size:0.85rem">${closed}</td>
        <td>$${t.entry_price?.toFixed(2) ?? '—'}</td>
        <td>$${t.exit_price?.toFixed(2) ?? '—'}</td>
        <td style="color:${rColor};font-size:0.8rem;font-weight:600">${t.exit_reason ?? '—'}</td>
        <td style="color:${pColor};font-weight:600">${pctStr}</td>
        <td style="color:${pColor};font-weight:600">${dolStr}</td>
      </tr>`;
    }).join('');
  } catch(e) { body.innerHTML = `<tr><td colspan="9" class="empty-row">Error: ${e.message}</td></tr>`; }
}

async function closePaperTrade(tradeId) {
  if (!confirm(`Close trade #${tradeId} at current market price?`)) return;
  try {
    const res = await fetch(`/api/paper/close/${tradeId}`, { method: 'POST' });
    if (!res.ok) { alert('Failed to close trade.'); return; }
    await loadPaperTab();
  } catch(e) { alert('Error: ' + e.message); }
}

async function checkPaperTrades() {
  try {
    const res = await fetch('/api/paper/check', { method: 'POST' });
    if (!res.ok) return;
    const data = await res.json();
    await loadPaperTab();
    if (data.trades_closed > 0) alert(`${data.trades_closed} trade(s) closed (stop/target/expiry hit).`);
  } catch(e) { console.error('check paper trades', e); }
}

// ── Backtesting ───────────────────────────────────────────────────────────────

async function loadBacktestTab() {
  await Promise.all([loadBtSummary(), loadBtRecent(), loadBtCalibration()]);
}

async function loadBtSummary() {
  try {
    const res = await fetch('/api/backtest/summary');
    if (!res.ok) return;
    const s = await res.json();

    document.getElementById('btTotal').textContent   = s.total_scored ?? '—';
    document.getElementById('btPending').textContent = s.pending_scoring ?? '—';

    const buy = s.buy || {};
    const sel = s.sell || {};

    const buyWinEl = document.getElementById('btBuyWin');
    buyWinEl.textContent = buy.win_rate_pct != null ? buy.win_rate_pct.toFixed(1) + '%' : '—';
    buyWinEl.style.color = buy.win_rate_pct >= 50 ? '#4ade80' : buy.win_rate_pct != null ? '#f87171' : '';

    const buyAvgEl = document.getElementById('btBuyAvg');
    buyAvgEl.textContent = buy.avg_return_pct != null ? (buy.avg_return_pct >= 0 ? '+' : '') + buy.avg_return_pct.toFixed(2) + '%' : '—';
    buyAvgEl.style.color = buy.avg_return_pct >= 0 ? '#4ade80' : buy.avg_return_pct != null ? '#f87171' : '';

    const selWinEl = document.getElementById('btSellWin');
    selWinEl.textContent = sel.win_rate_pct != null ? sel.win_rate_pct.toFixed(1) + '%' : '—';
    selWinEl.style.color = sel.win_rate_pct >= 50 ? '#4ade80' : sel.win_rate_pct != null ? '#f87171' : '';

    const selAvgEl = document.getElementById('btSellAvg');
    selAvgEl.textContent = sel.avg_return_pct != null ? (sel.avg_return_pct >= 0 ? '+' : '') + sel.avg_return_pct.toFixed(2) + '%' : '—';
    selAvgEl.style.color = sel.avg_return_pct >= 0 ? '#4ade80' : sel.avg_return_pct != null ? '#f87171' : '';

    // Score-vs-return bucket table
    const body = document.getElementById('btScoreBody');
    const svr  = s.score_vs_return || {};
    const keys  = Object.keys(svr).sort();
    if (!keys.length) {
      body.innerHTML = `<tr><td colspan="4" class="empty-row">No scored outcomes yet.</td></tr>`;
    } else {
      body.innerHTML = keys.map(bucket => {
        const b    = svr[bucket];
        const wr   = b.win_rate_pct;
        const ret  = b.avg_return_pct;
        const wrColor  = wr >= 60 ? '#4ade80' : wr >= 50 ? '#fbbf24' : '#f87171';
        const retColor = ret >= 0 ? '#4ade80' : '#f87171';
        return `<tr>
          <td style="font-weight:600;color:#e2e8f0">${bucket}</td>
          <td style="color:#94a3b8">${b.count}</td>
          <td style="color:${wrColor};font-weight:600">${wr?.toFixed(1)}%</td>
          <td style="color:${retColor};font-weight:600">${ret >= 0 ? '+' : ''}${ret?.toFixed(2)}%</td>
        </tr>`;
      }).join('');
    }
  } catch(e) { console.error('bt summary', e); }
}

async function loadBtRecent() {
  const body = document.getElementById('btRecentBody');
  try {
    const res = await fetch('/api/backtest/recent?limit=50');
    if (!res.ok) { body.innerHTML = `<tr><td colspan="8" class="empty-row">Error loading outcomes.</td></tr>`; return; }
    const rows = await res.json();
    if (!rows.length) { body.innerHTML = `<tr><td colspan="8" class="empty-row">No scored outcomes yet — run predictions and wait for the horizon to pass.</td></tr>`; return; }
    body.innerHTML = rows.map(o => _btOutcomeRow(o, true)).join('');
  } catch(e) { body.innerHTML = `<tr><td colspan="8" class="empty-row">Error: ${e.message}</td></tr>`; }
}

async function loadBtCalibration() {
  const body = document.getElementById('btCalBody');
  try {
    const res = await fetch('/api/backtest/calibration/scales');
    if (!res.ok) { body.innerHTML = `<tr><td colspan="4" class="empty-row">Unavailable.</td></tr>`; return; }
    const data = await res.json();
    const models = Object.keys(data).filter(m => !m.startsWith('naive'));
    if (!models.length) { body.innerHTML = `<tr><td colspan="4" class="empty-row">No data yet.</td></tr>`; return; }
    body.innerHTML = models.map(m => {
      const short  = data[m]?.short  ?? 1.0;
      const medium = data[m]?.medium ?? 1.0;
      const long   = data[m]?.long   ?? 1.0;
      const fmt = v => {
        const color = Math.abs(v - 1.0) < 0.05 ? '#4ade80' : v > 1.2 ? '#f87171' : '#fbbf24';
        return `<span style="color:${color}">${v.toFixed(3)}</span>`;
      };
      return `<tr>
        <td style="font-weight:600;color:#e2e8f0">${m}</td>
        <td>${fmt(short)}</td><td>${fmt(medium)}</td><td>${fmt(long)}</td>
      </tr>`;
    }).join('');
  } catch(e) { body.innerHTML = `<tr><td colspan="4" class="empty-row">Error: ${e.message}</td></tr>`; }
}

async function lookupBtSymbol() {
  const sym  = document.getElementById('btSymbolInput').value.trim().toUpperCase();
  if (!sym) return;
  const table = document.getElementById('btSymbolTable');
  const body  = document.getElementById('btSymbolBody');
  table.style.display = 'table';
  body.innerHTML = `<tr><td colspan="9" class="empty-row">Loading…</td></tr>`;
  try {
    const res = await fetch(`/api/backtest/${sym}?limit=30`);
    if (!res.ok) { body.innerHTML = `<tr><td colspan="9" class="empty-row">Symbol not found.</td></tr>`; return; }
    const rows = await res.json();
    if (!rows.length) { body.innerHTML = `<tr><td colspan="9" class="empty-row">No outcomes recorded for ${sym}.</td></tr>`; return; }
    body.innerHTML = rows.map(o => _btSymbolRow(o)).join('');
  } catch(e) { body.innerHTML = `<tr><td colspan="9" class="empty-row">Error: ${e.message}</td></tr>`; }
}

function _btOutcomeRow(o, showSymbol) {
  const ret      = o.return_pct;
  const retColor = ret == null ? '' : ret >= 0 ? '#4ade80' : '#f87171';
  const retStr   = ret != null ? (ret >= 0 ? '+' : '') + ret.toFixed(2) + '%' : '—';
  const result   = _btResultBadge(o);
  const date     = o.generated_at ? o.generated_at.slice(0, 10) : '—';
  const sigColor = o.signal === 'BUY' ? '#4ade80' : '#f87171';
  return `<tr>
    ${showSymbol ? `<td style="font-weight:700;color:#60a5fa">${o.symbol || '—'}</td>` : ''}
    <td style="color:#64748b;font-size:0.85rem">${date}</td>
    <td style="color:${sigColor};font-weight:700">${o.signal}</td>
    <td style="color:#94a3b8">${o.score?.toFixed(0) ?? '—'}</td>
    <td>$${o.entry_price?.toFixed(2) ?? '—'}</td>
    <td>$${o.actual_price_at_horizon?.toFixed(2) ?? '—'}</td>
    <td style="color:${retColor};font-weight:600">${retStr}</td>
    <td>${result}</td>
  </tr>`;
}

function _btSymbolRow(o) {
  const ret      = o.return_pct;
  const retColor = ret == null ? '' : ret >= 0 ? '#4ade80' : '#f87171';
  const retStr   = ret != null ? (ret >= 0 ? '+' : '') + ret.toFixed(2) + '%' : o.status === 'pending' ? '<span style="color:#475569">Pending</span>' : '—';
  const sigColor = o.signal === 'BUY' ? '#4ade80' : '#f87171';
  const date     = o.generated_at ? o.generated_at.slice(0, 10) : '—';
  return `<tr>
    <td style="color:#64748b;font-size:0.85rem">${date}</td>
    <td style="color:${sigColor};font-weight:700">${o.signal}</td>
    <td style="color:#94a3b8">${o.score?.toFixed(0) ?? '—'}</td>
    <td>$${o.entry_price?.toFixed(2) ?? '—'}</td>
    <td style="color:#4ade80">$${o.target_price?.toFixed(2) ?? '—'}</td>
    <td style="color:#f87171">$${o.stop_loss?.toFixed(2) ?? '—'}</td>
    <td>$${o.actual_price_at_horizon?.toFixed(2) ?? '—'}</td>
    <td style="color:${retColor};font-weight:600">${retStr}</td>
    <td>${_btResultBadge(o)}</td>
  </tr>`;
}

function _btResultBadge(o) {
  if (o.status === 'pending') return `<span style="color:#475569;font-size:0.8rem">Pending</span>`;
  if (o.hit_target) return `<span style="color:#4ade80;font-weight:700">✓ Target Hit</span>`;
  if (o.hit_stop)   return `<span style="color:#f87171;font-weight:700">✗ Stop Hit</span>`;
  const ret = o.return_pct;
  if (ret == null)  return `<span style="color:#64748b">—</span>`;
  return ret >= 0
    ? `<span style="color:#4ade80;font-weight:700">✓ Positive</span>`
    : `<span style="color:#f87171;font-weight:700">✗ Negative</span>`;
}

async function backfillAndScore() {
  try {
    const res  = await fetch('/api/backtest/backfill', { method: 'POST' });
    const data = await res.json();
    await loadBacktestTab();
    const msg = [];
    if (data.backfilled > 0) msg.push(`Backfilled ${data.backfilled} historical signal(s).`);
    if (data.scored > 0)     msg.push(`Scored ${data.scored} pending outcome(s).`);
    if (!msg.length)         msg.push('Nothing new to backfill or score.');
    alert(msg.join('\n'));
  } catch(e) { alert('Error: ' + e.message); }
}

// ── Deep Walk-Forward (Weekend) ───────────────────────────────────────────────

let _deepWfPoll = null;

async function runDeepWalkForward() {
  const symbol = getSymbol();
  if (!symbol) return setAdvancedStatus('Enter a ticker symbol first.', 'error');

  if (!confirm(`Start Deep Walk-Forward for ${symbol}?\n\nThis runs LSTM, Transformer, and CNN-LSTM through sliding windows — expect 1-2 hours on the RTX 4090. Best run on weekend evenings.`)) return;

  setLoading('deepWfBtn', true);
  setAdvancedStatus(`Starting deep walk-forward for ${symbol}…`, 'info');

  try {
    const res  = await fetch(`/api/predictions/deep-walk-forward/${symbol}`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Failed to start job');

    setAdvancedStatus(`Deep WF job ${data.job_id} started. Polling…`, 'info');
    _pollDeepWf(data.job_id, symbol);
  } catch (e) {
    setAdvancedStatus(`Error: ${e.message}`, 'error');
    setLoading('deepWfBtn', false);
  }
}

function _pollDeepWf(jobId, symbol) {
  if (_deepWfPoll) clearInterval(_deepWfPoll);
  _deepWfPoll = setInterval(async () => {
    try {
      const res  = await fetch(`/api/predictions/deep-walk-forward/status/${jobId}`);
      const data = await res.json();
      if (data.status === 'not_found') {
        clearInterval(_deepWfPoll);
        setAdvancedStatus(`Job ${jobId} not found.`, 'error');
        setLoading('deepWfBtn', false);
        return;
      }
      const modelStatus = Object.entries(data.models || {})
        .map(([m, v]) => `${m}: ${typeof v === 'string' ? v : (v.n_windows != null ? `${v.n_windows} windows` : '✓')}`)
        .join(' | ');
      if (data.status === 'complete') {
        clearInterval(_deepWfPoll);
        setAdvancedStatus(`Deep WF complete for ${symbol} in ${data.elapsed_s}s. ${modelStatus}`, 'success');
        setLoading('deepWfBtn', false);
      } else if (data.status === 'error') {
        clearInterval(_deepWfPoll);
        setAdvancedStatus(`Deep WF error: ${data.error}`, 'error');
        setLoading('deepWfBtn', false);
      } else {
        setAdvancedStatus(`Deep WF running… ${modelStatus}`, 'info');
      }
    } catch (_) {}
  }, 15000);
}

// ── Optuna Hyperparameter Tuning ──────────────────────────────────────────────

let _tunePoll = null;

async function runTuneHyperparams() {
  const symbol = getSymbol();
  if (!symbol) return setAdvancedStatus('Enter a ticker symbol first.', 'error');

  setLoading('tuneBtn', true);
  setAdvancedStatus(`Starting Optuna tuning for ${symbol} (XGBoost, 5-day, 20 trials)…`, 'info');

  try {
    const res  = await fetch(`/api/predictions/tune/${symbol}`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ model_type: 'xgboost', horizon_days: 5, n_trials: 20 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Failed to start job');

    setAdvancedStatus(`Tune job ${data.job_id} started…`, 'info');
    _pollTune(data.job_id, symbol);
  } catch (e) {
    setAdvancedStatus(`Error: ${e.message}`, 'error');
    setLoading('tuneBtn', false);
  }
}

function _pollTune(jobId, symbol) {
  if (_tunePoll) clearInterval(_tunePoll);
  _tunePoll = setInterval(async () => {
    try {
      const res  = await fetch(`/api/predictions/tune/status/${jobId}`);
      const data = await res.json();
      if (data.status === 'not_found') {
        clearInterval(_tunePoll);
        setAdvancedStatus(`Tune job ${jobId} not found.`, 'error');
        setLoading('tuneBtn', false);
        return;
      }
      if (data.status === 'complete') {
        clearInterval(_tunePoll);
        setAdvancedStatus(`Tuning complete for ${symbol}. Best MAPE: ${data.best_mape?.toFixed(4)}. Saved to disk — re-run predictions to use new params.`, 'success');
        setLoading('tuneBtn', false);
      } else if (data.status === 'error') {
        clearInterval(_tunePoll);
        setAdvancedStatus(`Tune error: ${data.error}`, 'error');
        setLoading('tuneBtn', false);
      } else {
        setAdvancedStatus(`Tuning… ${data.trials_done ?? 0}/${data.n_trials ?? 20} trials complete.`, 'info');
      }
    } catch (_) {}
  }, 5000);
}

function setAdvancedStatus(msg, type = 'info') {
  const el = document.getElementById('advancedStatus');
  if (!el) return;
  el.textContent = msg;
  el.className   = `status ${type}`;
  el.classList.remove('hidden');
}

// ── Intelligence Tab ──────────────────────────────────────────────────────────

let _intAccChart = null;
let _intWtChart  = null;

async function loadIntelligenceTab() {
  setIntStatus('Loading intelligence data…', 'info');
  try {
    const res  = await fetch('/api/intelligence/summary');
    if (!res.ok) throw new Error('API error');
    const d    = await res.json();
    setIntStatus('', '');
    _renderIntStats(d);
    _renderIntAccuracyChart(d.accuracy_trend || []);
    _renderIntWeightsChart(d.component_weights || {});
    _renderIntCompTable(d.component_stats || [], d.component_weights || {});
    _renderIntModelTable(d.model_health || []);
  } catch(e) {
    setIntStatus('Failed to load: ' + e.message, 'error');
  }
}

function setIntStatus(msg, type) {
  const el = document.getElementById('intStatus');
  if (!msg) { el.classList.add('hidden'); return; }
  el.textContent = msg;
  el.className = `status ${type}`;
  el.classList.remove('hidden');
}

function _renderIntStats(d) {
  const bt  = d.backtest_summary || {};
  const buy = bt.buy  || {};
  const sel = bt.sell || {};

  // Overall directional accuracy across BUY+SELL
  const buyN  = buy.count  || 0;
  const selN  = sel.count  || 0;
  const total = buyN + selN;
  const buyCorrect = Math.round((buy.win_rate_pct  || 0) / 100 * buyN);
  const selCorrect = Math.round((sel.win_rate_pct  || 0) / 100 * selN);
  const overallAcc = total > 0 ? ((buyCorrect + selCorrect) / total * 100).toFixed(1) + '%' : '—';

  const accEl = document.getElementById('intAccuracy');
  accEl.textContent = overallAcc;
  const rawAcc = total > 0 ? (buyCorrect + selCorrect) / total * 100 : 0;
  accEl.style.color = rawAcc >= 60 ? '#4ade80' : rawAcc >= 50 ? '#fbbf24' : '#f87171';

  const buyEl = document.getElementById('intBuyAcc');
  buyEl.textContent = buy.win_rate_pct != null ? buy.win_rate_pct.toFixed(1) + '%' : '—';
  buyEl.style.color = (buy.win_rate_pct || 0) >= 50 ? '#4ade80' : '#f87171';

  const selEl = document.getElementById('intSellAcc');
  selEl.textContent = sel.win_rate_pct != null ? sel.win_rate_pct.toFixed(1) + '%' : '—';
  selEl.style.color = (sel.win_rate_pct || 0) >= 50 ? '#4ade80' : '#f87171';

  const sampEl = document.getElementById('intSamples');
  sampEl.textContent = d.n_calibration_samples ?? '—';
  sampEl.style.color = d.using_defaults ? '#fbbf24' : '#4ade80';

  const metaEl = document.getElementById('intMeta');
  metaEl.textContent = d.meta_model_ready ? 'Ready' : 'Not trained';
  metaEl.style.color = d.meta_model_ready ? '#4ade80' : '#f87171';
}

function _renderIntAccuracyChart(trend) {
  const canvas = document.getElementById('intAccuracyChart');
  if (_intAccChart) { _intAccChart.destroy(); _intAccChart = null; }

  const points = trend.filter(r => r.n_scored > 0 && r.accuracy_pct != null);
  if (!points.length) {
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
    return;
  }

  const labels = points.map(r => r.date);
  const accs   = points.map(r => r.accuracy_pct);
  const avgs   = points.map(() => 50);  // baseline reference

  _intAccChart = new Chart(canvas, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Accuracy %',
          data:  accs,
          borderColor: '#60a5fa',
          backgroundColor: 'rgba(96,165,250,0.15)',
          fill: true,
          tension: 0.3,
          pointRadius: 4,
          pointBackgroundColor: accs.map(v => v >= 60 ? '#4ade80' : v >= 50 ? '#fbbf24' : '#f87171'),
        },
        {
          label: '50% (random)',
          data:  avgs,
          borderColor: '#475569',
          borderDash: [4, 4],
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#94a3b8', font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: '#64748b', font: { size: 10 } }, grid: { color: '#1e293b' } },
        y: {
          ticks: { color: '#94a3b8', callback: v => v + '%' },
          grid: { color: '#1e293b' },
          min: 0, max: 100,
        },
      },
    },
  });
}

function _renderIntWeightsChart(weights) {
  const canvas = document.getElementById('intWeightsChart');
  if (_intWtChart) { _intWtChart.destroy(); _intWtChart = null; }

  const LABELS = {
    price_magnitude: 'Price Mag',
    model_agreement: 'Model Agree',
    sentiment:       'Sentiment',
    technical:       'Technical',
    fundamental:     'Fundamental',
    macro:           'Macro',
    insider:         'Insider',
    market_intel:    'Mkt Intel',
  };

  const keys   = Object.keys(LABELS);
  const vals   = keys.map(k => +(weights[k] ?? 1.0).toFixed(4));
  const colors = vals.map(v => v > 1.1 ? '#4ade80' : v < 0.9 ? '#f87171' : '#60a5fa');

  _intWtChart = new Chart(canvas, {
    type: 'bar',
    data: {
      labels: keys.map(k => LABELS[k]),
      datasets: [{
        label: 'Weight',
        data:  vals,
        backgroundColor: colors,
        borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: {
          ticks: { color: '#94a3b8', callback: v => v.toFixed(2) + 'x' },
          grid: { color: '#1e293b' },
          min: 0, max: Math.max(2.2, ...vals) + 0.1,
        },
        y: { ticks: { color: '#e2e8f0', font: { size: 11 } }, grid: { display: false } },
      },
    },
  });
}

function _renderIntCompTable(stats, weights) {
  const body = document.getElementById('intCompBody');
  if (!stats.length) {
    body.innerHTML = '<tr><td colspan="6" class="empty-row">No outcome data yet — run predictions and wait 5 days for outcomes to resolve.</td></tr>';
    return;
  }
  body.innerHTML = stats.map(s => {
    const corr  = s.correlation_with_correct;
    const cColor = corr >= 0.1 ? '#4ade80' : corr >= 0 ? '#fbbf24' : '#f87171';
    const w     = (weights[s.component] ?? 1.0).toFixed(3);
    const wColor = w > 1.1 ? '#4ade80' : w < 0.9 ? '#f87171' : '#94a3b8';
    const bar   = '█'.repeat(Math.max(0, Math.round(s.avg_score_pct / 10)));
    return `<tr>
      <td style="font-weight:600;color:#e2e8f0;text-transform:capitalize">${s.component.replace(/_/g,' ')}</td>
      <td style="color:#94a3b8">${s.max_points}</td>
      <td style="color:#60a5fa">${s.avg_score.toFixed(1)}</td>
      <td style="color:#64748b;letter-spacing:-1px" title="${s.avg_score_pct.toFixed(1)}%">${bar} ${s.avg_score_pct.toFixed(0)}%</td>
      <td style="color:${cColor};font-weight:600">${corr >= 0 ? '+' : ''}${corr.toFixed(4)}</td>
      <td style="color:${wColor};font-weight:600">${w}×</td>
    </tr>`;
  }).join('');
}

function _renderIntModelTable(health) {
  const body = document.getElementById('intModelBody');
  if (!health.length) {
    body.innerHTML = '<tr><td colspan="5" class="empty-row">No walk-forward data yet — run Deep Walk-Forward on a symbol first.</td></tr>';
    return;
  }
  body.innerHTML = health.map(r => {
    const mape   = r.avg_mape;
    const mColor = mape == null ? '#64748b' : mape < 8 ? '#4ade80' : mape < 15 ? '#fbbf24' : '#f87171';
    const da     = r.avg_dir_acc;
    const dColor = da == null ? '#64748b' : da > 0.6 ? '#4ade80' : da > 0.5 ? '#fbbf24' : '#f87171';
    return `<tr>
      <td style="font-weight:600;color:#e2e8f0">${r.model}</td>
      <td style="color:#94a3b8">${r.horizon}</td>
      <td style="color:${mColor};font-weight:600">${mape != null ? mape.toFixed(1) + '%' : '—'}</td>
      <td style="color:${dColor};font-weight:600">${da != null ? (da * 100).toFixed(1) + '%' : '—'}</td>
      <td style="color:#64748b">${r.n_runs}</td>
    </tr>`;
  }).join('');
}

async function intRecalibrate() {
  setIntStatus('Recalibrating component weights…', 'info');
  setLoading('intRecalBtn', true);
  try {
    const res  = await fetch('/api/intelligence/recalibrate', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Recalibration failed');
    await loadIntelligenceTab();
    setIntStatus(`Recalibrated on ${data.n_samples} samples. Weights updated.`, 'success');
  } catch(e) {
    setIntStatus('Error: ' + e.message, 'error');
  } finally {
    setLoading('intRecalBtn', false);
  }
}

async function intRetrainMeta() {
  setIntStatus('Retraining meta-model (may take a moment)…', 'info');
  setLoading('intMetaBtn', true);
  try {
    const res  = await fetch('/api/intelligence/retrain-meta', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Retrain failed');
    await loadIntelligenceTab();
    if (data.status === 'skipped') {
      setIntStatus(`Meta-model skipped: ${data.reason}`, 'info');
    } else {
      setIntStatus(`Meta-model retrained on ${data.n_samples} samples. MAE: ${data.mae?.toFixed(4) ?? '—'}`, 'success');
    }
  } catch(e) {
    setIntStatus('Error: ' + e.message, 'error');
  } finally {
    setLoading('intMetaBtn', false);
  }
}

// ── Init ──────────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  loadWatchlistSummary();
  document.getElementById('watchSymbol').addEventListener('keydown', e => { if (e.key === 'Enter') addToWatchlist(); });
  document.getElementById('symbolInput').addEventListener('keydown', e => { if (e.key === 'Enter') analyze(); });
});
