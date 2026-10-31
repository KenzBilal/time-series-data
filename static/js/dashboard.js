/* NSE Stock Forecaster - dashboard logic
 *
 * Flow: user picks stock + horizon -> fetch /api/analyze (REAL Prophet
 * pipeline on the server) -> render interactive Plotly charts + metric
 * cards. Every number rendered here was computed from genuine market data;
 * nothing on this page is hard-coded.
 */

"use strict";

// ---- Shared dark Plotly theme (matches style.css) ------------------------
const THEME = {
  paper_bgcolor: "#11151f",
  plot_bgcolor: "#11151f",
  font: { color: "#c9d1d9", family: "Segoe UI, Ubuntu, sans-serif" },
  margin: { l: 55, r: 20, t: 40, b: 45 },
  xaxis: { gridcolor: "#1f2530", zerolinecolor: "#1f2530" },
  yaxis: { gridcolor: "#1f2530", zerolinecolor: "#1f2530" },
  legend: { orientation: "h", y: 1.12 },
};
const GREEN = "#26a69a";
const RED = "#ef5350";
const BLUE = "#42a5f5";

const $ = (id) => document.getElementById(id);

function money(v) {
  return "₹" + Number(v).toLocaleString("en-IN", {
    minimumFractionDigits: 2, maximumFractionDigits: 2,
  });
}

function show(el) { el.classList.remove("d-none"); }
function hide(el) { el.classList.add("d-none"); }

function showError(message) {
  const box = $("errorBox");
  box.innerHTML = '<i class="bi bi-exclamation-triangle me-2"></i>' + message;
  show(box);
}

// ---- Chart renderers ------------------------------------------------------

function renderForecastChart(data) {
  const hist = data.history;
  const fut = data.forecast;

  const histTrace = {
    x: hist.map((r) => r.ds), y: hist.map((r) => r.y),
    mode: "lines", name: "Historical close",
    line: { color: GREEN, width: 1.6 },
  };
  // Forecast line starts at the last real close so the join is visible.
  const lastHist = hist[hist.length - 1];
  const futTrace = {
    x: [lastHist.ds, ...fut.map((r) => r.ds)],
    y: [lastHist.y, ...fut.map((r) => r.yhat)],
    mode: "lines+markers", name: `Forecast (${fut.length} days)`,
    line: { color: BLUE, width: 2, dash: "dash" },
    marker: { size: 4 },
  };
  const bandTrace = {
    x: [...fut.map((r) => r.ds), ...fut.map((r) => r.ds).reverse()],
    y: [...fut.map((r) => r.yhat_upper), ...fut.map((r) => r.yhat_lower).reverse()],
    fill: "toself", fillcolor: "rgba(66,165,245,0.16)",
    line: { color: "rgba(0,0,0,0)" }, name: "95% uncertainty",
  };

  Plotly.react("forecastChart", [histTrace, bandTrace, futTrace], {
    ...THEME,
    title: { text: `${data.ticker} — ${data.company}`, font: { size: 14 } },
    xaxis: { ...THEME.xaxis, title: "Date" },
    yaxis: { ...THEME.yaxis, title: "Price (INR)", tickformat: ",.0f" },
  }, { responsive: true, displayModeBar: false });
}

function renderEvalChart(data) {
  const cmp = data.comparison;
  const actual = {
    x: cmp.map((r) => r.ds), y: cmp.map((r) => r.actual),
    mode: "lines", name: "Actual close",
    line: { color: GREEN, width: 1.6 },
  };
  const predicted = {
    x: cmp.map((r) => r.ds), y: cmp.map((r) => r.predicted),
    mode: "lines", name: "Prophet predicted",
    line: { color: BLUE, width: 1.5, dash: "dash" },
  };
  const baseline = {
    x: cmp.map((r) => r.ds), y: cmp.map((r) => r.baseline),
    mode: "lines", name: "Naive baseline (last price)",
    line: { color: "#7e889b", width: 1, dash: "dot" },
  };
  Plotly.react("evalChart", [actual, predicted, baseline], {
    ...THEME,
    xaxis: { ...THEME.xaxis, title: "Held-out test window" },
    yaxis: { ...THEME.yaxis, title: "Price (INR)", tickformat: ",.0f" },
  }, { responsive: true, displayModeBar: false });
}

// ---- Cards ----------------------------------------------------------------

function renderPrediction(data) {
  const p = data.prediction;
  $("lastClose").textContent = money(p.last_close);
  $("horizonLabel").textContent = `${p.horizon_days} bd`;

  const predEl = $("predPrice");
  predEl.textContent = money(p.last_yhat);
  predEl.className = "fs-4 fw-semibold " + (p.direction === "up" ? "pos" : "neg");

  const chg = $("predChange");
  const sign = p.change_pct >= 0 ? "+" : "";
  chg.textContent = `${sign}${p.change_pct}% vs last close`;
  chg.className = "small " + (p.change_pct >= 0 ? "pos" : "neg");

  $("predInterval").textContent =
    `${money(p.last_yhat_lower)} – ${money(p.last_yhat_upper)}`;

  $("dataStamp").textContent =
    `${data.ticker} · source: ${data.data_source} · horizon ${p.horizon_days} bd · ${p.first_date} → ${p.last_date}`;
}

function renderMetrics(data) {
  const m = data.metrics;
  const tbody = $("metricsTable").querySelector("tbody");
  tbody.innerHTML = "";
  const rows = [
    ["MAE", "INR", 2], ["RMSE", "INR", 2], ["MAPE", "%", 2],
  ];
  for (const [name, unit, dp] of rows) {
    const p = m.prophet[name], b = m.baseline[name];
    const wins = m.prophet_beats_baseline[name];
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${name} <span class="text-secondary">(${unit})</span></td>
      <td class="${wins ? "pos" : "neg"} fw-semibold">${p.toFixed(dp)}
        <i class="bi ${wins ? "bi-trophy" : "bi-x-circle"} ms-1"></i></td>
      <td class="text-secondary">${b.toFixed(dp)}</td>`;
    tbody.appendChild(tr);
  }

  const wins3 = Object.values(m.prophet_beats_baseline).filter(Boolean).length;
  const v = $("verdict");
  if (wins3 === 3) {
    v.textContent = "Prophet wins";
    v.className = "fs-6 fw-semibold pos";
  } else if (wins3 === 0) {
    v.textContent = "Baseline wins";
    v.className = "fs-6 fw-semibold neg";
  } else {
    v.textContent = "Mixed";
    v.className = "fs-6 fw-semibold";
  }
  $("verdictDetail").textContent =
    `Prophet better on ${wins3}/3 metrics · trained ${m.n_train} d, tested ${m.n_test} d (${m.n_scored_days} scored)`;
  $("metricsExplain").textContent =
    "MAE/RMSE in rupees, MAPE in %. Lower is better for all three. " +
    "Baseline simply repeats the last known close — if Prophet cannot beat it, " +
    "the model is not adding information.";
}

function renderStats(data) {
  const s = data.stats;
  const items = [
    ["Mean close", money(s.mean_close)], ["Min close", money(s.min_close)],
    ["Max close", money(s.max_close)], ["Std deviation", money(s.std_close)],
    ["Total return", s.total_return_pct + "%"],
    ["Avg daily return", s.mean_daily_return_pct + "%"],
    ["Daily volatility", s.daily_volatility_pct + "%"],
    ["Avg volume", Number(s.avg_volume).toLocaleString("en-IN")],
    ["Observations", s.observations + " trading days"],
    ["Range", `${s.start_date} → ${s.end_date}`],
  ];
  $("statsGrid").innerHTML = items
    .map(([k, v]) => `<div class="col-6 col-md-4 col-lg-2">
        <div class="text-secondary">${k}</div>
        <div class="fw-semibold">${v}</div></div>`)
    .join("");
}

// ---- Main flow ------------------------------------------------------------

async function runAnalysis() {
  const ticker = $("stockSelect").value;
  const days = $("horizonSelect").value;

  hide($("errorBox"));
  hide($("results"));
  show($("loadingBox"));
  $("analyzeBtn").disabled = true;
  show($("btnSpin"));

  try {
    const resp = await fetch(`/api/analyze?ticker=${encodeURIComponent(ticker)}&days=${encodeURIComponent(days)}`);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `Server returned ${resp.status}`);

    renderForecastChart(data);
    renderEvalChart(data);
    renderPrediction(data);
    renderMetrics(data);
    renderStats(data);
    $("disclaimer").textContent = data.disclaimer;
    show($("results"));
  } catch (err) {
    showError(err.message);
  } finally {
    hide($("loadingBox"));
    $("analyzeBtn").disabled = false;
    hide($("btnSpin"));
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("analyzeBtn").addEventListener("click", runAnalysis);
  // Pre-selected stock (from /dashboard?ticker=...): run immediately so the
  // page is useful without a second click.
  if (window.PRESELECT) runAnalysis();
});
