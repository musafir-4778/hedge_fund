let STATE = null;
let TRADE_FILTER = "ALL";
let RULE_FILTER = "ALL";
let ACTIVE_SOURCE = "auto";

const $ = (id) => document.getElementById(id);

function esc(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtInr(val) {
  const n = Number(val || 0);
  const sign = n < 0 ? "-" : "";
  return sign + "₹" + Math.abs(n).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function fmtSignedInr(val) {
  const n = Number(val || 0);
  const prefix = n > 0 ? "+" : (n < 0 ? "-" : "");
  return prefix + "₹" + Math.abs(n).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function fmtPct(val, withSign = true) {
  const n = Number(val || 0);
  const p = withSign && n > 0 ? "+" : "";
  return p + n.toFixed(2) + "%";
}

function clsSign(val) {
  const n = Number(val || 0);
  if (n > 0) return "pos-txt";
  if (n < 0) return "neg-txt";
  return "";
}

function fmtIst(isoStr) {
  if (!isoStr) return "--";
  try {
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr).slice(0, 19);
    return d.toLocaleString("en-IN", { timeZone: "Asia/Kolkata", hour12: false });
  } catch {
    return String(isoStr).slice(0, 19);
  }
}

function normalizeTicker(tk) {
  const up = String(tk || "").trim().toUpperCase();
  if (!up) return "";
  return up.endsWith(".NS") || up.endsWith(".BO") ? up : up + ".NS";
}

function applyLiveQuotesToStatic(data, quotePayload) {
  const quotes = quotePayload?.quotes || {};
  if (!Object.keys(quotes).length) return false;

  const positions = data.positions || [];
  let liveHoldings = 0;
  let prevHoldings = 0;
  let costHoldings = 0;
  const secTotals = {};

  positions.forEach((p) => {
    const q = quotes[p.ticker];
    const qty = Number(p.qty || 0);
    const avg = Number(p.avg_price || 0);
    const sl = Number(p.stop_loss || 0);
    const tp = Number(p.target_price || 0);
    const lastP = Number(q?.price || p.last_price || avg);
    const prevP = Number(q?.prev_close || p.prev_close || avg);
    const openedStr = String(p.opened_at || "").slice(0, 10);
    const lastDt = q?.last_date || p.last_quote_date || "";
    const dayBase = (lastDt && openedStr === lastDt) ? avg : prevP;

    const mktVal = lastP * qty;
    const costVal = avg * qty;
    const dayPnl = (lastP - dayBase) * qty;
    const dayPct = dayBase > 0 ? ((lastP / dayBase) - 1.0) * 100.0 : 0.0;
    const totPnl = (lastP - avg) * qty;
    const totPct = avg > 0 ? ((lastP / avg) - 1.0) * 100.0 : 0.0;
    const span = tp - sl;
    const prog = span > 0 ? Math.min(100, Math.max(0, ((lastP - sl) / span) * 100.0)) : 50.0;

    p.last_price = Number(lastP.toFixed(2));
    p.prev_close = Number(dayBase.toFixed(2));
    if (lastDt) p.last_quote_date = lastDt;
    p.market_value = Number(mktVal.toFixed(2));
    p.day_pnl = Number(dayPnl.toFixed(2));
    p.day_pct = Number(dayPct.toFixed(2));
    p.total_pnl = Number(totPnl.toFixed(2));
    p.total_pct = Number(totPct.toFixed(2));
    p.dist_to_stop_pct = lastP > 0 ? Number((((lastP - sl) / lastP) * 100.0).toFixed(2)) : 0;
    p.dist_to_target_pct = lastP > 0 ? Number((((tp - lastP) / lastP) * 100.0).toFixed(2)) : 0;
    p.range_progress_pct = Number(prog.toFixed(1));

    liveHoldings += mktVal;
    prevHoldings += dayBase * qty;
    costHoldings += costVal;
    const sec = p.sector || "Other";
    secTotals[sec] = (secTotals[sec] || 0) + mktVal;
  });

  const s = data.summary || {};
  const cash = Number(s.cash || 0) + Number(s.liquid_fund_balance || 0);
  const initCap = Number(s.initial_capital || 10000);
  const liveNav = cash + liveHoldings;
  const prevNav = cash + prevHoldings;
  s.invested_value = Number(liveHoldings.toFixed(2));
  s.live_nav = Number(liveNav.toFixed(2));
  s.day_pnl = Number((liveNav - prevNav).toFixed(2));
  s.day_return_pct = prevNav > 0 ? Number((((liveNav / prevNav) - 1.0) * 100.0).toFixed(2)) : 0;
  s.unrealized_pnl = Number((liveHoldings - costHoldings).toFixed(2));
  s.total_return_inr = Number((liveNav - initCap).toFixed(2));
  s.total_return_pct = initCap > 0 ? Number((((liveNav / initCap) - 1.0) * 100.0).toFixed(2)) : 0;
  if (quotePayload.fetched_at_utc) s.quotes_fetched_at = quotePayload.fetched_at_utc;

  const allocs = Object.entries(secTotals)
    .sort((a, b) => b[1] - a[1])
    .map(([label, value]) => ({
      label,
      value: Number(value.toFixed(2)),
      pct: liveNav > 0 ? Number(((value / liveNav) * 100.0).toFixed(1)) : 0,
    }));
  if (cash > 0) {
    allocs.push({
      label: "Cash & Liquid Fund",
      value: Number(cash.toFixed(2)),
      pct: liveNav > 0 ? Number(((cash / liveNav) * 100.0).toFixed(1)) : 0,
    });
  }
  data.allocations = allocs;

  const bm = data.benchmarks || {};
  if (quotes["^NSEI"] && bm.nifty50) Object.assign(bm.nifty50, quotes["^NSEI"]);
  if (quotes["^CRSLDX"] && bm.nifty500) Object.assign(bm.nifty500, quotes["^CRSLDX"]);
  if (quotes["^INDIAVIX"] && bm.india_vix) Object.assign(bm.india_vix, quotes["^INDIAVIX"]);
  return true;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 8000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: ctrl.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function fetchDashboard(refreshQuotes = false) {
  const btn = $("btn-refresh");
  btn.disabled = true;
  btn.textContent = refreshQuotes ? "Refreshing NSE..." : "Loading...";

  let data = null;
  let isStatic = false;
  const isVercelHost = window.location.hostname.endsWith(".vercel.app");

  if (!isVercelHost) {
    try {
      const url = `/api/dashboard?source=${encodeURIComponent(ACTIVE_SOURCE)}&refresh=${refreshQuotes ? 1 : 0}`;
      const res = await fetchWithTimeout(url, {}, 12000);
      if (res.ok) {
        data = await res.json();
      }
    } catch {
      // Fallback below if running from static docs/ snapshot
    }
  }

  if (!data) {
    try {
      const statRes = await fetchWithTimeout(`./data.json?t=${Date.now()}`, {}, 8000);
      if (statRes.ok) {
        data = await statRes.json();
        isStatic = true;
      }
    } catch {
      // Ignore
    }
  }

  if (isStatic && data) {
    $("source-select").classList.add("hidden");
    $("btn-sync-cloud").classList.add("hidden");
    if (data.source_meta) {
      data.source_meta.cloud_ahead = false;
      data.source_meta.hosted_static = true;
    }
    // Paint static snapshot immediately, then enrich with live NSE quotes & workflow runs
    STATE = data;
    renderAll();

    const syms = (data.positions || []).map((p) => p.ticker).join(",");
    const [qResSettled, ghResSettled] = await Promise.allSettled([
      fetchWithTimeout(`/api/quotes?tickers=${encodeURIComponent(syms)}&t=${Date.now()}`, {}, 8000),
      fetchWithTimeout("https://api.github.com/repos/musafir-4778/hedge_fund/actions/runs?per_page=8", {}, 5000),
    ]);

    if (qResSettled.status === "fulfilled" && qResSettled.value.ok) {
      try {
        const qJson = await qResSettled.value.json();
        if (applyLiveQuotesToStatic(data, qJson)) {
          data.source_meta.vercel_live = true;
        }
      } catch {
        // Ignore malformed quote JSON
      }
    }
    if (ghResSettled.status === "fulfilled" && ghResSettled.value.ok) {
      try {
        const ghJson = await ghResSettled.value.json();
        data.cloud_runs = (ghJson.workflow_runs || []).map((item) => ({
          id: item.id,
          event: item.event,
          status: item.status,
          conclusion: item.conclusion,
          created_at: item.created_at,
          updated_at: item.updated_at,
          head_sha: (item.head_sha || "").slice(0, 7),
          html_url: item.html_url,
        }));
      } catch {
        // Keep pre-exported cloud_runs
      }
    }
  }

  btn.disabled = false;
  btn.textContent = "Refresh Live Prices";

  if (data && !data.error) {
    STATE = data;
    renderAll();
  } else {
    const banner = $("banner-alert");
    banner.textContent = "Failed to load dashboard data: " + (data?.error || "Check local dashboard server.");
    banner.classList.remove("hidden");
  }
}

function renderTopbar() {
  const s = STATE.summary || {};
  const b = STATE.benchmarks || {};
  const meta = STATE.source_meta || {};

  const srcBadge = meta.vercel_live
    ? `VERCEL LIVE (${meta.origin_commit || "main"})`
    : (meta.hosted_static ? "CLOUD SNAPSHOT" : (meta.active_source === "cloud" ? `CLOUD (${meta.origin_commit || "origin/main"})` : "LOCAL DB"));
  $("status-subtitle").textContent =
    `Source: ${srcBadge} | Quotes fetched: ${fmtIst(s.quotes_fetched_at)} IST`;

  const syncBtn = $("btn-sync-cloud");
  const banner = $("banner-alert");
  if (meta.cloud_ahead) {
    syncBtn.classList.remove("hidden");
    banner.innerHTML =
      `<span>Cloud <strong>origin/main (${esc(meta.origin_commit)})</strong> is newer than local DB ` +
      `(Cloud: ${esc(meta.cloud_latest_date)} vs Local: ${esc(meta.local_latest_date)}). Currently showing <strong>${esc(srcBadge)}</strong>.</span>`;
    banner.classList.remove("hidden");
  } else {
    syncBtn.classList.add("hidden");
    banner.classList.add("hidden");
  }

  const n50 = b.nifty50 || {};
  const n500 = b.nifty500 || {};
  const vix = b.india_vix || {};
  $("hdr-n50").textContent = Number(n50.price || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });
  $("hdr-n50-chg").textContent = fmtPct(n50.change_pct || 0);
  $("hdr-n50-chg").className = "chip-chg " + clsSign(n50.change_pct);

  $("hdr-n500").textContent = Number(n500.price || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });
  $("hdr-n500-chg").textContent = fmtPct(n500.change_pct || 0);
  $("hdr-n500-chg").className = "chip-chg " + clsSign(n500.change_pct);

  $("hdr-vix").textContent = Number(vix.price || 0).toFixed(2);
  $("hdr-vix-chg").textContent = fmtPct(vix.change_pct || 0);
  $("hdr-vix-chg").className = "chip-chg " + clsSign(-(vix.change_pct || 0));

  const reg = b.deterministic_regime || "UNKNOWN";
  const hmm = b.hmm ? ` | HMM: ${b.hmm.hmm_regime} (${(b.hmm.hmm_confidence * 100).toFixed(0)}%)` : "";
  const regEl = $("hdr-regime");
  regEl.textContent = `${reg}${hmm}`;
  regEl.className = "regime-pill " + (
    reg.includes("BULL") ? "regime-bull" : (reg.includes("BEAR") ? "regime-bear" : "regime-chop")
  );
}

function renderKpis() {
  const s = STATE.summary || {};
  const tax = STATE.tax_summary || {};
  const ml = STATE.ml_model || {};

  $("kpi-nav").textContent = fmtInr(s.live_nav);
  $("kpi-nav-sub").textContent = `Cash ${fmtInr(s.cash)} | Holdings ${fmtInr(s.invested_value)}`;

  const dpEl = $("kpi-day-pnl");
  dpEl.textContent = `${fmtSignedInr(s.day_pnl)} (${fmtPct(s.day_return_pct)})`;
  dpEl.className = "kpi-value " + clsSign(s.day_pnl);
  const qDate = STATE.benchmarks?.nifty50?.last_date || "--";
  $("kpi-day-sub").textContent = `NSE Session: ${qDate} | Start Cap ${fmtInr(s.initial_capital)}`;

  const trEl = $("kpi-tot-ret");
  trEl.textContent = `${fmtSignedInr(s.total_return_inr)} (${fmtPct(s.total_return_pct)})`;
  trEl.className = "kpi-value " + clsSign(s.total_return_inr);
  $("kpi-unrealized").textContent = `Open Unrealized: ${fmtSignedInr(s.unrealized_pnl)}`;

  const alEl = $("kpi-alpha");
  alEl.textContent = `Alpha ${fmtPct(s.alpha_pct)}`;
  alEl.className = "kpi-value " + clsSign(s.alpha_pct);
  $("kpi-risk-sub").textContent = `Beta ${Number(s.beta || 1).toFixed(2)} | Sharpe ${Number(s.sharpe_ratio || 0).toFixed(2)} | DD ${fmtPct(s.max_drawdown_pct, false)}`;

  $("kpi-positions").textContent = `${s.open_positions_count || 0} Open / ${s.total_trades_count || 0} Trades`;
  $("kpi-tax-sub").textContent = `Tax Paid ${fmtInr(tax.total_tax_paid)} | STCL Carry ${fmtInr(tax.stcl_carryforward)}`;

  const ic = ml.validation_ic !== undefined && ml.validation_ic !== null ? Number(ml.validation_ic).toFixed(5) : "--";
  $("kpi-ml-ic").textContent = `IC +${ic}`;
  $("kpi-ml-sub").textContent = `${ml.feature_count || 133}f (${ml.ensemble_mode || "V3"}) | ${s.active_rules_count || 0} Active Rules`;
}

function renderEquityChart() {
  const hist = STATE.nav_history || [];
  const svg = $("equity-chart");
  const strip = $("nav-history-strip");
  if (!hist.length) {
    svg.innerHTML = `<text x="50%" y="50%" fill="#8fa1bf" text-anchor="middle">No NAV history logged yet.</text>`;
    strip.innerHTML = "";
    return;
  }

  const w = 760, h = 225, padL = 44, padR = 14, padT = 14, padB = 26;
  const vals = [];
  hist.forEach((d) => vals.push(d.port_idx, d.nifty50_idx, d.nifty500_idx));
  let minY = Math.min(...vals);
  let maxY = Math.max(...vals);
  if (maxY - minY < 1.0) { minY -= 1.0; maxY += 1.0; }
  const padY = (maxY - minY) * 0.12;
  minY -= padY;
  maxY += padY;

  const xPos = (i) => hist.length === 1 ? (padL + w - padR) / 2 : padL + (i / (hist.length - 1)) * (w - padL - padR);
  const yPos = (v) => padT + (1 - (v - minY) / (maxY - minY)) * (h - padT - padB);
  const makePath = (key) => hist.map((d, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(d[key]).toFixed(1)}`).join(" ");

  let gridHtml = "";
  for (let g = 0; g <= 4; g++) {
    const val = minY + (g / 4) * (maxY - minY);
    const y = yPos(val).toFixed(1);
    gridHtml += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#25334d" stroke-dasharray="3,3"/>`;
    gridHtml += `<text x="${padL - 6}" y="${Number(y) + 4}" fill="#8fa1bf" font-size="10" text-anchor="end">${val.toFixed(1)}</text>`;
  }

  const pPort = makePath("port_idx");
  const pN50 = makePath("nifty50_idx");
  const pN500 = makePath("nifty500_idx");

  const dots = hist.map((d, i) => {
    const x = xPos(i).toFixed(1);
    return `
      <circle cx="${x}" cy="${yPos(d.port_idx).toFixed(1)}" r="4" fill="#10b981" class="chart-pt" data-idx="${i}" />
      <circle cx="${x}" cy="${yPos(d.nifty50_idx).toFixed(1)}" r="3.2" fill="#38bdf8" />
      <circle cx="${x}" cy="${yPos(d.nifty500_idx).toFixed(1)}" r="3" fill="#f59e0b" />
      <text x="${x}" y="${h - 6}" fill="#8fa1bf" font-size="10" text-anchor="middle">${esc(d.trade_date.slice(5))}</text>
    `;
  }).join("");

  svg.innerHTML = `
    ${gridHtml}
    <path d="${pN500}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-opacity="0.75" />
    <path d="${pN50}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-opacity="0.9" />
    <path d="${pPort}" fill="none" stroke="#10b981" stroke-width="2.6" />
    ${dots}
  `;

  const tip = $("chart-tooltip");
  svg.querySelectorAll(".chart-pt").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const idx = Number(el.getAttribute("data-idx"));
      const d = hist[idx];
      tip.innerHTML = `<strong>${esc(d.trade_date)}</strong><br/>NAV: ${fmtInr(d.total_nav)} (${d.port_idx})<br/>Nifty 50: ${Number(d.nifty50_close).toLocaleString("en-IN")} (${d.nifty50_idx})<br/>VIX: ${Number(d.india_vix).toFixed(2)}`;
      tip.classList.remove("hidden");
    });
    el.addEventListener("mouseleave", () => tip.classList.add("hidden"));
  });

  strip.innerHTML = hist.slice(-6).reverse().map((d) =>
    `<div class="nav-mini mono"><strong>${esc(d.trade_date)}</strong>: ${fmtInr(d.total_nav)} <span class="muted">(N50 ${Number(d.nifty50_close).toLocaleString("en-IN")})</span></div>`
  ).join("");
}

function renderAllocations() {
  const list = STATE.allocations || [];
  $("allocation-bars").innerHTML = list.map((a) => `
    <div class="bar-row">
      <div class="bar-meta">
        <span>${esc(a.label)}</span>
        <span class="mono">${fmtInr(a.value)} (${Number(a.pct).toFixed(1)}%)</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill ${a.label.includes("Cash") ? "bar-fill-amber" : "bar-fill-green"}" style="width:${Math.min(100, Number(a.pct))}%"></div>
      </div>
    </div>
  `).join("");
}

function renderPositions() {
  const positions = STATE.positions || [];
  $("pos-count-hdr").textContent = positions.length;
  if (!positions.length) {
    $("positions-tbody").innerHTML = `<tr><td colspan="10" class="muted">No active open positions (100% Cash/Liquid).</td></tr>`;
    return;
  }

  $("positions-tbody").innerHTML = positions.map((p, idx) => `
    <tr>
      <td>
        <strong>${esc(p.ticker)}</strong>
        <div class="sub-cell">${esc(p.fine_industry || "")}${p.conglomerate_house && p.conglomerate_house !== "INDEPENDENT" ? " • " + esc(p.conglomerate_house) : ""}</div>
      </td>
      <td>${esc(p.sector)}</td>
      <td class="num">${p.qty}</td>
      <td class="num">${fmtInr(p.avg_price)}</td>
      <td class="num">
        <strong>${fmtInr(p.last_price)}</strong>
        <div class="sub-cell">Val ${fmtInr(p.market_value)}</div>
      </td>
      <td class="num ${clsSign(p.day_pnl)}">
        ${fmtSignedInr(p.day_pnl)}
        <div class="sub-cell">${fmtPct(p.day_pct)}</div>
      </td>
      <td class="num ${clsSign(p.total_pnl)}">
        ${fmtSignedInr(p.total_pnl)}
        <div class="sub-cell">${fmtPct(p.total_pct)}</div>
      </td>
      <td class="range-box">
        <div class="range-labels mono">
          <span class="neg-txt">SL ₹${Number(p.stop_loss).toFixed(1)}</span>
          <span class="pos-txt">TP ₹${Number(p.target_price).toFixed(1)}</span>
        </div>
        <div class="range-track">
          <div class="range-marker" style="left:${Number(p.range_progress_pct)}%"></div>
        </div>
        <div class="range-labels mono" style="margin-top:2px">
          <span>-${Number(p.dist_to_stop_pct).toFixed(1)}% cushion</span>
          <span>+${Number(p.dist_to_target_pct).toFixed(1)}% upside</span>
        </div>
      </td>
      <td class="num">
        ${p.days_held}d
        <div class="sub-cell">till ${esc(String(p.max_hold_until || "").slice(0, 10))}</div>
      </td>
      <td><button class="btn btn-sm" onclick="openPositionModal(${idx})">Audit &amp; Peers</button></td>
    </tr>
  `).join("");
}

function renderTradesAndTax() {
  const q = ($("trade-search").value || "").trim().toUpperCase();
  const trades = (STATE.trades || []).filter((t) => {
    const actOk = TRADE_FILTER === "ALL" || t.action === TRADE_FILTER;
    const qOk = !q || String(t.ticker).toUpperCase().includes(q);
    return actOk && qOk;
  });

  $("trades-tbody").innerHTML = trades.length
    ? trades.map((t) => `
      <tr>
        <td class="mono">${esc(fmtIst(t.timestamp))}</td>
        <td><strong>${esc(t.ticker)}</strong></td>
        <td><span class="badge ${t.action === "BUY" ? "badge-green" : "badge-red"}">${esc(t.action)}</span></td>
        <td class="num">${t.qty}</td>
        <td class="num">${fmtInr(t.execution_price)}</td>
        <td class="num">${fmtInr(t.stt_and_charges)}</td>
        <td class="num ${t.action === "SELL" ? clsSign(t.realized_pnl) : "muted"}">
          ${t.action === "SELL" ? fmtSignedInr(t.realized_pnl) : "-"}
        </td>
        <td>${t.exit_reason ? `<span class="badge badge-amber">${esc(t.exit_reason)}</span>` : "-"}</td>
        <td class="rationale-cell">${esc(t.rationale)}</td>
      </tr>
    `).join("")
    : `<tr><td colspan="9" class="muted">No matching trade executions found.</td></tr>`;

  const ts = STATE.tax_summary || {};
  $("tax-summary-note").textContent =
    `${ts.current_fy || "FY"} | Gross P&L: ${fmtSignedInr(ts.gross_realized_pnl)} | Tax Paid: ${fmtInr(ts.total_tax_paid)} | STCL Carryforward: ${fmtInr(ts.stcl_carryforward)}`;
  const trows = STATE.tax_ledger || [];
  $("tax-tbody").innerHTML = trows.length
    ? trows.map((r) => `
      <tr>
        <td class="mono">${esc(String(r.timestamp || "").slice(0, 10))}</td>
        <td><strong>${esc(r.ticker)}</strong></td>
        <td><span class="badge badge-cyan">${esc(r.term_type)}</span></td>
        <td class="num">${r.holding_days}</td>
        <td class="num ${clsSign(r.gross_pnl)}">${fmtSignedInr(r.gross_pnl)}</td>
        <td class="num">${fmtInr(r.tax_deducted)}</td>
        <td class="num ${clsSign(r.net_pnl_after_tax)}">${fmtSignedInr(r.net_pnl_after_tax)}</td>
      </tr>
    `).join("")
    : `<tr><td colspan="7" class="muted">No taxable exits recorded yet.</td></tr>`;

  const snaps = STATE.thesis_snapshots || [];
  $("snapshots-tbody").innerHTML = snaps.length
    ? snaps.slice(0, 25).map((s) => `
      <tr>
        <td class="mono">#${s.id}</td>
        <td><strong>${esc(s.ticker)}</strong></td>
        <td><span class="badge ${s.status === "OPEN" ? "badge-green" : "badge-amber"}">${esc(s.status)}</span></td>
        <td class="num">${fmtInr(s.entry_price)}</td>
        <td class="num mono">₹${Number(s.stop_loss).toFixed(1)} / ₹${Number(s.target_price).toFixed(1)}</td>
        <td class="mono">${esc(String(s.opened_at || "").slice(0, 10))}</td>
        <td><button class="btn btn-sm" onclick="openSnapshotModal(${s.id})">Read Debate</button></td>
      </tr>
    `).join("")
    : `<tr><td colspan="7" class="muted">No thesis snapshots found.</td></tr>`;
}

function renderCommitteeAndRules() {
  const sc = STATE.agent_scorecard || {};
  $("agent-scorecard-list").innerHTML = Object.entries(sc).map(([role, d]) => {
    const pct = Number(d.accuracy_pct || 50);
    const barCls = pct >= 60 ? "bar-fill-green" : (pct >= 45 ? "bar-fill-amber" : "bar-fill-red");
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <strong>${esc(role)}</strong>
          <span class="mono">${pct.toFixed(1)}% (${d.accurate}W / ${d.failed}L)</span>
        </div>
        <div class="bar-track"><div class="bar-fill ${barCls}" style="width:${Math.min(100, pct)}%"></div></div>
      </div>
    `;
  }).join("");

  const vetoes = STATE.vetoes || [];
  $("vetoes-tbody").innerHTML = vetoes.length
    ? vetoes.map((v) => `
      <tr>
        <td class="mono">${esc(v.veto_date)}</td>
        <td><strong>${esc(v.ticker)}</strong></td>
        <td><span class="badge badge-amber">${esc(v.vetoing_stage)}</span></td>
        <td class="num">${fmtInr(v.price_at_veto)}</td>
        <td class="num ${clsSign(v.rs_alpha_at_veto)}">${fmtPct((v.rs_alpha_at_veto || 0) * 100)}</td>
        <td><span class="badge ${v.audited ? "badge-green" : "badge-cyan"}">${v.audited ? "Audited" : "Pending"}</span></td>
        <td class="rationale-cell">${esc(v.rationale)}</td>
      </tr>
    `).join("")
    : `<tr><td colspan="7" class="muted">No counterfactual vetoes logged yet.</td></tr>`;

  const pms = (STATE.post_mortems || []).filter((pm) => {
    if (RULE_FILTER === "ALL") return true;
    if (RULE_FILTER === "LESSON_AUDIT") return pm.outcome === "LESSON_AUDIT";
    return (pm.rule_polarity || pm.rule_type || "") === RULE_FILTER;
  });

  $("rules-list").innerHTML = pms.length
    ? pms.map((pm) => {
      const pol = pm.rule_polarity || pm.rule_type || "RISK_GUARDRAIL";
      const badgeCls = pol === "OPPORTUNITY_LEEWAY" ? "badge-green" : "badge-amber";
      return `
        <article class="rule-card">
          <div class="rule-top">
            <div>
              <strong>${esc(pm.ticker)}</strong>
              <span class="badge ${badgeCls}">${esc(pol)}</span>
              <span class="badge badge-cyan">${esc(pm.outcome)}</span>
            </div>
            <span class="mono sub-cell">${esc(String(pm.closed_at || "").slice(0, 10))} • ${fmtPct((pm.pnl_pct || 0) * 100)}</span>
          </div>
          <p class="rule-text">${esc(pm.actionable_rule)}</p>
          <p class="rule-cause">${esc(pm.root_cause)}</p>
        </article>
      `;
    }).join("")
    : `<p class="muted">No matching post-mortem rules.</p>`;
}

function renderMlAndCloud() {
  const ml = STATE.ml_model || {};
  $("ml-dataset-note").textContent =
    `${ml.dataset || "V3"} | ${ml.universe_stocks || 0} stocks (${ml.date_range || ""}) | Validated >= ${ml.val_start_date || ""}`;

  const stats = [
    ["OOS Daily IC", ml.validation_ic !== undefined ? `+${Number(ml.validation_ic).toFixed(5)}` : "--"],
    ["OOS ICIR", ml.validation_icir !== undefined ? `+${Number(ml.validation_icir).toFixed(2)}` : "--"],
    ["Liquid >=₹10Cr IC", ml.liq10_ic !== undefined ? `+${Number(ml.liq10_ic).toFixed(5)}` : "--"],
    ["Nifty 500 IC", ml.nifty500_ic !== undefined ? `+${Number(ml.nifty500_ic).toFixed(5)}` : "--"],
    ["Decile Spread", ml.decile_spread !== undefined ? fmtPct(ml.decile_spread * 100) : "--"],
    ["Top-Decile Win", ml.top_decile_win_rate !== undefined ? (Number(ml.top_decile_win_rate) * 100).toFixed(1) + "%" : "--"],
  ];
  $("ml-metrics-grid").innerHTML = stats.map(([k, v]) => `
    <div class="ml-stat"><div class="ml-stat-lbl">${esc(k)}</div><div class="ml-stat-val">${esc(v)}</div></div>
  `).join("");

  const weights = ml.expert_weights || {};
  $("ml-weights-list").innerHTML = Object.entries(weights).map(([k, w]) => `
    <div class="bar-row">
      <div class="bar-meta"><span>${esc(k)}</span><span class="mono">${(Number(w) * 100).toFixed(0)}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Number(w) * 100}%"></div></div>
    </div>
  `).join("");

  const imps = ml.top_feature_importances || {};
  const maxImp = Math.max(0.01, ...Object.values(imps).map(Number));
  $("ml-features-list").innerHTML = Object.entries(imps).map(([k, v]) => `
    <div class="bar-row">
      <div class="bar-meta"><span>${esc(k)}</span><span class="mono">${(Number(v) * 100).toFixed(2)}%</span></div>
      <div class="bar-track"><div class="bar-fill bar-fill-green" style="width:${(Number(v) / maxImp) * 100}%"></div></div>
    </div>
  `).join("");

  const chips = (STATE.positions || []).map((p) => p.ticker);
  ["HAL.NS", "BEL.NS", "TCS.NS", "TATASTEEL.NS"].forEach((t) => { if (!chips.includes(t)) chips.push(t); });
  $("peer-quick-chips").innerHTML = chips.slice(0, 8).map((tk) =>
    `<button class="quick-chip" onclick="loadPeers('${esc(tk)}')">${esc(tk)}</button>`
  ).join("");

  const runs = STATE.cloud_runs || [];
  $("cloud-runs-tbody").innerHTML = runs.length
    ? runs.map((r) => `
      <tr>
        <td class="mono"><a href="${esc(r.html_url || "#")}" target="_blank" style="color:var(--cyan);text-decoration:none">#${r.id}</a></td>
        <td class="mono">${esc(fmtIst(r.created_at))}</td>
        <td><span class="badge badge-cyan">${esc(r.event)}</span></td>
        <td class="mono">${esc(r.head_sha)}</td>
        <td><span class="badge ${r.conclusion === "success" ? "badge-green" : "badge-red"}">${esc(r.conclusion || r.status)}</span></td>
      </tr>
    `).join("")
    : `<tr><td colspan="5" class="muted">Cloud workflow history unavailable offline.</td></tr>`;
}

async function loadPeers(ticker) {
  $("peer-ticker-input").value = ticker;
  const target = $("peer-explorer-body");
  target.innerHTML = `<p class="muted">Inspecting V3 inter-stock graph for ${esc(ticker)}...</p>`;
  try {
    let p = null;
    try {
      const res = await fetch(`/api/peers?ticker=${encodeURIComponent(ticker)}`);
      if (res.ok) p = await res.json();
    } catch {
      // Fall back to static_peers below when opened as static docs snapshot
    }
    if (!p) {
      p = STATE?.static_peers?.[normalizeTicker(ticker)] || null;
    }
    if (!p) throw new Error("API unavailable");
    if (!p.available) {
      target.innerHTML = `<p class="muted">No V3 static graph record found for ${esc(p.ticker)}.</p>`;
      return;
    }
    const renderPeerList = (items) => items.length
      ? items.map((x) => `<span class="peer-chip" onclick="loadPeers('${esc(x.ticker)}')"><strong>${esc(x.ticker)}</strong> <span class="muted">(${(Number(x.weight) * 100).toFixed(1)}%) • ${esc(x.fine_industry)}</span></span>`).join("")
      : `<span class="muted">None mapped</span>`;

    target.innerHTML = `
      <div class="modal-section">
        <h4>Classification Metadata — ${esc(p.ticker)}</h4>
        <p>Fine Industry: <strong>${esc(p.fine_industry)}</strong> | Cap Tier: <strong>${esc(p.market_cap_tier)}</strong> | House: <strong>${esc(p.conglomerate_house)}</strong></p>
      </div>
      <div>
        <h3 class="sub-h3">Top Supply-Chain NLP KNN Peers (W_text)</h3>
        <div class="peer-tags">${renderPeerList(p.supply_chain_peers || [])}</div>
      </div>
      <div>
        <h3 class="sub-h3">Top Thematic NSE Index Peers (W_theme)</h3>
        <div class="peer-tags">${renderPeerList(p.thematic_peers || [])}</div>
      </div>
      <div>
        <h3 class="sub-h3">Business House Peers</h3>
        <div class="peer-tags">${(p.same_house_peers || []).length ? p.same_house_peers.map((tk) => `<span class="peer-chip" onclick="loadPeers('${esc(tk)}')">${esc(tk)}</span>`).join("") : '<span class="muted">Independent / None</span>'}</div>
      </div>
    `;
  } catch {
    target.innerHTML = `<p class="muted">Peer graph lookup requires live server (<code>python dashboard.py</code>).</p>`;
  }
}

window.openPositionModal = async function (posIdx) {
  const p = (STATE.positions || [])[posIdx];
  if (!p) return;
  showThesisModal(p.ticker, p.thesis, p);
};

window.openSnapshotModal = function (snapId) {
  const s = (STATE.thesis_snapshots || []).find((x) => Number(x.id) === Number(snapId));
  if (!s) return;
  showThesisModal(s.ticker, s, null);
};

async function showThesisModal(ticker, snap, pos) {
  $("modal-title").textContent = `${ticker} — Committee Audit & Inter-Stock Context`;
  $("modal-subtitle").textContent = pos
    ? `Qty ${pos.qty} @ ₹${pos.avg_price} | Live ₹${pos.last_price} (${fmtPct(pos.total_pct)}) | SL ₹${pos.stop_loss} / TP ₹${pos.target_price}`
    : (snap ? `Snapshot #${snap.id} (${snap.status}) | Entry ₹${snap.entry_price} | Opened ${snap.opened_at}` : "");

  const sections = [];
  if (snap) {
    sections.push(
      ["Portfolio Manager Rationale", snap.pm_rationale],
      ["1. Technical Audit", snap.technical_report],
      ["2. Fundamental Audit", snap.fundamental_report],
      ["3. News & Macro Audit", snap.news_macro_report],
      ["4. Dialectical Bull / Bear Debate", snap.debate_summary],
      ["5. Three-Angle Risk Committee", snap.risk_summary]
    );
  } else {
    sections.push(["Thesis Snapshot", "No entry snapshot linked."]);
  }

  $("modal-body").innerHTML = sections.map(([h, txt]) => `
    <div class="modal-section">
      <h4>${esc(h)}</h4>
      <p>${esc(txt || "N/A")}</p>
    </div>
  `).join("") + `<div class="modal-section" id="modal-peer-box"><h4>6. V3 Inter-Stock Peer Cluster</h4><p class="muted">Loading peers...</p></div>`;

  $("detail-modal").classList.remove("hidden");

  let pr = null;
  try {
    const res = await fetch(`/api/peers?ticker=${encodeURIComponent(ticker)}`);
    if (res.ok) pr = await res.json();
  } catch {
    // Static fallback below
  }
  if (!pr) {
    pr = STATE?.static_peers?.[normalizeTicker(ticker)] || null;
  }
  if (pr && pr.available) {
    const topSc = (pr.supply_chain_peers || []).slice(0, 6).map((x) => `${x.ticker} (${(x.weight * 100).toFixed(0)}%)`).join(", ") || "N/A";
    const topTh = (pr.thematic_peers || []).slice(0, 6).map((x) => `${x.ticker} (${(x.weight * 100).toFixed(0)}%)`).join(", ") || "N/A";
    $("modal-peer-box").innerHTML = `
      <h4>6. V3 Inter-Stock Peer Cluster (${esc(pr.fine_industry)} | ${esc(pr.conglomerate_house)})</h4>
      <p><strong>Supply-Chain Peers:</strong> ${esc(topSc)}\n<strong>Thematic Index Peers:</strong> ${esc(topTh)}</p>
    `;
  } else {
    $("modal-peer-box").innerHTML = `<h4>6. V3 Inter-Stock Peer Cluster</h4><p class="muted">Unavailable in static preview.</p>`;
  }
}

function renderAll() {
  try {
    renderTopbar();
    renderKpis();
    renderEquityChart();
    renderAllocations();
    renderPositions();
    renderTradesAndTax();
    renderCommitteeAndRules();
    renderMlAndCloud();
  } catch (err) {
    console.error("[Dashboard] Render error:", err);
    const banner = $("banner-alert");
    if (banner) {
      banner.textContent = "Dashboard render error: " + (err?.message || err);
      banner.classList.remove("hidden");
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.getAttribute("data-tab")).classList.add("active");
    });
  });

  document.querySelectorAll("[data-action-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-action-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      TRADE_FILTER = btn.getAttribute("data-action-filter");
      if (STATE) renderTradesAndTax();
    });
  });

  document.querySelectorAll("[data-rule-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-rule-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      RULE_FILTER = btn.getAttribute("data-rule-filter");
      if (STATE) renderCommitteeAndRules();
    });
  });

  $("trade-search").addEventListener("input", () => { if (STATE) renderTradesAndTax(); });
  $("source-select").addEventListener("change", (e) => { ACTIVE_SOURCE = e.target.value; fetchDashboard(false); });
  $("btn-refresh").addEventListener("click", () => fetchDashboard(true));
  $("btn-lookup-peers").addEventListener("click", () => loadPeers($("peer-ticker-input").value));

  $("btn-sync-cloud").addEventListener("click", async () => {
    const res = await fetch("/api/sync-cloud", { method: "POST" });
    if (res.ok) {
      ACTIVE_SOURCE = "local";
      $("source-select").value = "local";
      await fetchDashboard(true);
    }
  });

  $("modal-close-btn").addEventListener("click", () => $("detail-modal").classList.add("hidden"));
  $("modal-close-bg").addEventListener("click", () => $("detail-modal").classList.add("hidden"));

  fetchDashboard(false).then(() => {
    const firstTk = STATE?.positions?.[0]?.ticker || "HAL.NS";
    loadPeers(firstTk);
  });
});
