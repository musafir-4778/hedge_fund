let STATE = null;
let TRADE_FILTER = "ALL";
let RULE_FILTER = "ALL";
let ACTIVE_SOURCE = "auto";
let POS_SORT = "default";

const $ = (id) => document.getElementById(id);

const NAV_LINKS = [
  { key: "overview", href: "/", label: "Overview" },
  { key: "positions", href: "/positions", label: "Positions" },
  { key: "trades", href: "/trades", label: "Trades & Tax" },
  { key: "committee", href: "/committee", label: "AI & Rules" },
  { key: "intelligence", href: "/intelligence", label: "ML & Cloud" },
];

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
    if (Number.isNaN(d.getTime())) return String(isoStr).slice(0, 16);
    return d.toLocaleString("en-IN", {
      timeZone: "Asia/Kolkata",
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    });
  } catch {
    return String(isoStr).slice(0, 16);
  }
}

function normalizeTicker(tk) {
  const up = String(tk || "").trim().toUpperCase();
  if (!up) return "";
  return up.endsWith(".NS") || up.endsWith(".BO") ? up : up + ".NS";
}

function getRegimeMaxSlots(regime) {
  const r = String(regime || "").toUpperCase();
  if (r.includes("BULL")) return 8;
  if (r.includes("RECOVERY")) return 6;
  if (r.includes("CHOP")) return 4;
  return 3;
}

function initNavbarAndModal() {
  const activePage = document.body.getAttribute("data-page") || "overview";
  const navbar = $("app-navbar");
  if (navbar) {
    navbar.innerHTML = `
      <div class="navbar-inner">
        <a href="/" class="brand">
          <span class="brand-dot"></span>
          <span>Wealth Agent</span>
          <span class="hidden">WEALTH AGENT OFFICE</span>
        </a>

        <nav class="nav-links" aria-label="Primary Navigation">
          ${NAV_LINKS.map((n) => `<a href="${n.href}" class="nav-link ${n.key === activePage ? "active" : ""}">${esc(n.label)}</a>`).join("")}
        </nav>

        <div class="nav-right">
          <span class="nifty-inline mono" id="hdr-nifty">Nifty --</span>
          <select id="source-select" class="ctrl-select" title="Database Source">
            <option value="auto">Auto</option>
            <option value="cloud">Cloud</option>
            <option value="local">Local</option>
          </select>
          <button id="btn-sync-cloud" class="btn btn-amber btn-sm hidden">Sync Cloud</button>
          <button id="btn-refresh" class="btn btn-primary btn-sm">Refresh</button>
        </div>
      </div>
    `;
  }

  const modal = $("detail-modal");
  if (modal) {
    modal.innerHTML = `
      <div class="modal-backdrop" id="modal-close-bg"></div>
      <div class="modal-card">
        <div class="modal-head">
          <div>
            <h2 id="modal-title">Ticker Audit</h2>
            <p class="card-sub" id="modal-subtitle"></p>
          </div>
          <button class="btn btn-sm" id="modal-close-btn">Close</button>
        </div>
        <div id="modal-body"></div>
      </div>
    `;
  }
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
      label: "Cash Reserve",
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
  if (btn) {
    btn.disabled = true;
    btn.textContent = refreshQuotes ? "Updating..." : "Loading...";
  }

  let data = null;
  let isStatic = false;
  const isVercelHost = window.location.hostname.endsWith(".vercel.app");

  if (!isVercelHost) {
    try {
      const url = `/api/dashboard?source=${encodeURIComponent(ACTIVE_SOURCE)}&refresh=${refreshQuotes ? 1 : 0}`;
      const res = await fetchWithTimeout(url, {}, 12000);
      if (res.ok) data = await res.json();
    } catch {
      // Static fallback below
    }
  }

  if (!data) {
    try {
      const statRes = await fetchWithTimeout(`/data.json?t=${Date.now()}`, {}, 8000);
      if (statRes.ok) {
        data = await statRes.json();
        isStatic = true;
      }
    } catch {
      // Ignore
    }
  }

  if (isStatic && data) {
    if ($("source-select")) $("source-select").classList.add("hidden");
    if ($("btn-sync-cloud")) $("btn-sync-cloud").classList.add("hidden");
    if (data.source_meta) {
      data.source_meta.cloud_ahead = false;
      data.source_meta.hosted_static = true;
    }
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
        if (applyLiveQuotesToStatic(data, qJson)) data.source_meta.vercel_live = true;
      } catch { /* ignore */ }
    }
    if (ghResSettled.status === "fulfilled" && ghResSettled.value.ok) {
      try {
        const ghJson = await ghResSettled.value.json();
        data.cloud_runs = (ghJson.workflow_runs || []).map((item) => ({
          id: item.id, event: item.event, status: item.status, conclusion: item.conclusion,
          created_at: item.created_at, updated_at: item.updated_at,
          head_sha: (item.head_sha || "").slice(0, 7), html_url: item.html_url,
        }));
      } catch { /* ignore */ }
    }
  }

  if (btn) {
    btn.disabled = false;
    btn.textContent = "Refresh";
  }

  if (data && !data.error) {
    STATE = data;
    renderAll();
  } else {
    const banner = $("banner-alert");
    if (banner) {
      banner.textContent = "Failed to load data: " + (data?.error || "Check local dashboard server.");
      banner.classList.remove("hidden");
    }
  }
}

function renderNavbarState() {
  const s = STATE.summary || {};
  const b = STATE.benchmarks || {};
  const meta = STATE.source_meta || {};
  const n50 = b.nifty50 || {};

  if ($("hdr-nifty")) {
    const val = Number(n50.price || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });
    const chg = fmtPct(n50.change_pct || 0);
    $("hdr-nifty").innerHTML = `Nifty ${val} <span class="${clsSign(n50.change_pct)}">${chg}</span>`;
  }

  const syncBtn = $("btn-sync-cloud");
  const banner = $("banner-alert");
  if (syncBtn && banner) {
    if (meta.cloud_ahead) {
      syncBtn.classList.remove("hidden");
      banner.textContent = `Cloud (${meta.origin_commit}) is newer than your local DB. Click Sync Cloud to update.`;
      banner.classList.remove("hidden");
    } else {
      syncBtn.classList.add("hidden");
      banner.classList.add("hidden");
    }
  }

  if ($("page-meta")) {
    const reg = b.deterministic_regime || "UNKNOWN";
    $("page-meta").textContent = `Updated ${fmtIst(s.quotes_fetched_at)} IST · VIX ${Number(b.india_vix?.price || 0).toFixed(2)}`;
    if ($("regime-tag")) {
      $("regime-tag").textContent = reg;
      $("regime-tag").className = "tag " + (reg.includes("BULL") ? "tag-green" : (reg.includes("BEAR") ? "tag-red" : "tag-amber"));
    }
  }
}

function renderOverview() {
  if (!$("hero-nav")) return;
  const s = STATE.summary || {};
  const positions = STATE.positions || [];
  const reg = STATE.benchmarks?.deterministic_regime || "UNKNOWN";
  const maxSlots = getRegimeMaxSlots(reg);
  const freeCash = Number(s.cash || 0) + Number(s.liquid_fund_balance || 0);

  $("hero-nav").textContent = fmtInr(s.live_nav);
  $("hero-sub").textContent = `Cash ${fmtInr(freeCash)} · Invested ${fmtInr(s.invested_value)} · ${positions.length}/${maxSlots} slots`;

  $("stat-day").textContent = `${fmtSignedInr(s.day_pnl)} (${fmtPct(s.day_return_pct)})`;
  $("stat-day").className = "stat-item-val mono " + clsSign(s.day_pnl);

  $("stat-total").textContent = `${fmtSignedInr(s.total_return_inr)} (${fmtPct(s.total_return_pct)})`;
  $("stat-total").className = "stat-item-val mono " + clsSign(s.total_return_inr);

  $("stat-alpha").textContent = fmtPct(s.alpha_pct);
  $("stat-alpha").className = "stat-item-val mono " + clsSign(s.alpha_pct);

  renderEquityChart();
  renderAllocations();

  const tbody = $("overview-positions-tbody");
  if (tbody) {
    tbody.innerHTML = positions.length
      ? positions.map((p, idx) => `
        <tr class="clickable-row" onclick="openPositionModal(${idx})">
          <td><strong>${esc(p.ticker)}</strong><div class="sub-txt">${esc(p.sector)}</div></td>
          <td class="num mono">${p.qty}</td>
          <td class="num mono">${fmtInr(p.avg_price)}</td>
          <td class="num mono">${fmtInr(p.last_price)}</td>
          <td class="num mono ${clsSign(p.day_pnl)}">${fmtPct(p.day_pct)}</td>
          <td class="num mono ${clsSign(p.total_pnl)}">${fmtSignedInr(p.total_pnl)} (${fmtPct(p.total_pct)})</td>
        </tr>
      `).join("")
      : `<tr><td colspan="6" class="muted">No active open positions.</td></tr>`;
  }
}

function renderEquityChart() {
  const svg = $("equity-chart");
  if (!svg) return;
  const hist = STATE.nav_history || [];
  if (!hist.length) {
    svg.innerHTML = `<text x="50%" y="50%" fill="#9ca3af" text-anchor="middle">No NAV history logged yet.</text>`;
    return;
  }

  const w = 700, h = 225, padL = 42, padR = 14, padT = 14, padB = 24;
  const vals = [100];
  hist.forEach((d) => vals.push(d.port_idx, d.nifty50_idx));
  let minY = Math.min(...vals);
  let maxY = Math.max(...vals);
  if (maxY - minY < 1.2) { minY -= 1.0; maxY += 1.0; }
  const padY = (maxY - minY) * 0.14;
  minY -= padY;
  maxY += padY;

  const xPos = (i) => hist.length === 1 ? (padL + w - padR) / 2 : padL + (i / (hist.length - 1)) * (w - padL - padR);
  const yPos = (v) => padT + (1 - (v - minY) / (maxY - minY)) * (h - padT - padB);
  const makePath = (key) => hist.map((d, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(d[key]).toFixed(1)}`).join(" ");

  let gridHtml = "";
  for (let g = 0; g <= 3; g++) {
    const val = minY + (g / 3) * (maxY - minY);
    const y = yPos(val).toFixed(1);
    gridHtml += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#1f2937" />`;
    gridHtml += `<text x="${padL - 8}" y="${Number(y) + 4}" fill="#9ca3af" font-size="10.5" text-anchor="end">${val.toFixed(1)}</text>`;
  }

  const pPort = makePath("port_idx");
  const pN50 = makePath("nifty50_idx");
  const colW = hist.length > 1 ? (w - padL - padR) / (hist.length - 1) : 60;
  const pts = hist.map((d, i) => {
    const x = xPos(i).toFixed(1);
    const hitX = Math.max(padL, xPos(i) - colW / 2).toFixed(1);
    return `
      <circle cx="${x}" cy="${yPos(d.nifty50_idx).toFixed(1)}" r="3" fill="#38bdf8" />
      <circle cx="${x}" cy="${yPos(d.port_idx).toFixed(1)}" r="4" fill="#10b981" />
      <text x="${x}" y="${h - 4}" fill="#9ca3af" font-size="10.5" text-anchor="middle">${esc(d.trade_date.slice(5))}</text>
      <rect x="${hitX}" y="${padT}" width="${Math.max(24, colW).toFixed(1)}" height="${h - padT - padB}" fill="transparent" class="chart-hit" data-idx="${i}" style="cursor:crosshair" />
    `;
  }).join("");

  svg.innerHTML = `${gridHtml}<path d="${pN50}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-opacity="0.85" /><path d="${pPort}" fill="none" stroke="#10b981" stroke-width="2.5" />${pts}`;

  const tip = $("chart-tooltip");
  svg.querySelectorAll(".chart-hit").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const d = hist[Number(el.getAttribute("data-idx"))];
      tip.innerHTML = `<strong>${esc(d.trade_date)}</strong><br/>Portfolio: ${fmtInr(d.total_nav)} (${d.port_idx})<br/>Nifty 50: ${Number(d.nifty50_close).toLocaleString("en-IN")} (${d.nifty50_idx})`;
      tip.classList.remove("hidden");
    });
    el.addEventListener("mouseleave", () => tip.classList.add("hidden"));
  });
}

function renderAllocations() {
  const el = $("allocation-bars");
  if (!el) return;
  const list = STATE.allocations || [];
  el.innerHTML = list.map((a) => {
    const isCash = String(a.label).includes("Cash");
    return `
      <div>
        <div class="bar-meta">
          <span>${esc(a.label)}</span>
          <span class="mono muted">${Number(a.pct).toFixed(1)}% &middot; ${fmtInr(a.value)}</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${Math.min(100, Number(a.pct))}%;background:${isCash ? "var(--amber)" : "var(--green)"}"></div>
        </div>
      </div>
    `;
  }).join("");
}

function renderPositionsPage() {
  const tbody = $("positions-tbody");
  if (!tbody) return;

  const s = STATE.summary || {};
  const b = STATE.benchmarks || {};
  const reg = b.deterministic_regime || "CHOPPY_RANGE";
  const maxSlots = getRegimeMaxSlots(reg);
  const totalNav = Number(s.live_nav || 0);
  const freeCash = Number(s.cash || 0) + Number(s.liquid_fund_balance || 0);
  const shareCap = totalNav > 0 && totalNav <= 50000 ? totalNav * 0.22 : totalNav * 0.15;
  const rawPositions = STATE.positions || [];

  if ($("positions-summary-line")) {
    $("positions-summary-line").textContent =
      `${rawPositions.length} of ${maxSlots} slots used (${reg}) · Cash ${fmtInr(freeCash)} · Single-share cap ${fmtInr(shareCap)}`;
  }

  const indexed = rawPositions.map((p, idx) => ({ p, idx }));
  if (POS_SORT === "weight") indexed.sort((a, b2) => Number(b2.p.market_value) - Number(a.p.market_value));
  else if (POS_SORT === "pnl_desc") indexed.sort((a, b2) => Number(b2.p.total_pct) - Number(a.p.total_pct));
  else if (POS_SORT === "pnl_asc") indexed.sort((a, b2) => Number(a.p.total_pct) - Number(b2.p.total_pct));

  tbody.innerHTML = indexed.length
    ? indexed.map(({ p, idx }) => `
      <tr>
        <td><strong>${esc(p.ticker)}</strong><div class="sub-txt">${esc(p.fine_industry || "")} · ${p.days_held}d held</div></td>
        <td>${esc(p.sector)}</td>
        <td class="num mono">${p.qty}</td>
        <td class="num mono">${fmtInr(p.avg_price)}</td>
        <td class="num mono">${fmtInr(p.last_price)}</td>
        <td class="num mono ${clsSign(p.day_pnl)}">${fmtSignedInr(p.day_pnl)}<div class="sub-txt">${fmtPct(p.day_pct)}</div></td>
        <td class="num mono ${clsSign(p.total_pnl)}">${fmtSignedInr(p.total_pnl)}<div class="sub-txt">${fmtPct(p.total_pct)}</div></td>
        <td class="num mono">₹${Number(p.stop_loss).toFixed(0)} / ₹${Number(p.target_price).toFixed(0)}</td>
        <td class="num"><button class="btn btn-sm" onclick="openPositionModal(${idx})">Thesis</button></td>
      </tr>
    `).join("")
    : `<tr><td colspan="9" class="muted">No active open positions.</td></tr>`;
}

function renderTradesPage() {
  const tbody = $("trades-tbody");
  if (!tbody) return;

  const ts = STATE.tax_summary || {};
  const allTrades = STATE.trades || [];
  if ($("trades-meta")) {
    $("trades-meta").textContent = `${allTrades.length} fills · Realized ${fmtSignedInr(ts.gross_realized_pnl || 0)} · STCL carry ${fmtInr(ts.stcl_carryforward || 0)}`;
  }

  const q = ($("trade-search")?.value || "").trim().toUpperCase();
  const trades = allTrades.filter((t) => {
    const actOk = TRADE_FILTER === "ALL" || t.action === TRADE_FILTER;
    const qOk = !q || String(t.ticker).toUpperCase().includes(q);
    return actOk && qOk;
  });

  tbody.innerHTML = trades.length
    ? trades.map((t) => `
      <tr>
        <td class="mono muted">${esc(fmtIst(t.timestamp))}</td>
        <td><strong>${esc(t.ticker)}</strong></td>
        <td><span class="tag ${t.action === "BUY" ? "tag-green" : "tag-red"}">${esc(t.action)}</span></td>
        <td class="num mono">${t.qty}</td>
        <td class="num mono">${fmtInr(t.execution_price)}</td>
        <td class="num mono ${t.action === "SELL" ? clsSign(t.realized_pnl) : "muted"}">
          ${t.action === "SELL" ? fmtSignedInr(t.realized_pnl) : "-"}
        </td>
        <td class="note-cell">${esc(t.exit_reason || t.rationale)}</td>
      </tr>
    `).join("")
    : `<tr><td colspan="7" class="muted">No matching trades.</td></tr>`;

  if ($("tax-summary-note")) {
    $("tax-summary-note").textContent = `${ts.current_fy || "FY"} · Tax Paid ${fmtInr(ts.total_tax_paid)} · STCL Carry ${fmtInr(ts.stcl_carryforward)}`;
  }
  if ($("tax-tbody")) {
    const trows = STATE.tax_ledger || [];
    $("tax-tbody").innerHTML = trows.length
      ? trows.map((r) => `
        <tr>
          <td class="mono muted">${esc(String(r.timestamp || "").slice(0, 10))}</td>
          <td><strong>${esc(r.ticker)}</strong></td>
          <td><span class="tag tag-blue">${esc(r.term_type)}</span></td>
          <td class="num mono ${clsSign(r.gross_pnl)}">${fmtSignedInr(r.gross_pnl)}</td>
          <td class="num mono">${fmtInr(r.tax_deducted)}</td>
          <td class="num mono ${clsSign(r.net_pnl_after_tax)}">${fmtSignedInr(r.net_pnl_after_tax)}</td>
        </tr>
      `).join("")
      : `<tr><td colspan="6" class="muted">No taxable exits recorded yet.</td></tr>`;
  }

  if ($("snapshots-tbody")) {
    const snaps = STATE.thesis_snapshots || [];
    $("snapshots-tbody").innerHTML = snaps.length
      ? snaps.slice(0, 20).map((s) => `
        <tr>
          <td><strong>${esc(s.ticker)}</strong></td>
          <td><span class="tag ${s.status === "OPEN" ? "tag-green" : "tag-amber"}">${esc(s.status)}</span></td>
          <td class="num mono">${fmtInr(s.entry_price)}</td>
          <td class="mono muted">${esc(String(s.opened_at || "").slice(0, 10))}</td>
          <td class="num"><button class="btn btn-sm" onclick="openSnapshotModal(${s.id})">Read</button></td>
        </tr>
      `).join("")
      : `<tr><td colspan="5" class="muted">No snapshots found.</td></tr>`;
  }
}

function renderCommitteePage() {
  const scEl = $("agent-scorecard-list");
  if (!scEl) return;

  const sc = STATE.agent_scorecard || {};
  const vetoes = STATE.vetoes || [];
  const allPms = STATE.post_mortems || [];
  if ($("committee-meta")) {
    $("committee-meta").textContent = `${allPms.length} memory rules · ${vetoes.length} counterfactual vetoes logged`;
  }

  scEl.innerHTML = Object.entries(sc).map(([role, d]) => {
    const pct = Number(d.accuracy_pct || 50);
    const col = pct >= 60 ? "var(--green)" : (pct >= 45 ? "var(--amber)" : "var(--red)");
    return `
      <div>
        <div class="bar-meta">
          <span>${esc(role)}</span>
          <span class="mono muted">${pct.toFixed(1)}% (${d.accurate}W / ${d.failed}L)</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, pct)}%;background:${col}"></div></div>
      </div>
    `;
  }).join("");

  if ($("vetoes-tbody")) {
    $("vetoes-tbody").innerHTML = vetoes.length
      ? vetoes.map((v) => `
        <tr>
          <td class="mono muted">${esc(v.veto_date)}</td>
          <td><strong>${esc(v.ticker)}</strong></td>
          <td><span class="tag tag-amber">${esc(v.vetoing_stage)}</span></td>
          <td class="num mono">${fmtInr(v.price_at_veto)}</td>
          <td class="num mono ${clsSign(v.rs_alpha_at_veto)}">${fmtPct((v.rs_alpha_at_veto || 0) * 100)}</td>
        </tr>
      `).join("")
      : `<tr><td colspan="5" class="muted">No vetoes logged.</td></tr>`;
  }

  if ($("rules-list")) {
    const rq = ($("rule-search")?.value || "").trim().toUpperCase();
    const pms = allPms.filter((pm) => {
      const catOk = RULE_FILTER === "ALL" || (pm.rule_polarity || pm.rule_type || "") === RULE_FILTER;
      const qOk = !rq || String(pm.ticker).toUpperCase().includes(rq) || String(pm.actionable_rule || "").toUpperCase().includes(rq);
      return catOk && qOk;
    });

    $("rules-list").innerHTML = pms.length
      ? pms.map((pm) => {
        const pol = pm.rule_polarity || pm.rule_type || "RISK_GUARDRAIL";
        const isLeeway = pol === "OPPORTUNITY_LEEWAY";
        return `
          <div class="rule-item ${isLeeway ? "leeway" : ""}">
            <div class="rule-head">
              <strong>${esc(pm.ticker)} &middot; <span class="muted">${esc(pm.outcome)}</span></strong>
              <span class="mono muted">${esc(String(pm.closed_at || "").slice(0, 10))}</span>
            </div>
            <div class="rule-body">${esc(pm.actionable_rule)}</div>
          </div>
        `;
      }).join("")
      : `<p class="muted">No matching rules.</p>`;
  }
}

function renderIntelligencePage() {
  const noteEl = $("ml-dataset-note");
  if (!noteEl) return;

  const ml = STATE.ml_model || {};
  noteEl.textContent = `${ml.dataset || "V3"} · ${ml.universe_stocks || 0} stocks (${ml.date_range || ""})`;

  if ($("ml-metrics-row")) {
    const cards = [
      ["OOS Daily IC", ml.validation_ic !== undefined ? `+${Number(ml.validation_ic).toFixed(5)}` : "--"],
      ["OOS ICIR", ml.validation_icir !== undefined ? `+${Number(ml.validation_icir).toFixed(2)}` : "--"],
      ["Decile Spread", ml.decile_spread !== undefined ? fmtPct(ml.decile_spread * 100) : "--"],
      ["Top-Decile Win", ml.top_decile_win_rate !== undefined ? (Number(ml.top_decile_win_rate) * 100).toFixed(1) + "%" : "--"],
    ];
    $("ml-metrics-row").innerHTML = cards.map(([k, v]) => `
      <div class="metric-box"><div class="lbl">${esc(k)}</div><div class="val mono">${esc(v)}</div></div>
    `).join("");
  }

  if ($("ml-features-list")) {
    const imps = Object.entries(ml.top_feature_importances || {}).slice(0, 8);
    const maxImp = Math.max(0.01, ...imps.map(([, v]) => Number(v)));
    $("ml-features-list").innerHTML = imps.map(([k, v]) => `
      <div>
        <div class="bar-meta"><span>${esc(k)}</span><span class="mono muted">${(Number(v) * 100).toFixed(2)}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${(Number(v) / maxImp) * 100}%"></div></div>
      </div>
    `).join("");
  }

  if ($("peer-quick-chips")) {
    const chips = (STATE.positions || []).map((p) => p.ticker);
    ["HAL.NS", "BEL.NS", "TCS.NS"].forEach((t) => { if (!chips.includes(t)) chips.push(t); });
    $("peer-quick-chips").innerHTML = chips.slice(0, 6).map((tk) =>
      `<button class="peer-pill" onclick="loadPeers('${esc(tk)}')">${esc(tk)}</button>`
    ).join("");
  }

  if ($("sector-trends-tbody")) {
    const st = STATE.sector_trends || {};
    const rows = st.rows || [];
    if ($("sector-trends-note")) {
      $("sector-trends-note").textContent = st.as_of_date
        ? `As of ${st.as_of_date} · Green = streak >= 5d · Red = lagging (rank >= 7)`
        : "No daily_sector_history rows logged yet — populated after EOD close.";
    }
    $("sector-trends-tbody").innerHTML = rows.length
      ? rows.map((r) => {
        const streak = Number(r.leading_streak_days || 0);
        const rank = Number(r.rank_21d || 0);
        const rowCls = streak >= 5 ? "tag-green" : (rank >= 7 ? "tag-red" : "");
        return `
          <tr>
            <td class="mono"><span class="${rowCls ? `tag ${rowCls}` : ""}">#${rank}</span></td>
            <td><strong>${esc(r.sector_name)}</strong> <span class="muted mono" style="font-size:11px">${esc(r.sector_symbol)}</span></td>
            <td class="num mono ${clsSign(r.ret_1d)}">${fmtPct(r.ret_1d)}</td>
            <td class="num mono ${clsSign(r.ret_5d)}">${fmtPct(r.ret_5d)}</td>
            <td class="num mono ${clsSign(r.ret_21d)}">${fmtPct(r.ret_21d)}</td>
            <td class="num mono ${clsSign(r.alpha_vs_nifty_21d)}">${fmtPct(r.alpha_vs_nifty_21d)}</td>
            <td class="num mono">${streak >= 5 ? `<span class="tag tag-green">${streak}d</span>` : `${streak}d`}</td>
            <td class="muted" style="max-width:260px;font-size:12px">${esc(r.catalyst_summary || "--")}</td>
          </tr>
        `;
      }).join("")
      : `<tr><td colspan="8" class="muted">No sector history logged yet.</td></tr>`;
  }

  if ($("cloud-runs-tbody")) {
    const runs = STATE.cloud_runs || [];
    $("cloud-runs-tbody").innerHTML = runs.length
      ? runs.map((r) => `
        <tr>
          <td class="mono"><a href="${esc(r.html_url || "#")}" target="_blank" class="link-subtle">#${r.id}</a></td>
          <td class="mono muted">${esc(fmtIst(r.created_at))}</td>
          <td>${esc(r.event)}</td>
          <td class="mono muted">${esc(r.head_sha)}</td>
          <td><span class="tag ${r.conclusion === "success" ? "tag-green" : "tag-red"}">${esc(r.conclusion || r.status)}</span></td>
        </tr>
      `).join("")
      : `<tr><td colspan="5" class="muted">Cloud history unavailable.</td></tr>`;
  }
}

window.loadPeers = async function (ticker) {
  const inp = $("peer-ticker-input");
  const target = $("peer-explorer-body");
  if (!inp || !target) return;

  inp.value = ticker;
  target.innerHTML = `<p class="muted" style="margin-top:12px">Loading peers for ${esc(ticker)}...</p>`;
  try {
    let p = null;
    try {
      const res = await fetchWithTimeout(`/api/peers?ticker=${encodeURIComponent(ticker)}`, {}, 5000);
      if (res.ok) p = await res.json();
    } catch { /* fallback */ }
    if (!p) p = STATE?.static_peers?.[normalizeTicker(ticker)] || null;
    if (!p || !p.available) {
      target.innerHTML = `<p class="muted" style="margin-top:12px">No peer data available for ${esc(ticker)}.</p>`;
      return;
    }

    const renderGroup = (items) => items.length
      ? items.slice(0, 6).map((x) => `<span class="peer-pill" onclick="loadPeers('${esc(x.ticker)}')">${esc(x.ticker)} <span class="muted">(${(Number(x.weight) * 100).toFixed(0)}%)</span></span>`).join("")
      : `<span class="muted">None</span>`;

    target.innerHTML = `
      <div class="section-lbl">${esc(p.ticker)} &middot; ${esc(p.fine_industry)} &middot; ${esc(p.conglomerate_house)}</div>
      <div class="section-lbl">Supply-Chain Peers</div>
      <div class="chip-group">${renderGroup(p.supply_chain_peers || [])}</div>
      <div class="section-lbl">Thematic Index Peers</div>
      <div class="chip-group">${renderGroup(p.thematic_peers || [])}</div>
    `;
  } catch {
    target.innerHTML = `<p class="muted" style="margin-top:12px">Peer lookup requires live server (<code>python dashboard.py</code>).</p>`;
  }
};

window.openPositionModal = async function (posIdx) {
  const p = (STATE.positions || [])[posIdx];
  if (p) showThesisModal(p.ticker, p.thesis, p);
};

window.openSnapshotModal = function (snapId) {
  const s = (STATE.thesis_snapshots || []).find((x) => Number(x.id) === Number(snapId));
  if (s) showThesisModal(s.ticker, s, null);
};

async function showThesisModal(ticker, snap, pos) {
  if (!$("detail-modal")) return;
  $("modal-title").textContent = `${ticker} — Committee Thesis`;
  $("modal-subtitle").textContent = pos
    ? `Qty ${pos.qty} @ ${fmtInr(pos.avg_price)} · Live ${fmtInr(pos.last_price)} (${fmtPct(pos.total_pct)})`
    : (snap ? `Entry ${fmtInr(snap.entry_price)} · Opened ${String(snap.opened_at || "").slice(0, 10)}` : "");

  const sections = snap
    ? [
        ["Portfolio Manager", snap.pm_rationale],
        ["Technical", snap.technical_report],
        ["Fundamental", snap.fundamental_report],
        ["News & Macro", snap.news_macro_report],
        ["Debate Summary", snap.debate_summary],
        ["Risk Committee", snap.risk_summary],
      ]
    : [["Thesis", "No entry thesis snapshot linked."]];

  $("modal-body").innerHTML = sections.map(([h, txt]) => `
    <div class="modal-block">
      <h4>${esc(h)}</h4>
      <p>${esc(txt || "N/A")}</p>
    </div>
  `).join("");
  $("detail-modal").classList.remove("hidden");
}

function renderAll() {
  try {
    renderNavbarState();
    renderOverview();
    renderPositionsPage();
    renderTradesPage();
    renderCommitteePage();
    renderIntelligencePage();
  } catch (err) {
    console.error("[Dashboard] Render error:", err);
    const banner = $("banner-alert");
    if (banner) {
      banner.textContent = "Render error: " + (err?.message || err);
      banner.classList.remove("hidden");
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initNavbarAndModal();

  if ($("pos-sort-select")) {
    $("pos-sort-select").addEventListener("change", (e) => { POS_SORT = e.target.value; if (STATE) renderPositionsPage(); });
  }
  document.querySelectorAll("[data-action-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-action-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      TRADE_FILTER = btn.getAttribute("data-action-filter");
      if (STATE) renderTradesPage();
    });
  });
  document.querySelectorAll("[data-rule-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-rule-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      RULE_FILTER = btn.getAttribute("data-rule-filter");
      if (STATE) renderCommitteePage();
    });
  });

  if ($("trade-search")) $("trade-search").addEventListener("input", () => { if (STATE) renderTradesPage(); });
  if ($("rule-search")) $("rule-search").addEventListener("input", () => { if (STATE) renderCommitteePage(); });
  if ($("source-select")) $("source-select").addEventListener("change", (e) => { ACTIVE_SOURCE = e.target.value; fetchDashboard(false); });
  if ($("btn-refresh")) $("btn-refresh").addEventListener("click", () => fetchDashboard(true));
  if ($("btn-lookup-peers")) $("btn-lookup-peers").addEventListener("click", () => loadPeers($("peer-ticker-input").value));

  if ($("btn-sync-cloud")) {
    $("btn-sync-cloud").addEventListener("click", async () => {
      const res = await fetch("/api/sync-cloud", { method: "POST" });
      if (res.ok) {
        ACTIVE_SOURCE = "local";
        if ($("source-select")) $("source-select").value = "local";
        await fetchDashboard(true);
      }
    });
  }

  if ($("modal-close-btn")) $("modal-close-btn").addEventListener("click", () => $("detail-modal").classList.add("hidden"));
  if ($("modal-close-bg")) $("modal-close-bg").addEventListener("click", () => $("detail-modal").classList.add("hidden"));

  fetchDashboard(false).then(() => {
    if ($("peer-explorer-body")) {
      const firstTk = STATE?.positions?.[0]?.ticker || "HAL.NS";
      window.loadPeers(firstTk);
    }
  });
});
