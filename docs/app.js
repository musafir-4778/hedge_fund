let STATE = null;
let TRADE_FILTER = "ALL";
let RULE_FILTER = "ALL";
let ACTIVE_SOURCE = "auto";
let POS_VIEW = "cards";
let POS_SORT = "default";

const $ = (id) => document.getElementById(id);

const NAV_ITEMS = [
  { key: "overview", href: "/", label: "Overview", mobile: "Home", pillId: "nav-pill-overview" },
  { key: "positions", href: "/positions", label: "Positions & Risk", mobile: "Positions", pillId: "nav-pill-positions" },
  { key: "trades", href: "/trades", label: "Trades & Tax", mobile: "Trades", pillId: "nav-pill-trades" },
  { key: "committee", href: "/committee", label: "AI Committee", mobile: "AI Rules", pillId: "nav-pill-rules" },
  { key: "intelligence", href: "/intelligence", label: "V3 Graph & Cloud", mobile: "V3 Graph", pillId: "nav-pill-ml" },
];

const NAV_ICONS = {
  overview: `<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/></svg>`,
  positions: `<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>`,
  trades: `<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2"/><rect x="9" y="3" width="6" height="4" rx="1"/><path d="M9 12h6M9 16h4"/></svg>`,
  committee: `<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2a4 4 0 0 1 4 4v2a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4z"/><path d="M5 20a7 7 0 0 1 14 0"/><circle cx="19" cy="8" r="2"/><circle cx="5" cy="8" r="2"/></svg>`,
  intelligence: `<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><circle cx="5" cy="6" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="19" cy="18" r="2"/><path d="M6.7 7.3L9.8 10M17.3 7.3L14.2 10M6.7 16.7L9.8 14M17.3 16.7L14.2 14"/></svg>`,
};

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

function getRegimeMaxSlots(regime) {
  const r = String(regime || "").toUpperCase();
  if (r.includes("BULL")) return 8;
  if (r.includes("RECOVERY")) return 6;
  if (r.includes("CHOP")) return 4;
  return 3;
}

function computeBudgetMetrics(data) {
  const s = data.summary || {};
  const b = data.benchmarks || {};
  const positions = data.positions || [];
  const allocs = (data.allocations || []).filter((a) => !String(a.label).includes("Cash"));
  const regime = b.deterministic_regime || "CHOPPY_RANGE";
  const maxSlots = getRegimeMaxSlots(regime);
  const totalNav = Number(s.live_nav || 0);
  const deployable = Number(s.cash || 0) + Number(s.liquid_fund_balance || 0);
  const investedPct = totalNav > 0 ? Math.min(100, Math.max(0, (Number(s.invested_value || 0) / totalNav) * 100.0)) : 0;

  let openHeatInr = 0;
  positions.forEach((p) => {
    const avg = Number(p.avg_price || 0);
    const sl = Number(p.stop_loss || avg);
    const qty = Number(p.qty || 0);
    openHeatInr += Math.max(0, (avg - sl) * qty);
  });
  const openHeatPct = totalNav > 0 ? (openHeatInr / totalNav) * 100.0 : 0;
  const sharePriceCap = totalNav > 0 && totalNav <= 50000 ? totalNav * 0.22 : totalNav * 0.15;
  const minDeployGate = Math.max(500.0, totalNav * 0.08);
  const peakSector = allocs.length ? allocs[0] : { label: "Cash", pct: 0, value: 0 };

  return {
    regime,
    maxSlots,
    openCount: positions.length,
    totalNav,
    deployable,
    investedPct,
    openHeatInr,
    openHeatPct,
    sharePriceCap,
    minDeployGate,
    canAddNew: positions.length < maxSlots && deployable >= minDeployGate,
    peakSector,
  };
}

function initShell() {
  const activePage = document.body.getAttribute("data-page") || "overview";
  const pageTitle = document.body.getAttribute("data-title") || "WEALTH AGENT OFFICE";

  const sidebar = $("app-sidebar");
  if (sidebar) {
    sidebar.innerHTML = `
      <div>
        <div class="sidebar-brand">
          <div class="brand-mark">WA</div>
          <div>
            <div class="brand-name">WEALTH AGENT OFFICE</div>
            <div class="brand-subtag">NSE / BSE AI DESK</div>
          </div>
        </div>

        <div class="nav-section-label">Terminal Pages</div>
        <nav class="nav-list" aria-label="Primary Navigation">
          ${NAV_ITEMS.map((item) => `
            <a href="${item.href}" class="nav-item ${item.key === activePage ? "active" : ""}">
              <span class="nav-item-left">${NAV_ICONS[item.key]}<span>${esc(item.label)}</span></span>
              <span class="nav-pill" id="${item.pillId}">--</span>
            </a>
          `).join("")}
        </nav>
      </div>

      <div class="sidebar-footer">
        <div class="rail-card">
          <div class="rail-head"><span>Market Regime</span><span class="live-dot" title="Monitor Active"></span></div>
          <div class="rail-val" id="rail-regime">--</div>
          <div class="rail-note" id="rail-vix">India VIX: --</div>
        </div>

        <div class="rail-card">
          <div class="rail-head"><span>Capital &amp; Slots</span><span class="mono" id="rail-slots-lbl">--</span></div>
          <div class="rail-val mono" id="rail-budget-val">--</div>
          <div class="bar-track"><div class="bar-fill bar-fill-green" id="rail-budget-bar" style="width:0%"></div></div>
          <div class="rail-note" id="rail-budget-note">Cash reserve --</div>
        </div>

        <div class="rail-note" style="padding:0 4px;">
          Auto-Run: <strong style="color:var(--text-soft)">Mon–Fri 09:00–15:00 IST</strong>
        </div>
      </div>
    `;
  }

  const topbar = $("app-topbar");
  if (topbar) {
    topbar.innerHTML = `
      <div class="topbar-left">
        <button id="btn-menu-toggle" class="menu-toggle" aria-label="Toggle Menu">&#9776;</button>
        <div>
          <div class="page-title-row">
            <span>${esc(pageTitle)}</span>
            <span class="badge badge-cyan">NSE / BSE</span>
            <span class="hidden">WEALTH AGENT OFFICE</span>
          </div>
          <div class="brand-sub" id="status-subtitle">Initializing telemetry...</div>
        </div>
      </div>

      <div class="topbar-tickers">
        <div class="ticker-chip">
          <span class="chip-label">NIFTY 50</span>
          <span class="chip-val" id="hdr-n50">--</span>
          <span class="chip-chg" id="hdr-n50-chg">--</span>
        </div>
        <div class="ticker-chip">
          <span class="chip-label">NIFTY 500</span>
          <span class="chip-val" id="hdr-n500">--</span>
          <span class="chip-chg" id="hdr-n500-chg">--</span>
        </div>
        <div class="ticker-chip">
          <span class="chip-label">VIX</span>
          <span class="chip-val" id="hdr-vix">--</span>
          <span class="chip-chg" id="hdr-vix-chg">--</span>
        </div>
        <div class="regime-pill" id="hdr-regime">REGIME: --</div>
      </div>

      <div class="topbar-actions">
        <select id="source-select" class="ctrl-select" title="Database Source">
          <option value="auto">Auto (Freshest)</option>
          <option value="cloud">Cloud (origin/main)</option>
          <option value="local">Local DB</option>
        </select>
        <button id="btn-sync-cloud" class="btn btn-amber hidden" title="Copy latest origin/main portfolio DB into local workspace">
          Sync Cloud &rarr; Local
        </button>
        <button id="btn-refresh" class="btn btn-primary">Refresh Live Prices</button>
      </div>
    `;
  }

  const mobNav = $("mobile-nav");
  if (mobNav) {
    mobNav.innerHTML = NAV_ITEMS.map((item) => `
      <a href="${item.href}" class="mob-nav-item ${item.key === activePage ? "active" : ""}">
        ${NAV_ICONS[item.key]}
        <span>${esc(item.mobile)}</span>
      </a>
    `).join("");
  }

  const modal = $("detail-modal");
  if (modal) {
    modal.innerHTML = `
      <div class="modal-backdrop" id="modal-close-bg"></div>
      <div class="modal-card">
        <div class="modal-head">
          <div>
            <h2 id="modal-title">Ticker Audit</h2>
            <p class="panel-note" id="modal-subtitle"></p>
          </div>
          <button class="btn" id="modal-close-btn">Close</button>
        </div>
        <div class="modal-body" id="modal-body"></div>
      </div>
    `;
  }

  const menuBtn = $("btn-menu-toggle");
  const backdrop = $("sidebar-backdrop");
  if (menuBtn && sidebar && backdrop) {
    const closeMenu = () => { sidebar.classList.remove("open"); backdrop.classList.remove("open"); };
    menuBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("open");
    });
    backdrop.addEventListener("click", closeMenu);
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
  if (btn) {
    btn.disabled = true;
    btn.textContent = refreshQuotes ? "Refreshing NSE..." : "Loading...";
  }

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
        if (applyLiveQuotesToStatic(data, qJson)) {
          data.source_meta.vercel_live = true;
        }
      } catch {
        // Keep static snapshot prices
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
        // Keep exported cloud_runs
      }
    }
  }

  if (btn) {
    btn.disabled = false;
    btn.textContent = "Refresh Live Prices";
  }

  if (data && !data.error) {
    STATE = data;
    renderAll();
  } else {
    const banner = $("banner-alert");
    if (banner) {
      banner.textContent = "Failed to load dashboard data: " + (data?.error || "Check local dashboard server.");
      banner.classList.remove("hidden");
    }
  }
}

function renderTopbarAndSidebar() {
  const s = STATE.summary || {};
  const b = STATE.benchmarks || {};
  const meta = STATE.source_meta || {};
  const budget = computeBudgetMetrics(STATE);

  const srcBadge = meta.vercel_live
    ? `VERCEL LIVE (${meta.origin_commit || "main"})`
    : (meta.hosted_static ? "CLOUD SNAPSHOT" : (meta.active_source === "cloud" ? `CLOUD (${meta.origin_commit || "origin/main"})` : "LOCAL DB"));

  if ($("status-subtitle")) {
    $("status-subtitle").innerHTML = `<span class="live-dot"></span><span>Source: ${esc(srcBadge)} &bull; Quotes: ${esc(fmtIst(s.quotes_fetched_at))} IST</span>`;
  }

  const syncBtn = $("btn-sync-cloud");
  const banner = $("banner-alert");
  if (syncBtn && banner) {
    if (meta.cloud_ahead) {
      syncBtn.classList.remove("hidden");
      banner.innerHTML =
        `<span>Cloud <strong>origin/main (${esc(meta.origin_commit)})</strong> is newer than local DB ` +
        `(Cloud: ${esc(meta.cloud_latest_date)} vs Local: ${esc(meta.local_latest_date)}). Showing <strong>${esc(srcBadge)}</strong>.</span>`;
      banner.classList.remove("hidden");
    } else {
      syncBtn.classList.add("hidden");
      banner.classList.add("hidden");
    }
  }

  const n50 = b.nifty50 || {};
  const n500 = b.nifty500 || {};
  const vix = b.india_vix || {};
  if ($("hdr-n50")) {
    $("hdr-n50").textContent = Number(n50.price || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });
    $("hdr-n50-chg").textContent = fmtPct(n50.change_pct || 0);
    $("hdr-n50-chg").className = "chip-chg " + clsSign(n50.change_pct);
  }
  if ($("hdr-n500")) {
    $("hdr-n500").textContent = Number(n500.price || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });
    $("hdr-n500-chg").textContent = fmtPct(n500.change_pct || 0);
    $("hdr-n500-chg").className = "chip-chg " + clsSign(n500.change_pct);
  }
  if ($("hdr-vix")) {
    $("hdr-vix").textContent = Number(vix.price || 0).toFixed(2);
    $("hdr-vix-chg").textContent = fmtPct(vix.change_pct || 0);
    $("hdr-vix-chg").className = "chip-chg " + clsSign(-(vix.change_pct || 0));
  }

  const reg = b.deterministic_regime || "UNKNOWN";
  const hmm = b.hmm ? ` | HMM: ${b.hmm.hmm_regime} (${(b.hmm.hmm_confidence * 100).toFixed(0)}%)` : "";
  const regEl = $("hdr-regime");
  if (regEl) {
    regEl.textContent = `${reg}${hmm}`;
    regEl.className = "regime-pill " + (
      reg.includes("BULL") ? "regime-bull" : (reg.includes("BEAR") ? "regime-bear" : "regime-chop")
    );
  }

  // Sidebar live badges & rail cards
  if ($("nav-pill-overview")) {
    $("nav-pill-overview").textContent = fmtPct(s.total_return_pct || 0);
    $("nav-pill-overview").className = "nav-pill " + clsSign(s.total_return_pct);
  }
  if ($("nav-pill-positions")) $("nav-pill-positions").textContent = `${budget.openCount}/${budget.maxSlots}`;
  if ($("nav-pill-trades")) $("nav-pill-trades").textContent = String(s.total_trades_count || 0);
  if ($("nav-pill-rules")) $("nav-pill-rules").textContent = String(s.active_rules_count || 0);
  const mlIc = STATE.ml_model?.validation_ic;
  if ($("nav-pill-ml")) $("nav-pill-ml").textContent = mlIc ? `+${Number(mlIc).toFixed(2)}` : "V3";

  if ($("rail-regime")) $("rail-regime").textContent = reg;
  if ($("rail-vix")) $("rail-vix").textContent = `VIX ${Number(vix.price || 0).toFixed(2)} (${fmtPct(vix.change_pct || 0)})`;
  if ($("rail-slots-lbl")) $("rail-slots-lbl").textContent = `${budget.openCount} / ${budget.maxSlots} slots`;
  if ($("rail-budget-val")) $("rail-budget-val").textContent = `${budget.investedPct.toFixed(1)}% Deployed`;
  if ($("rail-budget-bar")) $("rail-budget-bar").style.width = `${budget.investedPct.toFixed(1)}%`;
  if ($("rail-budget-note")) $("rail-budget-note").textContent = `Cash ${fmtInr(budget.deployable)} • Cap ${fmtInr(budget.sharePriceCap)}`;
}

function renderOverviewKpis() {
  if (!$("kpi-nav")) return;
  const s = STATE.summary || {};
  const ml = STATE.ml_model || {};
  const budget = computeBudgetMetrics(STATE);

  $("kpi-nav").textContent = fmtInr(s.live_nav);
  $("kpi-nav-sub").textContent = `Cash ${fmtInr(s.cash)} | Invested ${fmtInr(s.invested_value)}`;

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

  $("kpi-slots").textContent = `${budget.openCount} / ${budget.maxSlots} Slots (${s.total_trades_count || 0} Fills)`;
  $("kpi-slots-sub").textContent = `Free ${fmtInr(budget.deployable)} | 22% Cap ${fmtInr(budget.sharePriceCap)}`;

  const ic = ml.validation_ic !== undefined && ml.validation_ic !== null ? Number(ml.validation_ic).toFixed(5) : "--";
  $("kpi-ml-ic").textContent = `IC +${ic}`;
  $("kpi-ml-sub").textContent = `${ml.feature_count || 133}f Ensemble | ${s.active_rules_count || 0} Active Rules`;
}

function renderEquityChart() {
  const svg = $("equity-chart");
  const strip = $("nav-history-strip");
  if (!svg || !strip) return;

  const hist = STATE.nav_history || [];
  if (!hist.length) {
    svg.innerHTML = `<text x="50%" y="50%" fill="#94a3b8" text-anchor="middle">No NAV history logged yet.</text>`;
    strip.innerHTML = "";
    return;
  }

  const w = 760, h = 238, padL = 46, padR = 16, padT = 16, padB = 26;
  const vals = [100];
  hist.forEach((d) => vals.push(d.port_idx, d.nifty50_idx, d.nifty500_idx));
  let minY = Math.min(...vals);
  let maxY = Math.max(...vals);
  if (maxY - minY < 1.2) { minY -= 1.0; maxY += 1.0; }
  const padY = (maxY - minY) * 0.14;
  minY -= padY;
  maxY += padY;

  const xPos = (i) => hist.length === 1 ? (padL + w - padR) / 2 : padL + (i / (hist.length - 1)) * (w - padL - padR);
  const yPos = (v) => padT + (1 - (v - minY) / (maxY - minY)) * (h - padT - padB);
  const makePath = (key) => hist.map((d, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(d[key]).toFixed(1)}`).join(" ");

  const y100 = yPos(100).toFixed(1);
  let gridHtml = `<line x1="${padL}" y1="${y100}" x2="${w - padR}" y2="${y100}" stroke="rgba(148,163,184,0.28)" stroke-dasharray="2,4"/>`;
  for (let g = 0; g <= 4; g++) {
    const val = minY + (g / 4) * (maxY - minY);
    const y = yPos(val).toFixed(1);
    gridHtml += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(51,65,85,0.45)" stroke-dasharray="3,4"/>`;
    gridHtml += `<text x="${padL - 8}" y="${Number(y) + 4}" fill="#94a3b8" font-size="10.5" text-anchor="end">${val.toFixed(1)}</text>`;
  }

  const pPort = makePath("port_idx");
  const pN50 = makePath("nifty50_idx");
  const pN500 = makePath("nifty500_idx");
  const firstX = xPos(0).toFixed(1);
  const lastX = xPos(hist.length - 1).toFixed(1);
  const baseY = (h - padB).toFixed(1);
  const areaPort = `${pPort} L${lastX},${baseY} L${firstX},${baseY} Z`;

  const colW = hist.length > 1 ? (w - padL - padR) / (hist.length - 1) : 60;
  const dotsAndHits = hist.map((d, i) => {
    const x = xPos(i);
    const xs = x.toFixed(1);
    const hitX = Math.max(padL, x - colW / 2).toFixed(1);
    const hitW = Math.min(colW, w - padR - Math.max(padL, x - colW / 2)).toFixed(1);
    return `
      <circle cx="${xs}" cy="${yPos(d.nifty500_idx).toFixed(1)}" r="3.1" fill="#f59e0b" />
      <circle cx="${xs}" cy="${yPos(d.nifty50_idx).toFixed(1)}" r="3.4" fill="#38bdf8" />
      <circle cx="${xs}" cy="${yPos(d.port_idx).toFixed(1)}" r="4.5" fill="#10b981" stroke="#070b14" stroke-width="1.5" />
      <text x="${xs}" y="${h - 6}" fill="#94a3b8" font-size="10.5" text-anchor="middle">${esc(d.trade_date.slice(5))}</text>
      <rect x="${hitX}" y="${padT}" width="${Math.max(24, Number(hitW))}" height="${h - padT - padB}" fill="transparent" class="chart-hit" data-idx="${i}" style="cursor:crosshair" />
    `;
  }).join("");

  svg.innerHTML = `
    <defs>
      <linearGradient id="portGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#10b981" stop-opacity="0.28" />
        <stop offset="100%" stop-color="#10b981" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    ${gridHtml}
    <path d="${areaPort}" fill="url(#portGrad)" />
    <path d="${pN500}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-opacity="0.78" />
    <path d="${pN50}" fill="none" stroke="#38bdf8" stroke-width="2.1" stroke-opacity="0.92" />
    <path d="${pPort}" fill="none" stroke="#10b981" stroke-width="2.8" />
    <line id="chart-crosshair" x1="0" y1="${padT}" x2="0" y2="${baseY}" stroke="rgba(241,245,249,0.28)" stroke-dasharray="3,3" visibility="hidden" />
    ${dotsAndHits}
  `;

  const tip = $("chart-tooltip");
  const cross = $("chart-crosshair");
  svg.querySelectorAll(".chart-hit").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const idx = Number(el.getAttribute("data-idx"));
      const d = hist[idx];
      const xs = xPos(idx).toFixed(1);
      if (cross) { cross.setAttribute("x1", xs); cross.setAttribute("x2", xs); cross.setAttribute("visibility", "visible"); }
      const alphaDay = (Number(d.port_idx) - Number(d.nifty50_idx)).toFixed(2);
      tip.innerHTML =
        `<strong>${esc(d.trade_date)}</strong><br/>` +
        `<span class="pos-txt">Portfolio:</span> ${fmtInr(d.total_nav)} (${d.port_idx})<br/>` +
        `<span class="cyan-txt">Nifty 50:</span> ${Number(d.nifty50_close).toLocaleString("en-IN")} (${d.nifty50_idx})<br/>` +
        `Spread vs N50: <strong class="${Number(alphaDay) >= 0 ? "pos-txt" : "neg-txt"}">${Number(alphaDay) >= 0 ? "+" : ""}${alphaDay} pts</strong> | VIX ${Number(d.india_vix).toFixed(2)}`;
      tip.classList.remove("hidden");
    });
    el.addEventListener("mouseleave", () => {
      if (cross) cross.setAttribute("visibility", "hidden");
      tip.classList.add("hidden");
    });
  });

  strip.innerHTML = hist.slice(-6).reverse().map((d) =>
    `<div class="nav-mini mono"><strong>${esc(d.trade_date)}</strong>: ${fmtInr(d.total_nav)} <span class="muted">(N50 ${Number(d.nifty50_close).toLocaleString("en-IN")})</span></div>`
  ).join("");
}

function renderAllocations() {
  const barsEl = $("allocation-bars");
  if (!barsEl) return;

  const list = STATE.allocations || [];
  const palette = ["#10b981", "#38bdf8", "#a78bfa", "#f43f5e", "#f59e0b"];
  const donutSvg = $("allocation-donut");
  const budget = computeBudgetMetrics(STATE);

  if (donutSvg && list.length) {
    const r = 52;
    const circ = 2 * Math.PI * r;
    let offset = 0;
    const rings = list.map((a, idx) => {
      const pct = Math.max(0, Number(a.pct || 0));
      const segLen = (pct / 100) * circ;
      const col = String(a.label).includes("Cash") ? "#f59e0b" : palette[idx % palette.length];
      const circle = `<circle cx="70" cy="70" r="${r}" fill="none" stroke="${col}" stroke-width="15" stroke-dasharray="${segLen.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 70 70)" />`;
      offset += segLen;
      return circle;
    }).join("");
    donutSvg.innerHTML = `<circle cx="70" cy="70" r="${r}" fill="none" stroke="#18233c" stroke-width="15" />${rings}`;
    if ($("donut-center-val")) $("donut-center-val").textContent = `${budget.investedPct.toFixed(1)}%`;
  }

  barsEl.innerHTML = list.map((a, idx) => {
    const isCash = String(a.label).includes("Cash");
    const col = isCash ? "#f59e0b" : palette[idx % palette.length];
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span><i class="dot" style="background:${col};margin-right:6px"></i>${esc(a.label)}</span>
          <span class="mono">${fmtInr(a.value)} (${Number(a.pct).toFixed(1)}%)</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${Math.min(100, Number(a.pct))}%;background:${col}"></div>
        </div>
      </div>
    `;
  }).join("");
}

function renderOverviewPreviews() {
  const posList = $("overview-positions-list");
  const actList = $("overview-activity-list");
  if (!posList && !actList) return;

  if (posList) {
    const sorted = [...(STATE.positions || [])].sort((a, b) => Number(b.market_value || 0) - Number(a.market_value || 0));
    posList.innerHTML = sorted.length
      ? sorted.slice(0, 6).map((p) => {
        const idx = (STATE.positions || []).indexOf(p);
        return `
          <div class="feed-row" style="cursor:pointer" onclick="openPositionModal(${idx})">
            <div>
              <strong>${esc(p.ticker)}</strong> <span class="badge">${p.qty} sh</span>
              <div class="sub-cell">${esc(p.sector)} &bull; ${esc(p.fine_industry || "")}</div>
            </div>
            <div class="num">
              <strong>${fmtInr(p.last_price)}</strong>
              <div class="sub-cell ${clsSign(p.total_pnl)}">${fmtSignedInr(p.total_pnl)} (${fmtPct(p.total_pct)})</div>
            </div>
          </div>
        `;
      }).join("")
      : `<p class="muted">No active equity holdings.</p>`;
  }

  if (actList) {
    const items = [];
    (STATE.trades || []).slice(0, 3).forEach((t) => {
      items.push(`
        <div class="feed-row">
          <div>
            <span class="badge ${t.action === "BUY" ? "badge-green" : "badge-red"}">${esc(t.action)}</span>
            <strong style="margin-left:6px">${esc(t.ticker)}</strong> <span class="muted">(${t.qty} @ ${fmtInr(t.execution_price)})</span>
            <div class="sub-cell">${esc(String(t.rationale || "").slice(0, 88))}...</div>
          </div>
          <div class="mono sub-cell">${esc(fmtIst(t.timestamp).slice(0, 16))}</div>
        </div>
      `);
    });
    const topRule = (STATE.post_mortems || [])[0];
    if (topRule) {
      items.push(`
        <div class="feed-row">
          <div>
            <span class="badge badge-violet">MEMORY RULE</span>
            <strong style="margin-left:6px">${esc(topRule.ticker)}</strong>
            <div class="sub-cell">${esc(String(topRule.actionable_rule || "").slice(0, 95))}...</div>
          </div>
          <a href="/committee" class="btn btn-sm btn-ghost">Rules</a>
        </div>
      `);
    }
    actList.innerHTML = items.length ? items.join("") : `<p class="muted">No recent executions recorded.</p>`;
  }
}

function renderBudgetAndPositionsPage() {
  const budget = computeBudgetMetrics(STATE);
  if ($("budget-slots")) {
    $("budget-slots").textContent = `${budget.openCount} / ${budget.maxSlots} Active`;
    $("budget-slots-sub").textContent = `Regime ${budget.regime} (${budget.canAddNew ? "Room for buys" : "At cap / cash limit"})`;
    $("budget-cash").textContent = fmtInr(budget.deployable);
    $("budget-cash-sub").textContent = `Max 1-Share Price (22%): ${fmtInr(budget.sharePriceCap)}`;
    $("budget-heat").textContent = `${budget.openHeatPct.toFixed(2)}% (${fmtInr(budget.openHeatInr)})`;
    $("budget-heat").className = "budget-val " + (budget.openHeatPct >= 6 ? "neg-txt" : (budget.openHeatPct >= 3 ? "warn-txt" : "pos-txt"));
    $("budget-heat-sub").textContent = budget.openHeatPct >= 6 ? "HIGH HEAT (<=8% size cap)" : "Within <=6% open-risk budget";
    $("budget-sector").textContent = `${esc(budget.peakSector.label)} (${Number(budget.peakSector.pct || 0).toFixed(1)}%)`;
    $("budget-sector-sub").textContent = `Value ${fmtInr(budget.peakSector.value || 0)} vs 35.0% ceiling`;
  }

  const cardsWrap = $("positions-cards-wrap");
  const tbody = $("positions-tbody");
  if (!cardsWrap && !tbody) return;

  const rawPositions = STATE.positions || [];
  if ($("pos-count-hdr")) $("pos-count-hdr").textContent = rawPositions.length;

  const indexed = rawPositions.map((p, idx) => ({ p, idx }));
  if (POS_SORT === "weight") indexed.sort((a, b) => Number(b.p.market_value) - Number(a.p.market_value));
  else if (POS_SORT === "pnl_desc") indexed.sort((a, b) => Number(b.p.total_pct) - Number(a.p.total_pct));
  else if (POS_SORT === "pnl_asc") indexed.sort((a, b) => Number(a.p.total_pct) - Number(b.p.total_pct));
  else if (POS_SORT === "stop_close") indexed.sort((a, b) => Number(a.p.dist_to_stop_pct) - Number(b.p.dist_to_stop_pct));

  if (!indexed.length) {
    if (cardsWrap) cardsWrap.innerHTML = `<p class="muted">No active open positions (100% Cash / Liquid Fund).</p>`;
    if (tbody) tbody.innerHTML = `<tr><td colspan="10" class="muted">No active open positions.</td></tr>`;
    return;
  }

  if (cardsWrap) {
    cardsWrap.innerHTML = indexed.map(({ p, idx }) => {
      const weightPct = budget.totalNav > 0 ? ((Number(p.market_value) / budget.totalNav) * 100).toFixed(1) : "0.0";
      return `
        <article class="pos-card">
          <div class="pos-card-top">
            <div>
              <div class="pos-ticker">${esc(p.ticker)} <span class="badge">${p.qty} sh &bull; ${weightPct}% wt</span></div>
              <div class="pos-meta">${esc(p.sector)} &bull; ${esc(p.fine_industry || "Other")}${p.conglomerate_house && p.conglomerate_house !== "INDEPENDENT" ? " &bull; " + esc(p.conglomerate_house) : ""}</div>
            </div>
            <span class="badge ${Number(p.total_pnl) >= 0 ? "badge-green" : "badge-red"} mono">${fmtPct(p.total_pct)}</span>
          </div>

          <div class="pos-stats-row">
            <div>
              <div class="pos-stat-lbl">Avg / Live</div>
              <div class="pos-stat-val">${fmtInr(p.avg_price).replace(".00", "")} &rarr; ${fmtInr(p.last_price)}</div>
            </div>
            <div>
              <div class="pos-stat-lbl">Day MTM</div>
              <div class="pos-stat-val ${clsSign(p.day_pnl)}">${fmtSignedInr(p.day_pnl)} (${fmtPct(p.day_pct)})</div>
            </div>
            <div>
              <div class="pos-stat-lbl">Total P&amp;L</div>
              <div class="pos-stat-val ${clsSign(p.total_pnl)}">${fmtSignedInr(p.total_pnl)}</div>
            </div>
          </div>

          <div class="range-box">
            <div class="range-labels mono">
              <span class="neg-txt">SL ₹${Number(p.stop_loss).toFixed(1)} (-${Number(p.dist_to_stop_pct).toFixed(1)}%)</span>
              <span class="pos-txt">TP ₹${Number(p.target_price).toFixed(1)} (+${Number(p.dist_to_target_pct).toFixed(1)}%)</span>
            </div>
            <div class="range-track">
              <div class="range-marker" style="left:${Number(p.range_progress_pct)}%"></div>
            </div>
          </div>

          <div class="pos-card-foot">
            <span class="sub-cell mono">Held ${p.days_held}d &bull; Till ${esc(String(p.max_hold_until || "").slice(0, 10))}</span>
            <button class="btn btn-sm btn-primary" onclick="openPositionModal(${idx})">Audit &amp; Peers</button>
          </div>
        </article>
      `;
    }).join("");
  }

  if (tbody) {
    tbody.innerHTML = indexed.map(({ p, idx }) => `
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
        <td class="num ${clsSign(p.day_pnl)}">${fmtSignedInr(p.day_pnl)}<div class="sub-cell">${fmtPct(p.day_pct)}</div></td>
        <td class="num ${clsSign(p.total_pnl)}">${fmtSignedInr(p.total_pnl)}<div class="sub-cell">${fmtPct(p.total_pct)}</div></td>
        <td class="range-box">
          <div class="range-labels mono">
            <span class="neg-txt">SL ₹${Number(p.stop_loss).toFixed(1)}</span>
            <span class="pos-txt">TP ₹${Number(p.target_price).toFixed(1)}</span>
          </div>
          <div class="range-track"><div class="range-marker" style="left:${Number(p.range_progress_pct)}%"></div></div>
          <div class="range-labels mono" style="margin-top:2px">
            <span>-${Number(p.dist_to_stop_pct).toFixed(1)}% cushion</span>
            <span>+${Number(p.dist_to_target_pct).toFixed(1)}% upside</span>
          </div>
        </td>
        <td class="num">${p.days_held}d<div class="sub-cell">till ${esc(String(p.max_hold_until || "").slice(0, 10))}</div></td>
        <td><button class="btn btn-sm" onclick="openPositionModal(${idx})">Audit &amp; Peers</button></td>
      </tr>
    `).join("");
  }

  const tableWrap = $("positions-table-wrap");
  if (cardsWrap && tableWrap) {
    cardsWrap.classList.toggle("hidden", POS_VIEW !== "cards");
    tableWrap.classList.toggle("hidden", POS_VIEW !== "table");
  }
}

function renderTradesAndTax() {
  const tbody = $("trades-tbody");
  if (!tbody) return;

  const allTrades = STATE.trades || [];
  const ts = STATE.tax_summary || {};
  if ($("exec-total")) {
    const buys = allTrades.filter((t) => t.action === "BUY").length;
    const sells = allTrades.filter((t) => t.action === "SELL").length;
    const totFees = allTrades.reduce((acc, t) => acc + Number(t.stt_and_charges || 0), 0);
    $("exec-total").textContent = `${allTrades.length} Trades`;
    $("exec-split").textContent = `${buys} BUY / ${sells} SELL`;
    $("exec-fees").textContent = fmtInr(totFees);
    $("exec-gross-pnl").textContent = fmtSignedInr(ts.gross_realized_pnl || 0);
    $("exec-gross-pnl").className = "budget-val " + clsSign(ts.gross_realized_pnl || 0);
    $("exec-tax-paid").textContent = `Tax Paid: ${fmtInr(ts.total_tax_paid || 0)}`;
    $("exec-stcl").textContent = fmtInr(ts.stcl_carryforward || 0);
    $("exec-fy").textContent = `${ts.current_fy || "FY2026-27"} Offset Pool`;
  }

  const q = ($("trade-search")?.value || "").trim().toUpperCase();
  const trades = allTrades.filter((t) => {
    const actOk = TRADE_FILTER === "ALL" || t.action === TRADE_FILTER;
    const qOk = !q || String(t.ticker).toUpperCase().includes(q) || String(t.rationale || "").toUpperCase().includes(q);
    return actOk && qOk;
  });

  tbody.innerHTML = trades.length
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

  if ($("tax-summary-note")) {
    $("tax-summary-note").textContent =
      `${ts.current_fy || "FY"} | Gross P&L: ${fmtSignedInr(ts.gross_realized_pnl)} | Tax Paid: ${fmtInr(ts.total_tax_paid)} | STCL Carryforward: ${fmtInr(ts.stcl_carryforward)}`;
  }
  if ($("tax-tbody")) {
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
  }

  if ($("snapshots-tbody")) {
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
}

function renderCommitteeAndRules() {
  const scEl = $("agent-scorecard-list");
  if (!scEl) return;

  const sc = STATE.agent_scorecard || {};
  const vetoes = STATE.vetoes || [];
  const allPms = STATE.post_mortems || [];
  const ml = STATE.ml_model || {};

  if ($("pipe-stage-ml") && ml.validation_ic) {
    $("pipe-stage-ml").textContent = `V3 Stack (${ml.feature_count || 133}f, IC +${Number(ml.validation_ic).toFixed(3)})`;
  }
  if ($("pipe-stage-debate")) {
    $("pipe-stage-debate").textContent = `${vetoes.length} counterfactual vetoes logged`;
  }
  if ($("pipe-stage-memory")) {
    $("pipe-stage-memory").textContent = `${allPms.length} learned memory rules active`;
  }

  scEl.innerHTML = Object.entries(sc).map(([role, d]) => {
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

  if ($("vetoes-tbody")) {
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
  }

  if ($("rules-list")) {
    const rq = ($("rule-search")?.value || "").trim().toUpperCase();
    const pms = allPms.filter((pm) => {
      const catOk = RULE_FILTER === "ALL"
        ? true
        : (RULE_FILTER === "LESSON_AUDIT"
          ? pm.outcome === "LESSON_AUDIT"
          : (pm.rule_polarity || pm.rule_type || "") === RULE_FILTER);
      const qOk = !rq || String(pm.ticker).toUpperCase().includes(rq) || String(pm.actionable_rule || "").toUpperCase().includes(rq);
      return catOk && qOk;
    });

    $("rules-list").innerHTML = pms.length
      ? pms.map((pm) => {
        const pol = pm.rule_polarity || pm.rule_type || "RISK_GUARDRAIL";
        const isLeeway = pol === "OPPORTUNITY_LEEWAY";
        return `
          <article class="rule-card ${isLeeway ? "rule-leeway" : ""}">
            <div class="rule-top">
              <div>
                <strong>${esc(pm.ticker)}</strong>
                <span class="badge ${isLeeway ? "badge-green" : "badge-amber"}">${esc(pol)}</span>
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
}

function renderMlAndCloud() {
  const noteEl = $("ml-dataset-note");
  if (!noteEl) return;

  const ml = STATE.ml_model || {};
  noteEl.textContent =
    `${ml.dataset || "V3"} | ${ml.universe_stocks || 0} stocks (${ml.date_range || ""}) | Validated >= ${ml.val_start_date || ""}`;

  const stats = [
    ["OOS Daily IC", ml.validation_ic !== undefined ? `+${Number(ml.validation_ic).toFixed(5)}` : "--"],
    ["OOS ICIR", ml.validation_icir !== undefined ? `+${Number(ml.validation_icir).toFixed(2)}` : "--"],
    ["Liquid >=₹10Cr IC", ml.liq10_ic !== undefined ? `+${Number(ml.liq10_ic).toFixed(5)}` : "--"],
    ["Nifty 500 IC", ml.nifty500_ic !== undefined ? `+${Number(ml.nifty500_ic).toFixed(5)}` : "--"],
    ["Decile Spread", ml.decile_spread !== undefined ? fmtPct(ml.decile_spread * 100) : "--"],
    ["Top-Decile Win", ml.top_decile_win_rate !== undefined ? (Number(ml.top_decile_win_rate) * 100).toFixed(1) + "%" : "--"],
  ];
  if ($("ml-metrics-grid")) {
    $("ml-metrics-grid").innerHTML = stats.map(([k, v]) => `
      <div class="ml-stat"><div class="ml-stat-lbl">${esc(k)}</div><div class="ml-stat-val">${esc(v)}</div></div>
    `).join("");
  }

  if ($("ml-weights-list")) {
    const weights = ml.expert_weights || {};
    $("ml-weights-list").innerHTML = Object.entries(weights).map(([k, w]) => `
      <div class="bar-row">
        <div class="bar-meta"><span>${esc(k)}</span><span class="mono">${(Number(w) * 100).toFixed(0)}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${Number(w) * 100}%"></div></div>
      </div>
    `).join("");
  }

  if ($("ml-features-list")) {
    const imps = ml.top_feature_importances || {};
    const maxImp = Math.max(0.01, ...Object.values(imps).map(Number));
    $("ml-features-list").innerHTML = Object.entries(imps).map(([k, v]) => `
      <div class="bar-row">
        <div class="bar-meta"><span>${esc(k)}</span><span class="mono">${(Number(v) * 100).toFixed(2)}%</span></div>
        <div class="bar-track"><div class="bar-fill bar-fill-green" style="width:${(Number(v) / maxImp) * 100}%"></div></div>
      </div>
    `).join("");
  }

  if ($("peer-quick-chips")) {
    const chips = (STATE.positions || []).map((p) => p.ticker);
    ["HAL.NS", "BEL.NS", "TCS.NS", "TATASTEEL.NS"].forEach((t) => { if (!chips.includes(t)) chips.push(t); });
    $("peer-quick-chips").innerHTML = chips.slice(0, 8).map((tk) =>
      `<button class="quick-chip" onclick="loadPeers('${esc(tk)}')">${esc(tk)}</button>`
    ).join("");
  }

  if ($("cloud-runs-tbody")) {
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
}

function renderPeerSvgGraph(p) {
  const svg = $("peer-svg-graph");
  if (!svg) return;
  if (!p || !p.available) {
    svg.innerHTML = `<text x="50%" y="50%" fill="#94a3b8" text-anchor="middle">Select a valid NSE ticker to map inter-stock peers</text>`;
    return;
  }

  const nodes = [];
  const seen = new Set([p.ticker]);
  (p.supply_chain_peers || []).slice(0, 4).forEach((x) => {
    if (!seen.has(x.ticker)) {
      seen.add(x.ticker);
      nodes.push({ ticker: x.ticker, color: "#38bdf8", label: `${(Number(x.weight) * 100).toFixed(0)}%` });
    }
  });
  (p.thematic_peers || []).slice(0, 4).forEach((x) => {
    if (!seen.has(x.ticker)) {
      seen.add(x.ticker);
      nodes.push({ ticker: x.ticker, color: "#a78bfa", label: `${(Number(x.weight) * 100).toFixed(0)}%` });
    }
  });
  (p.same_house_peers || []).slice(0, 2).forEach((tk) => {
    if (!seen.has(tk)) {
      seen.add(tk);
      nodes.push({ ticker: tk, color: "#10b981", label: "HOUSE" });
    }
  });

  const cx = 320, cy = 155, rx = 215, ry = 108;
  const edgesSvg = [];
  const nodesSvg = [];
  nodes.forEach((n, idx) => {
    const ang = (idx / Math.max(1, nodes.length)) * Math.PI * 2 - Math.PI / 2;
    const x = cx + Math.cos(ang) * rx;
    const y = cy + Math.sin(ang) * ry;
    const mx = ((cx + x) / 2).toFixed(1);
    const my = ((cy + y) / 2).toFixed(1);
    const clean = n.ticker.replace(".NS", "");
    edgesSvg.push(`
      <line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${n.color}" stroke-opacity="0.45" stroke-width="1.6" />
      <text x="${mx}" y="${my}" fill="${n.color}" font-size="9.5" text-anchor="middle" dy="-3">${esc(n.label)}</text>
    `);
    nodesSvg.push(`
      <g class="peer-node" onclick="loadPeers('${esc(n.ticker)}')">
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="26" fill="#0f172a" stroke="${n.color}" stroke-width="1.8" />
        <text x="${x.toFixed(1)}" y="${(y + 3).toFixed(1)}" fill="#f1f5f9" font-size="10.5" font-weight="700" text-anchor="middle">${esc(clean)}</text>
      </g>
    `);
  });

  const centerClean = p.ticker.replace(".NS", "");
  svg.innerHTML = `
    ${edgesSvg.join("")}
    ${nodesSvg.join("")}
    <g>
      <circle cx="${cx}" cy="${cy}" r="38" fill="#13223a" stroke="#10b981" stroke-width="2.6" />
      <text x="${cx}" y="${cy - 2}" fill="#ffffff" font-size="12" font-weight="800" text-anchor="middle">${esc(centerClean)}</text>
      <text x="${cx}" y="${cy + 13}" fill="#38bdf8" font-size="9.5" text-anchor="middle">${esc(String(p.market_cap_tier || "").replace("_CAP", ""))}</text>
    </g>
  `;
}

window.loadPeers = async function (ticker) {
  const inp = $("peer-ticker-input");
  const target = $("peer-explorer-body");
  if (!inp || !target) return;

  inp.value = ticker;
  target.innerHTML = `<p class="muted">Inspecting V3 inter-stock graph for ${esc(ticker)}...</p>`;
  try {
    let p = null;
    try {
      const res = await fetchWithTimeout(`/api/peers?ticker=${encodeURIComponent(ticker)}`, {}, 5000);
      if (res.ok) p = await res.json();
    } catch {
      // Fall back to static_peers below
    }
    if (!p) {
      p = STATE?.static_peers?.[normalizeTicker(ticker)] || null;
    }
    if (!p) throw new Error("API unavailable");
    renderPeerSvgGraph(p);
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
};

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
  if (!$("detail-modal")) return;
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
    const res = await fetchWithTimeout(`/api/peers?ticker=${encodeURIComponent(ticker)}`, {}, 5000);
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
    renderTopbarAndSidebar();
    renderOverviewKpis();
    renderEquityChart();
    renderAllocations();
    renderOverviewPreviews();
    renderBudgetAndPositionsPage();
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
  initShell();

  document.querySelectorAll("[data-pos-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-pos-view]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      POS_VIEW = btn.getAttribute("data-pos-view");
      if (STATE) renderBudgetAndPositionsPage();
    });
  });

  if ($("pos-sort-select")) {
    $("pos-sort-select").addEventListener("change", (e) => {
      POS_SORT = e.target.value;
      if (STATE) renderBudgetAndPositionsPage();
    });
  }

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

  if ($("trade-search")) $("trade-search").addEventListener("input", () => { if (STATE) renderTradesAndTax(); });
  if ($("rule-search")) $("rule-search").addEventListener("input", () => { if (STATE) renderCommitteeAndRules(); });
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
