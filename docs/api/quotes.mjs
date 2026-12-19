const SAFE_TICKER_RE = /^[A-Z0-9._^-]{1,24}$/;
const BENCHMARKS = ["^NSEI", "^CRSLDX", "^INDIAVIX"];

async function fetchYahooQuote(symbol) {
  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?range=5d&interval=1d`;
  const resp = await fetch(url, {
    headers: {
      "User-Agent": "Mozilla/5.0 (compatible; WealthAgentMonitor/1.0)",
      "Accept": "application/json",
    },
  });
  if (!resp.ok) {
    throw new Error(`Yahoo HTTP ${resp.status} for ${symbol}`);
  }
  const json = await resp.json();
  const res = json?.chart?.result?.[0];
  if (!res) return null;

  const meta = res.meta || {};
  const closes = (res.indicators?.quote?.[0]?.close || []).filter((v) => typeof v === "number" && Number.isFinite(v));
  const timestamps = res.timestamp || [];
  const lastPrice = typeof meta.regularMarketPrice === "number" && Number.isFinite(meta.regularMarketPrice)
    ? meta.regularMarketPrice
    : closes[closes.length - 1];
  const prevClose = closes.length >= 2
    ? closes[closes.length - 2]
    : (typeof meta.chartPreviousClose === "number" ? meta.chartPreviousClose : lastPrice);

  if (typeof lastPrice !== "number" || !Number.isFinite(lastPrice)) return null;
  const chgPct = prevClose > 0 ? ((lastPrice / prevClose) - 1.0) * 100.0 : 0.0;
  const lastTs = timestamps.length ? timestamps[timestamps.length - 1] : null;
  const lastDate = lastTs ? new Date(lastTs * 1000).toISOString().slice(0, 10) : null;

  return {
    price: Number(lastPrice.toFixed(2)),
    prev_close: Number((prevClose || lastPrice).toFixed(2)),
    change_pct: Number(chgPct.toFixed(2)),
    last_date: lastDate,
  };
}

export async function GET(request) {
  try {
    const url = new URL(request.url);
    const rawParam = url.searchParams.get("tickers") || "";
    const requested = rawParam
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter((s) => s && SAFE_TICKER_RE.test(s))
      .slice(0, 30);

    const symbols = Array.from(new Set([...requested, ...BENCHMARKS]));
    const entries = await Promise.all(
      symbols.map(async (sym) => {
        try {
          const q = await fetchYahooQuote(sym);
          return q ? [sym, q] : null;
        } catch (err) {
          console.error(`[quotes] Failed for ${sym}:`, err?.message || err);
          return null;
        }
      })
    );

    const quotes = Object.fromEntries(entries.filter(Boolean));
    return Response.json(
      {
        quotes,
        fetched_at_utc: new Date().toISOString(),
      },
      {
        headers: {
          "Cache-Control": "public, s-maxage=30, stale-while-revalidate=60",
        },
      }
    );
  } catch (err) {
    console.error("[quotes] Handler error:", err);
    return Response.json({ error: "Quote fetch failed" }, { status: 500 });
  }
}
