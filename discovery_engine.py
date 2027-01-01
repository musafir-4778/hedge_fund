"""discovery_engine.py — Stage -1: Nifty 500 Deterministic Funnel + Indian Financial RSS Scout.

Builds the daily 5-ticker Committee Docket before NSE pre-open (08:30 AM IST)
using 0 LLM calls for technical/fundamental filtering and exactly 1 free Flash call
for catalytic news extraction.
"""

import json
import logging
from typing import List, Dict, Any, Optional
import feedparser
import pandas as pd
import yfinance as yf

from config import (
    NIFTY500_CSV_PATH,
    BENCHMARK_TICKER,
    VIX_TICKER,
    MAX_DAILY_DOCKET_SIZE,
    get_quick_think_llm,
    paced_llm_invoke,
    extract_text_content,
)
from data_tools import (
    normalize_ticker,
    compute_wilder_rsi,
    fetch_fundamental_metrics,
    fetch_point_in_time_market_news,
    get_yf_session,
    load_nifty50_ticker_set,
    is_circuit_or_blowoff,
    compute_completed_volume_ratio,
)

logger = logging.getLogger("wealth_agent_office.discovery")

RSS_FEEDS = [
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "https://www.moneycontrol.com/rss/marketreports.xml",
    "https://www.livemint.com/rss/markets",
]


def load_nifty500_tickers(sample_limit: Optional[int] = None) -> List[Dict[str, str]]:
    """Loads Nifty 500 universe from data/ind_nifty500list.csv."""
    try:
        df = pd.read_csv(NIFTY500_CSV_PATH)
        records = []
        for _, row in df.iterrows():
            sym = str(row["Symbol"]).strip()
            ind = str(row.get("Industry", "General")).strip()
            records.append({
                "symbol": sym,
                "ticker": f"{sym}.NS",
                "industry": ind
            })
        if sample_limit:
            records = records[:sample_limit]
        return records
    except Exception as e:
        logger.error(f"Failed to load Nifty 500 list from {NIFTY500_CSV_PATH}: {e}")
        # Core fallback universe
        default_syms = [
            ("RELIANCE", "Oil & Gas"), ("TCS", "Information Technology"), ("HDFCBANK", "Financial Services"),
            ("ICICIBANK", "Financial Services"), ("INFY", "Information Technology"), ("BHARTIARTL", "Telecommunication"),
            ("ITC", "Fast Moving Consumer Goods"), ("LT", "Construction"), ("TRENT", "Consumer Services"),
            ("BEL", "Capital Goods"), ("HAL", "Capital Goods"), ("TITAN", "Consumer Durables"),
            ("TATAMOTORS", "Automobile"), ("M&M", "Automobile"), ("SBIN", "Financial Services")
        ]
        return [{"symbol": s, "ticker": f"{s}.NS", "industry": ind} for s, ind in default_syms]


def _attach_ml_scores_and_sort(
    survivors: List[Dict[str, Any]],
    universe_frames: Dict[str, pd.DataFrame],
    nifty_series: pd.Series,
    vix_series: Optional[pd.Series] = None,
    sector_group_map: Optional[Dict[str, str]] = None,
    sector_series_map: Optional[Dict[str, pd.Series]] = None,
    global_series_map: Optional[Dict[str, pd.Series]] = None,
) -> List[Dict[str, Any]]:
    """Scores survivors with cross-stock peer spillover & Nifty/Sector/Global ML ensemble."""
    if not survivors:
        return survivors

    try:
        from ml_ranker import (
            add_peer_spillover_features,
            compute_auxiliary_factor_context,
            compute_benchmark_context_series,
            compute_ticker_feature_frame,
            compute_v3_batch_interstock_features,
            load_ml_artifacts,
            load_nse_sector_lookup,
            score_candidates,
        )

        if load_ml_artifacts() is None or nifty_series is None or nifty_series.empty:
            survivors.sort(key=lambda x: x["rank_score"], reverse=True)
            return survivors

        sec_lookup = dict(load_nse_sector_lookup())
        if sector_group_map:
            sec_lookup.update(sector_group_map)

        bench_ctx = compute_benchmark_context_series(nifty_series, vix_close=vix_series)
        aux_ctx = compute_auxiliary_factor_context(sector_series_map, global_series_map)
        feat_rows = []
        for sym, df_sym in universe_frames.items():
            f_row = compute_ticker_feature_frame(
                ticker=sym,
                df_ticker=df_sym,
                nifty_close=nifty_series,
                vix_close=vix_series,
                bench_ctx=bench_ctx,
                sector_group=sec_lookup.get(sym, "INFRA_CAPGOODS"),
                aux_ctx=aux_ctx,
                latest_only=True,
            )
            if not f_row.empty:
                feat_rows.append(f_row)

        if not feat_rows:
            survivors.sort(key=lambda x: x["rank_score"], reverse=True)
            return survivors

        # Align all feature rows to the latest common benchmark date so peer spillover & ranks compare peers
        feat_df = pd.concat(feat_rows, ignore_index=True)
        feat_df["date"] = feat_df["date"].max()
        feat_df = add_peer_spillover_features(feat_df)
        feat_df = compute_v3_batch_interstock_features(
            feat_df,
            universe_frames=universe_frames,
            nifty_close=nifty_series,
            global_series_map=global_series_map,
        )
        scored_df = score_candidates(feat_df)
        if scored_df is None or scored_df.empty:
            survivors.sort(key=lambda x: x["rank_score"], reverse=True)
            return survivors

        has_gnn = "graph_peer_score" in scored_df.columns
        prob_map = {
            row["ticker"]: (
                float(row["ml_win_prob"]),
                float(row["ml_rank_percentile"]),
                float(row["graph_peer_score"]) if has_gnn and pd.notna(row.get("graph_peer_score")) else None,
            )
            for _, row in scored_df.iterrows()
        }
        scored_any = False
        for cand in survivors:
            if cand["ticker"] in prob_map:
                prob, pct, gnn_s = prob_map[cand["ticker"]]
                cand["ml_win_prob"] = round(prob, 4)
                cand["ml_rank_percentile"] = round(pct, 4)
                if gnn_s is not None:
                    cand["graph_peer_score"] = round(gnn_s, 4)
                scored_any = True

        if scored_any:
            survivors.sort(
                key=lambda x: (x.get("ml_win_prob", -1.0), x.get("rank_score", 0.0)),
                reverse=True,
            )
            logger.info(
                f"[ML Ranker] Scored {len(prob_map)} universe stocks; ranked {len(survivors)} survivors by ml_win_prob."
            )
            return survivors
    except Exception as e:
        logger.warning(f"[ML Ranker] Screener integration fallback ({e}).")

    survivors.sort(key=lambda x: x["rank_score"], reverse=True)
    return survivors


def run_quant_screener(
    universe_limit: Optional[int] = None,
    horizon_mode: str = "SWING_5D",
    max_share_price_inr: Optional[float] = None,
    exclude_tickers: Optional[set] = None,
    max_picks: int = 5,
) -> List[Dict[str, Any]]:
    """Deterministic Quantitative Funnel + ML Ensemble Ranking (0 LLM calls), calibrated by horizon_mode.

    Modes:
    - "INTRADAY_O2C": Regime-Switch (Bull thrust -> Vol>=1.3x + >50SMA + RS21>0 + RSI<=70; Chop -> >200SMA + lowest RSI(2)<25)
    - "SWING_5D": Near 52W High (>=0.90) + >20SMA + RS21>0 + RSI<=72 (avoids late-cycle mega-cap Stage-2 tops)
    - "POSITIONAL_60D": Classic Minervini Stage-2 for Nifty 500 mid-caps blending 21d & 63d RS Alpha
    """
    logger.info(f"Running Stage -1: Quant + ML Screener (mode={horizon_mode})...")
    universe = load_nifty500_tickers(sample_limit=universe_limit)
    from ml_ranker import (
        GLOBAL_FACTOR_TICKERS,
        NSE_SECTOR_INDEX_TICKERS,
        V3_GLOBAL_FACTOR_TICKERS,
        map_industry_to_sector_group,
    )

    sector_idx_syms = list(dict.fromkeys(NSE_SECTOR_INDEX_TICKERS.values()))
    all_glob_syms = list(dict.fromkeys(GLOBAL_FACTOR_TICKERS + V3_GLOBAL_FACTOR_TICKERS))
    ticker_map = {item["ticker"]: item for item in universe}
    symbols_to_download = list(
        dict.fromkeys(list(ticker_map.keys()) + [BENCHMARK_TICKER, VIX_TICKER] + sector_idx_syms + all_glob_syms)
    )

    try:
        sess = get_yf_session()
        data = yf.download(
            symbols_to_download,
            period="1y",
            interval="1d",
            group_by="ticker",
            session=sess,
            threads=True,
            progress=False
        )
    except Exception as e:
        logger.error(f"yfinance bulk download failed: {e}")
        return []

    from backtest_simulation import compute_point_in_time_indicators

    # Extract Nifty 50 benchmark & India VIX close series
    try:
        nifty_series = data[BENCHMARK_TICKER]["Close"].dropna()
        nc = float(nifty_series.iloc[-1])
        n50 = float(nifty_series.rolling(50).mean().iloc[-1]) if len(nifty_series) >= 50 else nc
        nifty_ret_63 = (nc / float(nifty_series.iloc[-63])) - 1.0 if len(nifty_series) >= 63 else 0.0
    except Exception:
        nifty_series = pd.Series(dtype=float)
        nc, n50, nifty_ret_63 = 0.0, 0.0, 0.0

    try:
        vix_series = data[VIX_TICKER]["Close"].dropna() if VIX_TICKER in data else None
    except Exception:
        vix_series = None

    is_strong_bull = (nc > n50) and (nifty_ret_63 > 0.04)
    excluded = {str(x).strip().upper() for x in (exclude_tickers or set())}
    nifty50_set = load_nifty50_ticker_set()
    candidates = []
    valid_frames: Dict[str, pd.DataFrame] = {}

    for item in universe:
        sym = item["ticker"]
        if sym.upper() in excluded:
            continue
        try:
            if sym not in data:
                continue
            df = data[sym].dropna(how="all").copy()
            if df.empty or len(df) < 63:
                continue

            close = df["Close"].dropna()
            volume = df["Volume"].dropna()
            if len(close) < 63:
                continue

            latest_close = float(close.iloc[-1])
            if max_share_price_inr and latest_close > max_share_price_inr:
                continue

            # 1. Liquidity Filter: 20-day average turnover >= ₹10 Crores (1e8 INR)
            avg_daily_turnover_inr = float((volume.tail(20) * close.tail(20)).mean())
            if avg_daily_turnover_inr < 1e8:  # 10 Crores
                continue

            # Pre-filter true locked circuits / >=14% spikes and dead-volume stocks before filling slots
            valid_frames[sym] = df
            if is_circuit_or_blowoff(df, lookback=5):
                continue

            vol_ratio_clean, _ = compute_completed_volume_ratio(df)
            is_mega_liq = (sym in nifty50_set) or (avg_daily_turnover_inr >= 5e9)
            vol_floor = 0.40 if is_mega_liq else 0.70
            if 0.0 < vol_ratio_clean < vol_floor:
                continue

            ind = compute_point_in_time_indicators(df, nifty_series)
            turn_cr = avg_daily_turnover_inr / 1e7

            if horizon_mode == "INTRADAY_O2C":
                if is_strong_bull:
                    if not (latest_close > ind["sma_50"] and ind["volume_ratio"] >= 1.3 and ind["rs_alpha_21d"] > 0.0 and ind["rsi_14"] <= 70.0 and ind["return_5d"] <= 0.10):
                        continue
                    rank_score = round(ind["rs_alpha_21d"] + (0.12 if ind["volume_ratio"] >= 1.5 else 0.05), 4)
                else:
                    if not (latest_close > ind["sma_200"] and ind["rsi_2"] < 25.0):
                        continue
                    rank_score = round((25.0 - ind["rsi_2"]) / 25.0 + max(ind["rs_alpha_63d"], -0.10), 4)
            elif horizon_mode == "SWING_5D":
                if not (ind["dist_52w_high"] >= 0.90 and latest_close > ind["sma_20"] and ind["rs_alpha_21d"] > 0.0 and ind["rsi_14"] <= 72.0):
                    continue
                vol_bonus = 0.08 if ind["volume_ratio"] >= 1.2 else 0.0
                rank_score = round(0.60 * ind["rs_alpha_21d"] + 0.40 * (ind["dist_52w_high"] - 0.85) + vol_bonus, 4)
            else:
                if not (ind["stage2_uptrend"] and ind["rs_alpha_63d"] > 0.0 and ind["rsi_14"] <= 74.0):
                    continue
                rank_score = round(0.50 * ind["rs_alpha_21d"] + 0.50 * ind["rs_alpha_63d"] + (0.08 if ind["volume_ratio"] >= 1.2 else 0.0), 4)

            candidates.append({
                "ticker": sym,
                "symbol": item["symbol"],
                "industry": item.get("industry", "General"),
                "latest_close": round(latest_close, 2),
                "rs_alpha_63d": ind["rs_alpha_63d"],
                "rs_alpha_21d": ind["rs_alpha_21d"],
                "rsi_2": ind["rsi_2"],
                "rsi_14": ind["rsi_14"],
                "dist_52w_high": ind["dist_52w_high"],
                "rank_score": rank_score,
                "avg_turnover_cr": round(turn_cr, 2),
                "source": "QUANT_SCREENER"
            })

        except Exception as e:
            logger.debug(f"Screener check skipped for {sym}: {e}")
            continue

    # Rank survivors by ML win probability descending (with graceful deterministic fallback)
    sec_grp_map = {
        item["ticker"]: map_industry_to_sector_group(item.get("industry"))
        for item in universe
    }
    sec_series_map: Dict[str, pd.Series] = {}
    for s_sym in sector_idx_syms:
        try:
            if s_sym in data:
                sec_series_map[s_sym] = data[s_sym]["Close"].dropna()
        except Exception:
            pass
    glob_series_map: Dict[str, pd.Series] = {}
    for g_sym in all_glob_syms:
        try:
            if g_sym in data:
                glob_series_map[g_sym] = data[g_sym]["Close"].dropna()
        except Exception:
            pass

    candidates = _attach_ml_scores_and_sort(
        candidates,
        valid_frames,
        nifty_series,
        vix_series=vix_series,
        sector_group_map=sec_grp_map,
        sector_series_map=sec_series_map,
        global_series_map=glob_series_map,
    )
    top_technical_leaders = candidates[:40]

    # Run fundamental audits on top ranked technical/ML leaders until up to max_picks pass quality checks
    top_picks = []
    for cand in top_technical_leaders:
        sym = cand["ticker"]
        try:
            fund = fetch_fundamental_metrics(sym)
            sector = fund.get("sector", cand.get("industry", "General"))
            industry = fund.get("industry", "")
            is_fin = any(k in (sector or "").lower() or k in (industry or "").lower() for k in ["bank", "financial", "nbfc", "lending", "insurance"])
            earn_g = float(fund.get("earnings_growth", 0.0) or 0.0)

            if is_fin:
                if fund.get("roe", 0.0) < 0.12 or earn_g < -0.05:
                    continue
            else:
                is_def = (sector or "").lower() in ["healthcare", "pharmaceuticals", "pharma"] or "pharma" in (industry or "").lower() or "defense" in (industry or "").lower()
                strong_def_rs = is_def and float(cand.get("rs_alpha_63d", 0.0) or 0.0) >= 0.03 and float(fund.get("operating_cash_flow", 0.0) or 0.0) > 0.0
                if not strong_def_rs and earn_g < -0.20:
                    continue
                roe_pass = fund.get("roe", 0.0) >= 0.12
                debt_pass = fund.get("debt_to_equity", 0.0) <= 150.0  # 1.5x
                rev_pass = fund.get("revenue_growth", 0.0) >= -0.05
                ocf_pass = fund.get("operating_cash_flow", 0.0) > 0.0
                if not (roe_pass and debt_pass and rev_pass and ocf_pass):
                    continue

            cand["sector"] = sector
            top_picks.append(cand)
            if len(top_picks) >= max_picks:
                break
        except Exception as e:
            logger.debug(f"Fundamental check failed for {sym}: {e}")
            continue

    logger.info(f"Quant Screener selected top {len(top_picks)} candidates: {[c['ticker'] for c in top_picks]}")
    return top_picks


def run_catalyst_scout() -> List[Dict[str, Any]]:
    """Indian Market News & Catalyst Scout (1 gemini-2.5-flash call).

    Parses Indian financial RSS feeds and extracts up to 2 NSE tickers experiencing
    concrete operational catalysts. Validates each symbol via yfinance.
    """
    logger.info("Running Stage -1: Indian Financial RSS Catalyst Scout...")
    headlines = []
    for feed_url in RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:10]:
                title = getattr(entry, "title", "").strip()
                summary = getattr(entry, "summary", "").strip()
                if title:
                    headlines.append(f"- {title} : {summary[:150]}")
        except Exception as e:
            logger.warning(f"Error fetching RSS feed {feed_url}: {e}")

    if not headlines:
        logger.warning("No RSS headlines fetched from feeds.")
        return []

    combined_news = "\n".join(headlines[:25])
    prompt = f"""You are the Indian Financial Catalyst Scout for a Wealth Management Investment Office.
Analyze these live Indian market headlines:
\"\"\"
{combined_news}
\"\"\"

Identify up to 2 NSE-listed Indian companies that have CONCRETE positive catalysts:
- Major PSU/defence/infrastructure order win
- PLI scheme approval or capex expansion
- Strong quarterly results beat
- Value-unlocking demerger or acquisition

Respond ONLY in valid raw JSON format matching this exact schema (no markdown fences, no extra text):
[
  {{
    "symbol": "NSE_SYMBOL_WITHOUT_SUFFIX",
    "catalyst": "Brief 1-sentence description of the catalyst"
  }}
]
If none qualify, return []."""

    try:
        llm = get_quick_think_llm(temperature=0.1)
        response = paced_llm_invoke(llm, prompt)
        text = extract_text_content(response)

        # Parse JSON
        text_clean = text.strip()
        if text_clean.startswith("```"):
            lines = text_clean.splitlines()
            text_clean = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        parsed = json.loads(text_clean)

        verified_catalysts = []
        for item in parsed[:2]:
            raw_sym = item.get("symbol", "").strip().upper()
            if not raw_sym:
                continue
            ticker = normalize_ticker(raw_sym)
            # Validate ticker with fast_info
            try:
                tk = yf.Ticker(ticker, session=get_yf_session())
                fi = tk.fast_info
                last_price = getattr(fi, "last_price", None)
                if last_price and last_price > 0:
                    fund = fetch_fundamental_metrics(ticker)
                    verified_catalysts.append({
                        "ticker": ticker,
                        "symbol": raw_sym,
                        "sector": fund.get("sector", "Industrials"),
                        "latest_close": round(float(last_price), 2),
                        "rs_alpha_63d": 0.05,
                        "catalyst_note": item.get("catalyst", ""),
                        "source": "CATALYST_SCOUT"
                    })
            except Exception as e:
                logger.debug(f"Catalyst ticker validation failed for {ticker}: {e}")

        logger.info(f"Catalyst Scout identified {len(verified_catalysts)} candidates: {[c['ticker'] for c in verified_catalysts]}")
        return verified_catalysts
    except Exception as e:
        logger.warning(f"Catalyst scout LLM parsing failed: {e}")
        return []


def fetch_nse_bulk_block_deals(
    session: Optional[Any] = None,
    timeout_sec: float = 8.0,
) -> Dict[str, Dict[str, Any]]:
    """Fetches NSE daily Bulk & Block Deals and tags institutional BUY disclosures per ticker."""
    import requests

    url_home = "https://www.nseindia.com"
    url_deals = "https://www.nseindia.com/api/snapshot-capital-market-largedeal"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.nseindia.com/market-data/bulk-block-deals",
    }
    try:
        sess = session or requests.Session()
        sess.headers.update(headers)
        if session is None:
            sess.get(url_home, timeout=timeout_sec)
        resp = sess.get(url_deals, timeout=timeout_sec)
        if getattr(resp, "status_code", 0) != 200:
            return {}
        payload = resp.json() or {}
    except Exception as e:
        logger.debug(f"[Catalyst Feed] NSE bulk/block deals unavailable: {e}")
        return {}

    out: Dict[str, Dict[str, Any]] = {}
    for bucket_key, label in (("BULK_DEALS_DATA", "BULK"), ("BLOCK_DEALS_DATA", "BLOCK")):
        for row in payload.get(bucket_key) or []:
            sym = str(row.get("symbol") or "").strip().upper()
            side = str(row.get("buySell") or "").strip().upper()
            if not sym or side != "BUY":
                continue
            tk = normalize_ticker(sym)
            client = str(row.get("clientName") or "Institutional").strip()[:40]
            qty = row.get("qty") or ""
            price = row.get("watp") or ""
            summary = f"{label} BUY by {client} ({qty} sh @ ₹{price})"
            entry = out.setdefault(tk, {"institutional_bulk_buy": True, "deals": []})
            entry["deals"].append(summary)

    for tk, info in out.items():
        info["bulk_deal_summary"] = "; ".join(info["deals"][:2])
        info.pop("deals", None)
    return out


def fetch_earnings_blackout_days(
    ticker: str,
    today_date: Optional[Any] = None,
) -> Optional[int]:
    """Returns days until next scheduled earnings date (None if unavailable or past)."""
    from datetime import date as _date, datetime as _dt
    import pytz
    from config import TIMEZONE
    from data_tools import run_with_timeout

    tk_norm = normalize_ticker(ticker)
    if tk_norm.startswith(("TEST_", "MOCK_")):
        return None
    ref_d = today_date or _dt.now(pytz.timezone(TIMEZONE)).date()
    if isinstance(ref_d, _dt):
        ref_d = ref_d.date()

    def _get_cal():
        return yf.Ticker(tk_norm, session=get_yf_session()).calendar

    cal = run_with_timeout(_get_cal, timeout_sec=4.0, default=None)
    if cal is None:
        return None

    dates_found = []
    try:
        if isinstance(cal, dict):
            raw_ed = cal.get("Earnings Date") or []
            if not isinstance(raw_ed, (list, tuple)):
                raw_ed = [raw_ed]
            dates_found.extend(raw_ed)
        elif hasattr(cal, "loc") and "Earnings Date" in getattr(cal, "index", []):
            vals = cal.loc["Earnings Date"]
            dates_found.extend(vals.tolist() if hasattr(vals, "tolist") else [vals])
    except Exception:
        return None

    future_days = []
    for item in dates_found:
        try:
            d_val = item.date() if hasattr(item, "date") else _date.fromisoformat(str(item)[:10])
            diff = (d_val - ref_d).days
            if diff >= 0:
                future_days.append(diff)
        except Exception:
            continue
    return int(min(future_days)) if future_days else None


def get_daily_docket(
    universe_limit: Optional[int] = None,
    horizon_mode: str = "SWING_5D",
    max_share_price_inr: Optional[float] = None,
    exclude_tickers: Optional[set] = None,
    docket_size: int = MAX_DAILY_DOCKET_SIZE,
) -> List[Dict[str, Any]]:
    """Builds the final Committee Docket for the trading day.

    Combines Quant Screener picks + Catalyst Scout picks, skipping already-vetoed tickers
    and respecting share-price granularity caps, earnings blackouts & Rule Book pre-filters.
    """
    excluded = {str(x).strip().upper() for x in (exclude_tickers or set())}
    quant_picks = run_quant_screener(
        universe_limit=universe_limit,
        horizon_mode=horizon_mode,
        max_share_price_inr=max_share_price_inr,
        exclude_tickers=excluded,
        max_picks=docket_size,
    )
    scout_picks = run_catalyst_scout()

    docket = []
    seen_tickers = set(excluded)

    for p in quant_picks:
        if p["ticker"].upper() not in seen_tickers and len(docket) < docket_size:
            docket.append(p)
            seen_tickers.add(p["ticker"].upper())

    for p in scout_picks:
        tk_up = p["ticker"].upper()
        if tk_up in seen_tickers:
            continue
        if max_share_price_inr and float(p.get("latest_close", 0.0) or 0.0) > max_share_price_inr:
            continue
        if len(docket) < docket_size:
            docket.append(p)
            seen_tickers.add(tk_up)

    bulk_map = fetch_nse_bulk_block_deals()
    filtered_docket = []
    for d in docket:
        b_info = bulk_map.get(d["ticker"], {})
        d["institutional_bulk_buy"] = bool(b_info.get("institutional_bulk_buy", False))
        d["bulk_deal_summary"] = str(b_info.get("bulk_deal_summary", ""))
        eb = fetch_earnings_blackout_days(d["ticker"])
        d["earnings_blackout_days"] = eb
        max_blackout = 2 if horizon_mode == "SWING_5D" else 3
        if eb is not None and 0 <= float(eb) <= max_blackout:
            logger.info(f"[Docket] Skipped {d['ticker']} ({horizon_mode}) due to earnings blackout ({eb}d <= {max_blackout}d).")
            continue
        filtered_docket.append(d)

    logger.info(f"Final Daily Committee Docket ({len(filtered_docket)} tickers): {[d['ticker'] for d in filtered_docket]}")
    return filtered_docket


def run_point_in_time_docket(
    as_of_date: str,
    current_dt: pd.Timestamp,
    data_by_ticker: Dict[str, pd.DataFrame],
    nifty_pit: pd.DataFrame,
    universe_items: List[Dict[str, str]],
    active_positions: set,
    regime: str,
    use_llm_catalyst: bool = True,
    max_docket_size: int = 5,
    horizon_mode: str = "SWING_5D",
    nifty_trend_63d: float = 0.0,
    max_share_price_inr: Optional[float] = None,
) -> Dict[str, Any]:
    """Full Stage -1 Point-in-Time Stock Picking + News Catalyst Scout strictly up to date T.

    1. Quantitative Funnel calibrated by horizon_mode:
       - "INTRADAY_O2C": Regime-Switch (Bull thrust -> Vol>=1.3x + >50SMA + RS21>0 + RSI<=70; Chop -> >200SMA + lowest RSI(2)<25)
       - "SWING_5D": Near 52W High (>=0.90) + >20SMA + RS21>0 + RSI<=72
       - "POSITIONAL_60D": Classic Stage-2 uptrend (blends 21d & 63d RS Alpha)
    2. Point-in-Time Market News & Catalyst Scout strictly <= as_of_date.
    """
    from backtest_simulation import compute_point_in_time_indicators

    nifty_close_series = nifty_pit["Close"].dropna()
    n_close = float(nifty_close_series.iloc[-1]) if not nifty_close_series.empty else 0.0
    n_sma50 = float(nifty_close_series.rolling(50).mean().iloc[-1]) if len(nifty_close_series) >= 50 else n_close
    is_strong_bull = (n_close > n_sma50) and (nifty_trend_63d > 0.04)
    is_recovery = regime in ["EARLY_RECOVERY_PIVOT", "CHOPPY_ROTATION"]

    tech_candidates = []
    pit_valid_frames: Dict[str, pd.DataFrame] = {}
    for item in universe_items:
        sym = item["ticker"]
        if sym in active_positions:
            continue
        hist_df = data_by_ticker.get(sym)
        if hist_df is None:
            continue
        pit_df = hist_df.loc[:current_dt]
        if len(pit_df) < 63:
            continue

        try:
            close = pit_df["Close"].dropna()
            volume = pit_df["Volume"].dropna()
            if len(close) < 63 or len(volume) < 20:
                continue

            avg_turnover_inr = float((volume.tail(20) * close.tail(20)).mean())
            if avg_turnover_inr < 1e8:  # Rs 10 Crores minimum daily liquidity
                continue

            pit_valid_frames[sym] = pit_df
            ind = compute_point_in_time_indicators(pit_df, nifty_close_series)
            if max_share_price_inr and ind["latest_close"] > max_share_price_inr:
                continue

            vol_ratio = ind["volume_ratio"]
            rsi_val = ind["rsi_14"]
            turn_cr = avg_turnover_inr / 1e7

            if horizon_mode == "INTRADAY_O2C":
                if is_strong_bull:
                    if not (ind["latest_close"] > ind["sma_50"] and vol_ratio >= 1.3 and ind["rs_alpha_21d"] > 0.0 and rsi_val <= 70.0 and ind["return_5d"] <= 0.10):
                        continue
                    rank_score = round(ind["rs_alpha_21d"] + (0.12 if vol_ratio >= 1.5 else 0.05), 4)
                else:
                    if not (ind["latest_close"] > ind["sma_200"] and ind["rsi_2"] < 25.0):
                        continue
                    rank_score = round((25.0 - ind["rsi_2"]) / 25.0 + max(ind["rs_alpha_63d"], -0.10), 4)
            elif horizon_mode == "SWING_5D":
                if not (ind["dist_52w_high"] >= 0.90 and ind["latest_close"] > ind["sma_20"] and ind["rs_alpha_21d"] > 0.0 and rsi_val <= 72.0):
                    continue
                vol_bonus = 0.08 if vol_ratio >= 1.2 else 0.0
                rank_score = round(0.60 * ind["rs_alpha_21d"] + 0.40 * (ind["dist_52w_high"] - 0.85) + vol_bonus, 4)
            else:
                stage2_ok = ind["stage2_uptrend"]
                recovery_ok = is_recovery and (ind["rs_alpha_63d"] > 0.03) and (ind["latest_close"] > ind["sma_50"])
                if not stage2_ok and not recovery_ok:
                    continue
                if ind["rs_alpha_63d"] <= 0.0:
                    continue
                if vol_ratio < 0.80 and ind["rs_alpha_63d"] < 0.15:
                    continue
                if rsi_val > 74.0:
                    continue
                vol_bonus = 0.12 if vol_ratio >= 1.2 else (0.05 if vol_ratio >= 1.0 else -0.05)
                rsi_bonus = 0.10 if (48.0 <= rsi_val <= 68.0) else (-0.08 if rsi_val > 72.0 else 0.0)
                liq_bonus = 0.08 if turn_cr >= 100.0 else (0.04 if turn_cr >= 50.0 else 0.0)
                sma20_dist = (ind["latest_close"] / max(ind["sma_20"], 1.0)) - 1.0
                fresh_bonus = 0.08 if (0.0 < sma20_dist <= 0.08) else 0.0
                rank_score = round(0.50 * ind["rs_alpha_21d"] + 0.50 * ind["rs_alpha_63d"] + vol_bonus + rsi_bonus + liq_bonus + fresh_bonus, 4)

            tech_candidates.append({
                "ticker": sym,
                "symbol": item.get("symbol", sym.replace(".NS", "")),
                "sector": item.get("industry", "General"),
                "indicators": ind,
                "latest_close": ind["latest_close"],
                "rs_alpha_63d": ind["rs_alpha_63d"],
                "rank_score": rank_score,
                "avg_turnover_cr": round(turn_cr, 2),
                "source": "QUANT_SCREENER",
                "catalyst_note": "",
            })
        except Exception:
            continue

    from ml_ranker import map_industry_to_sector_group
    pit_sec_map = {
        item["ticker"]: map_industry_to_sector_group(item.get("industry"))
        for item in universe_items
    }
    tech_candidates = _attach_ml_scores_and_sort(
        tech_candidates,
        pit_valid_frames,
        nifty_close_series,
        sector_group_map=pit_sec_map,
    )

    # Fundamental Quality Audit on top 18 technical leaders until 5 pass
    quant_picks = []
    for cand in tech_candidates[:18]:
        sym = cand["ticker"]
        try:
            fund = fetch_fundamental_metrics(sym)
            sec = fund.get("sector", cand["sector"])
            is_fin = any(k in (sec or "").lower() for k in ["bank", "financial", "nbfc", "insurance"])
            if is_fin:
                if fund.get("roe", 0.0) < 0.12 or fund.get("earnings_growth", 0.0) < -0.05:
                    continue
            else:
                if fund.get("roe", 0.0) < 0.12 or fund.get("debt_to_equity", 0.0) > 150.0 or fund.get("operating_cash_flow", 0.0) <= 0:
                    continue
            cand["sector"] = sec
            cand["fundamentals"] = fund
            quant_picks.append(cand)
            if len(quant_picks) >= 5:
                break
        except Exception:
            # Keep candidate if fundamental network check times out; committee will audit
            quant_picks.append(cand)
            if len(quant_picks) >= 5:
                break

    # Point-in-Time Market News & Catalyst Scout
    market_headlines = fetch_point_in_time_market_news(as_of_date, lookback_days=3) if use_llm_catalyst else []
    catalyst_picks = []
    if use_llm_catalyst and market_headlines:
        combined = "\n".join(market_headlines[:18])
        prompt = f"""You are the Indian Financial Catalyst Scout for a Wealth Management Investment Office on {as_of_date}.
Analyze these dated Indian market headlines (strictly up to {as_of_date}):
\"\"\"
{combined}
\"\"\"

Identify up to 2 NSE-listed Indian companies mentioned with CONCRETE positive catalysts (order wins, earnings beat, capex/PLI approval, rating upgrade, or strong institutional momentum).
Respond ONLY in valid raw JSON array (no markdown fences):
[
  {{"symbol": "NSE_SYMBOL_WITHOUT_SUFFIX", "catalyst": "Brief 1-sentence catalyst summary"}}
]
If none qualify, return []."""
        try:
            llm = get_quick_think_llm(temperature=0.1)
            response = paced_llm_invoke(llm, prompt)
            txt = extract_text_content(response).strip()
            if txt.startswith("```"):
                lines = txt.splitlines()
                txt = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
            parsed = json.loads(txt)
            for item in (parsed or [])[:2]:
                raw_sym = str(item.get("symbol", "")).strip().upper()
                if not raw_sym:
                    continue
                t_norm = normalize_ticker(raw_sym)
                if t_norm in active_positions or t_norm not in data_by_ticker:
                    continue
                pit_df = data_by_ticker[t_norm].loc[:current_dt]
                if len(pit_df) < 63:
                    continue
                ind = compute_point_in_time_indicators(pit_df, nifty_close_series)
                fund = fetch_fundamental_metrics(t_norm)
                catalyst_picks.append({
                    "ticker": t_norm,
                    "symbol": raw_sym,
                    "sector": fund.get("sector", "Industrials"),
                    "indicators": ind,
                    "fundamentals": fund,
                    "latest_close": ind["latest_close"],
                    "rs_alpha_63d": ind["rs_alpha_63d"],
                    "avg_turnover_cr": round(float((pit_df["Volume"].tail(20) * pit_df["Close"].tail(20)).mean()) / 1e7, 2),
                    "source": "CATALYST_SCOUT",
                    "catalyst_note": item.get("catalyst", ""),
                })
        except Exception as e:
            logger.debug(f"PIT Catalyst scout skipped/failed on {as_of_date}: {e}")

    # Combine into final Docket (max_docket_size)
    docket = []
    seen = set()
    for p in quant_picks + catalyst_picks:
        if p["ticker"] not in seen and len(docket) < max_docket_size:
            docket.append(p)
            seen.add(p["ticker"])

    return {
        "docket": docket,
        "quant_count": len(tech_candidates),
        "quant_picks": quant_picks,
        "catalyst_picks": catalyst_picks,
        "market_headlines": market_headlines,
    }

