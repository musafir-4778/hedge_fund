"""analytics.py — Daily NAV Tracking, Alpha/Beta vs Nifty 50, Sharpe Ratio & Scorecard Report.

Calculates rupee NAV history, annualized Sharpe, Max Drawdown, and Alpha against
Nifty 50 (^NSEI) and Nifty 500 (^CRSLDX).
"""

import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import yfinance as yf

from config import (
    BENCHMARK_TICKER,
    BROAD_BENCHMARK_TICKER,
    VIX_TICKER,
    INITIAL_CAPITAL_INR,
)
from database import (
    get_portfolio_account,
    get_all_positions,
    get_nav_history,
    log_daily_nav,
    get_agent_scorecard,
    get_trade_logs,
    get_top_actionable_rules,
    get_ist_now,
)

logger = logging.getLogger("wealth_agent_office.analytics")


def _fetch_yahoo_chart_last_close(symbol: str) -> Optional[float]:
    """Direct Yahoo v8 chart JSON fallback when yfinance crumb/DNS fails."""
    import json
    import urllib.parse
    import urllib.request
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?range=5d&interval=1d"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; WealthAgentOffice/2.0)", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        res = (payload.get("chart") or {}).get("result") or []
        if not res:
            return None
        closes = [c for c in ((res[0].get("indicators") or {}).get("quote") or [{}])[0].get("close", []) if c is not None]
        if closes:
            return float(closes[-1])
        meta_p = (res[0].get("meta") or {}).get("regularMarketPrice")
        return float(meta_p) if meta_p is not None else None
    except Exception as e:
        logger.warning(f"Yahoo chart fallback failed for {symbol}: {e}")
        return None


def _is_dummy_benchmark_row(row: Dict[str, Any]) -> bool:
    """Detects legacy hardcoded 24000.0 / 22000.0 fallback rows."""
    n50 = float(row.get("nifty50_close") or 0.0)
    n500 = float(row.get("nifty500_close") or 0.0)
    return n50 <= 0.0 or (abs(n50 - 24000.0) < 1e-6 and abs(n500 - 22000.0) < 1e-6)


def record_daily_nav() -> Dict[str, Any]:
    """Records end-of-day portfolio NAV, active positions, and real benchmark closes (no dummy fallbacks)."""
    acc = get_portfolio_account()
    cash = acc["cash"]
    liquid_bal = float(acc.get("liquid_fund_balance", 0.0) or 0.0)
    positions = get_all_positions()

    invested_value = 0.0
    for p in positions:
        ticker = p["ticker"]
        try:
            tk = yf.Ticker(ticker)
            last_price = tk.fast_info.last_price or p["avg_price"]
        except Exception:
            last_price = _fetch_yahoo_chart_last_close(ticker) or p["avg_price"]
        invested_value += p["qty"] * float(last_price)

    total_nav = cash + liquid_bal + invested_value
    trade_date = get_ist_now()[:10]

    # Fetch benchmarks (never substitute fake 24000/22000 constants)
    from data_tools import get_yf_session
    nifty_close: Optional[float] = None
    nifty500_close: Optional[float] = None
    india_vix: Optional[float] = None
    try:
        sess = get_yf_session()
        data = yf.download(
            [BENCHMARK_TICKER, BROAD_BENCHMARK_TICKER, VIX_TICKER],
            period="5d",
            interval="1d",
            group_by="ticker",
            session=sess,
            progress=False
        )
        lvl0 = set(data.columns.get_level_values(0)) if isinstance(data.columns, pd.MultiIndex) else set()
        if BENCHMARK_TICKER in lvl0 and not data[BENCHMARK_TICKER]["Close"].dropna().empty:
            nifty_close = float(data[BENCHMARK_TICKER]["Close"].dropna().iloc[-1])
        if BROAD_BENCHMARK_TICKER in lvl0 and not data[BROAD_BENCHMARK_TICKER]["Close"].dropna().empty:
            nifty500_close = float(data[BROAD_BENCHMARK_TICKER]["Close"].dropna().iloc[-1])
        if VIX_TICKER in lvl0 and not data[VIX_TICKER]["Close"].dropna().empty:
            india_vix = float(data[VIX_TICKER]["Close"].dropna().iloc[-1])
    except Exception as e:
        logger.warning(f"yfinance benchmark fetch failed ({e}); trying direct Yahoo chart API.")

    if nifty_close is None:
        nifty_close = _fetch_yahoo_chart_last_close(BENCHMARK_TICKER)
    if nifty500_close is None:
        nifty500_close = _fetch_yahoo_chart_last_close(BROAD_BENCHMARK_TICKER)
    if india_vix is None:
        india_vix = _fetch_yahoo_chart_last_close(VIX_TICKER)

    # Carry forward last REAL benchmark close if an individual feed failed
    prior_real = [r for r in get_nav_history(limit=30) if not _is_dummy_benchmark_row(r)]
    if prior_real:
        last_real = prior_real[-1]
        if nifty_close is None:
            nifty_close = float(last_real["nifty50_close"])
            logger.warning(f"Carried forward last real Nifty 50 close: {nifty_close:.2f}")
        if nifty500_close is None:
            nifty500_close = float(last_real["nifty500_close"])
        if india_vix is None:
            india_vix = float(last_real["india_vix"])

    if nifty_close is None or nifty500_close is None or india_vix is None:
        logger.error("[Daily NAV] Refusing to log synthetic benchmark closes; skipping NAV row until feed recovers.")
        return {
            "trade_date": trade_date,
            "total_nav": total_nav,
            "cash": cash,
            "invested_value": invested_value,
            "nifty50_close": nifty_close,
            "india_vix": india_vix,
            "skipped": True,
        }

    log_daily_nav(
        trade_date=trade_date,
        total_nav=total_nav,
        cash=cash,
        invested_value=invested_value,
        nifty50_close=nifty_close,
        nifty500_close=nifty500_close,
        india_vix=india_vix,
        active_positions_count=len(positions)
    )

    logger.info(
        f"[Daily NAV] Logged {trade_date}: Total NAV ₹{total_nav:,.2f} "
        f"(Cash ₹{cash:,.2f}, Invested ₹{invested_value:,.2f}) | Nifty 50: {nifty_close:,.2f}"
    )

    return {
        "trade_date": trade_date,
        "total_nav": total_nav,
        "cash": cash,
        "invested_value": invested_value,
        "nifty50_close": nifty_close,
        "india_vix": india_vix
    }


def compute_performance_metrics() -> Dict[str, Any]:
    """Calculates cumulative Excess Return, period-prorated Jensen's Alpha, Beta, Sharpe Ratio, and Max Drawdown."""
    acc = get_portfolio_account()
    positions = get_all_positions()

    init_cap = float(acc.get("initial_capital") or INITIAL_CAPITAL_INR or 1.0)
    liquid_bal = float(acc.get("liquid_fund_balance", 0.0) or 0.0)
    invested_value = sum(p["qty"] * p["avg_price"] for p in positions)
    current_nav = acc["cash"] + liquid_bal + invested_value
    total_return_pct = round(((current_nav - init_cap) / init_cap) * 100.0, 2)

    raw_history = get_nav_history(limit=252)
    history = [r for r in raw_history if not _is_dummy_benchmark_row(r)]
    if len(history) < 2:
        return {
            "current_nav": round(current_nav, 2),
            "cash": round(acc["cash"], 2),
            "invested_value": round(invested_value, 2),
            "total_return_pct": total_return_pct,
            "excess_return_pct": 0.0,
            "alpha": 0.0,
            "beta": 1.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "history_days": len(history)
        }

    df = pd.DataFrame(history)
    df["port_ret"] = df["total_nav"].pct_change()
    df["nifty_ret"] = df["nifty50_close"].pct_change()
    clean = df.dropna()

    if len(clean) < 2:
        return {
            "current_nav": round(current_nav, 2),
            "cash": round(acc["cash"], 2),
            "invested_value": round(invested_value, 2),
            "total_return_pct": total_return_pct,
            "excess_return_pct": 0.0,
            "alpha": 0.0,
            "beta": 1.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "history_days": len(history)
        }

    # Annualized Sharpe (Assumes 6.5% Indian risk-free rate)
    daily_rf = 0.065 / 252.0
    excess_ret = clean["port_ret"] - daily_rf
    mean_excess = excess_ret.mean()
    std_excess = excess_ret.std()
    sharpe = round(float((mean_excess / std_excess) * np.sqrt(252.0)), 2) if std_excess > 0 else 0.0

    # Beta vs Nifty 50
    cov = np.cov(clean["port_ret"], clean["nifty_ret"])[0][1]
    var_nifty = np.var(clean["nifty_ret"])
    beta = round(float(cov / var_nifty), 2) if var_nifty > 0 else 1.0

    # Period-prorated Jensen's Alpha (prevents subtracting a full year 6.5% RF from a 5-day window!)
    n_sessions = max(len(df) - 1, 1)
    period_rf = 0.065 * (n_sessions / 252.0)
    port_cum_ret = (df["total_nav"].iloc[-1] / df["total_nav"].iloc[0]) - 1.0
    nifty_cum_ret = (df["nifty50_close"].iloc[-1] / df["nifty50_close"].iloc[0]) - 1.0
    excess_return_pct = round(float((port_cum_ret - nifty_cum_ret) * 100.0), 2)
    alpha = round(float((port_cum_ret - (period_rf + beta * (nifty_cum_ret - period_rf))) * 100.0), 2)

    # Max Drawdown
    nav_series = df["total_nav"]
    rolling_max = nav_series.cummax()
    drawdowns = (nav_series - rolling_max) / rolling_max
    max_dd = round(float(drawdowns.min()) * 100.0, 2)

    return {
        "current_nav": round(current_nav, 2),
        "cash": round(acc["cash"], 2),
        "invested_value": round(invested_value, 2),
        "total_return_pct": total_return_pct,
        "excess_return_pct": excess_return_pct,
        "alpha": alpha,
        "beta": beta,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_dd,
        "history_days": len(history)
    }


def generate_scorecard_report():
    """Renders interactive executive scorecard report."""
    metrics = compute_performance_metrics()
    positions = get_all_positions()
    trades = get_trade_logs(limit=10)
    scorecard = get_agent_scorecard()
    lessons = get_top_actionable_rules(limit=5)

    try:
        from ui import display_rich_scorecard
        display_rich_scorecard(metrics, positions, trades, scorecard, lessons)
        return
    except Exception as e:
        logger.debug(f"Rich UI fallback: {e}")

    print("=" * 80)
    print("  WEALTH MANAGEMENT INVESTMENT OFFICE (NSE/BSE) — EXECUTIVE SCORECARD")
    print("=" * 80)
    print(f" Portfolio Total NAV:  ₹{metrics['current_nav']:>14,.2f}  |  Initial Capital:  ₹{INITIAL_CAPITAL_INR:>14,.2f}")
    print(f" Available Cash:       ₹{metrics['cash']:>14,.2f}  |  Total Return:     {metrics['total_return_pct']:>13.2f}%")
    print(f" Invested Value:       ₹{metrics['invested_value']:>14,.2f}  |  Max Drawdown:     {metrics['max_drawdown_pct']:>13.2f}%")
    print(f" Alpha vs Nifty 50:    {metrics['alpha']:>14.2f}%  |  Beta vs Nifty 50: {metrics['beta']:>14.2f}")
    print(f" Sharpe Ratio (6.5%):  {metrics['sharpe_ratio']:>14.2f}  |  History Sessions: {metrics['history_days']:>14}")
    print("-" * 80)

    print("\n[ACTIVE PORTFOLIO POSITIONS]")
    if positions:
        header = f"{'Ticker':<12} {'Sector':<20} {'Qty':<6} {'Avg Price':<11} {'Stop Loss':<11} {'Target':<11}"
        print(header)
        print("-" * len(header))
        for p in positions:
            print(f"{p['ticker']:<12} {p['sector']:<20} {p['qty']:<6} ₹{p['avg_price']:<10.2f} ₹{p['stop_loss']:<10.2f} ₹{p['target_price']:<10.2f}")
    else:
        print("No active open positions. (100% Cash)")

    print("\n[ROLLING 30-TRADE AGENT ACCURACY SCORECARD]")
    header_agent = f"{'Agent / Committee Role':<25} {'Accuracy %':<12} {'Accurate':<10} {'Failed':<10}"
    print(header_agent)
    print("-" * len(header_agent))
    for agent, d in scorecard.items():
        print(f"{agent:<25} {d['accuracy_pct']:>8.1f}%   {d['accurate']:<10} {d['failed']:<10}")

    print("\n[RECENT EXECUTED TRADES]")
    if trades:
        header_trades = f"{'Timestamp':<20} {'Ticker':<12} {'Action':<6} {'Qty':<6} {'Price':<10} {'PnL (INR)':<12} {'Reason':<15}"
        print(header_trades)
        print("-" * len(header_trades))
        for t in trades[:8]:
            pnl_str = f"₹{t['realized_pnl']:,.2f}" if t['action'] == 'SELL' else "-"
            reason_str = str(t['exit_reason'] or "")
            ts = t['timestamp'][:19]
            print(f"{ts:<20} {t['ticker']:<12} {t['action']:<6} {t['qty']:<6} ₹{t['execution_price']:<9.2f} {pnl_str:<12} {reason_str:<15}")
    else:
        print("No trade executions recorded yet.")

    print("=" * 80)

