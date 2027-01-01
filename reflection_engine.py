"""reflection_engine.py — Post-Mortem Reflection Pipeline & Root-Cause Attribution.

Audits closed trades using gemini-2.5-pro (with Flash fallback), reconstructs
price excursion (MFE/MAE), updates rolling 30-trade agent accuracy, and records
actionable guardrail rules for SQLite prompt injection.
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import yfinance as yf
from tax_engine import parse_datetime

from config import (
    BENCHMARK_TICKER,
    get_deep_think_llm,
    paced_llm_invoke,
    GOOGLE_API_KEY,
)
from data_tools import get_yf_session, get_market_regime
from database import (
    get_open_thesis_snapshot,
    close_thesis_snapshot,
    save_trade_post_mortem,
    get_db_connection,
    record_rule_injection_outcome,
    get_unaudited_vetoes,
    mark_veto_audited,
    get_portfolio_account,
    get_all_positions,
    get_ist_now,
)
from state import TradePostMortem

logger = logging.getLogger("wealth_agent_office.reflection")


def _is_mock_mode() -> bool:
    return not bool(GOOGLE_API_KEY)


def _flatten_ohlcv_df(df):
    """Flattens yfinance MultiIndex columns (Price, Ticker) cleanly into single-level OHLCV columns."""
    import pandas as pd
    if df is not None and not df.empty and isinstance(df.columns, pd.MultiIndex):
        out = df.copy()
        out.columns = out.columns.get_level_values(0)
        return out
    return df


def calculate_excursions(ticker: str, opened_at_str: str, closed_at_str: Optional[str], entry_price: float):
    """Computes Max Favorable Excursion (MFE) and Max Adverse Excursion (MAE) in percent."""
    if ticker.startswith("MOCK_") or ticker.startswith("TEST_"):
        return 0.0, 0.0
    try:
        opened_dt = parse_datetime(opened_at_str)
        start_date = opened_dt.strftime("%Y-%m-%d")
        closed_dt = parse_datetime(closed_at_str) if closed_at_str else datetime.now()
        end_date = (closed_dt + timedelta(days=1)).strftime("%Y-%m-%d")
        df = _flatten_ohlcv_df(
            yf.download(ticker, start=start_date, end=end_date, interval="1d", session=get_yf_session(), progress=False)
        )
        if df is None or df.empty or "High" not in df:
            return 0.0, 0.0

        highest = float(df["High"].max())
        lowest = float(df["Low"].min())
        mfe_pct = round(((highest - entry_price) / entry_price) * 100.0, 2)
        mae_pct = round(((lowest - entry_price) / entry_price) * 100.0, 2)
        return mfe_pct, mae_pct
    except Exception as e:
        logger.debug(f"Excursion calculation failed for {ticker}: {e}")
        return 0.0, 0.0


def run_post_mortem_audit(
    position: Dict[str, Any],
    exit_price: float,
    exit_reason: str,
    realized_pnl: float,
    closed_at: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Runs post-mortem self-reflection upon trade exit."""
    ticker = position["ticker"]
    snapshot_id = position["snapshot_id"]
    avg_price = position["avg_price"]
    opened_at = position["opened_at"]

    logger.info(f"[Post-Mortem] Starting reflection audit for closed trade {ticker}...")

    # Fetch thesis snapshot
    snapshot = None
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM thesis_snapshots WHERE id = ?;", (snapshot_id,)).fetchone()
        if row:
            snapshot = dict(row)

    if not snapshot:
        snapshot = get_open_thesis_snapshot(ticker)

    if not snapshot:
        logger.warning(f"[Post-Mortem] No thesis snapshot found for {ticker} (id={snapshot_id}); auditing from position context.")
        snapshot = {
            "id": 0,
            "indicators_json": json.dumps(position.get("indicators") or {}),
            "technical_report": "Unavailable (direct execution).",
            "fundamental_report": "Unavailable.",
            "news_macro_report": "Unavailable.",
            "debate_summary": "Unavailable.",
            "pm_rationale": f"Position entered @ ₹{avg_price:,.2f}.",
        }
        snapshot_id = 0

    # Calculate holding metrics
    pnl_pct = round(((exit_price - avg_price) / avg_price) * 100.0, 2)
    if realized_pnl > 0 and pnl_pct > 0.5:
        outcome = "WIN"
    elif pnl_pct < -0.5:
        outcome = "LOSS"
    else:
        outcome = "BREAKEVEN"

    # Update effectiveness tracking for rules injected into this trade's committee
    try:
        ind_raw = snapshot.get("indicators_json")
        ind_obj = json.loads(ind_raw) if isinstance(ind_raw, str) and ind_raw else {}
        injected_ids = ind_obj.get("injected_rule_ids") or position.get("injected_rule_ids") or []
        if injected_ids and outcome in ("WIN", "LOSS"):
            record_rule_injection_outcome(injected_ids, outcome_win=(outcome == "WIN"))
    except Exception:
        pass

    try:
        open_dt = parse_datetime(opened_at)
        close_dt = parse_datetime(closed_at) if closed_at else datetime.now()
        holding_days = max(1, (close_dt - open_dt).days)
    except Exception:
        holding_days = 1

    mfe_pct, mae_pct = calculate_excursions(ticker, opened_at, closed_at, avg_price)

    # Mock Mode Generation (or unit test tickers) — never persist synthetic fallback rules into live DB
    if _is_mock_mode() or ticker.startswith("MOCK_") or ticker.startswith("TEST_"):
        if outcome == "WIN":
            driver = "TECHNICAL_BREAKOUT_VALID"
            acc_agent = "TECHNICAL"
            fld_agent = "NONE"
            diagnosis = f"Trade in {ticker} hit target price of ₹{exit_price:,.2f} driven by Stage-2 momentum."
            rule = f"In BULL_STAGE2, maintain trailing stops on high RS-Alpha breakouts rather than premature trims."
            polarity = "OPPORTUNITY_LEEWAY"
            regime = "BULL_STAGE2"
        else:
            driver = "STOP_LOSS_TOO_TIGHT" if exit_reason == "STOP_LOSS_HIT" else "NIFTY_MACRO_SECTOR_DRAG"
            acc_agent = "RISK_COMMITTEE"
            fld_agent = "TECHNICAL"
            diagnosis = f"Trade in {ticker} was stopped out at ₹{exit_price:,.2f} due to {exit_reason}."
            rule = f"In BEAR_RISK_OFF or high VIX, size positions at 5% NAV with minimum 2.5x ATR stops."
            polarity = "DEFENSIVE_GUARDRAIL"
            regime = "BEAR_RISK_OFF"

        close_thesis_snapshot(snapshot_id)
        logger.info(
            f"[Post-Mortem] Skipped persisting deterministic/mock fallback rule for {ticker}: "
            f"{outcome} ({pnl_pct}%)."
        )
        return {
            "ticker": ticker,
            "outcome": outcome,
            "pnl_pct": pnl_pct,
            "accurate_agent": acc_agent,
            "failed_agent": fld_agent,
            "actionable_rule": None if _is_mock_mode() else rule,
            "persisted": False,
        }

    # Parse entry indicators, sector decomposition & exit-day macro news for grounded audit
    try:
        entry_ind = json.loads(snapshot.get("indicators_json") or "{}") if isinstance(snapshot.get("indicators_json"), str) else (snapshot.get("indicators_json") or {})
    except Exception:
        entry_ind = {}

    nifty_hold_ret_str = "N/A"
    sector_decomp_str = "Sector rotation decomposition unavailable."
    exit_macro_news_str = "No fresh exit-day macro headlines fetched."
    cur_regime = "BULL_STAGE2"
    pos_sector = position.get("sector", "General")
    if not ticker.startswith(("MOCK_", "TEST_")):
        try:
            from database import get_sector_window_comparison, map_sector_name_to_symbol
            from data_tools import fetch_global_macro_context_and_news, fetch_recent_stock_news

            cur_regime, _, _ = get_market_regime()
            s_dt = parse_datetime(opened_at).strftime("%Y-%m-%d")
            x_dt_obj = parse_datetime(closed_at) if closed_at else datetime.now()
            x_dt = x_dt_obj.strftime("%Y-%m-%d")
            e_dt = (x_dt_obj + timedelta(days=1)).strftime("%Y-%m-%d")
            bm_ret_val = None
            bm_df = _flatten_ohlcv_df(yf.download(BENCHMARK_TICKER, start=s_dt, end=e_dt, interval="1d", session=get_yf_session(), progress=False))
            if bm_df is not None and len(bm_df) >= 2:
                bm_ret_val = ((float(bm_df["Close"].dropna().iloc[-1]) / float(bm_df["Close"].dropna().iloc[0])) - 1.0) * 100.0
                nifty_hold_ret_str = f"{bm_ret_val:+.2f}% (Alpha vs Nifty: {pnl_pct - bm_ret_val:+.2f}%)"

            sec_sym = map_sector_name_to_symbol(pos_sector)
            sec_cmp = get_sector_window_comparison(s_dt, x_dt, sec_sym)
            sec_ret = sec_cmp.get("target_sector_ret")
            if bm_ret_val is None and sec_cmp.get("nifty_ret") is not None:
                bm_ret_val = float(sec_cmp["nifty_ret"])
                nifty_hold_ret_str = f"{bm_ret_val:+.2f}% (Alpha vs Nifty: {pnl_pct - bm_ret_val:+.2f}%)"
            top_txt = ", ".join([f"{t['sector_name']} ({t['ret_pct']:+.2f}%)" for t in sec_cmp.get("top", [])]) or "N/A"
            bot_txt = ", ".join([f"{b['sector_name']} ({b['ret_pct']:+.2f}%)" for b in sec_cmp.get("bottom", [])]) or "N/A"
            if sec_ret is not None and bm_ret_val is not None:
                sector_decomp_str = (
                    f"- Stock Return (Hold Window): {pnl_pct:+.2f}%\n"
                    f"- Own Sector ({sec_cmp['target_sector_name']}) Return: {sec_ret:+.2f}%\n"
                    f"- Nifty 50 (^NSEI) Return: {bm_ret_val:+.2f}%\n"
                    f"- Idiosyncratic Stock Alpha (vs Sector): {pnl_pct - sec_ret:+.2f}%\n"
                    f"- Sector Rotation Alpha (vs Nifty): {sec_ret - bm_ret_val:+.2f}%\n"
                    f"- Top 3 Leading Sectors (Hold Window): {top_txt}\n"
                    f"- Bottom 3 Lagging Sectors (Hold Window): {bot_txt}"
                )
            else:
                sector_decomp_str = (
                    f"- Top 3 Leading Sectors (Hold Window): {top_txt}\n"
                    f"- Bottom 3 Lagging Sectors (Hold Window): {bot_txt}"
                )

            fresh_stock_news = fetch_recent_stock_news(ticker)
            fresh_macro = fetch_global_macro_context_and_news(as_of_date=x_dt, lookback_days=3)
            exit_macro_news_str = f"{fresh_stock_news}\n\n{fresh_macro}"[:1400]
        except Exception as e:
            logger.debug(f"[Post-Mortem] Sector/macro enrichment skipped ({e}).")

    # Deep Think LLM Audit
    prompt = f"""You are the Chief Post-Mortem Auditor of an Indian Wealth Management Office.
A trade in {ticker} ({pos_sector}) has just been CLOSED. Conduct an objective root-cause post-mortem.

Trade Data:
- Entry Price: ₹{avg_price} | Exit Price: ₹{exit_price} ({exit_reason})
- Realized Net PnL: ₹{realized_pnl:,.2f} ({pnl_pct:+.2f}%)
- Benchmark Nifty 50 Return During Hold: {nifty_hold_ret_str} | Market Regime: {cur_regime}
- Holding Days: {holding_days} | Excursion: MFE=+{mfe_pct}% | MAE={mae_pct}%
- Entry Technicals: VolRatio={entry_ind.get('volume_ratio', entry_ind.get('volume_ratio_20d', 'N/A'))}x, RSI14={entry_ind.get('rsi_14', 'N/A')}, RS21={entry_ind.get('rs_alpha_21d', 'N/A')}, RS63={entry_ind.get('rs_alpha_63d', 'N/A')}, Stage2={entry_ind.get('stage2_uptrend', 'N/A')}

Stock vs. Own Sector vs. Nifty 50 Decomposition:
{sector_decomp_str}
Classify the loss/gain driver accurately:
- Idiosyncratic Stock Failure: stock_ret << sector_ret while sector held up.
- Sector Rotation Outflow: stock_ret ≈ sector_ret << nifty_ret.
- Broad Market Liquidation: sector_ret ≈ nifty_ret < 0.

Original Entry Thesis:
- Technical Report: {snapshot.get('technical_report')}
- Fundamental Report: {snapshot.get('fundamental_report')}
- News/Macro Report (at entry): {snapshot.get('news_macro_report')}
- Debate Synthesis: {snapshot.get('debate_summary')}
- PM Rationale: {snapshot.get('pm_rationale')}

Fresh Exit-Day Stock & Global Macro Catalysts (USD/INR, Brent, Nasdaq, Headlines):
\"\"\"
{exit_macro_news_str}
\"\"\"

Instructions:
1. Attribute the primary driver of this outcome.
2. Identify the SINGLE agent whose thesis was most accurate.
3. Identify the SINGLE agent whose analysis had the blind spot or failure.
4. Formulate exactly ONE concrete, actionable rule for future committee meetings.

CRITICAL GUARDRAIL FORMULATION RULES (NO STATIC BANS OR MICRO-SIZING):
1. FORBIDDEN: Never use absolute prohibition words ("Prohibit all", "Freeze all longs") and NEVER prescribe tiny 1%-4% micro-allocations that cause cash drag vs Nifty.
2. MANDATORY FORMAT: Every actionable_rule MUST be phrased as a Regime-Conditional Sizing or Stop-Width Adjustment:
   "In [Regime], when [Specific Condition A + Condition B] occur together, use a 6-8% tactical allocation with a full 3.0x ATR volatility buffer, unless [Offsetting Strength like RS Alpha > +10%] justifies 10-12% sizing."
3. WINNING TRADE REFLECTION: When auditing a WIN (outcome == "WIN" or Realized Net PnL > 0), set rule_polarity = "OPPORTUNITY_LEEWAY" and formulate a rule that gives winners room to compound (e.g., "Allow 2.5x-3.0x ATR trailing stops after +1 ATR gain rather than tightening prematurely").
4. GENERALIZATION MANDATE: NEVER name specific company tickers or conglomerate group names (e.g. NEVER mention 'Adani', 'Tata', 'Reliance')."""

    llm = get_deep_think_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(TradePostMortem)
    try:
        audit: TradePostMortem = paced_llm_invoke(structured_llm, prompt, is_deep_think=True, schema=TradePostMortem)
        # Enforce deterministic outcome polarity against actual realized PnL
        if realized_pnl > 0 and pnl_pct > 0.5:
            audit.outcome = "WIN"
            audit.rule_polarity = "OPPORTUNITY_LEEWAY"
        normalized_pnl = audit.pnl_pct / 100.0 if abs(audit.pnl_pct) > 1.0 else audit.pnl_pct
        app_regime = getattr(audit, "applicable_regime", "ALL_REGIMES")
        rule_pol = getattr(audit, "rule_polarity", "DEFENSIVE_GUARDRAIL")
        save_trade_post_mortem(
            snapshot_id=snapshot_id,
            ticker=ticker,
            sector=position.get("sector", "Industrials"),
            outcome=audit.outcome,
            pnl_pct=normalized_pnl,
            holding_days=holding_days,
            primary_driver=audit.primary_driver,
            accurate_agent=audit.accurate_agent,
            failed_agent=audit.failed_agent,
            root_cause=audit.root_cause_analysis,
            actionable_rule=audit.actionable_rule,
            applicable_regime=app_regime,
            rule_polarity=rule_pol
        )
        close_thesis_snapshot(snapshot_id)
        logger.info(f"[Post-Mortem] Completed LLM audit for {ticker}: {audit.outcome} | Driver: {audit.primary_driver}.")
        return audit.model_dump()
    except Exception as e:
        logger.error(f"[Post-Mortem] Failed to execute LLM audit for {ticker}: {e}")
        close_thesis_snapshot(snapshot_id)
        return None


def simulate_mistake_learning(
    ticker: str,
    sector: str,
    failed_agent: str,
    primary_driver: str,
    root_cause: str,
    actionable_rule: str,
    accurate_agent: str = "RISK_COMMITTEE"
) -> Dict[str, Any]:
    """Injects a diagnosed past mistake to test and demonstrate institutional learning."""
    from database import save_thesis_snapshot
    snap_id = save_thesis_snapshot(
        ticker=ticker,
        sector=sector,
        entry_price=500.0,
        stop_loss=475.0,
        target_price=565.0,
        indicators={"simulated": True},
        technical_report="Initial bullish thesis based on breakout.",
        fundamental_report="Accounting earnings appeared healthy.",
        news_macro_report="Sector tailwinds cited.",
        debate_summary="Approved by committee.",
        risk_summary="Standard stop loss placed.",
        pm_rationale="Historical entry."
    )
    pm_id = save_trade_post_mortem(
        snapshot_id=snap_id,
        ticker=ticker,
        sector=sector,
        outcome="LOSS",
        pnl_pct=-0.05,
        holding_days=7,
        primary_driver=primary_driver,
        accurate_agent=accurate_agent,
        failed_agent=failed_agent,
        root_cause=root_cause,
        actionable_rule=actionable_rule,
        market_regime="BEAR_RISK_OFF",
        rule_type="RISK_GUARDRAIL"
    )
    close_thesis_snapshot(snap_id)
    logger.info(f"[Post-Mortem Learning] Formulated rule from past loss in {ticker}: {actionable_rule}")
    return {
        "id": pm_id,
        "ticker": ticker,
        "failed_agent": failed_agent,
        "actionable_rule": actionable_rule
    }


def run_missed_opportunity_audit(
    snapshot_id: int,
    ticker: str,
    sector: str,
    entry_price: float,
    max_gain_pct: float,
    holding_days: int,
    market_regime: str = "BULL_STAGE2"
) -> Dict[str, Any]:
    """Records a missed winner outcome when a committee-vetoed stock subsequently rallied >= 12%."""
    rule_text = (
        f"In {market_regime} or early recoveries, approve decoupled {sector} breakouts with positive RS Alpha "
        f"at 5-6% NAV allocation rather than issuing a blanket veto."
    )
    pm_id = save_trade_post_mortem(
        snapshot_id=snapshot_id,
        ticker=ticker,
        sector=sector,
        outcome="MISSED_WINNER",
        pnl_pct=round(max_gain_pct, 4),
        holding_days=holding_days,
        primary_driver="OVER_DEFENSIVE_VETO_PARALYSIS",
        accurate_agent="BULL_BEAR_DEBATE",
        failed_agent="RISK_COMMITTEE",
        root_cause=f"Risk Committee over-enforced defensive veto on {ticker}; stock subsequently rallied +{max_gain_pct*100:.1f}%.",
        actionable_rule=rule_text,
        applicable_regime=market_regime,
        rule_polarity="OPPORTUNITY_LEEWAY",
        market_regime=market_regime,
        rule_type="RELAXATION_RULE",
        success_score=1.5,
        false_veto_count=0,
        is_active=1
    )
    with get_db_connection() as conn:
        conn.execute("UPDATE thesis_snapshots SET status = 'AUDITED_MISSED_WINNER' WHERE id = ?;", (snapshot_id,))
        conn.commit()

    return {
        "id": pm_id,
        "ticker": ticker,
        "outcome": "MISSED_WINNER",
        "actionable_rule": rule_text
    }


def audit_vetoed_opportunities(
    historical_data: Optional[Dict[str, Any]] = None,
    lookback_days: int = 90
) -> List[Dict[str, Any]]:
    """Audits vetoed committee candidates to detect False Negatives (Inaction Bias).

    Scans both `veto_log` (audited=0) and legacy `thesis_snapshots` (status='VETOED').
    If a vetoed stock rallies >= +12% without touching `stop_at_veto`, formulates
    an OPPORTUNITY_LEEWAY rule via TradePostMortem and updates the scorecard.
    """
    import yfinance as yf
    from database import get_db_connection, save_trade_post_mortem

    audited_relaxations = []

    def _get_forward_df(sym: str, veto_date: str):
        df = None
        if historical_data and sym in historical_data:
            df = historical_data[sym]
        elif not sym.startswith(("MOCK_", "TEST_")):
            df = yf.download(sym, start=veto_date, period="3mo", interval="1d", session=get_yf_session(), progress=False)
        df = _flatten_ohlcv_df(df)
        if df is None or df.empty:
            return None
        try:
            fwd = df.loc[veto_date:] if veto_date in df.index else df[df.index.strftime("%Y-%m-%d") >= veto_date]
            if len(fwd) > 1 and str(fwd.index[0])[:10] == veto_date:
                fwd = fwd.iloc[1:]
            return fwd
        except Exception:
            return df

    # 1. Counterfactual Audit on veto_log (audited = 0)
    for row in get_unaudited_vetoes(limit=50):
        veto_id = int(row["id"])
        sym = row["ticker"]
        sec = row.get("sector", "General")
        veto_date = str(row["veto_date"])[:10]
        entry_p = float(row["price_at_veto"])
        stop_p = float(row.get("stop_at_veto") or (entry_p * 0.92))
        regime = row.get("market_regime") or "BULL_STAGE2"
        stage = str(row.get("vetoing_stage") or "RISK_COMMITTEE").upper()
        failed_agent = stage if stage in ("RISK_COMMITTEE", "BULL_BEAR_DEBATE") else "RISK_COMMITTEE"

        try:
            fwd_df = _get_forward_df(sym, veto_date)
            if fwd_df is None or len(fwd_df) < 5 or entry_p <= 0:
                continue

            high_p = float(fwd_df["High"].max())
            low_p = float(fwd_df["Low"].min())
            max_gain = (high_p - entry_p) / entry_p

            if high_p >= (entry_p * 1.12) and low_p > stop_p:
                if _is_mock_mode() or sym.startswith(("MOCK_", "TEST_")):
                    rule_text = (
                        f"In {regime}, avoid vetoing {sec} RS leaders solely on marginal volume or streak checks; "
                        f"allow 8% tactical entry rather than missing +{max_gain*100:.1f}% rallies."
                    )
                    root_cause_txt = (
                        f"Counterfactual audit on {sym} showed a +{max_gain*100:.1f}% rally above ₹{entry_p:,.2f} "
                        f"without hitting stop ₹{stop_p:,.2f}; {failed_agent} was overly defensive."
                    )
                else:
                    prompt = (
                        f"You audited a counterfactual MISSED_WINNER in {sym} ({sec}) vetoed on {veto_date} "
                        f"in regime {regime} by {failed_agent}. Price at veto: ₹{entry_p:,.2f}, stop: ₹{stop_p:,.2f}, "
                        f"original rationale: {row.get('rationale', '')}. It subsequently surged +{max_gain*100:.1f}% "
                        f"(High ₹{high_p:,.2f}) without hitting stop (Low ₹{low_p:,.2f}). "
                        f"Formulate ONE OPPORTUNITY_LEEWAY rule (no ticker names) with outcome='MISSED_WINNER' and failed_agent='{failed_agent}'."
                    )
                    llm = get_deep_think_llm(temperature=0.1).with_structured_output(TradePostMortem)
                    pm_obj: TradePostMortem = paced_llm_invoke(llm, prompt, is_deep_think=True, schema=TradePostMortem)
                    rule_text = pm_obj.actionable_rule
                    root_cause_txt = pm_obj.root_cause_analysis or pm_obj.rationale if hasattr(pm_obj, "rationale") else pm_obj.root_cause_analysis

                logger.info(f"[Counterfactual Audit] MISSED_WINNER in {sym}: +{max_gain*100:.1f}% (Low ₹{low_p:,.2f} > Stop ₹{stop_p:,.2f}).")
                save_trade_post_mortem(
                    snapshot_id=0,
                    ticker=sym,
                    sector=sec,
                    outcome="MISSED_WINNER",
                    pnl_pct=round(max_gain, 4),
                    holding_days=len(fwd_df),
                    primary_driver="OVER_DEFENSIVE_VETO_PARALYSIS",
                    accurate_agent="BULL_BEAR_DEBATE" if failed_agent == "RISK_COMMITTEE" else "TECHNICAL",
                    failed_agent=failed_agent,
                    root_cause=root_cause_txt,
                    actionable_rule=rule_text,
                    applicable_regime=regime if regime in ("BULL_STAGE2", "CHOPPY_RANGE", "BEAR_RISK_OFF") else "BULL_STAGE2",
                    rule_polarity="OPPORTUNITY_LEEWAY",
                    market_regime=regime,
                    rule_type="RELAXATION_RULE",
                    success_score=1.5,
                    false_veto_count=0,
                    is_active=1,
                )
                audited_relaxations.append({
                    "veto_id": veto_id,
                    "ticker": sym,
                    "max_gain_pct": round(max_gain * 100, 2),
                    "relaxation_rule": rule_text,
                })

            if len(fwd_df) >= 20 or (historical_data and sym in historical_data):
                mark_veto_audited(veto_id)
        except Exception as e:
            logger.debug(f"[Counterfactual Audit] Error on veto {veto_id} ({sym}): {e}")

    # 2. Legacy check on thesis_snapshots WHERE status = 'VETOED'
    with get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, ticker, sector, opened_at, entry_price, stop_loss, target_price,
                   pm_rationale, debate_summary
            FROM thesis_snapshots
            WHERE status = 'VETOED'
            ORDER BY id DESC LIMIT 50;
            """
        ).fetchall()

    for r in rows:
        snap_id = r["id"]
        sym = r["ticker"]
        sec = r["sector"]
        veto_date = r["opened_at"][:10]
        entry_p = float(r["entry_price"])
        stop_p = float(r["stop_loss"] or (entry_p * 0.92))

        try:
            fwd_df = _get_forward_df(sym, veto_date)
            if fwd_df is None or len(fwd_df) < 5 or entry_p <= 0:
                continue

            high_p = float(fwd_df["High"].max())
            low_p = float(fwd_df["Low"].min())
            max_gain = (high_p - entry_p) / entry_p

            if high_p >= (entry_p * 1.12) and low_p > stop_p:
                if _is_mock_mode() and not sym.startswith(("MOCK_", "TEST_")):
                    logger.info(
                        f"[Inaction Bias Audit] Mock mode active — skipping synthetic relaxation rule for {sym}."
                    )
                    with get_db_connection() as conn:
                        conn.execute("UPDATE thesis_snapshots SET status = 'AUDITED_MISSED_WINNER' WHERE id = ?;", (snap_id,))
                        conn.commit()
                    continue

                if _is_mock_mode() or sym.startswith(("MOCK_", "TEST_")):
                    rule_text = (
                        f"In BULL_STAGE2 transitions, allow tactical entries up to 12% NAV for decoupled {sec} "
                        f"RS leaders with volume >= 0.80x instead of rejecting on borderline volume."
                    )
                    root_cause_txt = (
                        f"Committee over-enforced defensive veto on {sym}; stock subsequently surged "
                        f"+{max_gain*100:.1f}% without hitting stop ₹{stop_p:,.2f}."
                    )
                else:
                    prompt = (
                        f"You audited a legacy counterfactual MISSED_WINNER in {sym} ({sec}) vetoed on {veto_date}. "
                        f"Price at veto: ₹{entry_p:,.2f}, stop: ₹{stop_p:,.2f}, subsequent rally +{max_gain*100:.1f}% "
                        f"(High ₹{high_p:,.2f}, Low ₹{low_p:,.2f}). Formulate ONE concise OPPORTUNITY_LEEWAY rule "
                        f"(NO ticker names, NEVER exceed 15% single-stock position sizing) with outcome='MISSED_WINNER'."
                    )
                    llm = get_deep_think_llm(temperature=0.1).with_structured_output(TradePostMortem)
                    pm_obj: TradePostMortem = paced_llm_invoke(llm, prompt, is_deep_think=True, schema=TradePostMortem)
                    rule_text = pm_obj.actionable_rule
                    root_cause_txt = pm_obj.root_cause_analysis

                logger.info(f"[Inaction Bias Audit] False Veto detected in {sym}: Rallied +{max_gain*100:.1f}%. Formulating opportunity leeway rule.")

                save_trade_post_mortem(
                    snapshot_id=snap_id,
                    ticker=sym,
                    sector=sec,
                    outcome="MISSED_WINNER",
                    pnl_pct=round(max_gain, 4),
                    holding_days=len(fwd_df),
                    primary_driver="OVER_DEFENSIVE_VETO_PARALYSIS",
                    accurate_agent="BULL_BEAR_DEBATE",
                    failed_agent="RISK_COMMITTEE",
                    root_cause=root_cause_txt,
                    actionable_rule=rule_text,
                    market_regime="BULL_STAGE2",
                    rule_type="RELAXATION_RULE",
                    applicable_regime="BULL_STAGE2",
                    rule_polarity="OPPORTUNITY_LEEWAY",
                    success_score=1.5,
                    false_veto_count=0,
                    is_active=1
                )

                with get_db_connection() as conn:
                    conn.execute("UPDATE thesis_snapshots SET status = 'AUDITED_MISSED_WINNER' WHERE id = ?;", (snap_id,))
                    conn.commit()

                audited_relaxations.append({
                    "snapshot_id": snap_id,
                    "ticker": sym,
                    "max_gain_pct": round(max_gain * 100, 2),
                    "relaxation_rule": rule_text
                })

        except Exception as e:
            logger.debug(f"[Inaction Bias Audit] Could not audit forward action for {sym}: {e}")
            continue

    return audited_relaxations


def run_daily_portfolio_post_mortem(
    trade_date: Optional[str] = None,
    historical_data: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Runs an idempotent end-of-day portfolio-vs-Nifty post-mortem audit every trading day.

    Even on days where no position hits a hard stop/target, evaluates active holdings'
    1-day performance vs Nifty 50 (^NSEI), today's closed/opened trades, and worst/best
    performers so the agents continuously learn from daily alpha/drag.
    """
    target_date = (trade_date or get_ist_now()[:10])[:10]

    with get_db_connection() as conn:
        existing = conn.execute(
            "SELECT COUNT(*) FROM trade_post_mortems WHERE substr(closed_at, 1, 10) = ? AND outcome = 'LESSON_AUDIT';",
            (target_date,),
        ).fetchone()[0]
        if existing > 0:
            logger.info(f"[Daily Post-Mortem] Audit already recorded for {target_date}. Skipping duplicate.")
            return None

        today_trades = [
            dict(r)
            for r in conn.execute(
                "SELECT ticker, action, qty, execution_price, realized_pnl, exit_reason FROM trade_log WHERE substr(timestamp, 1, 10) = ?;",
                (target_date,),
            ).fetchall()
        ]
        today_vetoes = conn.execute(
            "SELECT COUNT(*) FROM veto_log WHERE veto_date = ?;",
            (target_date,),
        ).fetchone()[0]

    positions = get_all_positions()
    acc = get_portfolio_account()
    cash = float(acc.get("cash", 0.0) or 0.0)
    liq = float(acc.get("liquid_fund_balance", 0.0) or 0.0)

    if not positions and not today_trades:
        logger.info(f"[Daily Post-Mortem] No active holdings or trades on {target_date}. Skipping.")
        return None

    # Fetch 1D benchmark & holdings price action
    syms = list(dict.fromkeys([BENCHMARK_TICKER] + [p["ticker"] for p in positions]))
    data_map: Dict[str, Any] = {}
    if historical_data:
        for s in syms:
            if s in historical_data:
                data_map[s] = _flatten_ohlcv_df(historical_data[s])
    else:
        try:
            sess = get_yf_session()
            raw = yf.download(syms, period="10d", interval="1d", group_by="ticker", session=sess, progress=False)
            import pandas as pd
            if isinstance(raw.columns, pd.MultiIndex):
                lvl0 = set(raw.columns.get_level_values(0))
                for s in syms:
                    if s in lvl0:
                        sub = raw[s].dropna(subset=["Close"])
                        if not sub.empty:
                            data_map[s] = sub
            elif len(syms) == 1 and not raw.empty:
                data_map[syms[0]] = raw.dropna(subset=["Close"])
        except Exception as e:
            logger.debug(f"[Daily Post-Mortem] Market download failed: {e}")

    bm_df = data_map.get(BENCHMARK_TICKER)
    nifty_1d_pct = 0.0
    if bm_df is not None and len(bm_df["Close"].dropna()) >= 2:
        bm_c = bm_df["Close"].dropna()
        nifty_1d_pct = round(((float(bm_c.iloc[-1]) / float(bm_c.iloc[-2])) - 1.0) * 100.0, 2)

    eq_prev, eq_cur = 0.0, 0.0
    holding_moves = []
    for p in positions:
        sym = p["ticker"]
        qty = int(p["qty"])
        avg = float(p["avg_price"])
        sdf = data_map.get(sym)
        if sdf is not None and len(sdf["Close"].dropna()) >= 2:
            sc = sdf["Close"].dropna()
            c_prev, c_cur = float(sc.iloc[-2]), float(sc.iloc[-1])
        else:
            c_prev, c_cur = avg, avg
        eq_prev += qty * c_prev
        eq_cur += qty * c_cur
        chg_pct = round(((c_cur / c_prev) - 1.0) * 100.0, 2) if c_prev > 0 else 0.0
        holding_moves.append((sym, chg_pct, round((c_cur - c_prev) * qty, 2), round(((c_cur / avg) - 1.0) * 100.0, 2)))

    nav_prev = cash + liq + eq_prev
    nav_cur = cash + liq + eq_cur
    port_1d_pct = round(((nav_cur / nav_prev) - 1.0) * 100.0, 2) if nav_prev > 0 else 0.0
    alpha_1d_pct = round(port_1d_pct - nifty_1d_pct, 2)

    holding_moves.sort(key=lambda x: x[1], reverse=True)
    best_h = holding_moves[0] if holding_moves else ("NONE", 0.0, 0.0, 0.0)
    worst_h = holding_moves[-1] if holding_moves else ("NONE", 0.0, 0.0, 0.0)

    regime_str = "CONFIRMED_BULL_STAGE2" if not historical_data else "BULL_STAGE2"
    if not historical_data:
        try:
            regime_str, _, _ = get_market_regime()
        except Exception:
            pass
    app_regime = regime_str if regime_str in ("BULL_STAGE2", "CHOPPY_RANGE", "BEAR_RISK_OFF") else "BULL_STAGE2"

    focus_ticker = worst_h[0] if alpha_1d_pct < 0 else best_h[0]
    focus_sector = next((p.get("sector", "General") for p in positions if p["ticker"] == focus_ticker), "General")

    if _is_mock_mode() and not focus_ticker.startswith(("MOCK_", "TEST_")):
        logger.warning(
            f"[Daily Post-Mortem] Mock mode active (GOOGLE_API_KEY unconfigured) — "
            f"skipping synthetic LESSON_AUDIT rule write for {target_date} "
            f"(Portfolio {port_1d_pct:+.2f}% vs Nifty {nifty_1d_pct:+.2f}%, Alpha {alpha_1d_pct:+.2f}%)."
        )
        return {
            "id": None,
            "date": target_date,
            "portfolio_1d_pct": port_1d_pct,
            "nifty_1d_pct": nifty_1d_pct,
            "alpha_1d_pct": alpha_1d_pct,
            "skipped_mock_mode": True,
        }

    if _is_mock_mode() or focus_ticker.startswith(("MOCK_", "TEST_")):
        pol = "OPPORTUNITY_LEEWAY" if alpha_1d_pct >= 0 else "DEFENSIVE_GUARDRAIL"
        root_txt = (
            f"On {target_date}, portfolio 1D return was {port_1d_pct:+.2f}% vs Nifty 50 {nifty_1d_pct:+.2f}% "
            f"(Alpha {alpha_1d_pct:+.2f}%). Top leader {best_h[0]} ({best_h[1]:+.2f}%) vs lag {worst_h[0]} ({worst_h[1]:+.2f}%)."
        )
        rule_txt = (
            f"In {app_regime}, rotate out of holdings lagging Nifty by >2% below 20/50-SMA on volume and concentrate into "
            f"high-RS leaders holding >= 1.2x volume support."
        )
        drv = "TECHNICAL_BREAKOUT_VALID" if alpha_1d_pct >= 0 else "NIFTY_MACRO_SECTOR_DRAG"
        acc_ag = "BULL_BEAR_DEBATE" if alpha_1d_pct >= 0 else "RISK_COMMITTEE"
        fld_ag = "NONE" if alpha_1d_pct >= 0 else "TECHNICAL"
    else:
        summary_lines = "\n".join(
            [f"- {s}: 1D {d:+.2f}% (₹{rs:+.2f}) | Since Entry {cum:+.2f}%" for s, d, rs, cum in holding_moves]
        ) or "No open holdings."
        trades_str = ", ".join([f"{t['action']} {t['ticker']} @ ₹{t['execution_price']}" for t in today_trades]) or "None"
        try:
            from database import get_latest_sector_leaderboard
            lb_eod = get_latest_sector_leaderboard(limit_top=3, limit_bottom=3)
            all_sec = lb_eod.get("all_sectors") or []
            if all_sec:
                sec_lines = [
                    f"  #{r['rank_21d']} {r['sector_name']}: 1D {r['ret_1d']:+.2f}% | 5D {r['ret_5d']:+.2f}% | 21D {r['ret_21d']:+.2f}% (Alpha {r['alpha_vs_nifty_21d']:+.2f}%) | Streak {r['leading_streak_days']}d"
                    for r in all_sec
                ]
                cat_line = all_sec[0].get("catalyst_summary") or "N/A"
                sector_lb_str = "\n".join(sec_lines) + f"\n  Macro/News Catalyst: {cat_line}"
            else:
                sector_lb_str = "No sector snapshots logged yet."
        except Exception:
            sector_lb_str = "Sector leaderboard unavailable."

        prompt = f"""You are the Chief Post-Mortem Auditor conducting an end-of-day learning review for {target_date}.
Portfolio 1D Return: {port_1d_pct:+.2f}% vs Nifty 50: {nifty_1d_pct:+.2f}% (Daily Alpha: {alpha_1d_pct:+.2f}%)
Market Regime: {regime_str} | Today's Executions: {trades_str} | Positive-RS Vetoes Logged Today: {today_vetoes}
Holdings Breakdown:
{summary_lines}

NSE Sector Rotation Leaderboard (1D / 5D / 21D & Leading Streaks):
{sector_lb_str}

MANDATES:
1. In root_cause_analysis, explicitly state WHICH sector led today, WHY (macro/news catalyst), and whether the portfolio is aligned with the leading sectors.
2. Formulate ONE concrete, generalizable institutional rule comparing today's winning sectors/leaders vs laggards relative to Nifty 50.
3. Never name specific company tickers inside actionable_rule.
4. Focus on actionable entry/exit/rotation triggers (e.g., favoring persistent leading-streak sectors, rotating out of lagging <50-SMA holdings, volume/RSI discipline).
5. Tag applicable_regime as '{app_regime}' and rule_polarity as '{"OPPORTUNITY_LEEWAY" if alpha_1d_pct >= 0 else "DEFENSIVE_GUARDRAIL"}'."""
        try:
            llm = get_deep_think_llm(temperature=0.1).with_structured_output(TradePostMortem)
            audit: TradePostMortem = paced_llm_invoke(llm, prompt, is_deep_think=True, schema=TradePostMortem)
            root_txt = audit.root_cause_analysis
            rule_txt = audit.actionable_rule
            drv = audit.primary_driver
            acc_ag = audit.accurate_agent
            fld_ag = audit.failed_agent
            pol = getattr(audit, "rule_polarity", "OPPORTUNITY_LEEWAY" if alpha_1d_pct >= 0 else "DEFENSIVE_GUARDRAIL")
        except Exception as e:
            logger.warning(f"[Daily Post-Mortem] LLM audit failed ({e}); recording quantitative audit.")
            pol = "OPPORTUNITY_LEEWAY" if alpha_1d_pct >= 0 else "DEFENSIVE_GUARDRAIL"
            root_txt = f"EOD benchmark audit on {target_date}: Portfolio {port_1d_pct:+.2f}% vs Nifty {nifty_1d_pct:+.2f}% (Alpha {alpha_1d_pct:+.2f}%)."
            rule_txt = f"In {app_regime}, trim sub-50-SMA negative-RS holdings quickly and allocate strictly to >=1.2x volume RS leaders."
            drv = "NIFTY_MACRO_SECTOR_DRAG" if alpha_1d_pct < 0 else "TECHNICAL_BREAKOUT_VALID"
            acc_ag = "RISK_COMMITTEE"
            fld_ag = "TECHNICAL" if alpha_1d_pct < 0 else "NONE"

    pm_id = save_trade_post_mortem(
        snapshot_id=0,
        ticker=focus_ticker,
        sector=focus_sector,
        outcome="LESSON_AUDIT",
        pnl_pct=round(alpha_1d_pct / 100.0, 4),
        holding_days=1,
        primary_driver=drv,
        accurate_agent=acc_ag,
        failed_agent=fld_ag,
        root_cause=root_txt,
        actionable_rule=rule_txt,
        applicable_regime=app_regime,
        rule_polarity=pol,
        market_regime=regime_str,
        rule_type=pol,
        is_active=1,
        closed_at=f"{target_date}T15:35:00+05:30",
    )
    logger.info(f"[Daily Post-Mortem] Recorded LESSON_AUDIT #{pm_id} for {target_date} (Alpha {alpha_1d_pct:+.2f}%).")
    return {
        "id": pm_id,
        "date": target_date,
        "portfolio_1d_pct": port_1d_pct,
        "nifty_1d_pct": nifty_1d_pct,
        "alpha_1d_pct": alpha_1d_pct,
        "actionable_rule": rule_txt,
    }

