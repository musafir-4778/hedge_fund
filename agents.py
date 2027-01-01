"""agents.py — System Prompts & Node Implementations for Multi-Agent Committee.

Implements Analysts (Stage 1), Bull/Bear Debate (Stage 2), 3-Angle Risk (Stage 3),
and Lead Portfolio Manager (Stage 4) using paced Gemini calls.
"""

import json
import logging
from typing import Dict, Any
from config import (
    get_quick_think_llm,
    get_deep_think_llm,
    paced_llm_invoke,
    extract_text_content,
    MAX_SECTOR_EXPOSURE_PCT,
    MAX_SINGLE_STOCK_PCT,
    GOOGLE_API_KEY,
)
from state import InvestmentFirmState, TradeDecision, RiskCommitteeVerdict

logger = logging.getLogger("wealth_agent_office.agents")


def _is_mock_mode() -> bool:
    """Returns True if no Google API key is configured."""
    return not bool(GOOGLE_API_KEY)


def _format_ml_signal_line(state: InvestmentFirmState) -> str:
    """Formats calibrated ML Ranker probability & Nifty 500 percentile for committee prompts."""
    ml_prob = state.get("ml_win_prob")
    if ml_prob is None:
        return "ML Win Probability (Triple-Barrier 20d): Unavailable (use deterministic indicators)"
    ml_pct = float(state.get("ml_rank_percentile") or 0.5)
    top_pct = max(1, min(100, int(round((1.0 - ml_pct) * 100.0))))
    return f"ML Win Probability (Triple-Barrier 20d): {float(ml_prob):.1%} (Top {top_pct}% of Nifty 500)"


# ---------------------------------------------------------
# Stage 1: Specialized Analyst Team
# ---------------------------------------------------------

def technical_analyst_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Audits Minervini Stage-2 trends, RSI, ATR, and volume confirmation."""
    ticker = state["ticker"]
    print(f"  -> [1/8] Technical Analyst auditing {ticker}...", flush=True)
    tech = state["technicals"]
    regime = state["market_regime"]
    vix = state["india_vix"]

    if _is_mock_mode():
        report = (
            f"Technical Audit for {ticker}: Latest Close ₹{tech.get('latest_close')}. "
            f"Stage-2 Uptrend: {tech.get('stage2_uptrend')}. RSI: {tech.get('rsi_14')} "
            f"(Sweet spot: 50-68). Volume Ratio: {tech.get('volume_ratio_20d')}x. "
            f"Circuit limit warning: {tech.get('circuit_limit_warning')}. "
            f"Market regime: {regime} with India VIX at {vix}."
        )
        return {"technical_report": report}

    ml_signal = _format_ml_signal_line(state)
    bm = state.get("benchmark_context") or {}
    bm_str = f"Nifty 50: ₹{bm.get('nifty_close', 'N/A')} | 50 SMA: ₹{bm.get('nifty_sma50', 'N/A')} | 200 SMA: ₹{bm.get('nifty_sma200', 'N/A')} | India VIX: {vix}"

    prompt = f"""You are the Lead Technical Analyst for an Indian Wealth Management Office.
Analyze {ticker} using these deterministic indicators (zero speculation):
- Benchmark Context: {bm_str}
- {ml_signal}
- Latest Close: ₹{tech.get('latest_close')}
- Moving Averages: SMA_20=₹{tech.get('sma_20')}, SMA_50=₹{tech.get('sma_50')}, SMA_150=₹{tech.get('sma_150')}, SMA_200=₹{tech.get('sma_200')}
- Wilder RSI (14): {tech.get('rsi_14')} (Momentum sweet spot: 50–68)
- ATR (14): ₹{tech.get('atr_14')}
- 20-Day Volume Ratio: {tech.get('volume_ratio_20d')}x
- 52-Week Distance: {tech.get('dist_52w_high_pct')}% from 52W High
- 63-Day RS Alpha vs Nifty 50: {tech.get('rs_alpha_63d')}
- Circuit Limit Warning: {tech.get('circuit_limit_warning')}
- Minervini Stage-2 Uptrend Criteria: {tech.get('stage2_uptrend')}

REGIME-ADAPTIVE TECHNICAL EVALUATION RULES:
1. Trend & Moving Average Structure:
   - In BULL_STAGE2: Look for classic Minervini Stage-2 alignment (Close > SMA_50 > SMA_150 > SMA_200).
   - In BEAR_RISK_OFF or Early Recovery (Nifty < 200-SMA or 50-SMA): Moving averages are lagging indicators. Do NOT disqualify a stock solely because SMA_50 < SMA_200 if the stock is trading above its own rising SMA_20 and SMA_50 with positive 63-day RS Alpha (> +0.02). Classify this as an "Early Stage-1/2 Turnaround Leader".
2. Dynamic Volume Confirmation:
   - Standard Breakout Hurdle: Volume Ratio >= 1.15x.
   - Quiet Institutional Accumulation Exception: During market pullbacks, consolidations, or early relief rallies, institutional buying is absorbed quietly. Accept Volume Ratio >= 0.80x as constructive if 63-day RS Alpha > 0.0 and Wilder RSI is in the 45–68 accumulation zone.
3. Overextension Leeway:
   - Allow price extension up to 25-30% above SMA_50 for structural momentum leaders before flagging exhaustion.

Write a concise 3-bullet technical audit:
1. Regime-adjusted trend structure & Minervini Stage 2 status relative to broader benchmark.
2. Volume breakout confirmation, relative strength alpha, and momentum health (Wilder RSI).
3. ATR volatility, risk boundary & circuit limit assessment. Keep concise and factual."""

    llm = get_quick_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt)
    report = extract_text_content(response)
    return {"technical_report": report}


def fundamental_analyst_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Audits cash flow conversion, ROE, valuation, debt safety, and promoter holding."""
    ticker = state["ticker"]
    print(f"  -> [2/8] Fundamental Analyst auditing {ticker}...", flush=True)
    fund = state["fundamentals"]
    sector = state["sector"]
    industry = fund.get("industry", "")

    # Exemption for financial institutions (banks, NBFCs, lenders)
    is_financial = any(fin in (sector or "").lower() or fin in (industry or "").lower()
                       for fin in ["bank", "financial", "nbfc", "lending", "insurance"])

    if _is_mock_mode():
        report = (
            f"Fundamental Audit for {ticker} ({sector}): Market Cap ₹{fund.get('market_cap_cr')} Cr. "
            f"ROE: {round(fund.get('roe', 0)*100, 1)}%. Debt/Equity: {fund.get('debt_to_equity')}%. "
            f"PE: {fund.get('pe_ratio')} vs Forward PE: {fund.get('forward_pe')}. "
            f"OCF: ₹{fund.get('operating_cash_flow'):,.0f} vs Net Income: ₹{fund.get('net_income'):,.0f}."
        )
        return {"fundamental_report": report}

    lessons = state.get("episodic_lessons", "")

    if is_financial:
        accounting_rule = (
            "1. Financial Institution Accounting Exemption: DO NOT apply industrial CFO/PAT > 0.8 test. "
            "In banking/lending, loan disbursements are classified as operating cash outflows, making CFO naturally negative during expansion. "
            "Instead audit ROE (target >= 14%), Net Interest / Earnings Growth (target >= 15%), and PE/PB valuation reasonableness."
        )
    else:
        accounting_rule = (
            "1. Cash Conversion Quality: Strictly check OCF / Net Income (CFO/PAT >= 0.8) to detect aggressive accruals. "
            "Flag governance/accounting distortion if CFO/PAT < 0.8."
        )

    prompt = f"""You are the Lead Fundamental Analyst for an Indian Wealth Management Office.
Analyze {ticker} ({sector}) using these deterministic fundamental metrics:
- Sector / Industry: {fund.get('sector')} / {industry}
- Market Cap: ₹{fund.get('market_cap_cr')} Crores
- Return on Equity (ROE): {round(fund.get('roe', 0.0) * 100, 2)}%
- Debt-to-Equity: {fund.get('debt_to_equity')}%
- Revenue Growth: {round(fund.get('revenue_growth', 0.0) * 100, 2)}%
- Earnings Growth: {round(fund.get('earnings_growth', 0.0) * 100, 2)}%
- PE Ratio: {fund.get('pe_ratio')} | Forward PE: {fund.get('forward_pe')}
- PEG Ratio: {fund.get('peg_ratio', 'N/A')} | Forward PE Compression: {fund.get('pe_compression_pct', 0.0)}%
- Operating Cash Flow: ₹{fund.get('operating_cash_flow'):,.0f}
- Net Income: ₹{fund.get('net_income'):,.0f}
- Promoter Holding: {fund.get('promoter_holding_pct')}%

Mandatory Lessons Learned from Firm's Past Mistakes (Strict Guardrails):
\"\"\"
{lessons}
\"\"\"

Audit Requirements:
{accounting_rule}
2. Contextual Rule Application: Treat firm past-mistake rules as risk flags (conviction adjustments), NOT automatic hard vetoes, unless non-financial earnings growth is collapsing (< -20%) alongside negative operating cash flow.
3. Forward Earnings Trajectory: If Forward PE is lower than Trailing PE (indicating expected earnings expansion) and ROE >= 14%, highlight positive operating leverage.
4. Solvency & Promoter Skin-in-the-Game: Flag red flags only if Debt/Equity > 150% (non-financial) or promoter holding is < 25%. Keep concise and factual."""

    llm = get_quick_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt)
    report = extract_text_content(response)
    return {"fundamental_report": report}


def news_macro_analyst_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Evaluates earnings calendar blackout, macro tailwinds, and news flow."""
    ticker = state["ticker"]
    print(f"  -> [3/8] Macro & News Catalyst Analyst evaluating {ticker}...", flush=True)
    news = state["recent_news"]
    regime = state["market_regime"]
    vix = state["india_vix"]
    cat_flags = state.get("catalyst_flags") or {}
    disclosure_lines = []
    if cat_flags.get("institutional_bulk_buy"):
        disclosure_lines.append(f"[INSTITUTIONAL BULK/BLOCK BUY]: {cat_flags.get('bulk_deal_summary', 'Active NSE bulk/block buy')}")
    eb_days = cat_flags.get("earnings_blackout_days")
    if eb_days is not None and eb_days < 5:
        disclosure_lines.append(f"[EARNINGS BLACKOUT WARNING]: Upcoming results in {eb_days} day(s) (< 5d risk threshold).")
    if disclosure_lines:
        news = "\n".join(disclosure_lines) + "\n\n" + news

    if _is_mock_mode():
        report = (
            f"News & Macro Audit for {ticker}: Nifty Regime: {regime}, India VIX: {vix}. "
            f"Recent headlines: {news[:200]}."
        )
        return {"news_macro_report": report}

    bm = state.get("benchmark_context") or {}
    bm_str = (
        f"Nifty 50 Close: ₹{bm.get('nifty_close', 'N/A')} | "
        f"50-day SMA: ₹{bm.get('nifty_sma50', 'N/A')} | "
        f"200-day SMA: ₹{bm.get('nifty_sma200', 'N/A')} | "
        f"63-day Benchmark Trend: {bm.get('nifty_trend_63d_pct', 0.0):+.1f}% | "
        f"India VIX: {vix}"
    )
    from data_tools import format_sector_leaderboard_block
    sec_lb_block = format_sector_leaderboard_block(
        (state.get("portfolio_context") or {}).get("sector_leaderboard"),
        candidate_sector=state.get("sector"),
    )

    prompt = f"""You are the Indian & Global Macro News Catalyst Analyst for an Indian Wealth Management Office.
Analyze both **WORLD/GLOBAL MACRO NEWS** and **INDIAN COMPANY/MARKET NEWS** for {ticker}:
- Benchmark Macro Indicators: {bm_str}
{sec_lb_block}
- Company News, Global Macro Telemetry & World Headlines:
\"\"\"
{news}
\"\"\"

Audit Requirements:
1. Nuanced Regime Classification: Classify the macro environment into one of FOUR operational states based on Nifty 50 SMAs, 63d trend, and India VIX:
   - CONFIRMED_BULL_STAGE2 (Nifty > 50-SMA > 200-SMA, VIX < 18): Full risk-on deployment (up to 8 positions / 80–96% equity).
   - EARLY_RECOVERY_PIVOT (Nifty > 50-SMA but <= 200-SMA, or stabilizing with strong RS Alpha decoupling): Selective accumulation allowed at 60–75% equity deployment.
   - CHOPPY_ROTATION (Rangebound index): Focus strictly on sector-specific relative strength leaders.
   - ACTIVE_LIQUIDATION_BEAR (Nifty < 50-SMA AND < 200-SMA with VIX > 22): Defensive posture + 6.75% Liquid Fund parking.
2. Global World News & Spillover Audit: Explicitly judge how US Fed/10Y yields, S&P 500/Nasdaq risk tone, Brent Crude oil, USD/INR currency moves, and global geopolitics/tariffs impact {ticker} (e.g., IT exports benefit from Nasdaq risk-on/weak INR; Ports/Energy/Consumers react to crude, trade tariffs, and global freight).
3. Earnings Blackout Check & Domestic Tailwinds: Flag caution only if quarterly results are within < 5 trading days, and highlight PLI, capex, or domestic sector catalysts. Keep concise and factual."""

    llm = get_quick_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt)
    report = extract_text_content(response)
    return {"news_macro_report": report}


# ---------------------------------------------------------
# Stage 2: Dialectical Bull/Bear Debate
# ---------------------------------------------------------

def bull_researcher_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Constructs high-conviction bullish thesis grounded in Stage 1 reports."""
    ticker = state["ticker"]
    print(f"  -> [4/8] Bull Researcher building upside thesis for {ticker}...", flush=True)
    tech_rep = state.get("technical_report", "")
    fund_rep = state.get("fundamental_report", "")
    news_rep = state.get("news_macro_report", "")
    past_bears = state.get("bear_arguments", [])

    if _is_mock_mode():
        arg = f"Bull Thesis for {ticker}: Strong Stage-2 momentum, sound fundamentals, and high relative strength."
        args = list(state.get("bull_arguments", [])) + [arg]
        return {"bull_arguments": args, "debate_round": state.get("debate_round", 0) + 1}

    tech = state.get("technicals") or {}
    sma_20 = tech.get("sma_20", "N/A")

    prompt = f"""You are the Bull Equity Researcher in a high-conviction Indian Wealth Management Office.
Build a falsifiable, probability-weighted bullish case for {ticker} based strictly on these analyst reports:
- Technical Report: {tech_rep}
- Fundamental Report: {fund_rep}
- News/Macro Report: {news_rep}
- Previous Bear Rebuttals (if any): {past_bears}

FALSIFIABLE THESIS MANDATE:
1. Catalyst & Acceleration: State the exact fundamental/technical driver (RS Alpha, earnings acceleration / PE compression, or order book).
2. Opportunity Cost vs 6.75% Liquid Fund: Quantify why deploying capital here beats sitting in overnight liquid yield given >= 2.5:1 R:R.
3. Explicit Invalidation Trigger: State the exact price level or metric that would falsify your bullish thesis within 15 trading days (e.g., "Invalidated on a daily close below 20-SMA ₹{sma_20} or volume dry-up below 0.7x")."""

    llm = get_quick_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt)
    arg = extract_text_content(response)
    new_args = list(state.get("bull_arguments", [])) + [arg]
    return {"bull_arguments": new_args, "debate_round": state.get("debate_round", 0) + 1}


def bear_researcher_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Red-teams the bullish case, citing past post-mortems and structural risks."""
    ticker = state["ticker"]
    print(f"  -> [5/8] Bear Researcher red-teaming vulnerabilities for {ticker}...", flush=True)
    bull_args = state.get("bull_arguments", [])
    lessons = state.get("episodic_lessons", "")
    fund_rep = state.get("fundamental_report", "")
    tech_rep = state.get("technical_report", "")
    tech = state.get("technicals") or {}
    fund = state.get("fundamentals") or {}
    risk_m = (state.get("portfolio_context") or {}).get("risk_metrics") or {}
    hard_stop = tech.get("hard_stop_price", "N/A")
    min_target = tech.get("min_valid_target", "N/A")

    if _is_mock_mode():
        arg = f"Bear Counter for {ticker}: Check valuation stretch and market regime risk off."
        args = list(state.get("bear_arguments", [])) + [arg]
        return {"bear_arguments": args}

    prompt = f"""You are the Bear Equity Researcher (Chief Red-Teamer) in an Indian Wealth Management Office.
Attack and stress-test the bullish thesis for {ticker}.
- Bull's Arguments: {bull_args}
- Fundamental Report: {fund_rep}
- Technical Report: {tech_rep}
- Quantitative Risk Context: PEG={fund.get('peg_ratio', 'N/A')} | Max 63d Pairwise Correlation={risk_m.get('max_correlation', 0.0)} with {risk_m.get('most_correlated_holding', 'NONE')} | Open Portfolio Heat={risk_m.get('open_risk_pct', 0.0)}%
- Past Post-Mortem Failure Lessons Learned by this firm:
\"\"\"
{lessons}
\"\"\"

QUANTIFIED RED-TEAM MANDATE:
1. Specific Failure Mechanism: Do NOT write generic warnings ("macro headwinds" or "rich valuation"). State the exact mechanism that would push {ticker} down to its hard stop-loss (₹{hard_stop}) within 30 days.
2. Stop-Out Probability Estimate: Explicitly estimate the probability of hitting ₹{hard_stop} before ₹{min_target} (< 20%, 20%–35%, or > 35%) and justify using PEG, CFO/PAT, or pairwise correlation data.
3. Proportional Sizing Recommendation: Recommend a concrete position size adjustment (e.g., 8% instead of 14%) unless a fatal governance/earnings blackout exists."""

    llm = get_quick_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt)
    arg = extract_text_content(response)
    new_args = list(state.get("bear_arguments", [])) + [arg]
    return {"bear_arguments": new_args}


def research_manager_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Adjudicates Bull/Bear debate using deep_think_llm (Pro with Flash fallback)."""
    ticker = state["ticker"]
    print(f"  -> [6/8] Research Manager synthesizing debate for {ticker}...", flush=True)
    bulls = state.get("bull_arguments", [])
    bears = state.get("bear_arguments", [])
    scorecard = state.get("agent_scorecard", "")

    if _is_mock_mode():
        proposal = (
            f"Research Manager Synthesis for {ticker}: Bull momentum confirmed, "
            f"bear cautions noted. Proceed to Risk Committee with moderate conviction."
        )
        return {"research_proposal": proposal}

    lessons = state.get("episodic_lessons", "")
    ml_signal = _format_ml_signal_line(state)
    from data_tools import format_sector_leaderboard_block
    sec_lb_block = format_sector_leaderboard_block(
        (state.get("portfolio_context") or {}).get("sector_leaderboard"),
        candidate_sector=state.get("sector"),
    )

    prompt = f"""You are the Research Manager for an Indian Wealth Management Office.
Synthesize the dialectical debate for {ticker}:
- Agent Scorecard (Historical Hit Rates): {scorecard}
- Stage -1 Quant ML Signal: {ml_signal}
{sec_lb_block}
- Historical Guardrail Rules (Learned from Past Trade Failures):
\"\"\"
{lessons}
\"\"\"
- Bull Case: {bulls}
- Bear Case: {bears}

CONVICTION SCORING & GUARDRAIL RESOLUTION RUBRIC:
Start with a base score of 50 and adjust:
- +20 pts if 63-day RS Alpha vs Nifty 50 > +0.02 (decoupled leadership).
- +15 pts if Stage-2 aligned OR reclaiming 50-SMA during an index pullback.
- +15 pts if ROE >= 15% (or >= 14% for Financials) with positive OCF/earnings trajectory.
- +10 pts if 63-day RS Alpha > +0.15 (elite institutional accumulation) OR 20d Volume Ratio >= 1.2x.
- +10 pts if ML Win Probability (Triple-Barrier 20d) >= 60.0%; -10 pts caution penalty if ML Win Probability < 45.0% (when available).
- -10 pts (Soft Penalty, NOT a hard veto) if 20d Volume Ratio is between 0.75x and 1.05x.
- -15 pts ONLY if Nifty 50 is below BOTH its 50-SMA AND 200-SMA (true bear liquidation; do NOT penalize when Nifty > 50-SMA).

If Final Conviction Score >= 60: Recommend PROCEED (BUY with appropriate regime sizing).
If Final Conviction Score < 60: Recommend VETO (HOLD).

REGIME-ADAPTIVE SYNTHESIS INSTRUCTIONS:
- Soft Conviction Penalties over Binary Bans: Do NOT issue binary hard vetoes solely based on past trade scars. If a historical post-mortem rule is triggered, treat it as a conviction deduction rather than an absolute roadblock. Allow a HIGH-conviction override if 63-day RS Alpha exceeds +0.05 and the setup demonstrates strong earnings quality.
- Opportunity Cost vs Inaction Bias: Actively weigh opportunity cost against capital preservation. A static post-mortem rule must NOT override an asymmetric setup satisfying >= 2.5:1 Risk-to-Reward and strong relative strength alpha (> 0.03).
- Resolve Rule Conflict: If the benchmark is below its 50/200 SMA, Rule #137 (50% position sizing, max 6% NAV) takes precedence over Rule #136 (blanket veto) for stocks with positive 63d RS Alpha.
- Early Rebound Volume: In market consolidations or relief rebounds (Nifty RSI < 42 or below moving averages), accept 20-day volume ratio >= 0.80x-0.85x for high relative strength leaders rather than strictly requiring 1.2x.
- Dynamic Overextension: Allow 25–35% extension above 50-SMA for structural compounders with institutional accumulation.

Deliver an executive synthesis:
1. Final Conviction Score (0–100) with detailed rubric points breakdown.
2. Verdict: Does the bullish edge outweigh the red-team risks and comply with past mistake guardrails?
3. Decisive Catalyst or Vulnerability.
4. Recommended Stance for the Risk Committee (Proceed / Veto)."""

    llm = get_deep_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt, is_deep_think=True)
    proposal = extract_text_content(response)
    return {"research_proposal": proposal}


# ---------------------------------------------------------
# Stage 3: Unified Risk Committee (Consolidated Node)
# ---------------------------------------------------------

def risk_committee_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Unified Stage 3 Risk Committee: Audits Aggressive, Neutral, and Conservative risk angles in a single call."""
    ticker = state["ticker"]
    print(f"  -> [7/8] Risk Committee (Aggressive, Neutral, Conservative) auditing {ticker}...", flush=True)
    proposal = state.get("research_proposal", "")
    tech = state["technicals"]
    sector = state["sector"]
    p_ctx = state["portfolio_context"]
    regime = state["market_regime"]
    vix = state["india_vix"]

    latest_close = float(tech.get("latest_close", 100.0))
    hard_stop = float(tech.get("hard_stop_price", round(latest_close * 0.95, 2)))
    min_target = float(tech.get("min_valid_target", round(latest_close * 1.15, 2)))
    risk_per_share = float(tech.get("risk_per_share", round(latest_close - hard_stop, 2)))
    sector_exposure = p_ctx.get("sector_weights", {}).get(sector, 0.0)
    risk_m = p_ctx.get("risk_metrics") or {}
    open_risk_pct = float(risk_m.get("open_risk_pct", 0.0) or 0.0)
    open_risk_inr = float(risk_m.get("open_risk_inr", 0.0) or 0.0)
    max_corr = float(risk_m.get("max_correlation", 0.0) or 0.0)
    corr_holding = risk_m.get("most_correlated_holding", "NONE")
    heat_status = risk_m.get("heat_status", "ZERO_HEAT_FULL_CAPACITY")

    tm = state.get("timemachine_stats") or {}
    if tm.get("available"):
        h_wr = f"{tm['historical_setup_win_rate']:.1%} (n={tm.get('historical_setup_matches', 0)})" if tm.get("historical_setup_win_rate") is not None else "Insufficient matches"
        tm_line = (
            f"Pre-Trade Monte Carlo ({tm.get('n_sims', 2000)} paths, {tm.get('horizon_days', 20)}d): "
            f"P(Target before Stop)={tm.get('prob_target_before_stop', 0.0):.1%} | "
            f"P(Gap <= Stop)={tm.get('prob_gap_below_stop', 0.0):.1%} | "
            f"Median MAE={tm.get('median_max_adverse_excursion_pct', 0.0):+.2f}% | "
            f"Historical Setup Win Rate={h_wr}"
        )
    else:
        tm_line = "Pre-Trade Monte Carlo: Unavailable (rely on ATR/R:R & ML probability)."
    ml_signal = _format_ml_signal_line(state)

    if _is_mock_mode():
        verdict = RiskCommitteeVerdict(
            aggressive_view=f"Aggressive View: Strong RS Alpha ({tech.get('rs_alpha_63d')}) justifies deployment.",
            neutral_view=f"Neutral View: Sector '{sector}' exposure is {sector_exposure*100:.1f}% (cap: 35%). Open Risk Heat {open_risk_pct}% ({heat_status}); Max Correlation {max_corr} with {corr_holding}.",
            conservative_view=f"Conservative View: Hard stop at ₹{hard_stop} (risk ₹{risk_per_share}/share). Regime {regime}.",
            recommended_action="BUY" if regime != "BEAR_RISK_OFF" else "HOLD",
            risk_approved=regime != "BEAR_RISK_OFF",
            hard_stop_price=hard_stop,
            target_price=min_target
        )
        return {
            "aggressive_risk_view": verdict.aggressive_view,
            "neutral_risk_view": verdict.neutral_view,
            "conservative_risk_view": verdict.conservative_view,
            "risk_committee_verdict": verdict.model_dump()
        }

    bm = state.get("benchmark_context") or {}
    bm_str = f"Nifty 50: ₹{bm.get('nifty_close', 'N/A')} | 50 SMA: ₹{bm.get('nifty_sma50', 'N/A')} | 200 SMA: ₹{bm.get('nifty_sma200', 'N/A')} | 63d Trend: {bm.get('nifty_trend_63d_pct', 0.0):+.1f}% | India VIX: {vix}"
    horizon = state.get("horizon_mode") or "SWING_5D"
    held_pos = p_ctx.get("held_position") or next((p for p in (p_ctx.get("active_positions") or []) if p.get("ticker") == ticker), None)
    held_banner = ""
    if held_pos:
        avg_e = float(held_pos.get("avg_price", latest_close) or latest_close)
        qty_e = int(held_pos.get("qty", 1) or 1)
        pos_w = (qty_e * latest_close / max(float(p_ctx.get("total_nav", 1.0) or 1.0), 1.0)) * 100.0
        pnl_e = ((latest_close / max(avg_e, 1e-6)) - 1.0) * 100.0
        held_banner = (
            f"\nACTIVE HOLDING AUDIT (ALREADY OWNED): Qty {qty_e} @ Entry ₹{avg_e:,.2f} "
            f"(Current P&L: {pnl_e:+.2f}%, Weight: {pos_w:.1f}% NAV, Stop ₹{held_pos.get('stop_loss')}).\n"
            f"- Issue recommended_action = 'VETO' (risk_approved = False) to trigger SELL & free capital if this holding suffered structural breakdown "
            f"(Close < 50-SMA with negative 21d/63d RS Alpha, Close < 20-SMA on >=1.2x selling volume with RS21 < 0, or oversized >25% weight losing 20-SMA).\n"
        )

    prompt = f"""You are the Unified Risk Committee of an Indian Wealth Management Office.
Active Trading Horizon: {horizon}{held_banner}
You must conduct a rigorous, SELECTIVE three-angle risk audit on the trade proposal for {ticker}:

1. Aggressive Risk View (Alpha Maximizer):
   - Relative Strength: 21-Day RS Alpha = {tech.get('rs_alpha_21d', 'N/A')} | 63-Day RS Alpha = {tech.get('rs_alpha_63d')}
   - 52W High Proximity: {tech.get('dist_52w_high', 'N/A')} | Wilder RSI(14): {tech.get('rsi_14')} | Fast RSI(2): {tech.get('rsi_2', 'N/A')}
   - 20-Day Volume Ratio: {tech.get('volume_ratio_20d')}x | 5-Day Return: {tech.get('return_5d', 'N/A')}
   - Evaluate whether edge cleanly matches {horizon} (for INTRADAY_O2C: bull-thrust volume >= 1.3x or oversold >200SMA pullback RSI(2)<25; for SWING_5D: Near 52W High >= 0.90 + fresh 21d RS).

2. Neutral Risk View (Portfolio Structurer):
   - Sector: {sector} | Current Sector Exposure: {sector_exposure*100:.1f}% (Hard Cap: {MAX_SECTOR_EXPOSURE_PCT*100}%)
   - True Open Risk (Portfolio Heat): {open_risk_pct}% of NAV (₹{open_risk_inr:,.0f}) — Status: {heat_status}
   - Max 63-Day Return Correlation: {max_corr} with {corr_holding} (Cap size at 8% if correlation > 0.75)
   - Active Positions: {len(p_ctx.get('active_positions', []))}
   - Available Cash: ₹{p_ctx.get('cash', 0):,.2f} | NAV: ₹{p_ctx.get('total_nav', 0):,.2f}
   - Small-Account Whole-Share Check: 1 share = ₹{latest_close:,.2f} ({(latest_close/max(p_ctx.get('total_nav', 1), 1))*100:.1f}% of NAV). Reject if single share forces > 22% concentration.
   - Verify sector concentration compliance, portfolio heat, pairwise correlation, and risk-free parking yield.

3. Conservative CRO View (Capital Protector & Selectivity Auditor):
   - Benchmark Indicators: {bm_str}
   - {ml_signal}
   - {tm_line}
   - ANCHORED CURRENT MARKET PRICE (CMP): ₹{latest_close}
   - ANCHORED HARD STOP-LOSS: ₹{hard_stop} (Exact risk per share = ₹{risk_per_share})
   - MINIMUM VALID TARGET: ₹{min_target} (Satisfies >= 2.5:1 Risk-to-Reward)
   - Circuit Warning: {tech.get('circuit_limit_warning')}
   - CRITICAL CRO INSTRUCTION: DO NOT recalculate or hallucinate new price numbers. You MUST use hard_stop_price = {hard_stop} and target_price >= {min_target}.
   - GENUINE SELECTIVITY MANDATE (NO RUBBER-STAMPING): Never approve every candidate by default. Set recommended_action = "HOLD" and risk_approved = False whenever:
     * INTRADAY_O2C setup is overextended (RSI_14 > 70 or 5D gain > +10% in a bull rally) or fights clear global macro risk (e.g., export IT on Nasdaq < -1.5% selloff, or low-beta defensives during risk-on V-rebounds).
     * Breakout lacks institutional volume (< 1.0x) outside an oversold RSI(2)<25 mean-reversion bounce.
     * SWING_5D setup sits far from 52W highs (< 0.88) or has negative 21-day RS Alpha.
   - REGIME-PROPORTIONAL SIZING (When risk_approved = True):
     * CONFIRMED_BULL_STAGE2 / EARLY_RECOVERY_PIVOT: Approve 12%–15% NAV for top 3-4 elite leaders rather than diluting across 8 marginal names.
     * CHOPPY_ROTATION: Approve 8%–10% NAV only on sharp oversold dips (RSI(2) < 25 above 200-SMA) or exceptional leaders.
     * ACTIVE_LIQUIDATION_BEAR: Approve 5%–6% NAV strictly for decoupled leaders; otherwise HOLD in 6.75% Liquid Fund.

Research Proposal Under Review:
\"\"\"
{proposal}
\"\"\"

Output your combined audit adhering to the strict RiskCommitteeVerdict schema."""

    llm = get_deep_think_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(RiskCommitteeVerdict)
    try:
        verdict = paced_llm_invoke(structured_llm, prompt, is_deep_think=True, schema=RiskCommitteeVerdict)
        if isinstance(verdict, RiskCommitteeVerdict):
            # Guardrails to prevent any numeric hallucination
            verdict.hard_stop_price = hard_stop
            if verdict.target_price < min_target:
                verdict.target_price = min_target
            return {
                "aggressive_risk_view": verdict.aggressive_view,
                "neutral_risk_view": verdict.neutral_view,
                "conservative_risk_view": verdict.conservative_view,
                "risk_committee_verdict": verdict.model_dump()
            }
        return {
            "aggressive_risk_view": str(verdict),
            "neutral_risk_view": str(verdict),
            "conservative_risk_view": str(verdict),
            "risk_committee_verdict": None
        }
    except Exception as e:
        logger.error(f"Error in unified risk committee for {ticker}: {e}")
        fallback = RiskCommitteeVerdict(
            aggressive_view=f"Fallback aggressive review due to parsing error: {e}",
            neutral_view=f"Fallback neutral review: Sector weight {sector_exposure*100:.1f}%.",
            conservative_view=f"Fallback conservative review: Stop loss ₹{hard_stop}.",
            recommended_action="HOLD",
            risk_approved=False,
            hard_stop_price=hard_stop,
            target_price=min_target
        )
        return {
            "aggressive_risk_view": fallback.aggressive_view,
            "neutral_risk_view": fallback.neutral_view,
            "conservative_risk_view": fallback.conservative_view,
            "risk_committee_verdict": fallback.model_dump()
        }


# ---------------------------------------------------------
# Legacy Individual Risk Nodes (Preserved for Backwards Compatibility)
# ---------------------------------------------------------

def aggressive_risk_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Advocates maximizing upside when relative strength and catalysts align."""
    ticker = state["ticker"]
    print(f"  -> Aggressive Risk Officer auditing {ticker}...", flush=True)
    proposal = state.get("research_proposal", "")
    tech = state["technicals"]

    if _is_mock_mode():
        view = f"Aggressive Risk View for {ticker}: RS Alpha is positive ({tech.get('rs_alpha_63d')}). Full size justified if approved."
        return {"aggressive_risk_view": view}

    prompt = f"""You are the Aggressive Risk Manager (Alpha Maximizer).
Evaluate {ticker} with:
- Proposal: {proposal}
- 63-Day RS Alpha vs Nifty 50: {tech.get('rs_alpha_63d')}
- 20-Day Volume Ratio: {tech.get('volume_ratio_20d')}x
Argue for maximum allowed capital allocation if strong alpha exists."""

    llm = get_quick_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt)
    view = extract_text_content(response)
    return {"aggressive_risk_view": view}


def neutral_risk_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Audits portfolio concentration, sector caps (30%), and liquidity."""
    ticker = state["ticker"]
    print(f"  -> Neutral Risk Officer auditing concentration for {ticker}...", flush=True)
    sector = state["sector"]
    p_ctx = state["portfolio_context"]

    sector_exposure = p_ctx.get("sector_weights", {}).get(sector, 0.0)

    if _is_mock_mode():
        view = f"Neutral Risk View for {ticker}: Current sector '{sector}' weight is {sector_exposure*100:.1f}% (cap: 30%). Compliant."
        return {"neutral_risk_view": view}

    prompt = f"""You are the Neutral Risk Officer (Portfolio Structurer).
Audit {ticker} against concentration rules:
- Sector: {sector} (Current Exposure: {sector_exposure*100:.1f}%, Hard Cap: {MAX_SECTOR_EXPOSURE_PCT*100}%)
- Active Positions: {len(p_ctx.get('active_positions', []))}
- Available Cash: ₹{p_ctx.get('cash', 0):,.2f}

Verify that adding {ticker} respects the 30% sector cap and provides adequate portfolio diversification."""

    llm = get_quick_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt)
    view = extract_text_content(response)
    return {"neutral_risk_view": view}


def conservative_risk_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Enforces stop-loss, 2.5:1 R:R, and vetoes earnings blackouts / bear regimes."""
    ticker = state["ticker"]
    print(f"  -> Conservative Risk Officer auditing stop-loss & risk/reward for {ticker}...", flush=True)
    regime = state["market_regime"]
    vix = state["india_vix"]
    tech = state["technicals"]

    if _is_mock_mode():
        view = f"Conservative Risk View for {ticker}: Stop-loss at ₹{tech.get('hard_stop_price')}, target ₹{tech.get('min_valid_target')}. Regime {regime}."
        return {"conservative_risk_view": view}

    bm = state.get("benchmark_context") or {}
    bm_str = f"Nifty 50: ₹{bm.get('nifty_close', 'N/A')} | 50 SMA: ₹{bm.get('nifty_sma50', 'N/A')} | 200 SMA: ₹{bm.get('nifty_sma200', 'N/A')} | India VIX: {vix}"

    prompt = f"""You are the Conservative Risk Officer (Chief Risk Officer & Capital Protector).
Audit {ticker} with strict risk veto rules:
- Benchmark Indicators: {bm_str}
- Pre-Calculated Hard Stop: ₹{tech.get('hard_stop_price')}
- Minimum Valid Target: ₹{tech.get('min_valid_target')} (>= 2.5:1 R:R)
- Circuit Limit Warning: {tech.get('circuit_limit_warning')}

Evaluate:
1. Is the 2.5:1 Risk-to-Reward ratio strictly achievable?
2. Do broader benchmark indicators (e.g. Nifty below moving averages or elevated VIX) justify an outright VETO? Keep concise."""

    llm = get_quick_think_llm(temperature=0.1)
    response = paced_llm_invoke(llm, prompt)
    view = extract_text_content(response)
    return {"conservative_risk_view": view}


# ---------------------------------------------------------
# Stage 4: Lead Portfolio Manager
# ---------------------------------------------------------

def portfolio_manager_node(state: InvestmentFirmState) -> Dict[str, Any]:
    """Synthesizes all inputs and outputs strict structured TradeDecision using deep_think_llm."""
    ticker = state["ticker"]
    
    # Zero-Token Short-Circuit Check
    if state.get("hard_veto_triggered") and state.get("trade_decision"):
        return {"trade_decision": state["trade_decision"]}

    tech = state["technicals"]
    regime = state["market_regime"]
    scorecard = state.get("agent_scorecard", "")
    proposal = state.get("research_proposal", "")
    p_ctx = state["portfolio_context"]
    fund = state.get("fundamentals", {})
    sector = state.get("sector", "")
    industry = fund.get("industry", "")

    latest_close = float(tech.get("latest_close", 100.0))
    hard_stop = float(tech.get("hard_stop_price", round(latest_close * 0.95, 2)))
    min_target = float(tech.get("min_valid_target", round(latest_close * 1.15, 2)))
    sma_50 = float(tech.get("sma_50", 0.0) or 0.0)

    # Financial institution detection
    is_financial = any(fin in sector.lower() or fin in industry.lower()
                       for fin in ["bank", "financial", "nbfc", "lending", "insurance"])
    earnings_growth = float(fund.get("earnings_growth", 0.0) or 0.0)

    held_pos = p_ctx.get("held_position") or next((p for p in (p_ctx.get("active_positions") or []) if p.get("ticker") == ticker), None)
    is_held = held_pos is not None

    # Deterministic Hard Vetoes (backup if short-circuit did not trigger)
    is_defensive = sector.lower() in ["healthcare", "pharmaceuticals", "pharma"] or "pharma" in industry.lower() or "defense" in industry.lower()
    has_strong_rs = float(tech.get("rs_alpha_63d", 0.0) or 0.0) >= 0.03 and float(fund.get("operating_cash_flow", 0.0) or 0.0) > 0
    if not is_financial and not (is_defensive and has_strong_rs) and earnings_growth < -0.20:
        decision = TradeDecision(
            ticker=ticker,
            action="SELL" if is_held else "HOLD",
            conviction="HIGH" if is_held else "LOW",
            allocation_pct=0.0,
            entry_price=latest_close,
            stop_loss_price=hard_stop,
            target_price=min_target,
            holding_horizon_days=30,
            rationale=f"Deterministic Hard {'Exit' if is_held else 'Veto'}: Severe earnings contraction of {earnings_growth*100:.1f}% (< -20%) violates capital preservation rules."
        )
        return {"trade_decision": decision.model_dump()}

    bm = state.get("benchmark_context") or {}
    bm_close = float(bm.get("nifty_close", 0.0) or 0.0)
    bm_sma50 = float(bm.get("nifty_sma50", 0.0) or 0.0)
    benchmark_downtrend = (bm_close > 0 and bm_sma50 > 0 and bm_close < bm_sma50) or (regime == "BEAR_RISK_OFF")
    rs_alpha = float(tech.get("rs_alpha_63d", 0.0) or 0.0)
    is_structural_breakdown = (sma_50 > 0 and latest_close < sma_50 * 0.97) or (sma_50 > 0 and latest_close < sma_50 and rs_alpha <= 0.0)

    if benchmark_downtrend and is_structural_breakdown:
        decision = TradeDecision(
            ticker=ticker,
            action="SELL" if is_held else "HOLD",
            conviction="HIGH" if is_held else "LOW",
            allocation_pct=0.0,
            entry_price=latest_close,
            stop_loss_price=hard_stop,
            target_price=min_target,
            holding_horizon_days=30,
            rationale=f"Deterministic Hard {'Exit' if is_held else 'Veto'}: In benchmark corrective downtrend, price ₹{latest_close} is below 50 SMA ₹{sma_50}."
        )
        return {"trade_decision": decision.model_dump()}

    print(f"  -> [8/8] Lead Portfolio Manager synthesizing & issuing final order for {ticker}...", flush=True)

    # Fallback / Mock Mode (Rule Book v2.0 Fail-Closed Policy)
    if _is_mock_mode():
        rs21_m = float(tech.get("rs_alpha_21d", 0.0) or 0.0)
        sma_20 = float(tech.get("sma_20", 0.0) or 0.0)
        nav_m = max(float(p_ctx.get("total_nav", 1.0) or 1.0), 1.0)
        held_wt_m = (int(held_pos.get("qty", 1) or 1) * latest_close / nav_m) if (is_held and held_pos) else 0.0
        broken_50 = is_held and sma_50 > 0 and latest_close < sma_50 and (rs21_m < 0.0 or rs_alpha < 0.0)
        oversized_broken_20 = is_held and held_wt_m > 0.25 and sma_20 > 0 and latest_close < sma_20 and rs21_m < 0.0

        if broken_50 or oversized_broken_20:
            action = "SELL"
            rat = (
                f"Defensive mock-mode EXIT for {ticker}: "
                + ("broken below 50-SMA with negative RS." if broken_50 else f"oversized ({held_wt_m*100:.1f}% NAV) below 20-SMA with negative 21d RS.")
            )
        elif not is_held and not ticker.startswith(("MOCK_", "TEST_")):
            # Fail-Closed: Never execute blind live BUYs when GOOGLE_API_KEY is unconfigured
            action = "HOLD"
            rat = f"Fail-Closed Rule Book Guard: Live BUY for {ticker} blocked while GOOGLE_API_KEY is unconfigured (mock mode)."
        else:
            action = "BUY" if (tech.get("stage2_uptrend") and regime != "BEAR_RISK_OFF") else "HOLD"
            rat = f"Automated evaluation for {ticker}: Regime {regime}, Stage-2={tech.get('stage2_uptrend')}, Held={is_held}."
        alloc = min(MAX_SINGLE_STOCK_PCT, 0.08) if action == "BUY" else 0.0
        decision = TradeDecision(
            ticker=ticker,
            action=action,
            conviction="HIGH" if action in ("BUY", "SELL") else "LOW",
            allocation_pct=alloc,
            entry_price=latest_close,
            stop_loss_price=hard_stop,
            target_price=min_target,
            holding_horizon_days=30,
            rationale=rat,
        )
        return {"trade_decision": decision.model_dump()}

    lessons = state.get("episodic_lessons", "")
    risk_verdict = state.get("risk_committee_verdict") or {}
    verdict_summary = json.dumps(risk_verdict, indent=2) if risk_verdict else "Unified risk audit complete."
    horizon = state.get("horizon_mode") or "SWING_5D"
    risk_m = p_ctx.get("risk_metrics") or {}
    open_risk_pct = float(risk_m.get("open_risk_pct", 0.0) or 0.0)
    open_risk_inr = float(risk_m.get("open_risk_inr", 0.0) or 0.0)
    max_corr = float(risk_m.get("max_correlation", 0.0) or 0.0)
    corr_holding = risk_m.get("most_correlated_holding", "NONE")
    heat_status = risk_m.get("heat_status", "ZERO_HEAT_FULL_CAPACITY")

    pm_held_block = ""
    if is_held and held_pos:
        avg_e = float(held_pos.get("avg_price", latest_close) or latest_close)
        qty_e = int(held_pos.get("qty", 1) or 1)
        pos_w = (qty_e * latest_close / max(float(p_ctx.get("total_nav", 1.0) or 1.0), 1.0)) * 100.0
        pnl_e = ((latest_close / max(avg_e, 1e-6)) - 1.0) * 100.0
        pm_held_block = (
            f"\nACTIVE HOLDING EXIT AUDIT (POSITION CURRENTLY OWNED: {qty_e} sh @ ₹{avg_e:,.2f} | P&L {pnl_e:+.2f}% | Weight {pos_w:.1f}%):\n"
            f"   - Do NOT default to HOLD if this existing holding is broken! Output `action = \"SELL\"` and `allocation_pct = 0.0` to rotate capital out whenever:\n"
            f"     * Price broke below 50-SMA (₹{sma_50:,.2f}) with negative 21d or 63d RS Alpha;\n"
            f"     * OR price broke below 20-SMA (₹{tech.get('sma_20', 'N/A')}) on >= 1.2x selling volume with negative 21d RS Alpha;\n"
            f"     * OR oversized small-account holding (> 25% NAV) broke below 20-SMA with negative 21d RS Alpha;\n"
            f"     * OR Risk Committee issued `recommended_action = \"VETO\"` / `risk_approved = False` citing thesis invalidation.\n"
            f"   - Output `action = \"HOLD\"` ONLY when the held stock remains healthy above trend support.\n"
        )

    from data_tools import format_sector_leaderboard_block
    sec_lb_block = format_sector_leaderboard_block(
        p_ctx.get("sector_leaderboard"),
        candidate_sector=sector,
    )

    prompt = f"""You are the Lead Portfolio Manager of an Indian Wealth Management Office.
Active Trading Horizon: {horizon}{pm_held_block}
{sec_lb_block}
You have the final authority to issue an execution order for {ticker}.

Mandatory Rules:
1. Weight analyst and debate claims using historical hit rates from the agent scorecard:
   {scorecard}
2. Institutional Memory Guardrails (Rules Learned From Past Trade Failures):
\"\"\"
{lessons}
\"\"\"
3. Selective Conviction & Alpha Discipline (Reject Marginal Setups!):
   - Do NOT rubber-stamp every Stage-1 stock with BUY. Concentrating capital into the top 3-4 highest-edge setups (or holding 6.75% Liquid Fund) beats owning mediocre marginal candidates that lag Nifty 50.
   - Follow RULEBOOK.md v2.0 strictly: reject `circuit_limit_warning = True`, thin-volume drift (`vol < 0.80x` standard, `0.70x` hard floor), sector weights above {MAX_SECTOR_EXPOSURE_PCT*100:.0f}%, non-financial negative OCF, and entries inside 3-day earnings blackouts.
   - If the Risk Committee issued `risk_approved = False` or `recommended_action = "HOLD"` due to overextension (`RSI_14 > 70`), weak 21d RS momentum, low volume, or global macro mismatch, issue `action = "HOLD"` and `allocation_pct = 0.0`.
   - Horizon Alignment ({horizon}):
     * INTRADAY_O2C: Set holding_horizon_days = 1. Only BUY clean bull-thrust volume breakouts (`Vol >= 1.3x`, `RSI <= 70`) or sharp >200-SMA pullbacks (`RSI(2) < 25`); reject tired multi-day rallies or conflicting sector macro bets.
     * SWING_5D: Set holding_horizon_days = 5. Prioritize near-52W-high (`>= 0.90`) leaders with positive 21d RS Alpha over stale slow movers.
     * POSITIONAL_60D: Set holding_horizon_days = 30 to 90 for mid/large-cap structural compounders.
4. Hard Stops: NEVER set stop_loss_price above ₹{hard_stop} (Pre-calculated boundary).
5. Asymmetric Target: target_price MUST satisfy at least ₹{min_target} (>= 2.5:1 Risk-to-Reward).
6. Sizing Tiers & Capital Allocation (Never issue 1%-4% micro-allocations when buying):
   - Tier 1 (Highest Conviction + Clean Horizon Fit): allocation_pct = 0.12 to 0.15 (12%–15% NAV).
   - Tier 2 (Standard Bull / Recovery Pivot): allocation_pct = 0.08 to 0.12 (8%–12% NAV).
   - Tier 3 (CHOPPY_ROTATION): allocation_pct = 0.08 to 0.10.
   - Tier 4 (ACTIVE_LIQUIDATION_BEAR): allocation_pct = 0.05 to 0.06 strictly for decoupled leaders, else HOLD (parked in 6.75% Liquid Fund).
7. Tax & Treasury Awareness (Indian Union Budget Rules):
   - Unallocated cash earns 6.75% risk-free Liquid Fund yield. Avoid needless STCG churn (20%) when marginal expected edge does not beat holding Nifty 50 + friction.

Inputs:
- Ticker: {ticker} | Horizon Mode: {horizon} | Sector: {sector}
- Key Metrics: Close=₹{latest_close}, 21d RS={tech.get('rs_alpha_21d', 'N/A')}, 63d RS={tech.get('rs_alpha_63d')}, Vol={tech.get('volume_ratio_20d')}x, RSI(14)={tech.get('rsi_14')}, RSI(2)={tech.get('rsi_2', 'N/A')}, 52W Prox={tech.get('dist_52w_high', 'N/A')}
- Benchmark Indicators: Nifty 50: ₹{bm.get('nifty_close', 'N/A')} (50 SMA: ₹{bm.get('nifty_sma50', 'N/A')}, 200 SMA: ₹{bm.get('nifty_sma200', 'N/A')}, 63d Trend: {bm.get('nifty_trend_63d_pct', 0.0):+.1f}%) | India VIX: {state['india_vix']}
- Pre-Calculated Risk Boundaries: Entry=₹{latest_close}, Stop=₹{hard_stop}, MinTarget=₹{min_target}
- Research Proposal: {proposal}
- Risk Committee Verdict:
{verdict_summary}
- Aggressive Risk View: {state.get('aggressive_risk_view', '')}
- Neutral Risk View: {state.get('neutral_risk_view', '')}
- Conservative Risk View: {state.get('conservative_risk_view', '')}
- Portfolio Cash: ₹{p_ctx.get('cash', 0):,.2f} | NAV: ₹{p_ctx.get('total_nav', 0):,.2f}
- Portfolio Heat & Correlation: Open Risk {open_risk_pct}% (₹{open_risk_inr:,.0f}, {heat_status}) | Max 63d Correlation {max_corr} with {corr_holding} (Cap allocation <= 0.08 if > 0.75 or HIGH_HEAT_REDUCE_SIZE)
- Portfolio Tax Context:
\"\"\"
{state.get('tax_context', 'No open positions.')}
\"\"\"
- Treasury & Sweep Context:
\"\"\"
{state.get('treasury_context', 'Standard cash reserves.')}
\"\"\"

Provide your final structured decision."""

    llm = get_deep_think_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(TradeDecision)
    try:
        decision = paced_llm_invoke(structured_llm, prompt, is_deep_think=True, schema=TradeDecision)
        if isinstance(decision, TradeDecision):
            # Guardrail checks
            if decision.stop_loss_price > hard_stop:
                decision.stop_loss_price = hard_stop
            if decision.target_price < min_target:
                decision.target_price = min_target
            if decision.allocation_pct > MAX_SINGLE_STOCK_PCT:
                decision.allocation_pct = MAX_SINGLE_STOCK_PCT
            if decision.action == "BUY" and (max_corr > 0.75 or heat_status == "HIGH_HEAT_REDUCE_SIZE"):
                decision.allocation_pct = min(decision.allocation_pct, 0.08)
            return {"trade_decision": decision.model_dump()}
        return {"trade_decision": decision}
    except Exception as e:
        logger.error(f"Error invoking structured portfolio manager for {ticker}: {e}")
        fallback_decision = TradeDecision(
            ticker=ticker,
            action="HOLD",
            conviction="LOW",
            allocation_pct=0.0,
            entry_price=latest_close,
            stop_loss_price=hard_stop,
            target_price=min_target,
            holding_horizon_days=30,
            rationale=f"Hold decision due to structured output parsing exception: {e}"
        )
        return {"trade_decision": fallback_decision.model_dump()}

