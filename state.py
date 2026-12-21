"""state.py — LangGraph TypedDict State & Strict Pydantic Output Schemas.

Defines the centralized multi-agent state container and the structured
decision and reflection models according to GEMINI.md specifications.
"""

from typing import TypedDict, Optional, Dict, Any, List, Literal
from pydantic import BaseModel, Field


class TradeDecision(BaseModel):
    """Structured output contract for the Lead Portfolio Manager (CoT-first ordering)."""
    step_by_step_synthesis: str = Field(
        default="",
        description="1) Regime & Open Risk Heat check, 2) Scorecard-weighted Bull vs Bear edge, 3) Tax/Treasury impact, 4) Final sizing justification."
    )
    ticker: str = Field(description="NSE ticker with .NS suffix, e.g., BEL.NS")
    action: Literal["BUY", "SELL", "HOLD"] = Field(description="Execution decision derived from step_by_step_synthesis")
    conviction: Literal["HIGH", "MEDIUM", "LOW"] = Field(description="Conviction level")
    allocation_pct: float = Field(ge=0.0, le=0.15, description="0.05-0.06 in Bear; 0.08-0.15 in Recovery/Bull Stage-2")
    entry_price: float = Field(description="Latest close / recommended entry price in INR")
    stop_loss_price: float = Field(description="Must be <= pre-calculated beta-adaptive hard_stop_price (2.5x to 3.0x ATR_14)")
    target_price: float = Field(description="Must satisfy >= 2.5x risk-to-reward ratio over stop distance")
    holding_horizon_days: int = Field(default=30, description="Review horizon in trading days (winners trailed via ATR)")
    rationale: str = Field(description="Concise 2-sentence executive summary for trade logs and Telegram alerts")


class TradePostMortem(BaseModel):
    """Structured output contract for the Post-Mortem Reflection Auditor (CoT-first ordering)."""
    root_cause_analysis: str = Field(
        default="",
        description="2-sentence diagnosis of why the thesis succeeded, failed, or missed upside."
    )
    outcome: Literal["WIN", "LOSS", "BREAKEVEN", "MISSED_WINNER", "MISSED_OPPORTUNITY"] = Field(description="Trade or veto outcome category")
    pnl_pct: float = Field(description="Net realized percentage gain/loss (or missed rally %)")
    applicable_regime: Literal["BULL_STAGE2", "CHOPPY_RANGE", "BEAR_RISK_OFF", "ALL_REGIMES"] = Field(
        default="ALL_REGIMES",
        description="The specific market regime where this rule applies. Bear-market rules MUST NOT be tagged ALL_REGIMES."
    )
    rule_polarity: Literal["DEFENSIVE_GUARDRAIL", "OPPORTUNITY_LEEWAY"] = Field(
        default="DEFENSIVE_GUARDRAIL",
        description="DEFENSIVE_GUARDRAIL if learned from a loss; OPPORTUNITY_LEEWAY if learned from a winner or missed rally."
    )
    primary_driver: Literal[
        "TECHNICAL_BREAKOUT_VALID",
        "FALSE_BREAKOUT_LOW_VOLUME",
        "FUNDAMENTAL_CATALYST_HIT",
        "EARNINGS_OR_SEBI_NEWS_SHOCK",
        "NIFTY_MACRO_SECTOR_DRAG",
        "STOP_LOSS_TOO_TIGHT",
        "OVER_DEFENSIVE_VETO_PARALYSIS",
        "FALSE_POSITIVE_VETO_MISSED_RALLY"
    ] = Field(description="Attributed primary driver of outcome")
    accurate_agent: Literal[
        "TECHNICAL", "FUNDAMENTAL", "NEWS_MACRO", "BULL_BEAR_DEBATE", "RISK_COMMITTEE", "NONE"
    ] = Field(description="Agent whose thesis was most accurate")
    failed_agent: Literal[
        "TECHNICAL", "FUNDAMENTAL", "NEWS_MACRO", "BULL_BEAR_DEBATE", "RISK_COMMITTEE", "NONE"
    ] = Field(description="Agent whose thesis had the fatal blindspot")
    actionable_rule: str = Field(description="Concrete 1-sentence conditional scoring rule (e.g., 'In [Regime], if [Condition], adjust conviction by [X] rather than issuing a blanket veto').")
    market_regime: Optional[str] = Field(default="ALL", description="Alias for applicable_regime for backward compatibility")
    rule_type: Optional[str] = Field(default="RISK_GUARDRAIL", description="Alias for rule_polarity for backward compatibility")


class RiskCommitteeVerdict(BaseModel):
    """Structured output contract for the Unified Risk Committee (CoT-first ordering)."""
    aggressive_view: str = Field(description="Aggressive risk critique evaluating alpha potential, RS momentum, and upside runway")
    neutral_view: str = Field(description="Neutral risk critique auditing sector concentration cap (35%), pairwise correlation, and portfolio heat")
    conservative_view: str = Field(description="Conservative CRO critique auditing ATR stop loss, 2.5:1 R:R, and regime sizing bounds")
    recommended_action: Literal["BUY", "HOLD", "VETO"] = Field(description="Consensus risk recommendation derived from the three views above")
    risk_approved: bool = Field(description="True if risk parameters satisfy institutional standards")
    hard_stop_price: float = Field(description="Exact verified hard stop-loss in INR")
    target_price: float = Field(description="Exact verified target price in INR")


class InvestmentFirmState(TypedDict):
    """Central state passed across all LangGraph nodes."""
    ticker: str
    sector: str
    market_regime: str                  # "BULL_STAGE2" | "CHOPPY_RANGE" | "BEAR_RISK_OFF"
    india_vix: float
    benchmark_context: Optional[Dict[str, Any]] # Raw Nifty 50 metrics: close, sma50, sma200, dist_52w, trend_63d
    portfolio_context: Dict[str, Any]   # Cash (INR), total NAV, active positions, sector weights
    technicals: Dict[str, Any]          # Pre-computed indicators + risk boundaries
    fundamentals: Dict[str, Any]        # Cached ratios + OCF/NetIncome quality check
    recent_news: str                    # Formatted headlines + upcoming quarterly results warning
    episodic_lessons: str               # Top 3 retrieved rules from trade_post_mortems
    agent_scorecard: str                # Rolling 30-trade accuracy string per agent
    
    # Tax & Treasury Context (Indian STCG/LTCG & Liquid Fund Sweep)
    tax_context: Optional[str]
    treasury_context: Optional[str]
    
    # Stage 1: Analyst Outputs
    technical_report: Optional[str]
    fundamental_report: Optional[str]
    news_macro_report: Optional[str]
    
    # Stage 2: Dialectical Debate State
    debate_round: int
    bull_arguments: List[str]
    bear_arguments: List[str]
    research_proposal: Optional[str]
    
    # Stage 3: Unified Risk Committee Outputs
    aggressive_risk_view: Optional[str]
    neutral_risk_view: Optional[str]
    conservative_risk_view: Optional[str]
    risk_committee_verdict: Optional[Dict[str, Any]]
    
    # Stage 4: Final Structured Decision
    trade_decision: Optional[Dict[str, Any]]
    
    # Stage -1 ML Quant Ranker Outputs
    ml_win_prob: Optional[float]
    ml_rank_percentile: Optional[float]

    # Pre-Trade Monte Carlo TimeMachine & Institutional Disclosure Catalyst Flags
    timemachine_stats: Optional[Dict[str, Any]]
    catalyst_flags: Optional[Dict[str, Any]]

    # Point-in-time and Short-circuit State Flags
    point_in_time_date: Optional[str]
    horizon_mode: Optional[str]         # "INTRADAY_O2C" | "SWING_5D" | "POSITIONAL_60D"
    hard_veto_triggered: Optional[bool]
    price_history_map: Optional[Dict[str, Any]]
    injected_rule_ids: Optional[List[int]]

