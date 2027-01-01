"""paper_broker.py — NSE Simulated Execution Engine & 5-Minute Intraday Guard.

Executes paper orders with realistic delivery transaction taxes (STT, SEBI,
stamp duty, and bid-ask slippage), and performs deterministic 5-minute stop/target checks.
"""

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
import yfinance as yf

from config import (
    MAX_ACTIVE_POSITIONS,
    MAX_SINGLE_STOCK_PCT,
    MAX_SECTOR_EXPOSURE_PCT,
    MAX_PORTFOLIO_RISK_PER_TRADE,
    DEFAULT_HOLDING_DAYS,
    STT_PCT,
    EXCHANGE_AND_SEBI_PCT,
    STAMP_DUTY_BUY_PCT,
    ESTIMATED_SLIPPAGE_PCT,
    REQUIRE_BROKER_CONFIRMATION,
    get_pending_orders_path,
)
from database import (
    get_portfolio_account,
    update_cash,
    get_all_positions,
    get_position,
    add_position,
    remove_position,
    update_position_stop_loss,
    log_trade,
    save_thesis_snapshot,
    get_open_thesis_snapshot,
    close_thesis_snapshot,
    get_ist_now,
    sweep_cash_to_liquid_fund,
    un_sweep_liquid_fund,
    accrue_liquid_fund_interest,
    log_tax_deduction,
)
from data_tools import get_yf_session, calculate_technical_indicators
from tax_engine import compute_capital_gains_tax
from state import TradeDecision

logger = logging.getLogger("wealth_agent_office.broker")


def get_tiered_slippage_pct(avg_turnover_inr: Optional[float] = None) -> float:
    """Returns liquidity-scaled slippage percentage based on 20-day avg daily turnover (INR)."""
    if avg_turnover_inr is None or float(avg_turnover_inr) <= 0.0:
        return ESTIMATED_SLIPPAGE_PCT
    turn = float(avg_turnover_inr)
    if turn >= 5e9:      # >= ₹500 Cr (large-cap)
        return 0.0005
    if turn >= 5e8:      # ₹50 Cr – ₹500 Cr (mid-cap)
        return 0.0010
    return 0.0018        # ₹10 Cr – ₹50 Cr (smaller / less liquid)


def compute_buy_charges(trade_value: float, avg_turnover_inr: Optional[float] = None) -> float:
    """Calculates STT, NSE turnover, SEBI, stamp duty, and liquidity-scaled slippage on buy."""
    slip = get_tiered_slippage_pct(avg_turnover_inr)
    pct = STT_PCT + EXCHANGE_AND_SEBI_PCT + STAMP_DUTY_BUY_PCT + slip
    return round(trade_value * pct, 2)


def compute_sell_charges(trade_value: float, avg_turnover_inr: Optional[float] = None) -> float:
    """Calculates STT, NSE turnover, SEBI, and liquidity-scaled slippage on sell (no stamp duty)."""
    slip = get_tiered_slippage_pct(avg_turnover_inr)
    pct = STT_PCT + EXCHANGE_AND_SEBI_PCT + slip
    return round(trade_value * pct, 2)


def load_pending_orders(tickets_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Loads persisted order tickets from `data/pending_orders.json` safely."""
    path = tickets_path or get_pending_orders_path()
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def write_order_ticket(ticket: Dict[str, Any], tickets_path: Optional[str] = None) -> Dict[str, Any]:
    """Upserts an explicit order ticket into `data/pending_orders.json` atomically."""
    path = tickets_path or get_pending_orders_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    existing = load_pending_orders(tickets_path=path)
    tid = ticket.get("ticket_id")
    updated = False
    for idx, row in enumerate(existing):
        if row.get("ticket_id") == tid:
            existing[idx] = ticket
            updated = True
            break
    if not updated:
        existing.append(ticket)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    os.replace(tmp_path, path)
    return ticket


def validate_and_build_order_ticket(
    ticker: str,
    action: str,
    qty: int,
    entry_price: float,
    stop_loss: float,
    target_price: float,
    total_nav: float,
    ticket_date: Optional[str] = None,
    status: str = "PENDING_CONFIRMATION",
    tickets_path: Optional[str] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Constructs a durable order ticket and applies the REFUSED_STOP_TOO_WIDE hard gate."""
    day_str = (ticket_date or get_ist_now())[:10]
    ticket_id = f"{day_str}_{ticker}_{action}"
    risk_per_share = max(0.0, float(entry_price) - float(stop_loss)) if action == "BUY" else 0.0
    max_loss_inr = round(risk_per_share * max(0, int(qty)), 2)
    risk_pct_nav = round((max_loss_inr / total_nav) * 100.0, 2) if total_nav > 0 else 0.0
    max_risk_budget_inr = round(total_nav * MAX_PORTFOLIO_RISK_PER_TRADE, 2) if total_nav > 0 else 0.0

    approved = True
    refusal_reason = None
    if int(qty) < 1:
        approved = False
        status = "REFUSED_ZERO_QTY"
        refusal_reason = "Computed quantity < 1 share."
    elif action == "BUY" and total_nav > 0 and max_loss_inr > (max_risk_budget_inr + 1e-6):
        approved = False
        status = "REFUSED_STOP_TOO_WIDE"
        refusal_reason = (
            f"Stop risk ₹{max_loss_inr:,.2f} ({risk_pct_nav:.2f}% NAV) exceeds max risk budget "
            f"₹{max_risk_budget_inr:,.2f} ({MAX_PORTFOLIO_RISK_PER_TRADE*100:.2f}% NAV)."
        )

    ticket = {
        "ticket_id": ticket_id,
        "ticker": ticker,
        "action": action,
        "qty": int(qty),
        "entry_price": round(float(entry_price), 2),
        "stop_loss": round(float(stop_loss), 2),
        "target_price": round(float(target_price), 2),
        "max_loss_inr": max_loss_inr,
        "risk_pct_nav": risk_pct_nav,
        "status": status,
        "timestamp_ist": get_ist_now(),
    }
    if refusal_reason:
        ticket["refusal_reason"] = refusal_reason
    write_order_ticket(ticket, tickets_path=tickets_path)
    return ticket, approved


def compute_half_kelly_allocation(
    base_alloc_pct: float,
    ml_win_prob: Optional[float],
    entry_price: float,
    stop_loss_price: float,
    target_price: float,
    market_regime: str = "BULL_STAGE2",
    max_correlation: float = 0.0,
    heat_status: str = "ZERO_HEAT_FULL_CAPACITY",
) -> float:
    """Modulates BUY allocation via Capped Half-Kelly bounded by regime and correlation limits."""
    if ml_win_prob is None:
        return round(min(MAX_SINGLE_STOCK_PCT, max(0.0, float(base_alloc_pct))), 4)

    p = min(0.99, max(0.01, float(ml_win_prob)))
    risk_per_share = max(0.0, float(entry_price) - float(stop_loss_price))
    reward_per_share = max(0.0, float(target_price) - float(entry_price))
    b = max(2.5, (reward_per_share / risk_per_share) if risk_per_share > 1e-6 else 2.5)

    # Half-Kelly fraction: 0.5 * (p*b - (1-p)) / b
    f_star = 0.5 * ((p * b - (1.0 - p)) / b)

    if market_regime in ("BEAR_RISK_OFF", "ACTIVE_LIQUIDATION_BEAR"):
        min_b, max_b = 0.05, 0.06
    elif market_regime in ("CHOPPY_RANGE", "CHOPPY_ROTATION"):
        min_b, max_b = 0.08, 0.10
    else:
        min_b, max_b = 0.08, MAX_SINGLE_STOCK_PCT

    kelly_alloc = min(max_b, max(min_b, f_star))
    if max_correlation > 0.75 or heat_status == "HIGH_HEAT_REDUCE_SIZE":
        kelly_alloc = min(kelly_alloc, 0.08)

    return round(kelly_alloc, 4)


def execute_buy_decision(
    decision: TradeDecision,
    state: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Validates and executes a BUY decision."""
    ticker = decision.ticker
    sector = state.get("sector", "Industrials")
    current_price = decision.entry_price

    if current_price <= 0:
        logger.warning(f"[Broker] Invalid entry price ₹{current_price} for {ticker}. Aborting.")
        return None

    # Check if already held
    if get_position(ticker):
        logger.info(f"[Broker] {ticker} is already in portfolio. Skipping duplicate buy.")
        return None

    positions = get_all_positions()
    if len(positions) >= MAX_ACTIVE_POSITIONS:
        logger.warning(f"[Broker] Max active positions ({MAX_ACTIVE_POSITIONS}) reached. Vetoing buy for {ticker}.")
        return None

    acc = get_portfolio_account()
    cash = acc["cash"]
    liquid_bal = float(acc.get("liquid_fund_balance", 0.0) or 0.0)
    invested_val = sum(p["qty"] * p["avg_price"] for p in positions)
    total_nav = cash + liquid_bal + invested_val

    # Check Sector Concentration Cap (30%)
    sector_invested = sum(p["qty"] * p["avg_price"] for p in positions if p.get("sector") == sector)
    if total_nav > 0 and (sector_invested / total_nav) >= MAX_SECTOR_EXPOSURE_PCT:
        logger.warning(f"[Broker] Sector {sector} already exceeds 30% cap. Vetoing buy for {ticker}.")
        return None

    # Sizing calculation (Capped Half-Kelly modulation when calibrated ml_win_prob is available)
    tech = state.get("technicals", {})
    p_ctx = state.get("portfolio_context") or {}
    risk_m = p_ctx.get("risk_metrics") or {}
    ml_prob = state.get("ml_win_prob")
    effective_alloc_pct = compute_half_kelly_allocation(
        base_alloc_pct=decision.allocation_pct,
        ml_win_prob=ml_prob,
        entry_price=current_price,
        stop_loss_price=decision.stop_loss_price,
        target_price=decision.target_price,
        market_regime=state.get("market_regime", "BULL_STAGE2"),
        max_correlation=float(risk_m.get("max_correlation", 0.0) or 0.0),
        heat_status=str(risk_m.get("heat_status", "ZERO_HEAT_FULL_CAPACITY")),
    )
    if ml_prob is not None:
        logger.info(
            f"[Broker Sizing] {ticker}: Half-Kelly modulated alloc {effective_alloc_pct*100:.1f}% "
            f"(p={float(ml_prob):.1%}, PM base={decision.allocation_pct*100:.1f}%)."
        )
    recommended_max_qty = tech.get("recommended_max_qty", int((total_nav * MAX_SINGLE_STOCK_PCT) // current_price))
    target_alloc_qty = int((total_nav * effective_alloc_pct) // current_price)
    qty = min(target_alloc_qty, recommended_max_qty)

    if qty <= 0:
        logger.warning(f"[Broker] Computed share quantity is 0 for {ticker}. Aborting buy.")
        return None

    avg_turn_inr = float(tech.get("avg_daily_turnover_inr") or 0.0) or None
    gross_value = qty * current_price
    buy_fees = compute_buy_charges(gross_value, avg_turnover_inr=avg_turn_inr)
    total_cost = gross_value + buy_fees

    liquid_bal = float(acc.get("liquid_fund_balance", 0.0) or 0.0)
    if total_cost > cash:
        # If cash is parked in Liquid Mutual Fund, automatically un-sweep to fund equity delivery
        if (cash + liquid_bal) >= total_cost:
            needed = total_cost - cash
            redeemed = un_sweep_liquid_fund(needed)
            acc = get_portfolio_account()
            cash = acc["cash"]
            logger.info(f"[Broker Treasury] Auto-redeemed ₹{redeemed:,.2f} from Liquid Mutual Fund to settle {ticker} BUY.")
        else:
            # Scale down quantity to fit available cash + liquid fund balance
            available_total = cash + liquid_bal
            qty = int((available_total * 0.98) // current_price)
            if qty <= 0:
                logger.warning(f"[Broker] Insufficient liquidity (Cash ₹{cash:,.2f} + Liquid ₹{liquid_bal:,.2f}) for {ticker}. Aborting.")
                return None
            gross_value = qty * current_price
            buy_fees = compute_buy_charges(gross_value, avg_turnover_inr=avg_turn_inr)
            total_cost = gross_value + buy_fees
            if total_cost > cash:
                un_sweep_liquid_fund(total_cost - cash)
                acc = get_portfolio_account()
                cash = acc["cash"]

    # Explicit Order-Ticket Contract & REFUSED_STOP_TOO_WIDE Hard Gate
    ticket_status = "PENDING_CONFIRMATION" if REQUIRE_BROKER_CONFIRMATION else "EXECUTED_PAPER"
    ticket, approved = validate_and_build_order_ticket(
        ticker=ticker,
        action="BUY",
        qty=qty,
        entry_price=current_price,
        stop_loss=decision.stop_loss_price,
        target_price=decision.target_price,
        total_nav=total_nav,
        status=ticket_status,
    )
    if not approved:
        logger.warning(f"[Broker Ticket] {ticket['status']} for {ticker}: {ticket.get('refusal_reason')}")
        return None
    if REQUIRE_BROKER_CONFIRMATION:
        logger.info(f"[Broker Ticket] {ticket['ticket_id']} awaiting live-broker confirmation.")
        try:
            from notifier import notify_order_ticket_pending
            notify_order_ticket_pending(ticket)
        except Exception as e:
            logger.debug(f"[Broker] Pending ticket notification failed: {e}")
        return {"ticket": ticket, "status": "PENDING_CONFIRMATION", "ticker": ticker, "action": "BUY", "qty": qty}

    # Deduct cash
    new_cash = cash - total_cost
    update_cash(new_cash)

    # Save thesis snapshot (persist ML scores, TimeMachine stats, injected_rule_ids & horizon_mode)
    snap_indicators = dict(tech or {})
    snap_indicators["horizon_mode"] = state.get("horizon_mode") or "SWING_5D"
    if state.get("ml_win_prob") is not None:
        snap_indicators["ml_win_prob"] = round(float(state["ml_win_prob"]), 4)
    if state.get("ml_rank_percentile") is not None:
        snap_indicators["ml_rank_percentile"] = round(float(state["ml_rank_percentile"]), 4)
    if state.get("graph_peer_score") is not None:
        snap_indicators["graph_peer_score"] = round(float(state["graph_peer_score"]), 4)
    tm_stats = state.get("timemachine_stats") or {}
    if tm_stats.get("available"):
        snap_indicators["timemachine_prob_target"] = tm_stats.get("prob_target_before_stop")
        snap_indicators["timemachine_gap_prob"] = tm_stats.get("prob_gap_below_stop")
    if state.get("injected_rule_ids"):
        snap_indicators["injected_rule_ids"] = state["injected_rule_ids"]
    snap_id = save_thesis_snapshot(
        ticker=ticker,
        sector=sector,
        entry_price=current_price,
        stop_loss=decision.stop_loss_price,
        target_price=decision.target_price,
        indicators=snap_indicators,
        technical_report=state.get("technical_report", ""),
        fundamental_report=state.get("fundamental_report", ""),
        news_macro_report=state.get("news_macro_report", ""),
        debate_summary=state.get("research_proposal", ""),
        risk_summary=f"Agg: {state.get('aggressive_risk_view')} | Cons: {state.get('conservative_risk_view')}",
        pm_rationale=decision.rationale
    )

    now_dt = datetime.now()
    hold_until = (now_dt + timedelta(days=decision.holding_horizon_days or DEFAULT_HOLDING_DAYS)).isoformat()

    # Add position
    add_position(
        ticker=ticker,
        sector=sector,
        qty=qty,
        avg_price=current_price,
        stop_loss=decision.stop_loss_price,
        target_price=decision.target_price,
        opened_at=get_ist_now(),
        max_hold_until=hold_until,
        snapshot_id=snap_id
    )

    # Log trade
    log_trade(
        ticker=ticker,
        action="BUY",
        qty=qty,
        execution_price=current_price,
        stt_and_charges=buy_fees,
        realized_pnl=0.0,
        exit_reason=None,
        rationale=decision.rationale
    )

    logger.info(
        f"[Broker] BOUGHT {qty} shares of {ticker} @ ₹{current_price:,.2f}. "
        f"Total Cost: ₹{total_cost:,.2f} (Fees: ₹{buy_fees:,.2f}). New Cash: ₹{new_cash:,.2f}."
    )

    try:
        from notifier import notify_trade_executed
        notify_trade_executed(
            action="BUY",
            ticker=ticker,
            qty=qty,
            price=current_price,
            stop=decision.stop_loss_price,
            target=decision.target_price,
            rationale=decision.rationale
        )
    except Exception as e:
        logger.debug(f"[Broker] Notification failed: {e}")

    return {
        "ticker": ticker,
        "action": "BUY",
        "qty": qty,
        "price": current_price,
        "execution_price": current_price,
        "fees": buy_fees,
        "buy_fees": buy_fees,
        "gross_value": gross_value,
        "total_cost": total_cost,
        "stop_loss": decision.stop_loss_price,
        "target_price": decision.target_price,
        "snapshot_id": snap_id
    }


def execute_sell(
    ticker: str,
    execution_price: float,
    exit_reason: str,
    rationale: str = "",
    sell_date: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Executes a SELL for an open position, deducts Indian STCG/LTCG capital gains tax, and credits net cash."""
    pos = get_position(ticker)
    if not pos:
        logger.warning(f"[Broker] Cannot sell {ticker}: position not found.")
        return None

    qty = pos["qty"]
    avg_price = pos["avg_price"]
    gross_proceeds = qty * execution_price
    sell_fees = compute_sell_charges(gross_proceeds)
    net_proceeds = gross_proceeds - sell_fees

    # Calculate net realized PnL before tax
    cost_basis = round(qty * avg_price, 2)
    gross_realized_pnl = round(net_proceeds - cost_basis, 2)

    # -------------------------------------------------------------
    # Indian Statutory Capital Gains Tax Calculation (STCG vs LTCG)
    # -------------------------------------------------------------
    actual_sell_date = sell_date or get_ist_now()
    buy_date = pos.get("opened_at") or actual_sell_date
    acc = get_portfolio_account()
    fy_exempt = float(acc.get("fy_ltcg_exempt_used", 0.0) or 0.0)

    tax_info = compute_capital_gains_tax(
        buy_date=buy_date,
        sell_date=actual_sell_date,
        cost_basis=cost_basis,
        net_proceeds=net_proceeds,
        fy_ltcg_exempt_used=fy_exempt
    )
    tax_deducted = tax_info["tax_deducted"]
    net_pnl_after_tax = tax_info["net_pnl_after_tax"]

    # Log to tax ledger
    log_tax_deduction(tax_info, ticker=ticker, timestamp=actual_sell_date)

    # Cash credited after statutory tax deduction
    net_cash_credited = round(net_proceeds - tax_deducted, 2)
    new_cash = round(acc["cash"] + net_cash_credited, 2)
    update_cash(new_cash)

    # Log trade with tax breakdown
    log_trade(
        ticker=ticker,
        action="SELL",
        qty=qty,
        execution_price=execution_price,
        stt_and_charges=sell_fees,
        realized_pnl=net_pnl_after_tax,
        exit_reason=exit_reason,
        rationale=f"{rationale} [Tax: ₹{tax_deducted:,.2f} {tax_info['term_type']} | Net PnL: ₹{net_pnl_after_tax:,.2f}]"
    )

    # Remove position
    remove_position(ticker)
    validate_and_build_order_ticket(
        ticker=ticker,
        action="SELL",
        qty=qty,
        entry_price=execution_price,
        stop_loss=float(pos.get("stop_loss", execution_price)),
        target_price=float(pos.get("target_price", execution_price)),
        total_nav=max(1.0, new_cash),
        ticket_date=actual_sell_date,
        status="EXECUTED_PAPER",
    )

    logger.info(
        f"[Broker] SOLD {qty} shares of {ticker} @ ₹{execution_price:,.2f} ({exit_reason}). "
        f"Gross PnL: ₹{gross_realized_pnl:,.2f}. Tax Deducted ({tax_info['term_type']}): ₹{tax_deducted:,.2f}. "
        f"Net After-Tax PnL: ₹{net_pnl_after_tax:,.2f}. New Cash: ₹{new_cash:,.2f}."
    )

    # Trigger Post-Mortem Audit & Alert
    try:
        from reflection_engine import run_post_mortem_audit
        from notifier import notify_trade_exit
        pm_res = run_post_mortem_audit(
            position=pos,
            exit_price=execution_price,
            exit_reason=exit_reason,
            realized_pnl=net_pnl_after_tax
        )
        pnl_pct = (net_pnl_after_tax / cost_basis) * 100.0 if cost_basis > 0 else 0.0
        new_rule = pm_res.get("actionable_rule") if pm_res else None
        notify_trade_exit(
            ticker=ticker,
            exit_price=execution_price,
            reason=exit_reason,
            pnl_pct=pnl_pct,
            pnl_inr=net_pnl_after_tax,
            new_rule=new_rule
        )
    except Exception as e:
        logger.error(f"[Broker] Failed to trigger post-mortem or alert for {ticker}: {e}")

    return {
        "ticker": ticker,
        "action": "SELL",
        "qty": qty,
        "price": execution_price,
        "gross_realized_pnl": gross_realized_pnl,
        "tax_deducted": tax_deducted,
        "realized_pnl": net_pnl_after_tax,
        "term_type": tax_info["term_type"],
        "holding_days": tax_info["holding_days"],
        "exit_reason": exit_reason
    }


def sweep_idle_cash_if_eligible(
    current_regime: str,
    total_nav: float,
    threshold_pct: float = 0.30,
    operational_buffer_pct: float = 0.10
) -> float:
    """Sweeps unallocated cash into Liquid Mutual Fund / T-Bills when cash > 30% NAV or in risk-off regimes."""
    acc = get_portfolio_account()
    cash = float(acc.get("cash", 0.0))
    if total_nav <= 0:
        return 0.0
    cash_ratio = cash / total_nav
    # Check eligibility: Cash > 30% NAV OR regime is BEAR_RISK_OFF or CHOPPY_RANGE
    if cash_ratio > threshold_pct or current_regime in ["BEAR_RISK_OFF", "CHOPPY_RANGE"]:
        # Keep an operational buffer of 10% NAV in liquid cash, sweep the rest
        target_cash_buffer = total_nav * operational_buffer_pct
        sweepable = max(0.0, cash - target_cash_buffer)
        if sweepable > 1000.0:  # Minimum sweep ₹1,000
            swept = sweep_cash_to_liquid_fund(sweepable)
            logger.info(f"[Broker Treasury] Swept ₹{swept:,.2f} idle cash into 6.75% Liquid Mutual Fund.")
            return swept
    return 0.0


def accrue_daily_risk_free_yield(days: int = 1, annual_yield: float = 0.0675) -> float:
    """Accrues daily interest (6.75% p.a. pro-rated) on swept liquid fund balances."""
    acc = get_portfolio_account()
    swept_bal = float(acc.get("liquid_fund_balance", 0.0) or 0.0)
    if swept_bal <= 0:
        return 0.0
    daily_rate = annual_yield / 365.0
    interest = round(swept_bal * daily_rate * days, 2)
    if interest > 0:
        accrue_liquid_fund_interest(interest)
        logger.debug(f"[Broker Treasury] Accrued ₹{interest:,.2f} risk-free interest on ₹{swept_bal:,.2f} liquid fund balance ({days}d).")
    return interest


def check_intraday_stops_and_targets() -> int:
    """5-minute polling guard: checks open positions against stops, targets, and max hold dates."""
    positions = get_all_positions()
    if not positions:
        return 0

    tickers = [p["ticker"] for p in positions]
    logger.debug(f"[Intraday Guard] Polling {len(tickers)} open positions for stop/target triggers...")

    # Fetch latest quotes in pure Python (zero LLM calls)
    try:
        quotes = {}
        data = yf.download(tickers, period="1d", interval="5m", session=get_yf_session(), progress=False, threads=True)
        for t in tickers:
            try:
                if len(tickers) == 1:
                    close_series = data["Close"].dropna()
                else:
                    close_series = data[t]["Close"].dropna()
                if not close_series.empty:
                    quotes[t] = float(close_series.iloc[-1])
            except Exception:
                pass
    except Exception as e:
        logger.warning(f"[Intraday Guard] Failed to batch download quotes: {e}")
        quotes = {}

    exits_executed = 0
    now_str = get_ist_now()

    for pos in positions:
        ticker = pos["ticker"]
        current_price = quotes.get(ticker)
        if not current_price or current_price <= 0:
            continue

        stop_loss = pos["stop_loss"]
        target = pos["target_price"]
        max_hold = pos["max_hold_until"]

        if current_price <= stop_loss:
            is_profit = current_price > pos["avg_price"]
            reason = "TRAILING_STOP_PROFIT" if is_profit else "STOP_LOSS_HIT"
            logger.warning(f"[Intraday Guard] {reason} for {ticker}: Price ₹{current_price} <= Stop ₹{stop_loss}!")
            execute_sell(ticker, current_price, reason, f"Automated {'Profit-Lock' if is_profit else 'ATR'} Stop Triggered at ₹{current_price}")
            exits_executed += 1
        elif current_price >= target:
            # Compounder Mode: Convert target_price into a tightened 1.5x ATR trailing stop rather than force-selling!
            try:
                tech = calculate_technical_indicators(ticker)
                cur_atr = float(tech.get("atr_14") or (current_price * 0.02))
            except Exception:
                cur_atr = current_price * 0.02
            tightened_stop = round(max(stop_loss, current_price - (1.5 * cur_atr), pos["avg_price"] * 1.02), 2)
            if tightened_stop > stop_loss:
                update_position_stop_loss(ticker, tightened_stop)
                logger.info(f"[Intraday Guard] TARGET CROSSED for {ticker} (₹{current_price} >= ₹{target}): Ratcheted stop to ₹{tightened_stop} (1.5x ATR) to ride winner!")
                try:
                    from notifier import notify_trade_alert_event
                    notify_trade_alert_event(
                        "TARGET_HIT_TRAIL_TIGHTENED",
                        ticker,
                        current_price,
                        f"Trailing stop tightened to ₹{tightened_stop:,.2f} (1.5x ATR)",
                    )
                except Exception:
                    pass
        elif now_str >= max_hold:
            logger.info(f"[Intraday Guard] TIME STOP EXPIRED for {ticker}: Max hold date reached.")
            execute_sell(ticker, current_price, "TIME_STOP_EXPIRED", "30-Day Holding Horizon Expired")
            exits_executed += 1

    return exits_executed

