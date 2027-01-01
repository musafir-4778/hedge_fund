"""daemon.py — Autonomous IST Market Daemon & CLI Entry Points.

Schedules and executes:
- 08:30 AM IST: Discovery Engine Docket generation (max 5 tickers)
- 09:30 AM IST: LangGraph Multi-Agent Committee evaluation & execution
- Every 5 min (09:15 - 15:30 IST Mon-Fri): Deterministic stop/target checks
- 03:45 PM IST: End-of-day NAV recording & post-mortem audits

CLI:
- python daemon.py --analyze TRENT.NS
- python daemon.py --discover
- python daemon.py --report
- python daemon.py --daemon
"""

import sys
import argparse
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any
import pytz

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from config import TIMEZONE, is_nse_trading_day
from database import (
    init_db,
    get_all_positions,
    get_position,
    get_portfolio_account,
    get_all_post_mortems,
    get_open_thesis_snapshot,
    reset_portfolio_account,
    log_vetoed_candidate,
    get_same_day_vetoed_tickers,
    checkpoint_sqlite_wal,
    get_scheduler_meta,
    set_scheduler_meta,
)
from data_tools import (
    normalize_ticker,
    calculate_technical_indicators,
    calculate_risk_boundaries,
    fetch_fundamental_metrics,
    check_intraday_vwap,
)
from discovery_engine import get_daily_docket
from graph import run_investment_committee
from paper_broker import (
    execute_buy_decision,
    execute_sell,
    check_intraday_stops_and_targets,
    sweep_idle_cash_if_eligible,
    accrue_daily_risk_free_yield,
)
from analytics import (
    record_daily_nav,
    generate_scorecard_report,
)
from reflection_engine import simulate_mistake_learning
from rich.table import Table
from rich.panel import Panel
from ui import (
    print_banner,
    print_market_regime_badge,
    display_analyst_reports,
    display_debate_and_synthesis,
    display_risk_committee,
    display_final_decision,
    display_memory_bank,
    console,
)
from state import TradeDecision

logger = logging.getLogger("wealth_agent_office.daemon")

# Global daily docket cache
_today_docket = []


def job_daily_discovery(horizon_mode: str = "SWING_5D"):
    """Runs before/at market open to build the horizon-calibrated daily docket."""
    global _today_docket
    logger.info(f"=== [09:00 AM IST] Executing Stage -1 Discovery Engine (mode={horizon_mode}) ===")
    try:
        acc = get_portfolio_account()
        holdings = get_all_positions()
        liquid_bal = float(acc.get("liquid_fund_balance", 0.0) or 0.0)
        total_nav = float(acc.get("cash", 0.0) or 0.0) + liquid_bal + sum(
            int(p["qty"]) * float(p["avg_price"]) for p in holdings
        )
        max_price_cap = round(total_nav * 0.22, 2) if 0 < total_nav <= 50000.0 else None
        _today_docket = get_daily_docket(horizon_mode=horizon_mode, max_share_price_inr=max_price_cap)
        logger.info(f"Today's docket prepared with {len(_today_docket)} tickers: {[d['ticker'] for d in _today_docket]}")
        from data_tools import get_market_regime
        from notifier import notify_morning_docket
        reg, n_close, vix = get_market_regime()
        notify_morning_docket(_today_docket, reg, n_close)
    except Exception as e:
        logger.error(f"Daily discovery job failed: {e}")


def job_daily_committee(horizon_mode: str = "SWING_5D"):
    """Runs LangGraph Multi-Agent Committee Review & executes qualified orders."""
    global _today_docket
    logger.info(f"=== Executing LangGraph Committee Review (mode={horizon_mode}) ===")
    try:
        # 1. Review existing holdings for potential sell/trim signals
        holdings = get_all_positions()
        for pos in holdings:
            t = pos["ticker"]
            logger.info(f"Committee reviewing active holding: {t}")
            result = run_investment_committee(
                ticker=t,
                sector=pos.get("sector"),
                point_in_time_state={"horizon_mode": horizon_mode},
            )
            decision_data = result.get("trade_decision")
            if decision_data and decision_data.get("action") == "SELL":
                price = result["technicals"].get("latest_close", pos["avg_price"])
                logger.info(f"Committee signaled SELL for active holding {t}.")
                execute_sell(t, price, "PM_SIGNAL", decision_data.get("rationale", ""))

        # 2. Evaluate today's discovered docket
        if not _today_docket:
            job_daily_discovery(horizon_mode=horizon_mode)

        for item in _today_docket:
            t = item["ticker"]
            logger.info(f"Committee evaluating docket pick: {t}")
            result = run_investment_committee(
                ticker=t,
                sector=item.get("sector"),
                point_in_time_state={
                    "horizon_mode": horizon_mode,
                    "ml_win_prob": item.get("ml_win_prob"),
                    "ml_rank_percentile": item.get("ml_rank_percentile"),
                    "catalyst_flags": {
                        "institutional_bulk_buy": bool(item.get("institutional_bulk_buy")),
                        "bulk_deal_summary": item.get("bulk_deal_summary", ""),
                        "earnings_blackout_days": item.get("earnings_blackout_days"),
                    },
                },
            )
            decision_data = result.get("trade_decision")
            if decision_data:
                decision = TradeDecision(**decision_data)
                if decision.action == "BUY" and decision.conviction in ["HIGH", "MEDIUM"]:
                    execute_buy_decision(decision, result)
                elif decision.action in ["HOLD", "SELL"]:
                    tech = result.get("technicals") or {}
                    rs_val = float(tech.get("rs_alpha_63d", 0.0) or 0.0)
                    if rs_val > 0.0:
                        risk_v = result.get("risk_committee_verdict") or {}
                        v_stage = (
                            "HARD_VETO" if result.get("hard_veto_triggered")
                            else ("RISK_COMMITTEE" if (risk_v and not risk_v.get("risk_approved", True)) else "BULL_BEAR_DEBATE")
                        )
                        log_vetoed_candidate(
                            veto_date=datetime.now().strftime("%Y-%m-%d"),
                            ticker=t,
                            sector=result.get("sector") or item.get("sector", "General"),
                            market_regime=result.get("market_regime", "CHOPPY_RANGE"),
                            price_at_veto=float(tech.get("latest_close", decision.entry_price) or decision.entry_price),
                            stop_at_veto=float(decision.stop_loss_price),
                            rs_alpha_at_veto=rs_val,
                            vetoing_stage=v_stage,
                            rationale=decision.rationale,
                        )

    except Exception as e:
        logger.error(f"Daily committee job failed: {e}")


def job_intraday_guard():
    """Runs every 5 minutes during NSE hours (09:15 - 15:30 IST)."""
    try:
        exits = check_intraday_stops_and_targets()
        if exits > 0:
            logger.info(f"[Intraday Guard] Executed {exits} risk exit(s).")
    except Exception as e:
        logger.error(f"Intraday guard polling error: {e}")


def job_trailing_stops_check():
    """Runs at 03:15 PM IST (15 mins before market close) to trail stops on winning positions."""
    logger.info("=== [03:15 PM IST] Running Pre-Close Trailing Stop Elevation Audit ===")
    try:
        from database import get_all_positions, update_position_stop_loss
        from data_tools import calculate_technical_indicators
        positions = get_all_positions()
        for p in positions:
            t = p["ticker"]
            tech = calculate_technical_indicators(t)
            cmp = tech.get("latest_close", p["avg_price"])
            atr = tech.get("atr_14", cmp * 0.02)
            unrealized_gain = cmp - p["avg_price"]
            if unrealized_gain > (1.0 * atr):
                new_stop = round(max(p["stop_loss"], cmp - (2.0 * atr)), 2)
                if new_stop > p["stop_loss"]:
                    update_position_stop_loss(t, new_stop)
                    logger.info(f"[Trailing Stop] Raised stop for {t} from ₹{p['stop_loss']:,.2f} to ₹{new_stop:,.2f} (CMP: ₹{cmp:,.2f})")
    except Exception as e:
        logger.error(f"Trailing stop check failed: {e}")


def job_daily_close():
    """Runs after market close: records NAV, runs daily & counterfactual post-mortem learning, prunes weak rules, and notifies."""
    logger.info("=== [EOD CLOSE] Logging End-of-Day NAV, Post-Mortem Learning & Benchmarks ===")
    try:
        try:
            accrued = accrue_daily_risk_free_yield(days=1)
            if accrued > 0:
                logger.info(f"[Treasury] Accrued ₹{accrued:,.2f} daily Liquid Fund interest.")
            from data_tools import get_market_regime
            reg_eod, _, _ = get_market_regime()
            acc_eod = get_portfolio_account()
            pos_eod = get_all_positions()
            nav_eod = float(acc_eod.get("cash", 0.0) or 0.0) + float(acc_eod.get("liquid_fund_balance", 0.0) or 0.0) + sum(int(p["qty"]) * float(p["avg_price"]) for p in pos_eod)
            sweep_idle_cash_if_eligible(reg_eod, nav_eod)
        except Exception as e:
            logger.warning(f"[Treasury] EOD sweep/interest step failed: {e}")
        record_daily_nav()
        try:
            from data_tools import record_daily_sector_snapshot
            record_daily_sector_snapshot()
        except Exception as e:
            logger.warning(f"[EOD Sector History] Sector rotation snapshot failed: {e}")
        try:
            from reflection_engine import run_daily_portfolio_post_mortem, audit_vetoed_opportunities
            from database import prune_stale_or_invalid_rules
            run_daily_portfolio_post_mortem()
            audit_vetoed_opportunities()
            prune_stale_or_invalid_rules(max_age_days=180, max_false_vetoes=3)
        except Exception as e:
            logger.warning(f"[EOD Post-Mortem] Reflection/audit step failed: {e}")
        generate_scorecard_report()
        from notifier import notify_evening_summary, notify_ml_drift_alert
        from database import get_portfolio_account, get_all_positions, get_top_actionable_rules, get_db_connection
        from config import GOOGLE_API_KEY
        ml_age_days = None
        try:
            from ml_ranker import compute_ml_drift_health
            drift = compute_ml_drift_health()
            ml_age_days = drift.get("artifact_age_days")
            if drift.get("alert_triggered"):
                logger.warning(drift.get("alert_message"))
                notify_ml_drift_alert(drift.get("rolling_ic_20d"), ml_age_days, drift.get("alert_message"))
        except Exception as e:
            logger.warning(f"[ML Drift] Health check failed: {e}")

        acc = get_portfolio_account()
        positions = get_all_positions()
        rules = get_top_actionable_rules(limit=3)
        with get_db_connection() as conn:
            active_rules_cnt = conn.execute(
                "SELECT COUNT(*) FROM trade_post_mortems WHERE COALESCE(is_active, 1) = 1;"
            ).fetchone()[0]
        init_cap = float(acc.get("initial_capital") or 10000.0)
        liquid_bal = float(acc.get("liquid_fund_balance", 0.0) or 0.0)
        total_nav = acc["cash"] + liquid_bal + sum(p["qty"] * p["avg_price"] for p in positions)
        ret_pct = ((total_nav - init_cap) / init_cap) * 100.0
        llm_mode = "LIVE" if GOOGLE_API_KEY else "MOCK"
        notify_evening_summary(
            total_nav, ret_pct, acc["cash"], positions, rules,
            llm_mode=llm_mode, ml_artifact_age_days=ml_age_days, active_rules_count=active_rules_cnt,
        )
        checkpoint_sqlite_wal()
    except Exception as e:
        logger.error(f"Daily close job failed: {e}")


def handle_morning_run():
    """Runs 09:00 AM IST discovery + committee review in sequence (cloud serverless trigger)."""
    init_db()
    job_daily_discovery(horizon_mode="SWING_5D")
    job_daily_committee(horizon_mode="SWING_5D")


def handle_close_run():
    """Runs 03:00 PM IST stop/target exits + trailing stop audit + EOD NAV settlement (cloud trigger)."""
    init_db()
    job_intraday_guard()
    job_trailing_stops_check()
    job_daily_close()


def job_intraday_flat_close(now_ist: Optional[datetime] = None) -> int:
    """One-shot Flat-by-Close guard (`>= 15:10 IST`): force-closes open `INTRADAY_O2C` positions."""
    import json as _json

    positions = get_all_positions()
    closed = 0
    for pos in positions:
        t = pos["ticker"]
        is_intraday = False
        try:
            snap = get_open_thesis_snapshot(t)
            if snap and snap.get("indicators_json"):
                ind = _json.loads(snap["indicators_json"])
                is_intraday = ind.get("horizon_mode") == "INTRADAY_O2C"
        except Exception:
            is_intraday = False
        if not is_intraday:
            continue

        avg_p = float(pos["avg_price"])
        try:
            tech = calculate_technical_indicators(t)
            cmp = float(tech.get("latest_close", avg_p) or avg_p)
        except Exception:
            cmp = avg_p
        logger.warning(f"[Flat-by-Close] Closing INTRADAY_O2C position {t} @ ₹{cmp:,.2f} before market close.")
        res = execute_sell(t, cmp, "INTRADAY_FLAT_CLOSE", "Auto square-off for INTRADAY_O2C at >= 15:10 IST.")
        if res:
            closed += 1
            try:
                from notifier import notify_trade_alert_event
                notify_trade_alert_event("INTRADAY_FLAT_CLOSE", t, cmp, "MIS/O2C square-off before NSE close.")
            except Exception:
                pass
    return closed


def handle_hourly_run(force: bool = False, horizon_mode: str = "SWING_5D", skip_if_ran_this_hour: bool = False):
    """Runs an hourly autonomous market surveillance and decision cycle during IST session.

    1. Pure-Python stop/target exits + trailing-stop elevation every hour (0 tokens).
    2. Reviews open holdings via Committee at key hours (9, 12, 15 IST) or when stressed (>1% drawdown).
    3. Runs cash-aware Stage -1 discovery & Committee BUY review (max 3 new candidates/hour)
       only when open slots and deployable capital exist (>= max(500, 8% NAV)).
    4. Settles EOD NAV, scorecard, counterfactual veto audit, and rule deprecation when hour >= 15 IST.
    """
    global _today_docket
    init_db()
    ist = pytz.timezone(TIMEZONE)
    now_ist = datetime.now(ist)
    hour_ist = now_ist.hour
    slot_key = now_ist.strftime("%Y-%m-%d-%H")
    logger.info(f"=== [HOURLY DECISION CYCLE] {now_ist.strftime('%Y-%m-%d %H:%M IST')} (mode={horizon_mode}) ===")

    if not force and not is_nse_trading_day(now_ist.date()):
        logger.info(f"[Hourly Cycle] {now_ist.strftime('%Y-%m-%d')} is an NSE holiday or weekend. Exiting cleanly.")
        return

    if not force and (hour_ist < 8 or hour_ist > 20):
        logger.info("Outside active NSE decision window. Skipping LLM committee calls.")
        return

    if skip_if_ran_this_hour and not force:
        if get_scheduler_meta("last_hourly_slot") == slot_key:
            logger.info(f"[Hourly Cycle] Slot {slot_key} already completed by earlier trigger. Skipping duplicate.")
            return

    # 1. Deterministic Intraday Stops/Targets & Trailing Stop Ratchet (0 LLM calls)
    job_intraday_guard()
    job_trailing_stops_check()

    # 2. Holdings Committee Audit (re-evaluate at key hours or if holding is under pressure)
    holdings = get_all_positions()
    for pos in holdings:
        t = pos["ticker"]
        avg_p = float(pos["avg_price"])
        stop_p = float(pos["stop_loss"])
        try:
            tech = calculate_technical_indicators(t)
            cmp = float(tech.get("latest_close", avg_p) or avg_p)
            atr = float(tech.get("atr_14", cmp * 0.02) or (cmp * 0.02))
        except Exception:
            cmp, atr = avg_p, avg_p * 0.02

        stressed = (cmp < avg_p * 0.99) or ((cmp - stop_p) <= 1.0 * atr)
        key_review_hour = hour_ist in (9, 12, 15)
        if not (force or stressed or key_review_hour):
            continue

        logger.info(f"[Hourly Cycle] Committee reviewing active holding {t} (CMP ₹{cmp:,.2f} vs Entry ₹{avg_p:,.2f})...")
        result = run_investment_committee(
            ticker=t,
            sector=pos.get("sector"),
            point_in_time_state={"horizon_mode": horizon_mode},
        )
        decision_data = result.get("trade_decision") or {}
        if decision_data.get("action") == "SELL":
            price = (result.get("technicals") or {}).get("latest_close", cmp)
            logger.info(f"[Hourly Cycle] Committee signaled SELL for active holding {t} @ ₹{price:,.2f}.")
            execute_sell(t, float(price), "PM_SIGNAL", decision_data.get("rationale", ""))

    # 3. Cash-Aware Stage -1 Discovery & Committee Allocation
    acc = get_portfolio_account()
    holdings = get_all_positions()
    held_tickers = {p["ticker"] for p in holdings}
    deployable = float(acc.get("cash", 0.0) or 0.0) + float(acc.get("liquid_fund_balance", 0.0) or 0.0)
    total_nav = deployable + sum(int(p["qty"]) * float(p["avg_price"]) for p in holdings)

    from config import get_regime_max_positions
    from data_tools import get_market_regime
    reg, n_close, vix = get_market_regime()
    max_pos = get_regime_max_positions(reg)

    if len(holdings) < max_pos and deployable >= max(500.0, total_nav * 0.08):
        today_str = now_ist.strftime("%Y-%m-%d")
        vetoed_today = get_same_day_vetoed_tickers(today_str, stage="HARD_VETO")
        max_price_cap = round(total_nav * 0.22, 2) if 0 < total_nav <= 50000.0 else None
        _today_docket = get_daily_docket(
            horizon_mode=horizon_mode,
            max_share_price_inr=max_price_cap,
            exclude_tickers=vetoed_today,
            docket_size=8,
        )
        fresh_candidates = [d for d in _today_docket if d["ticker"] not in held_tickers and d["ticker"].upper() not in vetoed_today]
        logger.info(
            f"[Hourly Cycle] Evaluating up to 3 Committee reviews from {len(fresh_candidates)} fresh candidates "
            f"(Skipped {len(vetoed_today)} already hard-vetoed today, Deployable ₹{deployable:,.2f}, Regime {reg})."
        )
        committee_evals = 0
        for item in fresh_candidates[:8]:
            if committee_evals >= 3:
                break
            t = item["ticker"]
            result = run_investment_committee(
                ticker=t,
                sector=item.get("sector"),
                point_in_time_state={
                    "horizon_mode": horizon_mode,
                    "ml_win_prob": item.get("ml_win_prob"),
                    "ml_rank_percentile": item.get("ml_rank_percentile"),
                    "catalyst_flags": {
                        "institutional_bulk_buy": bool(item.get("institutional_bulk_buy")),
                        "bulk_deal_summary": item.get("bulk_deal_summary", ""),
                        "earnings_blackout_days": item.get("earnings_blackout_days"),
                    },
                },
            )
            if not result.get("hard_veto_triggered"):
                committee_evals += 1
            decision_data = result.get("trade_decision")
            if decision_data:
                decision = TradeDecision(**decision_data)
                if decision.action == "BUY" and decision.conviction in ["HIGH", "MEDIUM"]:
                    vwap_res = check_intraday_vwap(t)
                    if not vwap_res.get("passed", True):
                        logger.info(
                            f"[Hourly Cycle] Deferred BUY for {t} to next hourly cycle: "
                            f"{vwap_res.get('reason')} (RVOL={vwap_res.get('rvol')})."
                        )
                        continue
                    logger.info(
                        f"[Hourly Cycle] Intraday timing confirmed for {t}: "
                        f"CMP ₹{vwap_res.get('current_price')} vs VWAP ₹{vwap_res.get('vwap')} "
                        f"({vwap_res.get('pct_from_vwap'):+.2f}%), RVOL={vwap_res.get('rvol')}x."
                    )
                    execute_buy_decision(decision, result)
                elif decision.action in ["HOLD", "SELL"]:
                    tech = result.get("technicals") or {}
                    rs_val = float(tech.get("rs_alpha_63d", 0.0) or 0.0)
                    if rs_val > 0.0:
                        risk_v = result.get("risk_committee_verdict") or {}
                        v_stage = (
                            "HARD_VETO" if result.get("hard_veto_triggered")
                            else ("RISK_COMMITTEE" if (risk_v and not risk_v.get("risk_approved", True)) else "BULL_BEAR_DEBATE")
                        )
                        log_vetoed_candidate(
                            veto_date=today_str,
                            ticker=t,
                            sector=result.get("sector") or item.get("sector", "General"),
                            market_regime=result.get("market_regime", reg),
                            price_at_veto=float(tech.get("latest_close", decision.entry_price) or decision.entry_price),
                            stop_at_veto=float(decision.stop_loss_price),
                            rs_alpha_at_veto=rs_val,
                            vetoing_stage=v_stage,
                            rationale=decision.rationale,
                        )
    else:
        logger.info(f"[Hourly Cycle] Skipping new buys (Positions: {len(holdings)}/{max_pos}, Deployable: ₹{deployable:,.2f}).")

    # 3a. Auto-sweep idle cash above 30% NAV into 6.75% Liquid Fund (auto-un-sweeps on BUY)
    try:
        acc_post = get_portfolio_account()
        pos_post = get_all_positions()
        nav_post = float(acc_post.get("cash", 0.0) or 0.0) + float(acc_post.get("liquid_fund_balance", 0.0) or 0.0) + sum(int(p["qty"]) * float(p["avg_price"]) for p in pos_post)
        sweep_idle_cash_if_eligible(reg, nav_post)
    except Exception as e:
        logger.warning(f"[Hourly Cycle] Treasury sweep skipped: {e}")

    # 3b. One-Shot Flat-by-Close Rule for INTRADAY_O2C positions (>= 15:10 IST)
    if (hour_ist == 15 and now_ist.minute >= 10) or hour_ist > 15:
        job_intraday_flat_close(now_ist=now_ist)

    # 4. EOD Settlement & Robust Daily Post-Mortem Learning (3:00 PM+ IST)
    if hour_ist >= 15 or force:
        job_daily_close()

    set_scheduler_meta("last_hourly_slot", slot_key)
    set_scheduler_meta("last_hourly_completed_at_ist", datetime.now(ist).isoformat())
    checkpoint_sqlite_wal()


def run_daemon():
    """Starts APScheduler in Asia/Kolkata timezone."""
    init_db()
    ist = pytz.timezone(TIMEZONE)
    scheduler = BlockingScheduler(timezone=ist)

    # 1. 08:30 AM IST Mon-Fri: Discovery Engine
    scheduler.add_job(
        job_daily_discovery,
        CronTrigger(hour=8, minute=30, day_of_week="mon-fri", timezone=ist),
        name="daily_discovery"
    )

    # 2. 09:30 AM IST Mon-Fri: Committee Run
    scheduler.add_job(
        job_daily_committee,
        CronTrigger(hour=9, minute=30, day_of_week="mon-fri", timezone=ist),
        name="daily_committee"
    )

    # 3. Every 5 mins between 09:15 and 15:30 IST Mon-Fri: Stop/Target Guard
    scheduler.add_job(
        job_intraday_guard,
        CronTrigger(minute="*/5", hour="9-15", day_of_week="mon-fri", timezone=ist),
        name="intraday_guard"
    )

    # 4. Every hour on the hour (09:00 AM - 03:00 PM IST Mon-Fri): Autonomous Decision Cycle
    scheduler.add_job(
        handle_hourly_run,
        CronTrigger(minute=0, hour="9-15", day_of_week="mon-fri", timezone=ist),
        name="hourly_decisions"
    )

    # 5. 03:15 PM IST Mon-Fri: Pre-Close Trailing Stop Elevation
    scheduler.add_job(
        job_trailing_stops_check,
        CronTrigger(hour=15, minute=15, day_of_week="mon-fri", timezone=ist),
        name="trailing_stops"
    )

    # 5. 03:45 PM IST Mon-Fri: Daily Close NAV & Report
    scheduler.add_job(
        job_daily_close,
        CronTrigger(hour=15, minute=45, day_of_week="mon-fri", timezone=ist),
        name="daily_close"
    )

    logger.info("=" * 70)
    logger.info(f" Wealth Management Autonomous Daemon started [{TIMEZONE}]")
    logger.info(" Schedule:")
    logger.info("  - 08:30 AM IST : Stage -1 Discovery Engine (Nifty 500 + Catalysts)")
    logger.info("  - 09:30 AM IST : LangGraph Committee Review & Execution")
    logger.info("  - 09:15 - 15:30 : 5-Minute Pure Python Intraday Stop/Target Guard")
    logger.info("  - 03:15 PM IST : Pre-Close Trailing Stop Elevation on Winning Holdings")
    logger.info("  - 03:45 PM IST : End-of-Day NAV, Benchmark Logging & Scorecard")
    logger.info("=" * 70)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Daemon stopped by user.")


def handle_analyze(ticker: str):
    """Runs committee review on a single ticker and displays rich terminal debate."""
    init_db()
    print_banner(ticker)
    console.print(f"\n[bold cyan]🚀 Initiating Autonomous Investment Committee Review for: [yellow]{ticker}[/yellow][/bold cyan]")

    result = run_investment_committee(ticker=ticker)
    technicals = result.get("technicals", {})

    print_market_regime_badge(
        regime=technicals.get("market_regime", "BULL_STAGE2"),
        nifty_close=technicals.get("nifty_close", 24500.0),
        india_vix=technicals.get("india_vix", 14.5)
    )

    display_analyst_reports(
        tech_rep=result.get("technical_report", ""),
        fund_rep=result.get("fundamental_report", ""),
        news_rep=result.get("news_macro_report", "")
    )

    display_debate_and_synthesis(
        bull_args=result.get("bull_arguments", []),
        bear_args=result.get("bear_arguments", []),
        proposal=result.get("research_proposal", "")
    )

    display_risk_committee(
        agg_view=result.get("aggressive_risk_view", ""),
        neu_view=result.get("neutral_risk_view", ""),
        cons_view=result.get("conservative_risk_view", "")
    )

    decision = result.get("trade_decision", {})
    display_final_decision(decision)

    # Prompt or auto-execute if high conviction BUY
    if decision.get("action") == "BUY" and decision.get("conviction") in ["HIGH", "MEDIUM"]:
        console.print(f"\n[bold green]⚡ High/Medium conviction BUY formed. Executing in paper broker...[/bold green]")
        dec_obj = TradeDecision(**decision)
        execute_buy_decision(dec_obj, result)
        console.print("[bold green]✅ Order executed in paper broker successfully.[/bold green]\n")


def handle_discover(limit: int = None):
    """Tests the Stage -1 Discovery Engine."""
    init_db()
    print_banner("STAGE -1 DISCOVERY FUNNEL")
    console.print("\n[bold cyan]Scanning Nifty 500 & Curated Indian Catalysts...[/bold cyan]")
    docket = get_daily_docket(universe_limit=limit)

    if docket:
        table = Table(title=f"[bold green]Daily Docket ({len(docket)} Selected Candidates)[/bold green]", show_header=True, header_style="bold cyan", expand=True)
        table.add_column("Ticker", style="bold white")
        table.add_column("Sector")
        table.add_column("Price (INR)", justify="right")
        table.add_column("RS Alpha (63d)", justify="right")
        table.add_column("ML WinProb", justify="right")
        table.add_column("Discovery Source", style="dim")

        for d in docket:
            price_str = f"₹{d.get('latest_close', 0):,.2f}"
            alpha = d.get('rs_alpha_63d', 0.0)
            alpha_style = "bold green" if alpha > 0 else "bold red"
            ml_p = d.get('ml_win_prob')
            ml_str = f"{float(ml_p):.1%}" if ml_p is not None else "N/A"
            table.add_row(
                d["ticker"],
                d.get("sector", ""),
                price_str,
                f"[{alpha_style}]{alpha:+.2%}[/{alpha_style}]",
                ml_str,
                d.get("source", "")
            )
        console.print(table)
    else:
        console.print("[yellow]No candidates discovered.[/yellow]")


def handle_learn():
    """Displays the Institutional Memory Bank and learned guardrail rules."""
    init_db()
    print_banner("INSTITUTIONAL MEMORY")
    post_mortems = get_all_post_mortems()
    display_memory_bank(post_mortems)


def handle_simulate_mistake(ticker: str = "TATAMOTORS.NS"):
    """Demonstrates how the system learns from mistakes by simulating a trade loss,
    attributing root cause, and synthesizing a persistent guardrail rule."""
    init_db()
    print_banner("SIMULATING LEARNING FROM MISTAKE")
    console.print(f"[bold yellow]⚠️  Simulating trade loss & post-mortem learning for {ticker}...[/bold yellow]")

    res = simulate_mistake_learning(
        ticker=ticker,
        sector="Automobile",
        failed_agent="FUNDAMENTAL_ANALYST",
        primary_driver="ACCOUNTING_QUALITY",
        root_cause="Over-reliance on reported accounting PAT while ignoring negative Cash Flow from Operations (CFO) and rising debt-to-equity.",
        actionable_rule="Mandate CFO/PAT ratio > 0.8 over trailing 12 months; automatic downgrade to HOLD if CFO is negative."
    )
    console.print(f"[bold green]✓ Episodic post-mortem learning recorded into Institutional Memory Bank (ID: {res['id']})![/bold green]")
    console.print(f"[bold cyan]Learned Rule:[/bold cyan] [italic]{res['actionable_rule']}[/italic]\n")

    post_mortems = get_all_post_mortems()
    display_memory_bank(post_mortems)


def handle_reset(clean_trades: bool = False):
    """Resets portfolio cash to ₹10,00,000 and clears active positions."""
    init_db()
    reset_portfolio_account(clean_trades=clean_trades)
    print_banner("PORTFOLIO RESET")
    console.print(f"[bold green]✓ Portfolio successfully reset to clean ₹10,00,000.00 cash balance.[/bold green]")
    generate_scorecard_report()


def handle_trade_now(ticker: Optional[str] = None, limit: int = 1):
    """Executes a live paper trading session immediately."""
    init_db()
    print_banner("LIVE PAPER TRADING SESSION")

    candidates = []
    if ticker:
        candidates = [{"ticker": normalize_ticker(ticker), "sector": "Auto"}]
        console.print(f"\n[bold cyan]Targeting specified ticker for paper trading: [yellow]{ticker}[/yellow][/bold cyan]")
    else:
        console.print(f"\n[bold cyan]Running Discovery Engine to find top momentum candidates...[/bold cyan]")
        docket = get_daily_docket(universe_limit=25)
        if docket:
            candidates = docket[:limit]
        else:
            console.print("[yellow]Quant criteria screened 0 stocks today. Falling back to benchmark leader: TRENT.NS[/yellow]")
            candidates = [{"ticker": "TRENT.NS", "sector": "Consumer Discretionary"}]

    executed_count = 0
    for cand in candidates:
        t = cand["ticker"]
        sec = cand.get("sector")
        console.print(f"\n[bold gold1]{'='*80}[/bold gold1]")
        console.print(f"[bold cyan]▶ Convening Multi-Agent Investment Committee for: [yellow]{t}[/yellow][/bold cyan]")
        console.print(f"[bold gold1]{'='*80}[/bold gold1]")

        result = run_investment_committee(ticker=t, sector=sec)
        technicals = result.get("technicals", {})

        print_market_regime_badge(
            regime=technicals.get("market_regime", "BULL_STAGE2"),
            nifty_close=technicals.get("nifty_close", 24500.0),
            india_vix=technicals.get("india_vix", 14.5)
        )

        display_analyst_reports(
            tech_rep=result.get("technical_report", ""),
            fund_rep=result.get("fundamental_report", ""),
            news_rep=result.get("news_macro_report", "")
        )

        display_debate_and_synthesis(
            bull_args=result.get("bull_arguments", []),
            bear_args=result.get("bear_arguments", []),
            proposal=result.get("research_proposal", "")
        )

        display_risk_committee(
            agg_view=result.get("aggressive_risk_view", ""),
            neu_view=result.get("neutral_risk_view", ""),
            cons_view=result.get("conservative_risk_view", "")
        )

        decision = result.get("trade_decision", {})
        display_final_decision(decision)

        if decision.get("action") == "BUY" and decision.get("conviction") in ["HIGH", "MEDIUM"]:
            console.print(f"\n[bold green]⚡ Executing BUY order for {t} in Paper Broker...[/bold green]")
            dec_obj = TradeDecision(**decision)
            res = execute_buy_decision(dec_obj, result)
            if res:
                executed_count += 1
                console.print(f"[bold green]✅ BOUGHT {res['qty']} shares of {t} @ ₹{res['execution_price']:,.2f}![/bold green]")
        else:
            console.print(f"[yellow]Action is {decision.get('action')}. No BUY order executed for {t}.[/yellow]")

    # Run intraday stop guard
    exits = check_intraday_stops_and_targets()
    if exits > 0:
        console.print(f"[bold red]Intraday guard triggered {exits} exit(s).[/bold red]")

    # Display updated portfolio scorecard
    console.print("\n[bold cyan]Rendering Updated Live Portfolio Dashboard...[/bold cyan]")
    generate_scorecard_report()


def handle_direct_buy(ticker: str):
    """Directly executes a paper buy order for a stock using live market data and ATR risk sizing."""
    init_db()
    t = normalize_ticker(ticker)
    print_banner(f"PAPER BROKER BUY: {t}")

    console.print(f"[bold cyan]Hydrating real-time market data & indicators for [yellow]{t}[/yellow]...[/bold cyan]")
    tech = calculate_technical_indicators(t)
    fund = fetch_fundamental_metrics(t)
    sector = fund.get("sector", "Industrials")
    price = tech.get("latest_close", 0.0)
    atr = tech.get("atr_14", price * 0.02)

    acc = get_portfolio_account()
    total_nav = acc["cash"]
    bounds = calculate_risk_boundaries(price, atr, total_nav)
    tech.update(bounds)

    decision = TradeDecision(
        ticker=t,
        action="BUY",
        conviction="HIGH",
        allocation_pct=0.08,
        entry_price=price,
        stop_loss_price=bounds["hard_stop_price"],
        target_price=bounds["min_valid_target"],
        holding_horizon_days=30,
        rationale=f"Direct paper trade execution for {t}. Sector: {sector}."
    )

    state = {
        "sector": sector,
        "technicals": tech,
        "technical_report": f"Latest close ₹{price:,.2f}, 14-day ATR ₹{atr:,.2f}.",
        "fundamental_report": f"Market cap ₹{fund.get('market_cap_cr')} Cr, ROE {fund.get('roe')}.",
        "news_macro_report": "Direct paper execution.",
        "research_proposal": "Paper portfolio capital allocation.",
        "aggressive_risk_view": "Approved.",
        "conservative_risk_view": f"Hard stop at ₹{bounds['hard_stop_price']:,.2f}."
    }

    res = execute_buy_decision(decision, state)
    if res:
        console.print(f"\n[bold green]✅ Successfully executed paper BUY order for {t}![/bold green]")
        console.print(f"   Quantity: [bold]{res['qty']}[/bold] shares @ [bold]₹{res['execution_price']:,.2f}[/bold]")
        console.print(f"   Total Value: ₹{res['gross_value']:,.2f} | Taxes & Fees: ₹{res['buy_fees']:,.2f}")
        console.print(f"   Stop-Loss: [red]₹{res['stop_loss']:,.2f}[/red] (2xATR) | Target: [green]₹{res['target_price']:,.2f}[/green]")
    else:
        console.print(f"[bold red]❌ Failed to execute buy order for {t}. Check cash balance or sector limits.[/bold red]")

    generate_scorecard_report()


def handle_direct_sell(ticker: str):
    """Directly executes a paper sell order, closing an active position and triggering post-mortem audit."""
    init_db()
    t = normalize_ticker(ticker)
    print_banner(f"PAPER BROKER SELL: {t}")

    pos = get_position(t)
    if not pos:
        console.print(f"[bold red]❌ No open position found for {t}.[/bold red]")
        return

    tech = calculate_technical_indicators(t)
    curr_price = tech.get("latest_close", pos["avg_price"])

    console.print(f"[bold cyan]Selling active holding {t} ({pos['qty']} shares) @ current price ₹{curr_price:,.2f}...[/bold cyan]")
    res = execute_sell(t, curr_price, exit_reason="USER_EXIT", rationale="Direct paper sell executed via CLI.")

    if res:
        pnl = res["realized_pnl"]
        pnl_style = "bold green" if pnl >= 0 else "bold red"
        console.print(f"\n[bold green]✅ Position closed successfully for {t}![/bold green]")
        console.print(f"   Realized PnL: [{pnl_style}]₹{pnl:+,.2f}[/{pnl_style}] | Net Cash: ₹{res['new_cash']:,.2f}")
    else:
        console.print(f"[bold red]❌ Failed to close position for {t}.[/bold red]")

    generate_scorecard_report()


def handle_check_stops():
    """Runs 5-minute intraday stop/target monitor on active positions."""
    init_db()
    print_banner("INTRADAY RISK GUARD")
    console.print("[bold cyan]Scanning live market prices for active portfolio holdings...[/bold cyan]")
    exits = check_intraday_stops_and_targets()
    if exits > 0:
        console.print(f"[bold yellow]Executed {exits} risk exit(s).[/bold yellow]")
    else:
        console.print("[bold green]All active positions trading safely within 2xATR risk bands.[/bold green]")
    generate_scorecard_report()


import re
import warnings

class DualOutputLogger:
    """Tees all terminal output (stdout & stderr) to a clean text file in real time, strictly filtering HTTP noise."""
    def __init__(self, f_handle, original_stream):
        self.original_stream = original_stream
        self.f_handle = f_handle
        self.ansi_regex = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')
        self.noise_patterns = [
            "HTTP Request:",
            "AFC is enabled",
            "generativelanguage.googleapis.com",
            "chat_models.py",
            "[httpx]",
            "[httpcore]",
            "generateContent",
            "HTTP/1.1",
            "google_genai",
        ]

    def write(self, text: str):
        if any(np in text for np in self.noise_patterns):
            return
        self.original_stream.write(text)
        self.original_stream.flush()
        clean_text = self.ansi_regex.sub('', text)
        self.f_handle.write(clean_text)
        self.f_handle.flush()

    def flush(self):
        try:
            self.original_stream.flush()
            self.f_handle.flush()
        except Exception:
            pass

def enable_terminal_logging(filepath: str):
    """Hooks stdout, stderr, all logging handlers, and Python warnings to duplicate everything to a text file."""
    f_handle = open(filepath, "w", encoding="utf-8", buffering=1)
    dual_out = DualOutputLogger(f_handle, sys.stdout)
    dual_err = DualOutputLogger(f_handle, sys.stderr)
    sys.stdout = dual_out
    sys.stderr = dual_err

    # Update rich consoles
    try:
        from ui import console as ui_console
        ui_console.file = dual_out
    except Exception:
        pass
    try:
        import monthly_learning
        monthly_learning.console.file = dual_out
    except Exception:
        pass

    # Suppress verbose HTTP wire traffic & library warnings from polluting debate conversation logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore")


def handle_tax_report():
    """Prints comprehensive Indian STCG / LTCG tax ledger report."""
    init_db()
    from database import get_tax_ledger, get_fy_tax_summary, get_portfolio_account
    from rich.table import Table
    from rich.panel import Panel

    summary = get_fy_tax_summary()
    acc = get_portfolio_account()
    ledger = get_tax_ledger(limit=30)

    table = Table(title="Indian Equity Statutory Tax Ledger (STCG @ 20% | LTCG @ 12.5%)", title_style="bold green")
    table.add_column("Timestamp", style="dim")
    table.add_column("Ticker", style="bold yellow")
    table.add_column("FY", justify="center")
    table.add_column("Held (Days)", justify="right")
    table.add_column("Type", justify="center")
    table.add_column("Gross PnL", justify="right")
    table.add_column("Exemption", justify="right")
    table.add_column("Tax Deducted", justify="right", style="bold red")
    table.add_column("Net After-Tax", justify="right", style="bold green")

    for r in ledger:
        pnl_col = "green" if r["gross_pnl"] >= 0 else "red"
        table.add_row(
            r["timestamp"][:19],
            r["ticker"],
            r["financial_year"],
            f"{r['holding_days']}d",
            r["term_type"],
            f"[{pnl_col}]₹{r['gross_pnl']:,.2f}[/{pnl_col}]",
            f"₹{r['exemption_applied']:,.2f}",
            f"₹{r['tax_deducted']:,.2f}",
            f"₹{r['net_pnl_after_tax']:,.2f}"
        )
    console.print(table)

    panel_text = (
        f"• Total Trades Logged:          {summary['trade_count']}\n"
        f"• Gross Realized PnL:           ₹{summary['gross_realized_pnl']:,.2f}\n"
        f"• Short-Term Tax Paid (20%):    ₹{summary['stcg_tax_paid']:,.2f}\n"
        f"• Long-Term Tax Paid (12.5%):   ₹{summary['ltcg_tax_paid']:,.2f}\n"
        f"• Total Tax Paid to Date:       [bold red]₹{summary['total_tax_paid']:,.2f}[/bold red]\n"
        f"• LTCG Exemption Consumed:      ₹{summary['ltcg_exemption_used']:,.2f} of ₹1,25,000\n"
        f"• Net Realized PnL After Tax:   [bold green]₹{summary['net_pnl_after_tax']:,.2f}[/bold green]"
    )
    console.print(Panel(panel_text, title="🏛️ Indian Capital Gains Tax Summary", border_style="cyan"))


def handle_treasury_report():
    """Prints Liquid Mutual Fund parking and risk-free yield report."""
    init_db()
    from database import get_portfolio_account, get_db_connection
    from rich.table import Table
    from rich.panel import Panel

    acc = get_portfolio_account()
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM liquid_fund_ledger ORDER BY id DESC LIMIT 20;").fetchall()

    table = Table(title="Liquid Mutual Fund & Overnight Treasury Ledger (Yield ~6.75% p.a.)", title_style="bold cyan")
    table.add_column("Timestamp", style="dim")
    table.add_column("Action", style="bold")
    table.add_column("Amount (INR)", justify="right")
    table.add_column("Balance After", justify="right", style="cyan")
    table.add_column("Details", style="dim")

    for r in rows:
        act_col = "green" if r["action"] == "INTEREST_ACCRUED" else ("yellow" if r["action"] == "SWEEP" else "magenta")
        table.add_row(
            r["timestamp"][:19],
            f"[{act_col}]{r['action']}[/{act_col}]",
            f"₹{r['amount']:,.2f}",
            f"₹{r['balance_after']:,.2f}",
            r["details"] or ""
        )
    console.print(table)

    panel_text = (
        f"• Unallocated Cash in Bank:         ₹{acc['cash']:,.2f}\n"
        f"• Active Liquid Fund Balance:       [bold cyan]₹{acc.get('liquid_fund_balance', 0.0):,.2f}[/bold cyan] (~6.75% annualized)\n"
        f"• Cumulative Risk-Free Interest:    [bold green]+₹{acc.get('total_interest_earned', 0.0):,.2f}[/bold green]\n"
        f"• Effective Yield Strategy:         Automated sweep on cash > 30% NAV or BEAR_RISK_OFF"
    )
    console.print(Panel(panel_text, title="🏦 Overnight Liquid Sweep & Yield Scorecard", border_style="green"))


def handle_view_debate(ticker_filter: Optional[str] = None):
    """Displays verbatim investment committee debate transcripts from SQLite."""
    from database import get_db_connection
    init_db()
    with get_db_connection() as conn:
        if ticker_filter and ticker_filter != "ALL":
            t_norm = normalize_ticker(ticker_filter)
            rows = conn.execute(
                "SELECT * FROM thesis_snapshots WHERE ticker = ? ORDER BY id DESC LIMIT 5;",
                (t_norm,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM thesis_snapshots WHERE ticker NOT IN ('TEST_STOCK.NS', 'MOCK_STOCK.NS', 'TEST_LOSS.NS') ORDER BY id DESC LIMIT 5;"
            ).fetchall()

    if not rows:
        console.print("[yellow]No investment committee debate snapshots found in database.[/yellow]")
        return

    for r in rows:
        console.print(f"\n{'━'*80}", style="bold magenta")
        console.print(f"  🏛️ [bold bright_white]INVESTMENT COMMITTEE DEBATE TRANSCRIPT: {r['ticker']} (Snapshot #{r['id']})[/bold bright_white]", style="on magenta")
        console.print(f"{'━'*80}", style="bold magenta")
        console.print(f"[cyan]Sector:[/] {r['sector']} | [cyan]Entry Price:[/] ₹{r['entry_price']:,.2f} | [cyan]Stop:[/] ₹{r['stop_loss']:,.2f} | [cyan]Target:[/] ₹{r['target_price']:,.2f}")

        if r["debate_summary"]:
            console.print(Panel(r["debate_summary"], title=f"⚔️ Research Manager Debate Synthesis ({r['ticker']})", border_style="cyan"))
        if r["risk_summary"]:
            console.print(Panel(r["risk_summary"], title=f"🛡️ Risk Committee Perspective", border_style="red"))
        if r["pm_rationale"]:
            console.print(Panel(r["pm_rationale"], title=f"🎯 Lead Portfolio Manager Order & Rationale", border_style="green"))


def main():
    parser = argparse.ArgumentParser(description="Autonomous Indian Wealth Management Investment Office")
    parser.add_argument("--trade-now", type=str, nargs="?", const="AUTO_DISCOVER", help="Run immediate live paper trading session (optional ticker or auto-discover)")
    parser.add_argument("--buy", type=str, help="Immediately execute paper BUY order for a ticker (e.g., ADANIPORTS.NS)")
    parser.add_argument("--sell", type=str, help="Immediately execute paper SELL order for a ticker (e.g., ADANIPORTS.NS)")
    parser.add_argument("--check-stops", action="store_true", help="Run 5-minute intraday stop-loss / target monitor")
    parser.add_argument("--reset", action="store_true", help="Reset paper portfolio cash to clean ₹10,00,000 balance")
    parser.add_argument("--clean-all", action="store_true", help="When resetting, also purge test trade logs")
    parser.add_argument("--analyze", type=str, help="Run single-ticker committee dry-run (e.g., TRENT.NS)")
    parser.add_argument("--discover", action="store_true", help="Run Stage -1 Discovery Engine")
    parser.add_argument("--limit", type=int, default=None, help="Optional universe limit for discovery testing")
    parser.add_argument("--report", action="store_true", help="Print executive NAV and agent scorecard report")
    parser.add_argument("--tax-report", action="store_true", help="Print Indian Capital Gains Tax (STCG/LTCG) ledger report")
    parser.add_argument("--treasury-report", action="store_true", help="Print Liquid Mutual Fund sweep & risk-free yield report")
    parser.add_argument("--learn", action="store_true", help="Inspect Institutional Memory Bank of learned mistake rules")
    parser.add_argument("--prune-rules", action="store_true", help="Prune obsolete or false-veto rules from SQLite memory bank")
    parser.add_argument("--audit-inaction", action="store_true", help="Run missed opportunity / inaction bias audit on vetoed candidates")
    parser.add_argument("--simulate-mistake", type=str, nargs="?", const="TATAMOTORS.NS", help="Simulate a trade loss and synthesize an institutional guardrail rule")
    parser.add_argument("--simulate-1y", action="store_true", help="Run 1-year walk-forward point-in-time simulated learning backtest (strict no lookahead bias)")
    parser.add_argument("--full-training", action="store_true", help="Run complete end-to-end training for this month (Nifty 500 stock picking + News Scout + daily full debates)")
    parser.add_argument("--start-date", type=str, default=None, help="Optional start date YYYY-MM-DD for training window")
    parser.add_argument("--daily-training", action="store_true", help="Run day-to-day walk-forward training & simulation across 20 stocks")
    parser.add_argument("--stocks", type=int, default=20, help="Number of stocks for simulation universe (default: 20)")
    parser.add_argument("--days", type=int, default=21, help="Number of trading days for daily training (default: 21 for ~1 month)")
    parser.add_argument("--fast", action="store_true", help="Run fast quantitative sizing without invoking full LLM investment committee")
    parser.add_argument("--monthly-debate", action="store_true", help="Run month-to-month live multi-agent committee debate & learning across past year")
    parser.add_argument("--curriculum-block", type=str, choices=["block_1", "block_2", "block_3", "block_4", "oos_a", "oos_b"],
                        help="Execute multi-regime training block (e.g., block_1, block_2, block_3, block_4, oos_a, oos_b)")
    parser.add_argument("--months", type=int, default=12, help="Number of months for monthly debate (default: 12)")
    parser.add_argument("--log-file", type=str, default=None, help="Save all terminal output to a txt file (default: monthly_debate_output.txt)")
    parser.add_argument("--morning-run", action="store_true", help="Run 08:30 discovery + 09:30 committee review in sequence")
    parser.add_argument("--close-run", action="store_true", help="Run 03:15 trailing stop audit + 03:45 close settlement in sequence")
    parser.add_argument("--hourly-run", action="store_true", help="Run hourly market surveillance, committee review, and EOD close")
    parser.add_argument("--skip-if-ran-this-hour", action="store_true", help="Skip hourly cycle if this IST hour already completed")
    parser.add_argument("--view-debate", type=str, nargs="?", const="ALL", help="Inspect verbatim investment committee debate transcripts from database (e.g. ADANIPORTS.NS)")
    parser.add_argument("--daemon", action="store_true", help="Start unattended IST market hours daemon")

    args = parser.parse_args()

    # Enable terminal logging to txt file if requested or running monthly debate / daily training
    if args.log_file:
        enable_terminal_logging(args.log_file)
        print(f"[Logging] Saving all terminal output to: {args.log_file}")
    elif args.full_training:
        fname = "full_training_this_month.txt"
        enable_terminal_logging(fname)
        print(f"[Logging] Saving all terminal output to: {fname}")
    elif args.daily_training:
        fname = "daily_training_20stocks_1m.txt"
        enable_terminal_logging(fname)
        print(f"[Logging] Saving all terminal output to: {fname}")
    elif args.monthly_debate or args.curriculum_block:
        fname = f"curriculum_{args.curriculum_block}_output.txt" if args.curriculum_block else "monthly_debate_output.txt"
        enable_terminal_logging(fname)
        print(f"[Logging] Saving all terminal output to: {fname}")

    if args.full_training:
        from backtest_simulation import run_walkforward_simulation
        start_dt_str = args.start_date or datetime.now().strftime("%Y-%m-01")
        run_walkforward_simulation(
            start_date=start_dt_str,
            use_nifty500=True,
            show_full_debate=True,
            use_committee=not args.fast,
            use_llm_reflection=True,
            reset_db_first=args.reset,
            max_positions=8,
            full_training_mode=True,
        )
    elif args.daily_training:
        from backtest_simulation import run_walkforward_simulation, DEFAULT_20_STOCKS, DEFAULT_SIMULATION_UNIVERSE
        universe = DEFAULT_20_STOCKS if args.stocks >= 20 else DEFAULT_SIMULATION_UNIVERSE[:args.stocks]
        run_walkforward_simulation(
            universe=universe,
            duration_days=args.days,
            use_committee=not args.fast,
            use_llm_reflection=True,
            reset_db_first=args.reset,
        )
    elif args.curriculum_block:
        from monthly_learning import run_curriculum_block
        run_curriculum_block(args.curriculum_block, reset_db=args.reset, clean_all=args.clean_all)
    elif args.monthly_debate:
        from monthly_learning import run_monthly_agent_learning_simulation
        run_monthly_agent_learning_simulation(num_months=args.months, reset_db_first=args.reset)
    elif args.reset:
        handle_reset(clean_trades=args.clean_all)
    elif args.buy:
        handle_direct_buy(args.buy)
    elif args.sell:
        handle_direct_sell(args.sell)
    elif args.check_stops:
        handle_check_stops()
    elif args.trade_now:
        chosen_ticker = None if args.trade_now == "AUTO_DISCOVER" else args.trade_now
        handle_trade_now(ticker=chosen_ticker, limit=args.limit or 1)
    elif args.analyze:
        handle_analyze(args.analyze)
    elif args.discover:
        handle_discover(limit=args.limit)
    elif args.report:
        init_db()
        generate_scorecard_report()
    elif args.tax_report:
        handle_tax_report()
    elif args.treasury_report:
        handle_treasury_report()
    elif args.learn:
        handle_learn()
    elif args.prune_rules:
        from database import prune_stale_or_invalid_rules
        init_db()
        res = prune_stale_or_invalid_rules(max_age_days=180, max_false_vetoes=3)
        console.print(f"[bold green]✔ Pruned {res['pruned_false_vetoes']} false-veto rules and {res['pruned_stale']} obsolete blanket bans.[/bold green]")
    elif args.morning_run:
        handle_morning_run()
    elif args.close_run:
        handle_close_run()
    elif args.hourly_run:
        handle_hourly_run(skip_if_ran_this_hour=args.skip_if_ran_this_hour)
    elif args.audit_inaction:
        from reflection_engine import audit_vetoed_opportunities
        init_db()
        res = audit_vetoed_opportunities()
        console.print(f"[bold green]✔ Inaction Audit complete: Formulated {len(res)} relaxation rules.[/bold green]")
    elif args.simulate_mistake:
        handle_simulate_mistake(args.simulate_mistake)
    elif args.simulate_1y:
        from backtest_simulation import run_1year_walkforward_simulation
        run_1year_walkforward_simulation()
    elif args.view_debate:
        handle_view_debate(args.view_debate)
    elif args.daemon:
        run_daemon()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

