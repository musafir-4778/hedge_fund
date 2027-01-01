"""test_suite.py — Unit & Integration Test Suite for Wealth Management Investment Office.

Validates:
1. Pydantic contracts & validations (state.py)
2. Database schema, WAL mode & thread-safe CRUD (database.py)
3. Deterministic technical & risk boundaries math (data_tools.py)
4. Paper broker execution, taxes, fees & cash integrity (paper_broker.py)
5. Intraday guard stop-loss triggers (paper_broker.py)
6. Post-mortem reflection audit & 30-trade scorecard (reflection_engine.py)
7. LangGraph StateGraph compilation & sequential flow (graph.py)
"""

import os
import tempfile
import unittest
import numpy as np
import pandas as pd

# Isolate unit tests from production paper_portfolio_india.db so test fixtures never pollute live memory
_TEST_TMP_DIR = tempfile.TemporaryDirectory(prefix="wealth_agent_test_", ignore_cleanup_errors=True)
_TEST_DB_PATH = os.path.join(_TEST_TMP_DIR.name, "test_paper_portfolio.db")
_TEST_ORDERS_PATH = os.path.join(_TEST_TMP_DIR.name, "test_pending_orders.json")
os.environ["WEALTH_AGENT_DB_PATH"] = _TEST_DB_PATH
os.environ["WEALTH_AGENT_ORDERS_PATH"] = _TEST_ORDERS_PATH
import config as _cfg
_cfg.DB_PATH = _TEST_DB_PATH

from state import TradeDecision, TradePostMortem, InvestmentFirmState
from database import (
    init_db,
    get_portfolio_account,
    update_cash,
    add_position,
    get_position,
    remove_position,
    get_all_positions,
    log_trade,
    get_trade_logs,
    save_thesis_snapshot,
    get_open_thesis_snapshot,
    close_thesis_snapshot,
    save_trade_post_mortem,
    get_agent_scorecard,
    get_top_actionable_rules,
)
from data_tools import (
    normalize_ticker,
    compute_wilder_rsi,
    compute_atr,
    calculate_risk_boundaries,
)
from paper_broker import (
    compute_buy_charges,
    compute_sell_charges,
    execute_buy_decision,
    execute_sell,
)
from graph import build_investment_graph


class TestWealthAgentOffice(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        init_db()
        from database import reset_portfolio_account
        reset_portfolio_account(clean_trades=False)

    def test_01_state_contracts(self):
        """Validates Pydantic schemas enforce bounds and types."""
        # Valid TradeDecision
        dec = TradeDecision(
            ticker="BEL.NS",
            action="BUY",
            conviction="HIGH",
            allocation_pct=0.10,
            entry_price=300.0,
            stop_loss_price=280.0,
            target_price=350.0,
            holding_horizon_days=30,
            rationale="Strong order book breakout."
        )
        self.assertEqual(dec.ticker, "BEL.NS")
        self.assertEqual(dec.allocation_pct, 0.10)

        # Exceeding allocation cap (> 15%) must raise validation error
        with self.assertRaises(Exception):
            TradeDecision(
                ticker="BEL.NS",
                action="BUY",
                conviction="HIGH",
                allocation_pct=0.20,  # Exceeds max 0.15
                entry_price=300.0,
                stop_loss_price=280.0,
                target_price=350.0,
                rationale="Invalid cap."
            )

        # Valid TradePostMortem
        pm = TradePostMortem(
            outcome="WIN",
            pnl_pct=0.12,
            primary_driver="TECHNICAL_BREAKOUT_VALID",
            accurate_agent="TECHNICAL",
            failed_agent="NONE",
            root_cause_analysis="Clean breakout on high volume.",
            actionable_rule="Trail stops along 20 SMA on high-volume breakouts."
        )
        self.assertEqual(pm.outcome, "WIN")

    def test_02_database_operations(self):
        """Validates SQLite WAL initialization and CRUD helpers."""
        acc = get_portfolio_account()
        total_liquidity = acc["cash"] + float(acc.get("liquid_fund_balance", 0.0) or 0.0)
        self.assertGreater(total_liquidity, 0.0)

        # Test snapshot
        snap_id = save_thesis_snapshot(
            ticker="TEST_STOCK.NS",
            sector="Capital Goods",
            entry_price=500.0,
            stop_loss=475.0,
            target_price=565.0,
            indicators={"rsi": 62.0},
            technical_report="Bullish trend",
            fundamental_report="Healthy ROE",
            news_macro_report="PLI beneficiary",
            debate_summary="Approved by research manager",
            risk_summary="Risk acceptable",
            pm_rationale="High conviction entry"
        )
        self.assertIsInstance(snap_id, int)

        snap = get_open_thesis_snapshot("TEST_STOCK.NS")
        self.assertIsNotNone(snap)
        self.assertEqual(snap["status"], "OPEN")

        close_thesis_snapshot(snap_id)
        closed_snap = get_open_thesis_snapshot("TEST_STOCK.NS")
        self.assertIsNone(closed_snap)

    def test_03_deterministic_math(self):
        """Validates Wilder's RSI, ATR, and exact rupee risk boundaries."""
        self.assertEqual(normalize_ticker("reliance"), "RELIANCE.NS")
        self.assertEqual(normalize_ticker("TCS.NS"), "TCS.NS")

        # Risk boundaries with beta-adaptive ATR stop (default beta 1.0 -> 3.0x ATR)
        bounds = calculate_risk_boundaries(latest_close=1000.0, atr_14=30.0, total_nav=1_000_000.0, beta=1.0)
        # hard stop = 1000 - 3.0 * 30 = 910.0
        self.assertEqual(bounds["hard_stop_price"], 910.0)
        # risk per share = 90.0
        self.assertEqual(bounds["risk_per_share"], 90.0)
        # min target = 1000 + 2.5 * 90 = 1225.0
        self.assertEqual(bounds["min_valid_target"], 1225.0)
        # risk budget = 1,000,000 * 0.015 = 15,000 -> 15000 // 90 = 166 shares
        self.assertEqual(bounds["risk_based_max_shares"], 166)
        # cap budget = 1,000,000 * 0.15 = 150,000 -> 150000 // 1000 = 150 shares
        self.assertEqual(bounds["cap_based_max_shares"], 150)
        # recommended = min(166, 150) = 150
        self.assertEqual(bounds["recommended_max_qty"], 150)

        # Defensive low-beta test (beta 0.8 -> 2.5x ATR)
        bounds_low_beta = calculate_risk_boundaries(latest_close=1000.0, atr_14=30.0, total_nav=1_000_000.0, beta=0.8)
        self.assertEqual(bounds_low_beta["hard_stop_price"], 925.0)

    def test_04_paper_broker_execution_and_fees(self):
        """Validates realistic delivery trade cost model and execution."""
        trade_val = 100_000.0
        buy_fees = compute_buy_charges(trade_val)
        # STT (0.10%) + NSE/SEBI (~0.0035%) + Stamp (0.015%) + Slippage (0.05%) = ~0.1685%
        self.assertGreater(buy_fees, 150.0)
        self.assertLess(buy_fees, 200.0)

        sell_fees = compute_sell_charges(trade_val)
        # STT (0.10%) + NSE/SEBI (~0.0035%) + Slippage (0.05%) = ~0.1535% (no stamp duty)
        self.assertGreater(sell_fees, 140.0)
        self.assertLess(sell_fees, buy_fees)

        # Test trade execution cycle
        acc_before = get_portfolio_account()
        cash_before = acc_before["cash"]

        dec = TradeDecision(
            ticker="MOCK_STOCK.NS",
            action="BUY",
            conviction="HIGH",
            allocation_pct=0.05,
            entry_price=200.0,
            stop_loss_price=190.0,
            target_price=225.0,
            rationale="Test mock stock buy."
        )

        mock_state = {
            "sector": "Information Technology",
            "technicals": {
                "latest_close": 200.0,
                "hard_stop_price": 190.0,
                "min_valid_target": 225.0,
                "recommended_max_qty": 250
            }
        }

        res = execute_buy_decision(dec, mock_state)
        self.assertIsNotNone(res)
        self.assertEqual(res["ticker"], "MOCK_STOCK.NS")

        pos = get_position("MOCK_STOCK.NS")
        self.assertIsNotNone(pos)
        self.assertEqual(pos["qty"], res["qty"])

        # Execute sell at target
        sell_res = execute_sell(
            ticker="MOCK_STOCK.NS",
            execution_price=225.0,
            exit_reason="TARGET_HIT",
            rationale="Target hit in mock test."
        )
        self.assertIsNotNone(sell_res)
        self.assertGreater(sell_res["realized_pnl"], 0.0)

        # Position should be cleared
        pos_after = get_position("MOCK_STOCK.NS")
        self.assertIsNone(pos_after)

    def test_05_graph_compilation(self):
        """Validates LangGraph StateGraph builds successfully."""
        app = build_investment_graph()
        self.assertIsNotNone(app)

    def test_06_episodic_mistake_learning(self):
        """Validates that mistakes are audited, guardrails synthesized, and scorecard updated."""
        from reflection_engine import simulate_mistake_learning
        res = simulate_mistake_learning(
            ticker="TEST_LOSS.NS",
            sector="Automobile",
            failed_agent="FUNDAMENTAL_ANALYST",
            primary_driver="ACCOUNTING_QUALITY",
            root_cause="Negative cash flow from operations despite positive net income.",
            actionable_rule="Mandate CFO/PAT > 0.8; downgrade to HOLD if CFO < 0."
        )
        self.assertIsNotNone(res["id"])
        self.assertEqual(res["ticker"], "TEST_LOSS.NS")

        # Verify rule exists in top actionable rules
        rules = get_top_actionable_rules(limit=10)
        self.assertIn("Mandate CFO/PAT > 0.8; downgrade to HOLD if CFO < 0.", rules)

        # Verify scorecard reflects failed agent
        scorecard = get_agent_scorecard()
        self.assertIn("FUNDAMENTAL", scorecard)

    def test_07_jaccard_deduplication(self):
        """Validates token Jaccard similarity eliminates near-duplicate rules."""
        from database import _deduplicate_rules
        raw = [
            "Mandate CFO/PAT > 0.8 for non-financials",
            "Mandate CFO/PAT > 0.8 strictly for non-financials",
            "In BEAR_RISK_OFF maintain 50% cash preservation"
        ]
        deduped = _deduplicate_rules(raw, limit=5, threshold=0.65)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0], "Mandate CFO/PAT > 0.8 for non-financials")
        self.assertEqual(deduped[1], "In BEAR_RISK_OFF maintain 50% cash preservation")

    def test_08_hard_veto_gate(self):
        """Validates deterministic PM hard veto on severe earnings contraction without LLM calls."""
        from agents import portfolio_manager_node
        veto_state = {
            "ticker": "VETO_TEST.NS",
            "sector": "Metals",
            "market_regime": "BULL_STAGE2",
            "india_vix": 14.5,
            "portfolio_context": {"cash": 1_000_000.0, "total_nav": 1_000_000.0, "active_positions": []},
            "technicals": {"latest_close": 500.0, "hard_stop_price": 450.0, "min_valid_target": 625.0, "sma_50": 480.0},
            "fundamentals": {"earnings_growth": -0.28, "industry": "Steel Manufacturing"},
            "agent_scorecard": "",
            "research_proposal": "Bullish thesis",
            "episodic_lessons": ""
        }
        out = portfolio_manager_node(veto_state)
        dec = out["trade_decision"]
        self.assertEqual(dec["action"], "HOLD")
        self.assertEqual(dec["allocation_pct"], 0.0)
        self.assertIn("Deterministic Hard Veto", dec["rationale"])

    def test_09_stcg_tax_calculation(self):
        """Validates Indian Short-Term Capital Gains (STCG) 20% tax on holdings < 12 months."""
        from tax_engine import compute_capital_gains_tax
        # 100 days held, profit = ₹50,000 -> 20% STCG = ₹10,000 tax
        res = compute_capital_gains_tax(
            buy_date="2025-01-10T09:30:00",
            sell_date="2025-04-20T15:30:00",
            cost_basis=100000.0,
            net_proceeds=150000.0,
            fy_ltcg_exempt_used=0.0
        )
        self.assertEqual(res["term_type"], "STCG")
        self.assertFalse(res["is_long_term"])
        self.assertEqual(res["gross_pnl"], 50000.0)
        self.assertEqual(res["tax_rate"], 0.20)
        self.assertEqual(res["tax_deducted"], 10000.0)
        self.assertEqual(res["net_pnl_after_tax"], 40000.0)

    def test_10_ltcg_tax_and_exemption(self):
        """Validates Indian Long-Term Capital Gains (LTCG) 12.5% tax over ₹1.25L exemption."""
        from tax_engine import compute_capital_gains_tax
        # 400 days held (>= 365d), profit = ₹200,000.
        # Exemption = ₹125,000, Taxable = ₹75,000 @ 12.5% = ₹9,375.
        res = compute_capital_gains_tax(
            buy_date="2024-01-10T09:30:00",
            sell_date="2025-02-14T15:30:00",
            cost_basis=200000.0,
            net_proceeds=400000.0,
            fy_ltcg_exempt_used=0.0
        )
        self.assertEqual(res["term_type"], "LTCG")
        self.assertTrue(res["is_long_term"])
        self.assertEqual(res["gross_pnl"], 200000.0)
        self.assertEqual(res["exemption_applied"], 125000.0)
        self.assertEqual(res["taxable_pnl"], 75000.0)
        self.assertEqual(res["tax_rate"], 0.125)
        self.assertEqual(res["tax_deducted"], 9375.0)
        self.assertEqual(res["net_pnl_after_tax"], 190625.0)
        self.assertEqual(res["new_fy_exempt_used"], 125000.0)

    def test_11_liquid_fund_sweep_and_yield(self):
        """Validates idle cash sweep into 6.75% Liquid Mutual Fund and yield accrual."""
        from database import reset_portfolio_account, get_portfolio_account
        from paper_broker import sweep_idle_cash_if_eligible, accrue_daily_risk_free_yield
        reset_portfolio_account(clean_trades=True, initial_capital=1_000_000.0)

        # In BEAR_RISK_OFF with 100% cash (₹1,000,000), sweeps excess above 10% NAV buffer (₹100,000)
        swept = sweep_idle_cash_if_eligible("BEAR_RISK_OFF", total_nav=1_000_000.0)
        self.assertEqual(swept, 900000.0)

        acc = get_portfolio_account()
        self.assertEqual(acc["cash"], 100000.0)
        self.assertEqual(acc["liquid_fund_balance"], 900000.0)

        # Accrue 30 days of yield: 900,000 * (0.0675 / 365) * 30 = ~₹4,993.15
        interest = accrue_daily_risk_free_yield(days=30, annual_yield=0.0675)
        self.assertGreater(interest, 4900.0)
        self.assertLess(interest, 5100.0)

        acc_after = get_portfolio_account()
        self.assertGreater(acc_after["liquid_fund_balance"], 904900.0)

        # Clean reset back to ₹10,00,000
        reset_portfolio_account(clean_trades=True, initial_capital=1_000_000.0)

    def test_12_curriculum_blocks_configuration(self):
        """Validates historical curriculum blocks and out-of-sample window dates."""
        from monthly_learning import CURRICULUM_BLOCKS, get_first_trading_days_in_window
        import pandas as pd

        self.assertIn("block_1", CURRICULUM_BLOCKS)
        self.assertIn("block_2", CURRICULUM_BLOCKS)
        self.assertIn("block_3", CURRICULUM_BLOCKS)
        self.assertIn("block_4", CURRICULUM_BLOCKS)
        self.assertIn("oos_a", CURRICULUM_BLOCKS)
        self.assertIn("oos_b", CURRICULUM_BLOCKS)

        # Generate synthetic dates index
        idx = pd.date_range("2020-01-01", "2026-11-14", freq="B")
        b1_days = get_first_trading_days_in_window(idx, "2020-06-01", "2021-10-01")
        self.assertEqual(len(b1_days), 17)  # June 2020 through Oct 2021 (inclusive)

    def test_13_autonomous_curriculum_and_rpm_guardrails(self):
        """Validates zero regime label leakage in curriculum and safe RPM rate limiting."""
        from monthly_learning import CURRICULUM_BLOCKS
        from config import MIN_SECONDS_BETWEEN_LLM_CALLS, _rate_limiter

        # Ensure NO regime label or evaluation description leakage in curriculum
        for b_key, b_val in CURRICULUM_BLOCKS.items():
            self.assertNotIn("regime", b_val, f"Curriculum block {b_key} leaks regime label!")
            self.assertNotIn("description", b_val, f"Curriculum block {b_key} leaks description!")

        # Verify rate limiter safe RPM parameters
        self.assertGreaterEqual(MIN_SECONDS_BETWEEN_LLM_CALLS, 5.0)
        self.assertLessEqual(_rate_limiter.max_rpm, 12)

    def test_14_zero_token_short_circuit(self):
        """Validates zero-token short-circuit routes directly to END without calling LLM agents."""
        from graph import data_and_memory_node, check_hard_veto, investment_app

        # Case A: Severe Earnings Contraction (< -20%) -> Hard Veto 1
        state_veto1 = {
            "ticker": "TEST_HV1.NS",
            "sector": "Capital Goods",
            "market_regime": "CONFIRMED_BULL_STAGE2",
            "technicals": {"latest_close": 200.0, "atr_14": 5.0, "sma_50": 190.0, "rs_alpha_63d": 0.01},
            "fundamentals": {"earnings_growth": -0.35, "sector": "Capital Goods", "industry": "Industrial Machinery", "operating_cash_flow": 1000.0},
            "benchmark_metrics": {"nifty_close": 24000.0, "nifty_sma50": 23500.0},
            "portfolio_context": {},
        }
        res1 = data_and_memory_node(state_veto1)
        self.assertTrue(res1.get("hard_veto_triggered"))
        self.assertEqual(res1["trade_decision"]["action"], "HOLD")
        self.assertEqual(check_hard_veto(res1), "END")

        # Invoke graph directly: verify it terminates immediately at END with zero downstream LLM calls
        final_app_res = investment_app.invoke(state_veto1)
        self.assertTrue(final_app_res.get("hard_veto_triggered"))
        self.assertEqual(final_app_res["trade_decision"]["action"], "HOLD")
        self.assertIsNone(final_app_res.get("technical_report"))
        self.assertIsNone(final_app_res.get("fundamental_report"))

        # Case B: Benchmark Downtrend + Price < 50-SMA -> Hard Veto 2
        state_veto2 = {
            "ticker": "TEST_HV2.NS",
            "sector": "Automobile",
            "market_regime": "BEAR_RISK_OFF",
            "technicals": {"latest_close": 150.0, "atr_14": 4.0, "sma_50": 180.0, "rs_alpha_63d": -0.05},
            "fundamentals": {"earnings_growth": 0.10, "sector": "Automobile", "industry": "Auto Parts", "operating_cash_flow": 5000.0},
            "benchmark_metrics": {"nifty_close": 21000.0, "nifty_sma50": 22000.0},
            "portfolio_context": {},
        }
        res2 = data_and_memory_node(state_veto2)
        self.assertTrue(res2.get("hard_veto_triggered"))
        self.assertEqual(res2["trade_decision"]["action"], "HOLD")
        self.assertEqual(check_hard_veto(res2), "END")

    def test_15_regime_balanced_rules(self):
        """Validates balanced retrieval: max 2 regime defensive, max 2 sector, min 1 opportunity leeway."""
        from database import get_regime_balanced_rules, get_db_connection

        with get_db_connection() as conn:
            conn.execute("DELETE FROM trade_post_mortems WHERE ticker LIKE 'TEST_BAL_%';")
            conn.execute("""
                INSERT INTO trade_post_mortems (
                    snapshot_id, ticker, sector, closed_at, outcome, pnl_pct, holding_days,
                    primary_driver, accurate_agent, failed_agent, root_cause,
                    actionable_rule, applicable_regime, rule_polarity, is_active
                ) VALUES 
                (101, 'TEST_BAL_1.NS', 'IT', '2024-05-01', 'LOSS', -0.05, 10, 'Technical', 'Conservative', 'Technical', 'False breakout', 'Rule 1: Mandate stop-loss at 50-SMA during early recovery.', 'EARLY_RECOVERY_PIVOT', 'DEFENSIVE_GUARDRAIL', 1),
                (102, 'TEST_BAL_2.NS', 'IT', '2024-05-02', 'LOSS', -0.07, 12, 'Macro', 'Conservative', 'Technical', 'Market breakdown', 'Rule 2: Never buy below 200-SMA in severe liquidation.', 'ACTIVE_LIQUIDATION_BEAR', 'DEFENSIVE_GUARDRAIL', 1),
                (103, 'TEST_BAL_3.NS', 'IT', '2024-05-03', 'LOSS', -0.04, 8, 'Risk', 'Conservative', 'Fundamental', 'Concentration', 'Rule 3: Enforce client concentration limit in IT sector.', 'ALL_REGIMES', 'DEFENSIVE_GUARDRAIL', 1),
                (104, 'TEST_BAL_4.NS', 'IT', '2024-05-04', 'WIN', 0.15, 20, 'Technical', 'Technical', 'Conservative', 'Rally missed', 'Rule 4: Allow volume relaxation to 0.85x when RS Alpha > 0.05.', 'EARLY_RECOVERY_PIVOT', 'OPPORTUNITY_LEEWAY', 1);
            """)
            conn.commit()

        rules = get_regime_balanced_rules(sector="IT", market_regime="EARLY_RECOVERY_PIVOT", limit=5)

        # Rule 1 (matching defensive) should be present
        self.assertTrue(any("Rule 1" in r for r in rules))
        # Rule 2 (ACTIVE_LIQUIDATION_BEAR) must NOT be present in EARLY_RECOVERY_PIVOT context
        self.assertFalse(any("Rule 2" in r for r in rules))
        # Rule 4 (OPPORTUNITY_LEEWAY) must be present
        self.assertTrue(any("Rule 4" in r for r in rules))
        self.assertLessEqual(len(rules), 5)

        # Cleanup test records
        with get_db_connection() as conn:
            conn.execute("DELETE FROM trade_post_mortems WHERE ticker LIKE 'TEST_BAL_%';")
            conn.commit()

    def test_16_intra_year_stcl_offset(self):
        """Validates intra-year STCL loss offsets subsequent STCG gains and resets across April 1."""
        from tax_engine import compute_capital_gains_tax

        # 1. Loss trade generates ₹20,000 STCL carryforward in FY2024-25
        loss_res = compute_capital_gains_tax(
            buy_date="2024-05-01",
            sell_date="2024-06-01",
            cost_basis=100000.0,
            net_proceeds=80000.0,
            fy_stcl_carryforward=0.0,
            current_fy="FY2024-25"
        )
        self.assertEqual(loss_res["term_type"], "STCG")
        self.assertEqual(loss_res["gross_pnl"], -20000.0)
        self.assertEqual(loss_res["new_fy_stcl"], 20000.0)
        self.assertEqual(loss_res["tax_deducted"], 0.0)

        # 2. Subsequent ₹50,000 gain in same FY offsets ₹20,000 STCL -> tax on net ₹30,000 @ 20% = ₹6,000
        gain_res = compute_capital_gains_tax(
            buy_date="2024-07-01",
            sell_date="2024-08-01",
            cost_basis=100000.0,
            net_proceeds=150000.0,
            fy_stcl_carryforward=loss_res["new_fy_stcl"],
            current_fy="FY2024-25"
        )
        self.assertEqual(gain_res["gross_pnl"], 50000.0)
        self.assertEqual(gain_res["stcl_offset_applied"], 20000.0)
        self.assertEqual(gain_res["taxable_pnl"], 30000.0)
        self.assertEqual(gain_res["tax_deducted"], 6000.0)
        self.assertEqual(gain_res["new_fy_stcl"], 0.0)

        # 3. New trade in next financial year (FY2025-26) resets prior STCL carryforward across April 1
        rollover_res = compute_capital_gains_tax(
            buy_date="2025-04-10",
            sell_date="2025-05-15",
            cost_basis=100000.0,
            net_proceeds=130000.0,
            fy_stcl_carryforward=20000.0,
            current_fy="FY2024-25"  # Prior FY triggers April 1 reset
        )
        self.assertEqual(rollover_res["financial_year"], "FY2025-26")
        self.assertEqual(rollover_res["stcl_offset_applied"], 0.0)
        self.assertEqual(rollover_res["taxable_pnl"], 30000.0)
        self.assertEqual(rollover_res["tax_deducted"], 6000.0)

    def test_17_horizon_indicators_and_small_account_guard(self):
        """Validates 21d RS, RSI(2), 52W-high proximity and small-account whole-share guard."""
        from backtest_simulation import compute_point_in_time_indicators
        from database import reset_portfolio_account
        from graph import data_and_memory_node

        dates = pd.date_range("2025-01-01", periods=100, freq="B")
        stock_df = pd.DataFrame({
            "Open": np.linspace(100, 140, 100),
            "High": np.linspace(102, 142, 100),
            "Low": np.linspace(99, 138, 100),
            "Close": np.linspace(100, 140, 100),
            "Volume": np.full(100, 1_000_000.0),
        }, index=dates)
        nifty_s = pd.Series(np.linspace(20000, 22000, 100), index=dates)

        ind = compute_point_in_time_indicators(stock_df, nifty_s)
        for key in ["rsi_2", "rs_alpha_21d", "dist_52w_high", "return_5d"]:
            self.assertIn(key, ind)
        self.assertGreater(ind["dist_52w_high"], 0.95)
        self.assertGreater(ind["rs_alpha_21d"], 0.0)

        # Verify small-account whole-share concentration guard triggers cleanly
        reset_portfolio_account(clean_trades=False, initial_capital=10000.0)
        out = data_and_memory_node({
            "ticker": "TEST_EXPENSIVE.NS",
            "sector": "Consumer Cyclical",
            "market_regime": "CONFIRMED_BULL_STAGE2",
            "india_vix": 14.5,
            "horizon_mode": "SWING_5D",
            "portfolio_context": {},
            "technicals": {"latest_close": 3300.0, "atr_14": 80.0, "sma_50": 3100.0, "rs_alpha_63d": 0.05},
            "fundamentals": {"roe": 0.25, "earnings_growth": 0.20, "operating_cash_flow": 1e9},
            "recent_news": "No news",
            "episodic_lessons": "",
            "agent_scorecard": "",
            "debate_round": 0,
            "bull_arguments": [],
            "bear_arguments": [],
        })
        self.assertTrue(out.get("hard_veto_triggered"))
        self.assertEqual(out["trade_decision"]["action"], "HOLD")
        reset_portfolio_account(clean_trades=False)

    def test_18_portfolio_heat_and_correlation(self):
        """Validates CoT-first Pydantic field ordering, PEG/PE compression, Portfolio Heat, and 63d pairwise correlation."""
        from state import TradeDecision, TradePostMortem, RiskCommitteeVerdict
        from data_tools import compute_portfolio_risk_metrics, enrich_valuation_metrics

        self.assertEqual(list(TradeDecision.model_fields.keys())[0], "step_by_step_synthesis")
        self.assertEqual(list(TradePostMortem.model_fields.keys())[0], "root_cause_analysis")
        self.assertEqual(list(RiskCommitteeVerdict.model_fields.keys())[0], "aggressive_view")

        val = enrich_valuation_metrics({"pe_ratio": 30.0, "forward_pe": 24.0, "earnings_growth": 0.20})
        self.assertEqual(val["peg_ratio"], 1.5)
        self.assertEqual(val["pe_compression_pct"], -20.0)

        dates = pd.date_range("2025-06-01", periods=70, freq="B")
        rng = np.random.default_rng(42)
        rets = rng.normal(0.002, 0.015, size=70)
        p_hold = pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates)
        p_cand = pd.Series(200.0 * np.cumprod(1.0 + rets * 1.05 + 0.0005), index=dates)

        positions = [
            {"ticker": "TEST_HOLD.NS", "avg_price": 100.0, "stop_loss": 92.0, "qty": 50},
            {"ticker": "TEST_FREE.NS", "avg_price": 100.0, "stop_loss": 108.0, "qty": 50},
        ]
        rm = compute_portfolio_risk_metrics(
            candidate_ticker="TEST_CAND.NS",
            active_positions=positions,
            total_nav=10000.0,
            price_history_map={"TEST_CAND.NS": p_cand, "TEST_HOLD.NS": p_hold},
        )
        self.assertEqual(rm["open_risk_inr"], 400.0)
        self.assertEqual(rm["open_risk_pct"], 4.0)
        self.assertEqual(rm["heat_status"], "MODERATE_HEAT")
        self.assertGreater(rm["max_correlation"], 0.90)
        self.assertEqual(rm["most_correlated_holding"], "TEST_HOLD.NS")

    def test_19_counterfactual_veto_audit(self):
        """Validates veto_log counterfactual MISSED_WINNER audit and rule efficacy pruning."""
        from database import (
            log_vetoed_candidate,
            get_unaudited_vetoes,
            get_all_post_mortems,
            save_trade_post_mortem,
            record_rules_injected,
            record_rule_injection_outcome,
            prune_obsolete_rules,
            get_db_connection,
        )
        from reflection_engine import audit_vetoed_opportunities

        veto_id = log_vetoed_candidate(
            veto_date="2025-08-01",
            ticker="TEST_MISSED.NS",
            sector="Industrials",
            market_regime="BULL_STAGE2",
            price_at_veto=100.0,
            stop_at_veto=92.0,
            rs_alpha_at_veto=0.08,
            vetoing_stage="RISK_COMMITTEE",
            rationale="Volume marginally below threshold.",
        )
        self.assertTrue(any(v["id"] == veto_id for v in get_unaudited_vetoes()))

        fwd_dates = pd.date_range("2025-08-01", periods=10, freq="B")
        fwd_df = pd.DataFrame({
            "Open": np.linspace(100, 115, 10),
            "High": np.linspace(102, 118, 10),
            "Low": np.full(10, 96.0),
            "Close": np.linspace(101, 117, 10),
        }, index=fwd_dates)

        relaxations = audit_vetoed_opportunities(historical_data={"TEST_MISSED.NS": fwd_df})
        self.assertTrue(any(r.get("ticker") == "TEST_MISSED.NS" for r in relaxations))
        self.assertFalse(any(v["id"] == veto_id for v in get_unaudited_vetoes()))
        pms = get_all_post_mortems(limit=5)
        self.assertEqual(pms[0]["outcome"], "MISSED_WINNER")
        self.assertEqual(pms[0]["rule_polarity"], "OPPORTUNITY_LEEWAY")

        # Verify DEFENSIVE_GUARDRAIL auto-deprecation (< 35% win rate after >= 5 injections)
        bad_id = save_trade_post_mortem(
            snapshot_id=0,
            ticker="TEST_BADRULE.NS",
            sector="Industrials",
            outcome="LOSS",
            pnl_pct=-0.05,
            holding_days=5,
            primary_driver="FALSE_BREAKOUT_LOW_VOLUME",
            accurate_agent="RISK_COMMITTEE",
            failed_agent="TECHNICAL",
            root_cause="Bad signal.",
            actionable_rule="Test guardrail for efficacy pruning verification.",
            applicable_regime="BULL_STAGE2",
            rule_polarity="DEFENSIVE_GUARDRAIL",
            is_active=1,
        )
        for _ in range(5):
            record_rules_injected([bad_id])
        record_rule_injection_outcome([bad_id], outcome_win=True)
        for _ in range(4):
            record_rule_injection_outcome([bad_id], outcome_win=False)

        prune_res = prune_obsolete_rules(min_injections=5, min_win_rate=0.35, max_trade_age=90)
        self.assertGreaterEqual(prune_res["pruned_low_efficacy"], 1)
        with get_db_connection() as conn:
            is_act = conn.execute("SELECT is_active FROM trade_post_mortems WHERE id = ?;", (bad_id,)).fetchone()[0]
        self.assertEqual(is_act, 0)

    def test_20_active_holding_sell_exit(self):
        """Verifies active broken holdings output SELL (not trapped in HOLD) and skip Hard Veto 0."""
        from database import reset_portfolio_account, add_position, remove_position
        from graph import data_and_memory_node
        from agents import portfolio_manager_node
        import agents as _agents

        reset_portfolio_account(clean_trades=False, initial_capital=5000.0)
        # 1. Broken 50-SMA holding must output SELL in PM mock/deterministic mode
        add_position(
            ticker="TEST_BROKEN.NS",
            sector="Industrials",
            qty=1,
            avg_price=1922.50,
            stop_loss=1791.82,
            target_price=2249.20,
            opened_at="2026-12-07T15:30:00",
            max_hold_until="2027-01-06",
            snapshot_id=0,
        )
        state_in = data_and_memory_node({
            "ticker": "TEST_BROKEN.NS",
            "sector": "Industrials",
            "market_regime": "CONFIRMED_BULL_STAGE2",
            "india_vix": 14.5,
            "horizon_mode": "SWING_5D",
            "portfolio_context": {},
            "technicals": {
                "latest_close": 1837.20,
                "atr_14": 43.0,
                "sma_20": 1893.0,
                "sma_50": 1846.0,
                "rs_alpha_21d": -0.0526,
                "rs_alpha_63d": -0.0382,
                "stage2_uptrend": False,
            },
            "fundamentals": {"roe": 0.18, "earnings_growth": 0.10, "operating_cash_flow": 1e9},
            "recent_news": "No news",
            "episodic_lessons": "",
            "agent_scorecard": "",
            "debate_round": 0,
            "bull_arguments": [],
            "bear_arguments": [],
        })
        self.assertFalse(state_in.get("hard_veto_triggered"))
        self.assertTrue(state_in["portfolio_context"]["is_active_holding"])

        orig_mock = _agents._is_mock_mode
        _agents._is_mock_mode = lambda: True
        try:
            pm_out = portfolio_manager_node(state_in)
            self.assertEqual(pm_out["trade_decision"]["action"], "SELL")
        finally:
            _agents._is_mock_mode = orig_mock
            remove_position("TEST_BROKEN.NS")
            reset_portfolio_account(clean_trades=False)

    def test_21_daily_eod_postmortem_and_multiindex(self):
        """Verifies daily EOD benchmark-relative post-mortem idempotency and MultiIndex OHLCV handling."""
        from database import reset_portfolio_account, add_position, remove_position, get_all_post_mortems
        from reflection_engine import run_daily_portfolio_post_mortem, _flatten_ohlcv_df
        from config import BENCHMARK_TICKER

        dates = pd.date_range("2026-12-15", periods=3, freq="B")
        mi_cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["TEST_POS.NS"]])
        mi_df = pd.DataFrame(
            [[100, 102, 99, 100, 1000], [100, 101, 95, 96, 1200], [96, 98, 94, 95, 1100]],
            index=dates,
            columns=mi_cols,
        )
        flat = _flatten_ohlcv_df(mi_df)
        self.assertNotIsInstance(flat.columns, pd.MultiIndex)
        self.assertEqual(float(flat["High"].max()), 102.0)

        bm_df = pd.DataFrame({"Close": [25000.0, 25000.0, 25000.0]}, index=dates)
        reset_portfolio_account(clean_trades=False, initial_capital=10000.0)
        add_position(
            ticker="TEST_POS.NS",
            sector="Industrials",
            qty=10,
            avg_price=100.0,
            stop_loss=90.0,
            target_price=125.0,
            opened_at="2026-12-15T15:30:00",
            max_hold_until="2027-01-15",
            snapshot_id=0,
        )
        try:
            res1 = run_daily_portfolio_post_mortem(
                trade_date="2026-12-17",
                historical_data={BENCHMARK_TICKER: bm_df, "TEST_POS.NS": mi_df},
            )
            self.assertIsNotNone(res1)
            pms = get_all_post_mortems(limit=3)
            self.assertEqual(pms[0]["outcome"], "LESSON_AUDIT")
            # Same-day repeat call must be strictly idempotent (returns None)
            res2 = run_daily_portfolio_post_mortem(
                trade_date="2026-12-17",
                historical_data={BENCHMARK_TICKER: bm_df, "TEST_POS.NS": mi_df},
            )
            self.assertIsNone(res2)
        finally:
            remove_position("TEST_POS.NS")
            reset_portfolio_account(clean_trades=False)

    def test_22_ml_ranker_inference_and_fallback(self):
        """Validates Stage -1 ML ranker feature parity, ensemble scoring, and missing-model fallback."""
        import json
        import joblib
        import lightgbm as lgb
        import xgboost as xgb
        from ml_ranker import (
            FEATURE_COLUMNS,
            RANK_SOURCE_COLUMNS,
            compute_ticker_feature_frame,
            reset_ml_cache,
            score_candidates,
        )

        # 1. Missing artifacts directory must fall back cleanly (returns None, no crash)
        with tempfile.TemporaryDirectory(prefix="ml_empty_") as empty_dir:
            reset_ml_cache()
            dummy_df = pd.DataFrame([{"date": pd.Timestamp("2026-12-17"), "ticker": "BEL.NS", **{c: 0.1 for c in FEATURE_COLUMNS}}])
            self.assertIsNone(score_candidates(dummy_df, models_dir=empty_dir))

        # 2. Compute backward-looking features on synthetic OHLCV + Nifty + VIX
        dates = pd.date_range("2025-01-01", periods=140, freq="B")
        nifty_s = pd.Series(np.linspace(23000.0, 24500.0, 140), index=dates)
        vix_s = pd.Series(np.full(140, 14.2), index=dates)
        feat_frames = []
        for idx_s, sym in enumerate(["SYN1.NS", "SYN2.NS", "SYN3.NS", "SYN4.NS", "SYN5.NS", "SYN6.NS"]):
            close_vals = np.linspace(100.0, 120.0 + idx_s * 5.0, 140)
            stk_df = pd.DataFrame(
                {
                    "Open": close_vals * 0.995,
                    "High": close_vals * 1.015,
                    "Low": close_vals * 0.985,
                    "Close": close_vals,
                    "Volume": np.full(140, 1_000_000.0 + idx_s * 100_000.0),
                },
                index=dates,
            )
            f_row = compute_ticker_feature_frame(sym, stk_df, nifty_s, vix_close=vix_s, latest_only=True)
            self.assertFalse(f_row.empty)
            feat_frames.append(f_row)

        cand_df = pd.concat(feat_frames, ignore_index=True)

        # 3. Export miniature LGBM + XGB models and verify ensemble inference (multi & single row)
        rng = np.random.default_rng(7)
        X_syn = rng.normal(0.0, 1.0, size=(80, len(FEATURE_COLUMNS))).astype("float32")
        y_syn = (X_syn[:, 0] + X_syn[:, 1] > 0).astype(int)

        with tempfile.TemporaryDirectory(prefix="ml_models_") as tmp_dir:
            lgbm_m = lgb.LGBMClassifier(n_estimators=15, num_leaves=7, random_state=42, verbose=-1)
            lgbm_m.fit(pd.DataFrame(X_syn, columns=FEATURE_COLUMNS), y_syn)
            xgb_m = xgb.XGBClassifier(n_estimators=15, max_depth=3, tree_method="hist", device="cpu", eval_metric="logloss", random_state=42)
            xgb_m.fit(X_syn, y_syn)

            joblib.dump(lgbm_m, os.path.join(tmp_dir, "lgbm_swing_ranker.joblib"))
            joblib.dump(xgb_m, os.path.join(tmp_dir, "xgb_swing_ranker.joblib"))
            q_grid = np.linspace(0.0, 1.0, 11).tolist()
            manifest = {
                "feature_names": FEATURE_COLUMNS,
                "rank_quantiles": {c: {"probs": q_grid, "values": np.linspace(-1.0, 1.0, 11).tolist()} for c in RANK_SOURCE_COLUMNS},
                "win_prob_quantiles": {"probs": q_grid, "values": q_grid},
            }
            with open(os.path.join(tmp_dir, "feature_manifest.json"), "w", encoding="utf-8") as mf:
                json.dump(manifest, mf)

            reset_ml_cache()
            scored_multi = score_candidates(cand_df, models_dir=tmp_dir)
            self.assertIsNotNone(scored_multi)
            self.assertEqual(len(scored_multi), 6)
            self.assertTrue(((scored_multi["ml_win_prob"] >= 0.0) & (scored_multi["ml_win_prob"] <= 1.0)).all())
            self.assertTrue(((scored_multi["ml_rank_percentile"] >= 0.0) & (scored_multi["ml_rank_percentile"] <= 1.0)).all())

            # Single-row scoring uses quantile interpolation instead of collapsing rank to 1.0
            scored_single = score_candidates(cand_df.iloc[[0]].copy(), models_dir=tmp_dir)
            self.assertIsNotNone(scored_single)
            self.assertEqual(len(scored_single), 1)
            reset_ml_cache()

    def test_23_intraday_vwap_filter(self):
        """Validates intraday VWAP gate, time-of-day RVOL calculation, and IST window behavior."""
        from datetime import datetime
        import pytz
        from data_tools import check_intraday_vwap

        ist = pytz.timezone("Asia/Kolkata")
        dates = pd.bdate_range("2026-12-01", periods=10)
        bars = []
        for d_idx, dt in enumerate(dates):
            is_today = d_idx == len(dates) - 1
            for hm in [(9, 30), (10, 30), (11, 30), (13, 30), (14, 30)]:
                ts = ist.localize(datetime(dt.year, dt.month, dt.day, hm[0], hm[1]))
                if is_today and hm[0] > 11:
                    continue
                base_vol = 200_000.0 if is_today else 100_000.0
                if is_today and hm == (11, 30):
                    # Last bar drops below morning VWAP (~105.0)
                    bars.append({"ts": ts, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 150_000.0})
                elif is_today:
                    bars.append({"ts": ts, "High": 108.0, "Low": 105.0, "Close": 106.0, "Volume": base_vol})
                else:
                    bars.append({"ts": ts, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": base_vol})

        intraday_df = pd.DataFrame(bars).set_index("ts")

        # 1. During active window (11:30 IST) below VWAP -> must block / defer
        res_block = check_intraday_vwap(
            "TEST_VWAP.NS",
            intraday_df=intraday_df,
            now_ist=datetime(2026, 12, 14, 11, 30),
        )
        self.assertTrue(res_block["in_intraday_window"])
        self.assertFalse(res_block["vwap_passed"])
        self.assertFalse(res_block["passed"])
        self.assertGreater(res_block["rvol"], 1.5)  # Today's cumulative volume > prior avg at 11:30

        # 2. Outside 09:30-14:30 window (e.g., 15:05 IST) -> allows execution
        res_late = check_intraday_vwap(
            "TEST_VWAP.NS",
            intraday_df=intraday_df,
            now_ist=datetime(2026, 12, 14, 15, 5),
        )
        self.assertFalse(res_late["in_intraday_window"])
        self.assertTrue(res_late["passed"])

        # 3. Raise latest Close cleanly above VWAP during 11:30 IST -> must pass
        intraday_df.iloc[-1, intraday_df.columns.get_loc("High")] = 110.0
        intraday_df.iloc[-1, intraday_df.columns.get_loc("Low")] = 107.0
        intraday_df.iloc[-1, intraday_df.columns.get_loc("Close")] = 109.0
        res_ok = check_intraday_vwap(
            "TEST_VWAP.NS",
            intraday_df=intraday_df,
            now_ist=datetime(2026, 12, 14, 11, 30),
        )
        self.assertTrue(res_ok["vwap_passed"])
        self.assertTrue(res_ok["passed"])

        # 4. Empty dataframe -> non-blocking graceful fallback
        res_empty = check_intraday_vwap("TEST_EMPTY.NS", intraday_df=pd.DataFrame())
        self.assertTrue(res_empty["passed"])

    def test_24_half_kelly_and_housekeeping(self):
        """Validates Capped Half-Kelly sizing, OPPORTUNITY_UNLOCK normalization, and mock post-mortem non-persistence."""
        from paper_broker import compute_half_kelly_allocation
        from database import save_trade_post_mortem, get_regime_balanced_rule_records, get_db_connection
        from reflection_engine import run_post_mortem_audit

        # 1. Half-Kelly math: p=0.50, b=2.5 -> f* = 0.5*(1.25 - 0.50)/2.5 = 0.15
        alloc_bull = compute_half_kelly_allocation(
            base_alloc_pct=0.10,
            ml_win_prob=0.50,
            entry_price=100.0,
            stop_loss_price=90.0,
            target_price=125.0,
            market_regime="BULL_STAGE2",
        )
        self.assertEqual(alloc_bull, 0.15)

        # Correlation > 0.75 clamps allocation <= 8%
        alloc_corr = compute_half_kelly_allocation(
            base_alloc_pct=0.15,
            ml_win_prob=0.65,
            entry_price=100.0,
            stop_loss_price=90.0,
            target_price=125.0,
            market_regime="BULL_STAGE2",
            max_correlation=0.82,
        )
        self.assertLessEqual(alloc_corr, 0.08)

        # Bear regime stays inside 5%-6% band
        alloc_bear = compute_half_kelly_allocation(
            base_alloc_pct=0.10,
            ml_win_prob=0.55,
            entry_price=100.0,
            stop_loss_price=90.0,
            target_price=125.0,
            market_regime="BEAR_RISK_OFF",
        )
        self.assertGreaterEqual(alloc_bear, 0.05)
        self.assertLessEqual(alloc_bear, 0.06)

        # 2. OPPORTUNITY_UNLOCK normalized to OPPORTUNITY_LEEWAY on save
        unlock_id = save_trade_post_mortem(
            snapshot_id=0,
            ticker="TEST_UNLOCK.NS",
            sector="Technology",
            outcome="LESSON_AUDIT",
            pnl_pct=0.01,
            holding_days=1,
            primary_driver="TECHNICAL_BREAKOUT_VALID",
            accurate_agent="RISK_COMMITTEE",
            failed_agent="NONE",
            root_cause="Test unlock polarity normalization.",
            actionable_rule="Favor high-volume Technology RS leaders.",
            applicable_regime="BULL_STAGE2",
            rule_polarity="OPPORTUNITY_UNLOCK",
        )
        with get_db_connection() as conn:
            pol = conn.execute("SELECT rule_polarity FROM trade_post_mortems WHERE id = ?;", (unlock_id,)).fetchone()[0]
            self.assertEqual(pol, "OPPORTUNITY_LEEWAY")
            recs = get_regime_balanced_rule_records(sector="Technology", market_regime="BULL_STAGE2", limit=5)
            self.assertTrue(any(r["id"] == unlock_id for r in recs))

            # 3. Mock-mode post-mortem audit must NOT persist synthetic rule into trade_post_mortems
            cnt_before = conn.execute("SELECT COUNT(*) FROM trade_post_mortems;").fetchone()[0]

        pm_mock = run_post_mortem_audit(
            position={"ticker": "TEST_NOPERSIST.NS", "snapshot_id": 0, "avg_price": 100.0, "opened_at": "2026-12-10", "sector": "Industrials"},
            exit_price=94.0,
            exit_reason="STOP_LOSS_HIT",
            realized_pnl=-600.0,
        )
        self.assertIsNotNone(pm_mock)
        self.assertFalse(pm_mock.get("persisted", True))
        with get_db_connection() as conn:
            cnt_after = conn.execute("SELECT COUNT(*) FROM trade_post_mortems;").fetchone()[0]
            self.assertEqual(cnt_before, cnt_after)
            conn.execute("DELETE FROM trade_post_mortems WHERE id = ?;", (unlock_id,))
            conn.commit()

    def test_25_dashboard_snapshot_and_server(self):
        """Validates dashboard payload generation, V3 peer graph lookup, static export & HTTP endpoints."""
        import json
        import threading
        import urllib.request
        from dashboard import build_dashboard_payload, create_server, export_static_site, get_interstock_peers

        # 1. Offline payload assembly against test DB
        payload = build_dashboard_payload(
            db_path=_cfg.DB_PATH,
            include_live_quotes=False,
            include_cloud_runs=False,
        )
        self.assertIn("summary", payload)
        self.assertIn("positions", payload)
        self.assertIn("trades", payload)
        self.assertIn("agent_scorecard", payload)
        self.assertEqual(payload["source_label"], "custom")
        self.assertGreaterEqual(payload["summary"]["live_nav"], 0.0)

        # 2. V3 inter-stock peer lookup
        peers = get_interstock_peers("HAL.NS")
        self.assertEqual(peers["ticker"], "HAL.NS")
        self.assertTrue(peers["available"])
        self.assertGreater(len(peers["supply_chain_peers"]), 0)

        # 3. Static export into temporary directory
        with tempfile.TemporaryDirectory() as tmp_out:
            json_path = export_static_site(
                output_dir=tmp_out,
                source="local",
                include_live_quotes=False,
                include_cloud_runs=False,
            )
            self.assertTrue(os.path.exists(json_path))
            self.assertTrue(os.path.exists(os.path.join(tmp_out, "index.html")))
            self.assertTrue(os.path.exists(os.path.join(tmp_out, "app.js")))

        # 4. Ephemeral HTTP server GET routes
        srv = create_server(host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("WEALTH AGENT OFFICE", html)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/peers?ticker=BEL", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                peer_json = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(peer_json["ticker"], "BEL.NS")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_26_hourly_scheduler_dedup(self):
        """Validates scheduler_meta persistence and hourly slot dedup skipping duplicate fallback runs."""
        from datetime import datetime
        from unittest.mock import patch
        import pytz
        import daemon
        from database import get_scheduler_meta, set_scheduler_meta

        init_db()
        set_scheduler_meta("last_hourly_slot", "2026-12-21-10")
        self.assertEqual(get_scheduler_meta("last_hourly_slot"), "2026-12-21-10")

        ist = pytz.timezone("Asia/Kolkata")
        fake_now = ist.localize(datetime(2026, 12, 21, 10, 17, 0))

        class _FakeDatetime:
            @classmethod
            def now(cls, tz=None):
                return fake_now

        with patch.object(daemon, "datetime", _FakeDatetime), \
             patch.object(daemon, "job_intraday_guard") as guard_mock:
            daemon.handle_hourly_run(force=False, skip_if_ran_this_hour=True)
            guard_mock.assert_not_called()

    def test_27_stock_gat_gnn_parity_and_fallback(self):
        """Validates Tier 2 StockGAT pure-NumPy inference, PyG parity (if installed), and clean fallback."""
        from ml_ranker import (
            FEATURE_COLUMNS,
            STOCK_GAT_NPZ_FILENAME,
            build_static_graph_edges,
            load_ml_artifacts,
            load_v3_graph_resources,
            predict_stock_gat_np,
            reset_ml_cache,
            score_candidates,
        )

        # 1. Production bundle includes StockGAT weights and produces graph_peer_score
        reset_ml_cache()
        bundle = load_ml_artifacts(force_reload=True)
        self.assertIsNotNone(bundle)
        self.assertIsNotNone(bundle.get("stock_gat"))
        gnn_meta = (bundle["manifest"] or {}).get("gnn_model") or {}
        self.assertGreater(float(gnn_meta.get("oos_rank_ic", 0.0)), 0.02)

        res = load_v3_graph_resources()
        self.assertIsNotNone(res)
        tickers = res["tickers"][:18]
        rng = np.random.default_rng(19)
        df_syn = pd.DataFrame({
            "date": [pd.Timestamp("2026-12-21")] * len(tickers),
            "ticker": tickers,
            **{c: rng.normal(0.0, 1.0, len(tickers)).astype("float32") for c in FEATURE_COLUMNS},
        })

        np_preds = predict_stock_gat_np(bundle["stock_gat"], df_syn)
        self.assertIsNotNone(np_preds)
        self.assertEqual(np_preds.shape, (len(tickers),))
        self.assertTrue(np.all(np.isfinite(np_preds)))

        scored = score_candidates(df_syn)
        self.assertIsNotNone(scored)
        self.assertIn("graph_peer_score", scored.columns)

        # 2. Exact PyG vs NumPy parity when PyTorch + PyG are installed locally
        try:
            import torch
            from train_stock_gnn import build_stock_gat_model

            ckpt = torch.load(os.path.join(bundle["models_dir"], "stock_gat.pt"), map_location="cpu", weights_only=False)
            model = build_stock_gat_model(
                ckpt["in_channels"], ckpt["hidden_channels"], ckpt["heads"], ckpt["dropout"]
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            src, dst = build_static_graph_edges(tickers)
            raw = df_syn[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
            is_rl = np.array([
                c.startswith(("rank_", "within_sec_rank_")) or c.endswith("_breadth_sma50") or c == "sma50_above_sma200"
                for c in FEATURE_COLUMNS
            ])
            mu = raw.mean(axis=0, keepdims=True)
            sd = np.maximum(raw.std(axis=0, keepdims=True), 1e-6)
            x_n = np.clip((raw - mu) / sd, -4.0, 4.0)
            x_n[:, is_rl] = np.clip((raw[:, is_rl] - 0.5) * 2.0, -2.0, 2.0)
            with torch.no_grad():
                pt_preds = model(torch.from_numpy(x_n), torch.tensor(np.vstack([src, dst]), dtype=torch.long)).numpy()
            self.assertLess(float(np.max(np.abs(pt_preds - np_preds))), 1e-4)
        except ImportError:
            pass

        # 3. Graceful fallback when stock_gat_weights.npz is absent
        with tempfile.TemporaryDirectory(prefix="ml_nognn_") as no_gnn_dir:
            for fn in os.listdir(bundle["models_dir"]):
                if fn not in (STOCK_GAT_NPZ_FILENAME, "stock_gat.pt"):
                    src_f = os.path.join(bundle["models_dir"], fn)
                    if os.path.isfile(src_f):
                        import shutil
                        shutil.copy2(src_f, os.path.join(no_gnn_dir, fn))
            reset_ml_cache()
            scored_no_gnn = score_candidates(df_syn, models_dir=no_gnn_dir)
            self.assertIsNotNone(scored_no_gnn)
            self.assertIn("ml_win_prob", scored_no_gnn.columns)
            reset_ml_cache()

    def _load_fixture(self, filename: str) -> pd.DataFrame:
        p = os.path.join(os.path.dirname(__file__), "tests", "fixtures", filename)
        df = pd.read_csv(p)
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").sort_index()

    def test_28_pre_trade_timemachine_offline_fixtures(self):
        """Validates bootstrap Monte Carlo timemachine, correlation & ML features using offline fixtures."""
        from data_tools import compute_portfolio_risk_metrics, run_pre_trade_timemachine
        from ml_ranker import compute_ticker_feature_frame

        rel = self._load_fixture("RELIANCE.NS.csv")
        lt = self._load_fixture("LT.NS.csv")
        nsei = self._load_fixture("NSEI.csv")
        vix = self._load_fixture("INDIAVIX.csv")
        self.assertGreaterEqual(len(rel), 200)

        entry = float(rel["Close"].iloc[-1])
        atr_last = float(compute_atr(rel, 14).iloc[-1])
        stop = round(entry - 2.5 * atr_last, 2)
        target = round(entry + 6.25 * atr_last, 2)

        tm = run_pre_trade_timemachine(
            "RELIANCE.NS", entry, stop, target, horizon_days=20, n_sims=1000, price_df=rel, seed=7
        )
        self.assertTrue(tm["available"])
        self.assertEqual(tm["n_sims"], 1000)
        self.assertTrue(0.0 <= tm["prob_target_before_stop"] <= 1.0)
        self.assertTrue(0.0 <= tm["prob_gap_below_stop"] <= 1.0)
        self.assertLessEqual(tm["median_max_adverse_excursion_pct"], 0.0)

        rm = compute_portfolio_risk_metrics(
            "RELIANCE.NS",
            [{"ticker": "LT.NS", "qty": 10, "avg_price": float(lt["Close"].iloc[-1]), "stop_loss": float(lt["Close"].iloc[-1]) * 0.94}],
            total_nav=1_000_000.0,
            price_history_map={"RELIANCE.NS": rel, "LT.NS": lt},
        )
        self.assertIn("max_correlation", rm)

        feat = compute_ticker_feature_frame("RELIANCE.NS", rel, nsei["Close"], vix_close=vix["Close"], latest_only=True)
        self.assertFalse(feat.empty)

    def test_29_order_ticket_contract_and_stop_refusal(self):
        """Validates durable pending_orders.json contracts, REFUSED_STOP_TOO_WIDE & live confirmation gate."""
        from unittest.mock import patch
        import paper_broker

        # Wide stop exceeding 1.5% NAV must be refused without altering cash
        cash_before = get_portfolio_account()["cash"]
        tkt, ok = paper_broker.validate_and_build_order_ticket(
            ticker="TEST_WIDE.NS",
            action="BUY",
            qty=100,
            entry_price=500.0,
            stop_loss=200.0,   # ₹30,000 loss = 3% of ₹1M NAV (> 1.5%)
            target_price=1250.0,
            total_nav=1_000_000.0,
            ticket_date="2026-12-21",
        )
        self.assertFalse(ok)
        self.assertEqual(tkt["status"], "REFUSED_STOP_TOO_WIDE")
        self.assertEqual(get_portfolio_account()["cash"], cash_before)
        saved = paper_broker.load_pending_orders()
        self.assertTrue(any(r["ticket_id"] == "2026-12-21_TEST_WIDE.NS_BUY" and r["status"] == "REFUSED_STOP_TOO_WIDE" for r in saved))

        # REQUIRE_BROKER_CONFIRMATION=True pauses before broker cash deduction
        dec = TradeDecision(
            ticker="TEST_GATE.NS", action="BUY", conviction="HIGH", allocation_pct=0.05,
            entry_price=200.0, stop_loss_price=190.0, target_price=230.0, rationale="Gate test."
        )
        st = {"sector": "Industrials", "technicals": {"recommended_max_qty": 100}}
        with patch.object(paper_broker, "REQUIRE_BROKER_CONFIRMATION", True):
            res = paper_broker.execute_buy_decision(dec, st)
            self.assertIsNotNone(res)
            self.assertEqual(res["status"], "PENDING_CONFIRMATION")
            self.assertIsNone(get_position("TEST_GATE.NS"))
            self.assertEqual(get_portfolio_account()["cash"], cash_before)

    def test_30_nse_holidays_and_intraday_flat_close(self):
        """Validates NSE 2026 holiday calendar guard and INTRADAY_O2C flat-by-close force exit."""
        from datetime import datetime
        from unittest.mock import patch
        import pytz
        import daemon
        from config import is_nse_trading_day

        self.assertFalse(is_nse_trading_day("2026-01-26"))  # Republic Day
        self.assertFalse(is_nse_trading_day("2026-12-25"))  # Christmas
        self.assertFalse(is_nse_trading_day("2026-12-19"))  # Saturday
        self.assertTrue(is_nse_trading_day("2026-11-08"))   # Muhurat Trading
        self.assertTrue(is_nse_trading_day("2026-12-21"))   # Normal Monday

        ist = pytz.timezone("Asia/Kolkata")
        xmas_dt = ist.localize(datetime(2026, 12, 25, 10, 0, 0))

        class _FakeHolidayDt:
            @classmethod
            def now(cls, tz=None):
                return xmas_dt

        with patch.object(daemon, "datetime", _FakeHolidayDt), \
             patch.object(daemon, "job_intraday_guard") as g_mock:
            daemon.handle_hourly_run(force=False)
            g_mock.assert_not_called()

        # Verify INTRADAY_O2C closes while SWING_5D remains untouched
        init_db()
        s_intra = save_thesis_snapshot(
            "TEST_INTRA.NS", "IT", 100.0, 95.0, 112.0, {"horizon_mode": "INTRADAY_O2C"}, "", "", "", "", "", "O2C"
        )
        s_swing = save_thesis_snapshot(
            "TEST_SWING.NS", "IT", 100.0, 92.0, 120.0, {"horizon_mode": "SWING_5D"}, "", "", "", "", "", "SWING"
        )
        add_position("TEST_INTRA.NS", "IT", 5, 100.0, 95.0, 112.0, "2026-12-21T09:30:00+05:30", "2026-12-22", s_intra)
        add_position("TEST_SWING.NS", "IT", 5, 100.0, 92.0, 120.0, "2026-12-21T09:30:00+05:30", "2027-01-20", s_swing)
        with patch.object(daemon, "calculate_technical_indicators", return_value={"latest_close": 102.0}):
            closed_n = daemon.job_intraday_flat_close()
        self.assertEqual(closed_n, 1)
        self.assertIsNone(get_position("TEST_INTRA.NS"))
        self.assertIsNotNone(get_position("TEST_SWING.NS"))
        remove_position("TEST_SWING.NS")

    def test_31_bulk_deals_and_earnings_blackout(self):
        """Validates NSE Bulk/Block Deals parsing (mocked HTTP) and disclosure injection in news_macro_analyst_node."""
        from discovery_engine import fetch_nse_bulk_block_deals
        from agents import news_macro_analyst_node

        class _FakeResp:
            status_code = 200
            def json(self):
                return {
                    "BULK_DEALS_DATA": [
                        {"symbol": "BEL", "buySell": "BUY", "clientName": "Nippon MF", "qty": "500000", "watp": "312.50"},
                        {"symbol": "XYZ", "buySell": "SELL", "clientName": "Seller Co", "qty": "100000", "watp": "99.00"},
                    ],
                    "BLOCK_DEALS_DATA": [
                        {"symbol": "HAL", "buySell": "BUY", "clientName": "LIC", "qty": "50000", "watp": "4200.00"},
                    ],
                }

        class _FakeSess:
            headers = {}
            def get(self, url, timeout=8.0):
                return _FakeResp()

        deals = fetch_nse_bulk_block_deals(session=_FakeSess())
        self.assertIn("BEL.NS", deals)
        self.assertTrue(deals["BEL.NS"]["institutional_bulk_buy"])
        self.assertIn("HAL.NS", deals)
        self.assertNotIn("XYZ.NS", deals)

        from unittest.mock import patch
        import agents
        with patch.object(agents, "_is_mock_mode", return_value=True):
            out = news_macro_analyst_node({
                "ticker": "BEL.NS",
                "market_regime": "BULL_STAGE2",
                "india_vix": 13.5,
                "recent_news": "Order win update.",
                "catalyst_flags": {
                    "institutional_bulk_buy": True,
                    "bulk_deal_summary": deals["BEL.NS"]["bulk_deal_summary"],
                    "earnings_blackout_days": 2,
                },
            })
        self.assertIn("INSTITUTIONAL BULK/BLOCK BUY", out["news_macro_report"])
        self.assertIn("EARNINGS BLACKOUT WARNING", out["news_macro_report"])

    def test_32_rulebook_v2_analytics_dedup_and_failclosed(self):
        """Validates prorated alpha + dummy row filtering, rule dedup/pruning, V3-V5 vetoes & mock fail-closed."""
        from unittest.mock import patch
        import analytics
        import agents as _agents
        from graph import data_and_memory_node
        from database import (
            log_daily_nav,
            save_trade_post_mortem,
            prune_stale_or_invalid_rules,
            get_db_connection,
        )

        # 1. Dummy 24000 rows must be ignored & session RF must be prorated (not full 6.5%!)
        with get_db_connection() as conn:
            conn.execute("DELETE FROM daily_nav_history;")
            conn.commit()
        log_daily_nav("2026-12-15", 9775.37, 116.67, 9658.70, 24000.0, 22000.0, 15.0, 5)
        log_daily_nav("2026-12-17", 9725.75, 987.00, 8738.75, 25660.25, 24029.60, 14.13, 6)
        log_daily_nav("2026-12-18", 9828.85, 987.00, 8841.85, 25728.55, 24122.05, 13.35, 6)
        log_daily_nav("2026-12-22", 9709.95, 987.00, 8722.95, 25465.20, 23789.20, 13.38, 6)
        m = analytics.compute_performance_metrics()
        self.assertEqual(m["history_days"], 3)
        self.assertAlmostEqual(m["excess_return_pct"], 0.60, places=1)
        self.assertGreater(m["alpha"], -1.0)

        # 2. Rule dedup & 50%-sizing legacy ban pruning
        id_a = save_trade_post_mortem(
            0, "TEST_DUP1.NS", "IT", "LOSS", -0.04, 5, "FALSE_BREAKOUT_LOW_VOLUME",
            "RISK_COMMITTEE", "TECHNICAL", "Thin volume",
            "Reject thin volume breakouts below 0.70x average daily volume in stage two uptrends.",
            applicable_regime="BULL_STAGE2", rule_polarity="DEFENSIVE_GUARDRAIL", is_active=1
        )
        id_b = save_trade_post_mortem(
            0, "TEST_DUP2.NS", "IT", "LOSS", -0.05, 6, "FALSE_BREAKOUT_LOW_VOLUME",
            "RISK_COMMITTEE", "TECHNICAL", "Thin volume again",
            "Reject thin volume breakouts below 0.70x average daily volume in stage two uptrends.",
            applicable_regime="BULL_STAGE2", rule_polarity="DEFENSIVE_GUARDRAIL", is_active=1
        )
        self.assertEqual(id_a, id_b)
        with get_db_connection() as conn:
            conn.execute(
                """INSERT INTO trade_post_mortems
                (snapshot_id, ticker, sector, closed_at, outcome, pnl_pct, holding_days, primary_driver,
                 accurate_agent, failed_agent, root_cause, actionable_rule, market_regime, rule_type,
                 applicable_regime, rule_polarity, is_active)
                VALUES (0, 'TEST_BAD50.NS', 'IT', '2026-12-17T00:00:00', 'MISSED_WINNER', 0.15, 5,
                        'OVER_DEFENSIVE_VETO_PARALYSIS', 'TECHNICAL', 'RISK_COMMITTEE', 'bad',
                        'Relax gate and allow 50% position sizing for decoupled leaders.',
                        'BULL_STAGE2', 'RELAXATION_RULE', 'BULL_STAGE2', 'OPPORTUNITY_LEEWAY', 1);"""
            )
            conn.commit()
        prune_stale_or_invalid_rules()
        with get_db_connection() as conn:
            act = conn.execute(
                "SELECT is_active FROM trade_post_mortems WHERE ticker='TEST_BAD50.NS';"
            ).fetchone()[0]
        self.assertEqual(act, 0)

        # 3. Rule Book Vetoes V3 (OCF trap), V4 (circuit spike), V5 (thin volume drift)
        base = {
            "sector": "Consumer Defensive", "market_regime": "BULL_STAGE2", "india_vix": 14.0,
            "horizon_mode": "SWING_5D", "portfolio_context": {}, "recent_news": "",
            "episodic_lessons": "", "agent_scorecard": "", "debate_round": 0,
            "bull_arguments": [], "bear_arguments": [],
        }
        v3 = data_and_memory_node({
            **base, "ticker": "TEST_OCF.NS",
            "technicals": {"latest_close": 500.0, "atr_14": 15.0, "sma_50": 480.0, "volume_ratio_20d": 1.2, "stage2_uptrend": True},
            "fundamentals": {"sector": "Consumer Defensive", "earnings_growth": 0.10, "operating_cash_flow": -1e9, "net_income": 2e9},
        })
        self.assertTrue(v3["hard_veto_triggered"])
        self.assertIn("Cash-Flow Trap", v3["trade_decision"]["rationale"])

        v4 = data_and_memory_node({
            **base, "ticker": "TEST_CIRC.NS",
            "technicals": {"latest_close": 500.0, "atr_14": 15.0, "sma_50": 480.0, "volume_ratio_20d": 9.0, "circuit_limit_warning": True, "stage2_uptrend": True},
            "fundamentals": {"sector": "Consumer Defensive", "earnings_growth": 0.10, "operating_cash_flow": 1e9, "net_income": 1e9},
        })
        self.assertTrue(v4["hard_veto_triggered"])
        self.assertIn("Circuit/Spike", v4["trade_decision"]["rationale"])

        v5 = data_and_memory_node({
            **base, "ticker": "TEST_LOWVOL.NS",
            "technicals": {"latest_close": 400.0, "atr_14": 12.0, "sma_50": 370.0, "volume_ratio_20d": 0.57, "stage2_uptrend": True},
            "fundamentals": {"sector": "Financial Services", "earnings_growth": 0.10},
        })
        self.assertTrue(v5["hard_veto_triggered"])
        self.assertIn("Volume Floor", v5["trade_decision"]["rationale"])

        # 4. Fail-Closed Mock Mode blocks real-ticker live BUY
        with patch.object(_agents, "_is_mock_mode", return_value=True):
            pm_fc = _agents.portfolio_manager_node({
                "ticker": "RELIANCE.NS", "sector": "Energy", "market_regime": "BULL_STAGE2",
                "india_vix": 13.5, "portfolio_context": {"cash": 10000.0, "total_nav": 10000.0, "active_positions": []},
                "technicals": {"latest_close": 1200.0, "hard_stop_price": 1100.0, "min_valid_target": 1450.0, "sma_50": 1150.0, "stage2_uptrend": True, "rs_alpha_63d": 0.08},
                "fundamentals": {"sector": "Energy", "earnings_growth": 0.12},
            })
        self.assertEqual(pm_fc["trade_decision"]["action"], "HOLD")
        self.assertIn("Fail-Closed", pm_fc["trade_decision"]["rationale"])

    def test_33_docket_exclusion_intraday_vol_circuit_and_sweep(self):
        """Validates v2.1 fixes: true circuit detection, completed-day intraday vol, Nifty 50 0.40x floor & same-day veto exclusion."""
        from datetime import datetime
        import pytz
        from data_tools import is_circuit_or_blowoff, compute_completed_volume_ratio
        from database import log_vetoed_candidate, get_same_day_vetoed_tickers
        from graph import data_and_memory_node

        # 1. Normal 5.1% F&O swing (6.9% range like RUBICON.NS Dec 21) must NOT trigger circuit warning
        dates = pd.date_range("2026-12-15", periods=6, freq="B")
        normal_swing = pd.DataFrame({
            "Open": [100, 100, 100, 100, 100, 95],
            "High": [102, 102, 102, 102, 101, 97],
            "Low": [98, 98, 98, 98, 93, 93],
            "Close": [100, 100, 100, 100, 94.8, 95.5],
        }, index=dates)
        self.assertFalse(is_circuit_or_blowoff(normal_swing))

        # True locked circuit (+5% with <0.8% intraday range) MUST trigger warning
        locked_circuit = pd.DataFrame({
            "Open": [100, 100, 100, 100, 105, 105],
            "High": [101, 101, 101, 101, 105.2, 106],
            "Low": [99, 99, 99, 99, 105.0, 104],
            "Close": [100, 100, 100, 100, 105.1, 105.5],
        }, index=dates)
        self.assertTrue(is_circuit_or_blowoff(locked_circuit))

        # 2. Partial-day intraday bar (10:10 IST) must score last COMPLETED day (1.2x), NOT partial (0.1x)!
        d25 = pd.date_range("2026-11-24", periods=25, freq="B")
        vols = [1000] * 23 + [1200, 100]  # prev completed=1.2x, today partial=0.1x
        vdf = pd.DataFrame({"Volume": vols}, index=d25)
        ist = pytz.timezone("Asia/Kolkata")
        midday = ist.localize(datetime(d25[-1].year, d25[-1].month, d25[-1].day, 10, 10, 0))
        ratio, used_prev = compute_completed_volume_ratio(vdf, now_ist=midday)
        self.assertTrue(used_prev)
        self.assertAlmostEqual(ratio, 1.2, places=2)

        # 3. Nifty 50 stock at 0.55x volume passes Hard Veto 5 (floor 0.40x), while non-Nifty-50 0.55x is blocked
        base = {
            "sector": "Financial Services", "market_regime": "BULL_STAGE2", "india_vix": 13.0,
            "horizon_mode": "SWING_5D", "portfolio_context": {}, "recent_news": "",
            "episodic_lessons": "", "agent_scorecard": "", "debate_round": 0,
            "bull_arguments": [], "bear_arguments": [],
            "fundamentals": {"sector": "Financial Services", "earnings_growth": 0.12},
        }
        n50_ok = data_and_memory_node({
            **base, "ticker": "SBIN.NS",
            "technicals": {"latest_close": 1100.0, "atr_14": 25.0, "sma_50": 1050.0, "volume_ratio_20d": 0.55, "stage2_uptrend": True},
        })
        self.assertFalse(n50_ok.get("hard_veto_triggered"))

        # 4. Same-day HARD_VETO exclusion prevents slot jamming
        log_vetoed_candidate("2026-12-28", "ZYDUSLIFE.NS", "Healthcare", "BULL_STAGE2", 1300.0, 1200.0, 0.05, "HARD_VETO", "Earnings")
        log_vetoed_candidate("2026-12-28", "NYKAA.NS", "Consumer", "BULL_STAGE2", 200.0, 180.0, 0.04, "RISK_COMMITTEE", "Soft")
        hv_today = get_same_day_vetoed_tickers("2026-12-28", stage="HARD_VETO")
        self.assertIn("ZYDUSLIFE.NS", hv_today)
        self.assertNotIn("NYKAA.NS", hv_today)

    def test_34_sector_history_streaks_window_and_2027_holidays(self):
        """Validates daily_sector_history upsert idempotency, leading streaks, window comparison & 2027 NSE holidays."""
        from config import is_nse_trading_day
        from data_tools import SECTOR_INDEX_METADATA, format_sector_leaderboard_block, record_daily_sector_snapshot
        from database import (
            get_db_connection,
            get_latest_sector_leaderboard,
            get_sector_window_comparison,
        )

        # 1. Official 2027 & 2026 NSE holidays
        self.assertFalse(is_nse_trading_day("2027-01-26"))  # Republic Day (Tue)
        self.assertFalse(is_nse_trading_day("2027-03-22"))  # Holi (Mon)
        self.assertFalse(is_nse_trading_day("2027-10-29"))  # Diwali Laxmi Pujan (Fri)
        self.assertFalse(is_nse_trading_day("2026-12-25"))  # 2026 preserved
        self.assertTrue(is_nse_trading_day("2027-01-01"))   # Regular Fri session

        # 2. Build 2-day synthetic sector frames (Auto, Pharma, IT lead both days)
        syms = list(SECTOR_INDEX_METADATA.keys())
        idx = pd.date_range("2026-09-01", periods=70, freq="B")
        day1_data = {"^NSEI": pd.Series(np.linspace(24000, 24500, 70), index=idx)}
        day2_data = {"^NSEI": pd.Series(np.linspace(24000, 24600, 70), index=idx)}
        slopes = {
            "^CNXAUTO": 0.14, "^CNXPHARMA": 0.11, "^CNXIT": 0.09,
            "^NSEBANK": 0.05, "^CNXCONSUM": 0.04, "^CNXENERGY": 0.03,
            "^CNXINFRA": 0.02, "^CNXFMCG": -0.01, "^CNXMETAL": -0.03, "^CNXREALTY": -0.05,
        }
        for s in syms:
            sl = slopes[s]
            s1 = pd.Series(1000.0 * (1.0 + np.linspace(0.0, sl, 70)), index=idx)
            s2 = pd.concat([s1.iloc[1:], pd.Series([float(s1.iloc[-1]) * (1.02 if sl > 0 else 0.99)], index=[idx[-1] + pd.Timedelta(days=1)])])
            day1_data[s] = s1
            day2_data[s] = s2

        r1 = record_daily_sector_snapshot("2026-12-30", historical_data=day1_data, catalyst_summary="Test day 1")
        r1_dup = record_daily_sector_snapshot("2026-12-30", historical_data=day1_data, catalyst_summary="Test day 1 dup")
        self.assertEqual(len(r1), 10)
        self.assertEqual(len(r1_dup), 10)
        with get_db_connection() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM daily_sector_history WHERE date = '2026-12-30';").fetchone()[0]
        self.assertEqual(cnt, 10)  # Strict upsert idempotency

        r2 = record_daily_sector_snapshot("2026-12-31", historical_data=day2_data, catalyst_summary="Auto & Pharma lead")
        auto_rec = next(x for x in r2 if x["sector_symbol"] == "^CNXAUTO")
        realty_rec = next(x for x in r2 if x["sector_symbol"] == "^CNXREALTY")
        self.assertEqual(auto_rec["rank_21d"], 1)
        self.assertEqual(auto_rec["leading_streak_days"], 2)
        self.assertEqual(realty_rec["leading_streak_days"], 0)

        lb = get_latest_sector_leaderboard(3, 3)
        self.assertEqual(lb["as_of_date"], "2026-12-31")
        self.assertEqual(lb["top"][0]["sector_symbol"], "^CNXAUTO")
        block = format_sector_leaderboard_block(lb, candidate_sector="Automobile")
        self.assertIn("LIVE NSE SECTOR ROTATION LEADERBOARD (as of 2026-12-31):", block)
        self.assertIn("Candidate Sector: Auto (Rank #1/10)", block)

        win = get_sector_window_comparison("2026-12-30", "2026-12-31", "^CNXAUTO")
        self.assertEqual(win["source"], "daily_sector_history")
        self.assertAlmostEqual(win["target_sector_ret"], 2.0, places=1)
        self.assertEqual(win["top"][0]["sector_symbol"], "^CNXAUTO")

    def test_35_production_hardening_slippage_drift_and_polarity(self):
        """Validates ^CNXCONSUM proxy, OPPORTUNITY_UNLOCK normalization, tiered slippage, near-upper-lock, ML drift & WAL."""
        import json
        import tempfile
        from datetime import datetime, timezone
        from data_tools import SECTOR_INDEX_METADATA, is_circuit_or_blowoff
        from database import (
            OPPORTUNITY_POLARITIES,
            checkpoint_sqlite_wal,
            get_db_connection,
            map_sector_name_to_symbol,
            save_thesis_snapshot,
        )
        from ml_ranker import NSE_SECTOR_INDEX_TICKERS, compute_ml_drift_health
        from paper_broker import compute_buy_charges, get_tiered_slippage_pct

        # 1. CONSUMER_DISC proxy mapped to ^CNXCONSUM (separate from ^CNXFMCG staples)
        self.assertEqual(NSE_SECTOR_INDEX_TICKERS["CONSUMER_DISC"], "^CNXCONSUM")
        self.assertIn("^CNXCONSUM", SECTOR_INDEX_METADATA)
        self.assertEqual(map_sector_name_to_symbol("Consumer Cyclical"), "^CNXCONSUM")
        self.assertEqual(map_sector_name_to_symbol("Consumer Defensive"), "^CNXFMCG")

        # 2. Polarity normalization constant includes both labels
        self.assertEqual(OPPORTUNITY_POLARITIES, {"OPPORTUNITY_LEEWAY", "OPPORTUNITY_UNLOCK"})

        # 3. Tiered liquidity-scaled slippage
        self.assertAlmostEqual(get_tiered_slippage_pct(6e9), 0.0005, places=6)   # >= ₹500 Cr
        self.assertAlmostEqual(get_tiered_slippage_pct(1e9), 0.0010, places=6)   # ₹50–₹500 Cr
        self.assertAlmostEqual(get_tiered_slippage_pct(2e8), 0.0018, places=6)   # ₹10–₹50 Cr
        self.assertGreater(compute_buy_charges(10000.0, 2e8), compute_buy_charges(10000.0, 6e9))

        # 4. Near-upper-circuit lock (+4.5%, close within 1% of high, tight range < 1.5%)
        dates = pd.date_range("2026-12-20", periods=4, freq="B")
        near_uc = pd.DataFrame({
            "Open": [100.0, 100.0, 100.0, 104.0],
            "High": [101.0, 101.0, 101.0, 104.8],
            "Low": [99.0, 99.0, 99.0, 103.7],
            "Close": [100.0, 100.0, 100.0, 104.6],
        }, index=dates)
        self.assertTrue(is_circuit_or_blowoff(near_uc))

        # 5. ML drift monitor flags stale manifest (> 45d) & computes Spearman IC cleanly
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "feature_manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"trained_at_utc": "2026-10-01T00:00:00+00:00"}, f)
            for i in range(5):
                save_thesis_snapshot(
                    f"TEST_DRIFT_{i}.NS", "IT", 100.0, 90.0, 125.0,
                    {"ml_win_prob": 0.30 + i * 0.1}, "", "", "", "", "", "drift"
                )
            ret_map = {f"TEST_DRIFT_{i}.NS": 0.08 - i * 0.03 for i in range(5)}  # negative IC
            health = compute_ml_drift_health(
                models_dir=td,
                min_samples=5,
                max_age_days=45,
                historical_returns=ret_map,
                now_utc=datetime(2027, 1, 1, tzinfo=timezone.utc),
            )
            self.assertTrue(health["alert_triggered"])
            self.assertGreater(health["artifact_age_days"], 45)
            self.assertLess(health["rolling_ic_20d"], 0.0)
            self.assertIn("ML Ranker Health Alert", health["alert_message"])

        # 6. WAL checkpoint helper runs without error
        checkpoint_sqlite_wal()


if __name__ == "__main__":
    unittest.main()

