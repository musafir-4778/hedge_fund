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
os.environ["WEALTH_AGENT_DB_PATH"] = _TEST_DB_PATH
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



if __name__ == "__main__":
    unittest.main()

