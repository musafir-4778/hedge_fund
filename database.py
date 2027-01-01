"""database.py — SQLite Schema Initialization, WAL Mode & Thread-Safe CRUD Helpers.

Handles SQLite connection pooling in WAL mode for paper_portfolio_india.db,
ensuring the 5-minute stop-loss daemon and LangGraph committee never deadlock.
"""

import sqlite3
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict, Any
import config
from config import INITIAL_CAPITAL_INR, CURRENCY, TIMEZONE

logger = logging.getLogger("wealth_agent_office.database")

def get_ist_now() -> str:
    """Returns current ISO timestamp in IST timezone."""
    # IST is UTC+5:30
    ist = timezone(timedelta(hours=5, minutes=30))
    return datetime.now(ist).isoformat()


def get_db_connection() -> sqlite3.Connection:
    """Creates a SQLite connection with WAL mode enabled and Row factory."""
    conn = sqlite3.connect(config.DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db():
    """Initializes all database tables and seeds initial capital if empty."""
    with get_db_connection() as conn:
        cursor = conn.cursor()

        # 1. Portfolio Account
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS portfolio_account (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            cash REAL NOT NULL,
            initial_capital REAL NOT NULL,
            currency TEXT NOT NULL DEFAULT 'INR',
            updated_at TEXT NOT NULL
        );
        """)

        # 2. Open Positions
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS positions (
            ticker TEXT PRIMARY KEY,
            sector TEXT NOT NULL,
            qty INTEGER NOT NULL,
            avg_price REAL NOT NULL,
            stop_loss REAL NOT NULL,
            target_price REAL NOT NULL,
            opened_at TEXT NOT NULL,
            max_hold_until TEXT NOT NULL,
            snapshot_id INTEGER NOT NULL
        );
        """)

        # 3. Trade Execution Log
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS trade_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            ticker TEXT NOT NULL,
            action TEXT NOT NULL,
            qty INTEGER NOT NULL,
            execution_price REAL NOT NULL,
            stt_and_charges REAL NOT NULL,
            realized_pnl REAL DEFAULT 0.0,
            exit_reason TEXT,
            rationale TEXT
        );
        """)

        # 4. Daily NAV History
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_nav_history (
            trade_date TEXT PRIMARY KEY,
            total_nav REAL NOT NULL,
            cash REAL NOT NULL,
            invested_value REAL NOT NULL,
            nifty50_close REAL NOT NULL,
            nifty500_close REAL NOT NULL,
            india_vix REAL NOT NULL,
            active_positions_count INTEGER NOT NULL
        );
        """)

        # 5. Fundamental Cache
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS fundamental_cache (
            ticker TEXT PRIMARY KEY,
            sector TEXT,
            industry TEXT,
            market_cap_cr REAL,
            roe REAL,
            debt_to_equity REAL,
            revenue_growth REAL,
            earnings_growth REAL,
            pe_ratio REAL,
            forward_pe REAL,
            operating_cash_flow REAL,
            net_income REAL,
            promoter_holding_pct REAL,
            updated_at TEXT NOT NULL
        );
        """)

        # 6. Thesis Snapshots (Immutable at entry)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS thesis_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            sector TEXT NOT NULL,
            opened_at TEXT NOT NULL,
            entry_price REAL NOT NULL,
            stop_loss REAL NOT NULL,
            target_price REAL NOT NULL,
            indicators_json TEXT NOT NULL,
            technical_report TEXT NOT NULL,
            fundamental_report TEXT NOT NULL,
            news_macro_report TEXT NOT NULL,
            debate_summary TEXT NOT NULL,
            risk_summary TEXT NOT NULL,
            pm_rationale TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN'
        );
        """)

        # 7. Trade Post-Mortems
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS trade_post_mortems (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            sector TEXT NOT NULL,
            closed_at TEXT NOT NULL,
            outcome TEXT NOT NULL,
            pnl_pct REAL NOT NULL,
            holding_days INTEGER NOT NULL,
            primary_driver TEXT NOT NULL,
            accurate_agent TEXT NOT NULL,
            failed_agent TEXT NOT NULL,
            root_cause TEXT NOT NULL,
            actionable_rule TEXT NOT NULL
        );
        """)

        # 8. Tax Ledger (Indian STCG / LTCG Execution Records)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS tax_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            ticker TEXT NOT NULL,
            financial_year TEXT NOT NULL,
            holding_days INTEGER NOT NULL,
            term_type TEXT NOT NULL,
            cost_basis REAL NOT NULL,
            net_proceeds REAL NOT NULL,
            gross_pnl REAL NOT NULL,
            exemption_applied REAL NOT NULL,
            taxable_pnl REAL NOT NULL,
            tax_rate REAL NOT NULL,
            tax_deducted REAL NOT NULL,
            net_pnl_after_tax REAL NOT NULL
        );
        """)

        # 9. Liquid Fund & Overnight Yield Ledger
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS liquid_fund_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            action TEXT NOT NULL,
            amount REAL NOT NULL,
            balance_after REAL NOT NULL,
            details TEXT
        );
        """)

        # 10. Counterfactual Veto Log (Missed Winner Auditing)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS veto_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            veto_date TEXT NOT NULL,
            ticker TEXT NOT NULL,
            sector TEXT NOT NULL,
            market_regime TEXT NOT NULL,
            price_at_veto REAL NOT NULL,
            stop_at_veto REAL NOT NULL,
            rs_alpha_at_veto REAL NOT NULL,
            vetoing_stage TEXT NOT NULL,
            rationale TEXT NOT NULL,
            audited INTEGER NOT NULL DEFAULT 0
        );
        """)

        # 11. Scheduler Idempotency / Metadata Key-Value Store
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS scheduler_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """)

        # 12. Daily NSE Sector Rotation History (9 Sector Indices + Streak + Catalyst)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_sector_history (
            date TEXT NOT NULL,
            sector_symbol TEXT NOT NULL,
            sector_name TEXT NOT NULL,
            close_price REAL NOT NULL,
            ret_1d REAL NOT NULL,
            ret_5d REAL NOT NULL,
            ret_21d REAL NOT NULL,
            ret_63d REAL NOT NULL,
            alpha_vs_nifty_5d REAL NOT NULL,
            alpha_vs_nifty_21d REAL NOT NULL,
            rank_21d INTEGER NOT NULL,
            leading_streak_days INTEGER NOT NULL DEFAULT 0,
            catalyst_summary TEXT DEFAULT '',
            PRIMARY KEY (date, sector_symbol)
        );
        """)

        # Auto-migration of portfolio_account for liquid fund & tax tracking
        cursor.execute("PRAGMA table_info(portfolio_account);")
        columns = [c[1] for c in cursor.fetchall()]
        if "liquid_fund_balance" not in columns:
            cursor.execute("ALTER TABLE portfolio_account ADD COLUMN liquid_fund_balance REAL DEFAULT 0.0;")
        if "total_interest_earned" not in columns:
            cursor.execute("ALTER TABLE portfolio_account ADD COLUMN total_interest_earned REAL DEFAULT 0.0;")
        if "total_tax_paid" not in columns:
            cursor.execute("ALTER TABLE portfolio_account ADD COLUMN total_tax_paid REAL DEFAULT 0.0;")
        if "fy_ltcg_exempt_used" not in columns:
            cursor.execute("ALTER TABLE portfolio_account ADD COLUMN fy_ltcg_exempt_used REAL DEFAULT 0.0;")
        if "current_fy" not in columns:
            cursor.execute("ALTER TABLE portfolio_account ADD COLUMN current_fy TEXT DEFAULT 'FY2025-26';")
        if "fy_stcl_carryforward" not in columns:
            cursor.execute("ALTER TABLE portfolio_account ADD COLUMN fy_stcl_carryforward REAL DEFAULT 0.0;")

        # Seed initial account if not present
        cursor.execute("SELECT COUNT(*) FROM portfolio_account WHERE id = 1;")
        if cursor.fetchone()[0] == 0:
            now_str = get_ist_now()
            cursor.execute(
                """
                INSERT INTO portfolio_account 
                (id, cash, initial_capital, currency, updated_at, liquid_fund_balance, total_interest_earned, total_tax_paid, fy_ltcg_exempt_used, current_fy, fy_stcl_carryforward)
                VALUES (1, ?, ?, ?, ?, 0.0, 0.0, 0.0, 0.0, 'FY2025-26', 0.0);
                """,
                (INITIAL_CAPITAL_INR, INITIAL_CAPITAL_INR, CURRENCY, now_str)
            )
            logger.info(f"Initialized portfolio_account with ₹{INITIAL_CAPITAL_INR:,.2f} INR.")

        # Auto-migration of trade_post_mortems for regime tagging, relaxation rules, and hit-rate pruning
        cursor.execute("PRAGMA table_info(trade_post_mortems);")
        pm_columns = [c[1] for c in cursor.fetchall()]
        if "market_regime" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN market_regime TEXT DEFAULT 'ALL';")
        if "rule_type" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN rule_type TEXT DEFAULT 'RISK_GUARDRAIL';")
        if "success_score" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN success_score REAL DEFAULT 1.0;")
        if "false_veto_count" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN false_veto_count INTEGER DEFAULT 0;")
        if "is_active" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN is_active INTEGER DEFAULT 1;")
        if "applicable_regime" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN applicable_regime TEXT DEFAULT 'ALL_REGIMES';")
        if "rule_polarity" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN rule_polarity TEXT DEFAULT 'DEFENSIVE_GUARDRAIL';")
        if "veto_count" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN veto_count INTEGER DEFAULT 0;")
        if "times_injected" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN times_injected INTEGER DEFAULT 0;")
        if "post_injection_wins" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN post_injection_wins INTEGER DEFAULT 0;")
        if "post_injection_losses" not in pm_columns:
            cursor.execute("ALTER TABLE trade_post_mortems ADD COLUMN post_injection_losses INTEGER DEFAULT 0;")

        # Normalize legacy OPPORTUNITY_UNLOCK polarity to OPPORTUNITY_LEEWAY
        cursor.execute(
            "UPDATE trade_post_mortems SET rule_polarity = 'OPPORTUNITY_LEEWAY' WHERE rule_polarity = 'OPPORTUNITY_UNLOCK';"
        )
        cursor.execute(
            "UPDATE trade_post_mortems SET rule_type = 'OPPORTUNITY_LEEWAY' WHERE rule_type = 'OPPORTUNITY_UNLOCK';"
        )

        conn.commit()


# ---------------------------------------------------------
# Account & Positions Helpers
# ---------------------------------------------------------

def get_portfolio_account() -> Dict[str, Any]:
    """Returns the single row from portfolio_account."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM portfolio_account WHERE id = 1;").fetchone()
        if row:
            d = dict(row)
            d.setdefault("liquid_fund_balance", 0.0)
            d.setdefault("total_interest_earned", 0.0)
            d.setdefault("total_tax_paid", 0.0)
            d.setdefault("fy_ltcg_exempt_used", 0.0)
            return d
        return {
            "id": 1,
            "cash": INITIAL_CAPITAL_INR,
            "initial_capital": INITIAL_CAPITAL_INR,
            "currency": CURRENCY,
            "updated_at": get_ist_now(),
            "liquid_fund_balance": 0.0,
            "total_interest_earned": 0.0,
            "total_tax_paid": 0.0,
            "fy_ltcg_exempt_used": 0.0
        }


def update_cash(new_cash: float):
    """Updates current cash balance in portfolio_account."""
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE portfolio_account SET cash = ?, updated_at = ? WHERE id = 1;",
            (round(new_cash, 2), get_ist_now())
        )
        conn.commit()


def reset_portfolio_account(clean_trades: bool = False, initial_capital: float = INITIAL_CAPITAL_INR):
    """Resets portfolio cash to initial capital, resets liquid fund balances, and clears positions."""
    with get_db_connection() as conn:
        conn.execute(
            """
            UPDATE portfolio_account 
            SET cash = ?, initial_capital = ?, updated_at = ?,
                liquid_fund_balance = 0.0, total_interest_earned = 0.0,
                total_tax_paid = 0.0, fy_ltcg_exempt_used = 0.0
            WHERE id = 1;
            """,
            (round(initial_capital, 2), round(initial_capital, 2), get_ist_now())
        )
        conn.execute("DELETE FROM positions;")
        if clean_trades:
            conn.execute("DELETE FROM trade_log;")
            conn.execute("DELETE FROM daily_nav_history;")
            conn.execute("DELETE FROM tax_ledger;")
            conn.execute("DELETE FROM liquid_fund_ledger;")
        conn.commit()


# ---------------------------------------------------------
# Liquid Fund / Overnight Yield & Sweep Helpers
# ---------------------------------------------------------

def sweep_cash_to_liquid_fund(amount: float, timestamp: Optional[str] = None) -> float:
    """Sweeps unallocated cash into simulated Liquid Mutual Fund / T-Bills earning ~6.75% annualized."""
    if amount <= 0:
        return 0.0
    ts = timestamp or get_ist_now()
    with get_db_connection() as conn:
        acc = conn.execute("SELECT cash, liquid_fund_balance FROM portfolio_account WHERE id = 1;").fetchone()
        current_cash = float(acc["cash"])
        current_liquid = float(acc["liquid_fund_balance"] or 0.0)
        
        sweep_amt = min(amount, current_cash)
        if sweep_amt <= 0:
            return 0.0
            
        new_cash = current_cash - sweep_amt
        new_liquid = current_liquid + sweep_amt
        
        conn.execute(
            "UPDATE portfolio_account SET cash = ?, liquid_fund_balance = ?, updated_at = ? WHERE id = 1;",
            (round(new_cash, 2), round(new_liquid, 2), ts)
        )
        conn.execute(
            """
            INSERT INTO liquid_fund_ledger (timestamp, action, amount, balance_after, details)
            VALUES (?, 'SWEEP', ?, ?, 'Swept idle cash into 6.75% Liquid Mutual Fund');
            """,
            (ts, round(sweep_amt, 2), round(new_liquid, 2))
        )
        conn.commit()
        return round(sweep_amt, 2)


def un_sweep_liquid_fund(amount: float, timestamp: Optional[str] = None) -> float:
    """Instantly redeems capital from Liquid Mutual Fund to settle equity delivery BUY orders."""
    if amount <= 0:
        return 0.0
    ts = timestamp or get_ist_now()
    with get_db_connection() as conn:
        acc = conn.execute("SELECT cash, liquid_fund_balance FROM portfolio_account WHERE id = 1;").fetchone()
        current_cash = float(acc["cash"])
        current_liquid = float(acc["liquid_fund_balance"] or 0.0)
        
        redeem_amt = min(amount, current_liquid)
        if redeem_amt <= 0:
            return 0.0
            
        new_cash = current_cash + redeem_amt
        new_liquid = current_liquid - redeem_amt
        
        conn.execute(
            "UPDATE portfolio_account SET cash = ?, liquid_fund_balance = ?, updated_at = ? WHERE id = 1;",
            (round(new_cash, 2), round(new_liquid, 2), ts)
        )
        conn.execute(
            """
            INSERT INTO liquid_fund_ledger (timestamp, action, amount, balance_after, details)
            VALUES (?, 'UNSWEEP', ?, ?, 'Redeemed from Liquid Fund for equity delivery deployment');
            """,
            (ts, round(redeem_amt, 2), round(new_liquid, 2))
        )
        conn.commit()
        return round(redeem_amt, 2)


def accrue_liquid_fund_interest(interest_amount: float, timestamp: Optional[str] = None) -> float:
    """Credits daily accrued risk-free yield from liquid fund into cash balance."""
    if interest_amount <= 0:
        return 0.0
    ts = timestamp or get_ist_now()
    with get_db_connection() as conn:
        acc = conn.execute(
            "SELECT cash, liquid_fund_balance, total_interest_earned FROM portfolio_account WHERE id = 1;"
        ).fetchone()
        current_cash = float(acc["cash"])
        current_liquid = float(acc["liquid_fund_balance"] or 0.0)
        tot_interest = float(acc["total_interest_earned"] or 0.0)
        
        new_liquid = current_liquid + interest_amount
        new_tot_interest = tot_interest + interest_amount
        
        conn.execute(
            """
            UPDATE portfolio_account 
            SET liquid_fund_balance = ?, total_interest_earned = ?, updated_at = ? 
            WHERE id = 1;
            """,
            (round(new_liquid, 2), round(new_tot_interest, 2), ts)
        )
        conn.execute(
            """
            INSERT INTO liquid_fund_ledger (timestamp, action, amount, balance_after, details)
            VALUES (?, 'INTEREST_ACCRUED', ?, ?, 'Daily yield accrual (6.75% p.a. pro-rated)');
            """,
            (ts, round(interest_amount, 2), round(new_liquid, 2))
        )
        conn.commit()
        return round(interest_amount, 2)


# ---------------------------------------------------------
# Tax Ledger CRUD Helpers
# ---------------------------------------------------------

def log_tax_deduction(tax_data: Dict[str, Any], ticker: str, timestamp: Optional[str] = None) -> int:
    """Logs an executed tax event to the tax_ledger and updates portfolio totals."""
    ts = timestamp or get_ist_now()
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO tax_ledger 
            (timestamp, ticker, financial_year, holding_days, term_type, cost_basis,
             net_proceeds, gross_pnl, exemption_applied, taxable_pnl, tax_rate, tax_deducted, net_pnl_after_tax)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ts,
                ticker,
                tax_data.get("financial_year", "FY2024-25"),
                tax_data.get("holding_days", 0),
                tax_data.get("term_type", "STCG"),
                tax_data.get("cost_basis", 0.0),
                tax_data.get("net_proceeds", 0.0),
                tax_data.get("gross_pnl", 0.0),
                tax_data.get("exemption_applied", 0.0),
                tax_data.get("taxable_pnl", 0.0),
                tax_data.get("tax_rate", 0.0),
                tax_data.get("tax_deducted", 0.0),
                tax_data.get("net_pnl_after_tax", 0.0),
            )
        )
        tax_id = cursor.lastrowid
        
        # Update cumulative totals in portfolio_account
        tax_deducted = tax_data.get("tax_deducted", 0.0)
        new_exempt = tax_data.get("new_fy_exempt_used", 0.0)
        new_stcl = tax_data.get("new_fy_stcl", 0.0)
        fy_str = tax_data.get("financial_year", "FY2025-26")

        conn.execute(
            """
            UPDATE portfolio_account 
            SET total_tax_paid = total_tax_paid + ?,
                fy_ltcg_exempt_used = ?,
                fy_stcl_carryforward = ?,
                current_fy = ?,
                updated_at = ?
            WHERE id = 1;
            """,
            (round(tax_deducted, 2), round(new_exempt, 2), round(new_stcl, 2), fy_str, ts)
        )
        conn.commit()
        return tax_id


def get_tax_ledger(limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves recent tax deduction entries."""
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM tax_ledger ORDER BY id DESC LIMIT ?;", (limit,)).fetchall()
        return [dict(r) for r in rows]


def get_fy_tax_summary(fy_str: Optional[str] = None) -> Dict[str, Any]:
    """Computes total gross gains, tax deducted, and net after-tax return for a financial year."""
    with get_db_connection() as conn:
        if fy_str:
            rows = conn.execute("SELECT * FROM tax_ledger WHERE financial_year = ?;", (fy_str,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM tax_ledger;").fetchall()
            
    stcg_tax = sum(r["tax_deducted"] for r in rows if r["term_type"] == "STCG")
    ltcg_tax = sum(r["tax_deducted"] for r in rows if r["term_type"] == "LTCG")
    gross_pnl = sum(r["gross_pnl"] for r in rows)
    tot_tax = stcg_tax + ltcg_tax
    net_pnl = gross_pnl - tot_tax
    exempt_applied = sum(r["exemption_applied"] for r in rows)
    
    return {
        "financial_year": fy_str or "ALL_TIME",
        "trade_count": len(rows),
        "gross_realized_pnl": round(gross_pnl, 2),
        "stcg_tax_paid": round(stcg_tax, 2),
        "ltcg_tax_paid": round(ltcg_tax, 2),
        "total_tax_paid": round(tot_tax, 2),
        "ltcg_exemption_used": round(exempt_applied, 2),
        "net_pnl_after_tax": round(net_pnl, 2),
    }



def get_all_positions() -> List[Dict[str, Any]]:
    """Returns all open positions."""
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM positions ORDER BY opened_at ASC;").fetchall()
        return [dict(r) for r in rows]


def get_position(ticker: str) -> Optional[Dict[str, Any]]:
    """Retrieves open position for a given ticker."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM positions WHERE ticker = ?;", (ticker,)).fetchone()
        return dict(row) if row else None


def add_position(
    ticker: str,
    sector: str,
    qty: int,
    avg_price: float,
    stop_loss: float,
    target_price: float,
    opened_at: str,
    max_hold_until: str,
    snapshot_id: int
):
    """Inserts a new open position."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO positions 
            (ticker, sector, qty, avg_price, stop_loss, target_price, opened_at, max_hold_until, snapshot_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (ticker, sector, qty, round(avg_price, 2), round(stop_loss, 2), round(target_price, 2),
             opened_at, max_hold_until, snapshot_id)
        )
        conn.commit()


def remove_position(ticker: str):
    """Deletes position upon exit."""
    with get_db_connection() as conn:
        conn.execute("DELETE FROM positions WHERE ticker = ?;", (ticker,))
        conn.commit()


def update_position_stop_loss(ticker: str, new_stop: float):
    """Updates the active stop-loss for a position (trailing stop)."""
    with get_db_connection() as conn:
        conn.execute("UPDATE positions SET stop_loss = ? WHERE ticker = ?;", (round(new_stop, 2), ticker))
        conn.commit()


# ---------------------------------------------------------
# Trade Log Helpers
# ---------------------------------------------------------

def log_trade(
    ticker: str,
    action: str,
    qty: int,
    execution_price: float,
    stt_and_charges: float,
    realized_pnl: float = 0.0,
    exit_reason: Optional[str] = None,
    rationale: Optional[str] = None
) -> int:
    """Logs an executed trade to trade_log."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO trade_log 
            (timestamp, ticker, action, qty, execution_price, stt_and_charges, realized_pnl, exit_reason, rationale)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (get_ist_now(), ticker, action, qty, round(execution_price, 2),
             round(stt_and_charges, 2), round(realized_pnl, 2), exit_reason, rationale)
        )
        conn.commit()
        return cursor.lastrowid


def get_trade_logs(limit: int = 50) -> List[Dict[str, Any]]:
    """Returns recent executed trade records."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM trade_log ORDER BY id DESC LIMIT ?;", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------
# Daily NAV History
# ---------------------------------------------------------

def log_daily_nav(
    trade_date: str,
    total_nav: float,
    cash: float,
    invested_value: float,
    nifty50_close: float,
    nifty500_close: float,
    india_vix: float,
    active_positions_count: int
):
    """Saves daily portfolio NAV benchmark record."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO daily_nav_history 
            (trade_date, total_nav, cash, invested_value, nifty50_close, nifty500_close, india_vix, active_positions_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (trade_date, round(total_nav, 2), round(cash, 2), round(invested_value, 2),
             round(nifty50_close, 2), round(nifty500_close, 2), round(india_vix, 2), active_positions_count)
        )
        conn.commit()


def get_nav_history(limit: int = 252) -> List[Dict[str, Any]]:
    """Returns chronological daily NAV history."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM daily_nav_history ORDER BY trade_date ASC LIMIT ?;", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------
# Fundamental Cache
# ---------------------------------------------------------

def get_cached_fundamentals(ticker: str, max_age_days: int = 14) -> Optional[Dict[str, Any]]:
    """Returns cached fundamental metrics if fresh within max_age_days."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM fundamental_cache WHERE ticker = ?;", (ticker,)).fetchone()
        if not row:
            return None
        cached = dict(row)
        try:
            updated_dt = datetime.fromisoformat(cached["updated_at"])
            now_dt = datetime.fromisoformat(get_ist_now())
            if (now_dt - updated_dt).days <= max_age_days:
                return cached
        except Exception:
            pass
        return None


def save_cached_fundamentals(ticker: str, data: Dict[str, Any]):
    """Caches fundamental ratios in fundamental_cache table."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO fundamental_cache
            (ticker, sector, industry, market_cap_cr, roe, debt_to_equity, revenue_growth,
             earnings_growth, pe_ratio, forward_pe, operating_cash_flow, net_income,
             promoter_holding_pct, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ticker,
                data.get("sector"),
                data.get("industry"),
                data.get("market_cap_cr"),
                data.get("roe"),
                data.get("debt_to_equity"),
                data.get("revenue_growth"),
                data.get("earnings_growth"),
                data.get("pe_ratio"),
                data.get("forward_pe"),
                data.get("operating_cash_flow"),
                data.get("net_income"),
                data.get("promoter_holding_pct"),
                get_ist_now()
            )
        )
        conn.commit()


# ---------------------------------------------------------
# Thesis Snapshots & Post-Mortems
# ---------------------------------------------------------

def save_thesis_snapshot(
    ticker: str,
    sector: str,
    entry_price: float,
    stop_loss: float,
    target_price: float,
    indicators: Dict[str, Any],
    technical_report: str,
    fundamental_report: str,
    news_macro_report: str,
    debate_summary: str,
    risk_summary: str,
    pm_rationale: str,
    status: str = "OPEN"
) -> int:
    """Stores immutable entry snapshot for post-mortem analysis."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO thesis_snapshots 
            (ticker, sector, opened_at, entry_price, stop_loss, target_price, indicators_json,
             technical_report, fundamental_report, news_macro_report, debate_summary,
             risk_summary, pm_rationale, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ticker,
                sector,
                get_ist_now(),
                round(entry_price, 2),
                round(stop_loss, 2),
                round(target_price, 2),
                json.dumps(indicators or {}),
                technical_report or "N/A",
                fundamental_report or "N/A",
                news_macro_report or "N/A",
                debate_summary or "N/A",
                risk_summary or "N/A",
                pm_rationale or "N/A",
                status or "OPEN"
            )
        )
        conn.commit()
        return cursor.lastrowid


def get_open_thesis_snapshot(ticker: str) -> Optional[Dict[str, Any]]:
    """Returns latest OPEN thesis snapshot for a ticker."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM thesis_snapshots WHERE ticker = ? AND status = 'OPEN' ORDER BY id DESC LIMIT 1;",
            (ticker,)
        ).fetchone()
        return dict(row) if row else None


def close_thesis_snapshot(snapshot_id: int):
    """Marks thesis snapshot as CLOSED."""
    with get_db_connection() as conn:
        conn.execute("UPDATE thesis_snapshots SET status = 'CLOSED' WHERE id = ?;", (snapshot_id,))
        conn.commit()


def clear_post_mortems_and_snapshots():
    """Clears trade post mortems and thesis snapshots to reload fresh simulated learnings."""
    with get_db_connection() as conn:
        conn.execute("DELETE FROM trade_post_mortems;")
        conn.execute("DELETE FROM thesis_snapshots;")
        conn.commit()


def save_trade_post_mortem(
    snapshot_id: int,
    ticker: str,
    sector: str,
    outcome: str,
    pnl_pct: float,
    holding_days: int,
    primary_driver: str,
    accurate_agent: str,
    failed_agent: str,
    root_cause: str,
    actionable_rule: str,
    market_regime: str = "ALL",
    rule_type: str = "RISK_GUARDRAIL",
    success_score: float = 1.0,
    false_veto_count: int = 0,
    is_active: int = 1,
    applicable_regime: Optional[str] = None,
    rule_polarity: Optional[str] = None,
    veto_count: int = 0,
    closed_at: Optional[str] = None,
) -> int:
    """Inserts a structured post-mortem reflection with regime tagging, polarity, and hit-rate tracking."""
    final_regime = applicable_regime or market_regime or "ALL_REGIMES"
    final_polarity = rule_polarity or rule_type or "DEFENSIVE_GUARDRAIL"
    if str(final_polarity).strip().upper() == "OPPORTUNITY_UNLOCK":
        final_polarity = "OPPORTUNITY_LEEWAY"
    final_veto = veto_count or false_veto_count or 0
    closed_ts = closed_at or get_ist_now()

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(trade_post_mortems);")
        cols = [c[1] for c in cursor.fetchall()]

        # Deduplicate against active rules in the same (regime, polarity) bucket
        rule_clean = (actionable_rule or "").strip()
        if rule_clean:
            has_app = "applicable_regime" in cols
            has_pol = "rule_polarity" in cols
            has_act = "is_active" in cols
            dup_q = "SELECT id, actionable_rule FROM trade_post_mortems WHERE actionable_rule != ''"
            dup_p: List[Any] = []
            if has_act:
                dup_q += " AND COALESCE(is_active, 1) = 1"
            if has_app:
                dup_q += " AND COALESCE(applicable_regime, market_regime, 'ALL_REGIMES') = ?"
                dup_p.append(final_regime)
            if has_pol:
                dup_q += " AND COALESCE(rule_polarity, rule_type, 'DEFENSIVE_GUARDRAIL') = ?"
                dup_p.append(final_polarity)
            dup_q += " ORDER BY id DESC LIMIT 100;"
            for existing in cursor.execute(dup_q, tuple(dup_p)).fetchall():
                ex_rule = str(existing["actionable_rule"] or "").strip()
                if ex_rule.lower() == rule_clean.lower() or _jaccard_similarity(ex_rule, rule_clean) >= 0.78:
                    logger.info(
                        f"[Rule Dedup] Skipped duplicate rule matching #{existing['id']} "
                        f"({final_regime}/{final_polarity})."
                    )
                    return int(existing["id"])

        if "applicable_regime" in cols and "rule_polarity" in cols:
            cursor.execute(
                """
                INSERT INTO trade_post_mortems
                (snapshot_id, ticker, sector, closed_at, outcome, pnl_pct, holding_days,
                 primary_driver, accurate_agent, failed_agent, root_cause, actionable_rule,
                 market_regime, rule_type, success_score, false_veto_count, is_active,
                 applicable_regime, rule_polarity, veto_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    snapshot_id,
                    ticker,
                    sector,
                    closed_ts,
                    outcome,
                    round(pnl_pct, 4),
                    holding_days,
                    primary_driver,
                    accurate_agent,
                    failed_agent,
                    root_cause,
                    actionable_rule,
                    final_regime,
                    final_polarity,
                    success_score,
                    final_veto,
                    is_active,
                    final_regime,
                    final_polarity,
                    final_veto
                )
            )
        else:
            cursor.execute(
                """
                INSERT INTO trade_post_mortems
                (snapshot_id, ticker, sector, closed_at, outcome, pnl_pct, holding_days,
                 primary_driver, accurate_agent, failed_agent, root_cause, actionable_rule,
                 market_regime, rule_type, success_score, false_veto_count, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    snapshot_id,
                    ticker,
                    sector,
                    closed_ts,
                    outcome,
                    round(pnl_pct, 4),
                    holding_days,
                    primary_driver,
                    accurate_agent,
                    failed_agent,
                    root_cause,
                    actionable_rule,
                    final_regime,
                    final_polarity,
                    success_score,
                    final_veto,
                    is_active
                )
            )
        conn.commit()
        return cursor.lastrowid


def _jaccard_similarity(text1: str, text2: str) -> float:
    """Computes word token Jaccard similarity between two rule strings."""
    tokens1 = set(text1.lower().split())
    tokens2 = set(text2.lower().split())
    if not tokens1 or not tokens2:
        return 0.0
    intersection = len(tokens1 & tokens2)
    union = len(tokens1 | tokens2)
    return intersection / union if union > 0 else 0.0


def _deduplicate_rules(rules: List[str], limit: int, threshold: float = 0.65) -> List[str]:
    """Filters duplicate or highly similar rules using Jaccard token similarity."""
    unique_rules: List[str] = []
    for r in rules:
        r_clean = r.strip()
        if not r_clean:
            continue
        is_duplicate = False
        for u in unique_rules:
            if _jaccard_similarity(r_clean, u) >= threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_rules.append(r_clean)
        if len(unique_rules) >= limit:
            break
    return unique_rules


def get_top_actionable_rules(limit: int = 5, market_regime: Optional[str] = None) -> List[str]:
    """Retrieves top recent diverse actionable guardrail rules filtered by regime and active status."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(trade_post_mortems);")
        cols = [c[1] for c in cursor.fetchall()]
        has_regime = "market_regime" in cols
        has_active = "is_active" in cols

        query = "SELECT actionable_rule FROM trade_post_mortems WHERE actionable_rule != ''"
        params: List[Any] = []

        if has_active:
            query += " AND (is_active = 1 OR is_active IS NULL)"

        if has_regime and market_regime:
            # If in BULL_STAGE2 or recovery, mask pure bear-market rules
            if market_regime in ["BULL_STAGE2", "CHOPPY_RANGE"]:
                query += " AND (market_regime IN (?, 'ALL', '') OR market_regime IS NULL)"
                params.append(market_regime)
            else:
                query += " AND (market_regime IN (?, 'ALL', '') OR market_regime IS NULL)"
                params.append(market_regime)

        query += " ORDER BY id DESC LIMIT ?;"
        params.append(limit * 5)

        rows = conn.execute(query, tuple(params)).fetchall()
        raw_rules = [r["actionable_rule"] for r in rows]
        return _deduplicate_rules(raw_rules, limit=limit, threshold=0.65)


OPPORTUNITY_POLARITIES = {"OPPORTUNITY_LEEWAY", "OPPORTUNITY_UNLOCK"}


def _deduplicate_rule_records(records: List[Dict[str, Any]], limit: int, threshold: float = 0.65) -> List[Dict[str, Any]]:
    """Deduplicates rule dicts ({id, actionable_rule}) via Jaccard token similarity."""
    unique: List[Dict[str, Any]] = []
    for rec in records:
        r_txt = rec.get("actionable_rule", "")
        if not r_txt or not r_txt.strip():
            continue
        if not any(_jaccard_similarity(r_txt, u["actionable_rule"]) >= threshold for u in unique):
            unique.append(rec)
            if len(unique) >= limit:
                break
    return unique


def get_regime_balanced_rule_records(sector: str, market_regime: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Retrieves balanced 5-rule dicts ({id, actionable_rule}) for tracking post-injection efficacy."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(trade_post_mortems);")
        cols = [c[1] for c in cursor.fetchall()]
        has_active = "is_active" in cols
        has_polarity = "rule_polarity" in cols
        has_applicable = "applicable_regime" in cols

        # 1. Max 2 Regime-Matching Defensive Guardrails
        q1 = "SELECT id, actionable_rule FROM trade_post_mortems WHERE actionable_rule != ''"
        p1: List[Any] = []
        if has_active:
            q1 += " AND (is_active = 1 OR is_active IS NULL)"
        if has_polarity:
            q1 += " AND (rule_polarity = 'DEFENSIVE_GUARDRAIL' OR outcome = 'LOSS')"
        else:
            q1 += " AND outcome = 'LOSS'"

        if has_applicable:
            q1 += " AND (applicable_regime IN (?, 'ALL_REGIMES', 'ALL') OR applicable_regime IS NULL)"
            p1.append(market_regime)
        else:
            q1 += " AND (market_regime IN (?, 'ALL', '') OR market_regime IS NULL)"
            p1.append(market_regime)
        q1 += " ORDER BY id DESC LIMIT 15;"
        rows1 = [dict(r) for r in conn.execute(q1, tuple(p1)).fetchall()]
        regime_recs = _deduplicate_rule_records(rows1, limit=2)

        # 2. Max 2 Sector-Specific Guardrails
        q2 = "SELECT id, actionable_rule FROM trade_post_mortems WHERE sector = ? AND actionable_rule != ''"
        p2: List[Any] = [sector]
        if has_active:
            q2 += " AND (is_active = 1 OR is_active IS NULL)"
        q2 += " ORDER BY id DESC LIMIT 15;"
        rows2 = [dict(r) for r in conn.execute(q2, tuple(p2)).fetchall()]
        sector_recs = _deduplicate_rule_records(rows2, limit=2)

        # 3. Min 1 Opportunity / Profit-Capture Rule
        q3 = "SELECT id, actionable_rule FROM trade_post_mortems WHERE actionable_rule != ''"
        if has_active:
            q3 += " AND (is_active = 1 OR is_active IS NULL)"
        if has_polarity:
            pol_in = ",".join("?" for _ in OPPORTUNITY_POLARITIES)
            q3 += f" AND (rule_polarity IN ({pol_in}) OR outcome IN ('WIN', 'MISSED_WINNER', 'MISSED_OPPORTUNITY') OR rule_type IN ('RELAXATION_RULE', 'OPPORTUNITY_UNLOCK'))"
            p3: List[Any] = list(OPPORTUNITY_POLARITIES)
        else:
            q3 += " AND (outcome IN ('WIN', 'MISSED_WINNER', 'MISSED_OPPORTUNITY') OR rule_type IN ('RELAXATION_RULE', 'OPPORTUNITY_UNLOCK'))"
            p3 = []
        q3 += " ORDER BY id DESC LIMIT 15;"
        rows3 = [dict(r) for r in conn.execute(q3, tuple(p3)).fetchall()]
        opp_recs = _deduplicate_rule_records(rows3, limit=2)

        combined: List[Dict[str, Any]] = []
        seen_txt = set()
        for rec in regime_recs[:2]:
            if rec["actionable_rule"] not in seen_txt:
                combined.append(rec)
                seen_txt.add(rec["actionable_rule"])
        for rec in sector_recs[:2]:
            if rec["actionable_rule"] not in seen_txt and len(combined) < 4:
                combined.append(rec)
                seen_txt.add(rec["actionable_rule"])
        for rec in opp_recs:
            if rec["actionable_rule"] not in seen_txt:
                combined.append(rec)
                break

        return combined[:limit]


def get_regime_balanced_rules(sector: str, market_regime: str, limit: int = 5) -> List[str]:
    """Retrieves a balanced 5-rule context (Max 2 Regime-Matching Defensive, Max 2 Sector, Min 1 Opportunity Leeway)."""
    return [r["actionable_rule"] for r in get_regime_balanced_rule_records(sector=sector, market_regime=market_regime, limit=limit)]


def record_rules_injected(rule_ids: List[int]):
    """Increments times_injected whenever a learned rule is supplied to the committee."""
    clean_ids = [int(i) for i in dict.fromkeys(rule_ids or []) if i]
    if not clean_ids:
        return
    with get_db_connection() as conn:
        cols = [c[1] for c in conn.execute("PRAGMA table_info(trade_post_mortems);").fetchall()]
        if "times_injected" not in cols:
            return
        placeholders = ",".join("?" for _ in clean_ids)
        conn.execute(
            f"UPDATE trade_post_mortems SET times_injected = COALESCE(times_injected, 0) + 1 WHERE id IN ({placeholders});",
            tuple(clean_ids),
        )
        conn.commit()


def record_rule_injection_outcome(rule_ids: List[int], outcome_win: bool):
    """Updates post_injection_wins / post_injection_losses after a trade closes."""
    clean_ids = [int(i) for i in dict.fromkeys(rule_ids or []) if i]
    if not clean_ids:
        return
    with get_db_connection() as conn:
        cols = [c[1] for c in conn.execute("PRAGMA table_info(trade_post_mortems);").fetchall()]
        col = "post_injection_wins" if outcome_win else "post_injection_losses"
        if col not in cols:
            return
        placeholders = ",".join("?" for _ in clean_ids)
        conn.execute(
            f"UPDATE trade_post_mortems SET {col} = COALESCE({col}, 0) + 1 WHERE id IN ({placeholders});",
            tuple(clean_ids),
        )
        conn.commit()


def log_vetoed_candidate(
    veto_date: str,
    ticker: str,
    sector: str,
    market_regime: str,
    price_at_veto: float,
    stop_at_veto: float,
    rs_alpha_at_veto: float,
    vetoing_stage: str,
    rationale: str,
) -> int:
    """Records a committee-vetoed positive-RS candidate for counterfactual Missed-Winner auditing."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO veto_log
            (veto_date, ticker, sector, market_regime, price_at_veto, stop_at_veto,
             rs_alpha_at_veto, vetoing_stage, rationale, audited)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0);
            """,
            (
                veto_date[:10],
                ticker,
                sector or "General",
                market_regime or "CHOPPY_RANGE",
                float(price_at_veto),
                float(stop_at_veto),
                float(rs_alpha_at_veto),
                vetoing_stage,
                rationale or "",
            ),
        )
        conn.commit()
        return cursor.lastrowid


def get_unaudited_vetoes(limit: int = 50) -> List[Dict[str, Any]]:
    """Fetches unaudited veto_log rows for counterfactual inspection."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM veto_log WHERE audited = 0 ORDER BY id DESC LIMIT ?;",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_same_day_vetoed_tickers(veto_date: str, stage: str = "HARD_VETO") -> set:
    """Returns tickers already blocked by a given veto stage on veto_date so hourly scans rotate forward."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT ticker FROM veto_log WHERE veto_date = ? AND vetoing_stage = ?;",
            (veto_date[:10], stage),
        ).fetchall()
        return {str(r["ticker"]).strip().upper() for r in rows if r["ticker"]}


def mark_veto_audited(veto_id: int):
    """Marks a veto_log entry as audited."""
    with get_db_connection() as conn:
        conn.execute("UPDATE veto_log SET audited = 1 WHERE id = ?;", (veto_id,))
        conn.commit()




def get_sector_actionable_rules(sector: str, limit: int = 3, market_regime: Optional[str] = None) -> List[str]:
    """Retrieves rules learned specifically from past trades in this sector with regime and active filtering."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(trade_post_mortems);")
        cols = [c[1] for c in cursor.fetchall()]
        has_regime = "market_regime" in cols
        has_active = "is_active" in cols

        query = "SELECT actionable_rule FROM trade_post_mortems WHERE sector = ? AND actionable_rule != ''"
        params: List[Any] = [sector]

        if has_active:
            query += " AND (is_active = 1 OR is_active IS NULL)"

        if has_regime and market_regime:
            query += " AND (market_regime IN (?, 'ALL', '') OR market_regime IS NULL)"
            params.append(market_regime)

        query += " ORDER BY id DESC LIMIT ?;"
        params.append(limit * 5)

        rows = conn.execute(query, tuple(params)).fetchall()
        raw_rules = [r["actionable_rule"] for r in rows]
        return _deduplicate_rules(raw_rules, limit=limit, threshold=0.65)


def record_rule_veto_outcome(rule_id: int, stock_dropped: bool):
    """Updates hit-rate score for a rule used in a veto: rewards correct defense, penalizes missed rallies."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(trade_post_mortems);")
        cols = [c[1] for c in cursor.fetchall()]
        if "false_veto_count" not in cols:
            return

        if stock_dropped:
            # Correct defensive veto
            cursor.execute(
                """
                UPDATE trade_post_mortems
                SET success_score = success_score + 0.5,
                    false_veto_count = MAX(0, false_veto_count - 1)
                WHERE id = ?;
                """,
                (rule_id,)
            )
        else:
            # False positive veto (vetoed stock rallied > 15%)
            cursor.execute(
                """
                UPDATE trade_post_mortems
                SET success_score = success_score - 1.0,
                    false_veto_count = false_veto_count + 1,
                    is_active = CASE WHEN false_veto_count + 1 >= 3 THEN 0 ELSE is_active END
                WHERE id = ?;
                """,
                (rule_id,)
            )
        conn.commit()


def prune_obsolete_rules(
    min_injections: int = 5,
    min_win_rate: float = 0.35,
    max_trade_age: int = 90
) -> Dict[str, int]:
    """Archives DEFENSIVE_GUARDRAIL rules with <35% post-injection win rate (>=5 injections) or older than 90 trades."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cols = [c[1] for c in cursor.execute("PRAGMA table_info(trade_post_mortems);").fetchall()]
        if "is_active" not in cols:
            return {"pruned_low_efficacy": 0, "pruned_aged": 0}

        pruned_efficacy = 0
        if "times_injected" in cols and "post_injection_wins" in cols and "post_injection_losses" in cols:
            cursor.execute(
                """
                UPDATE trade_post_mortems
                SET is_active = 0
                WHERE COALESCE(is_active, 1) = 1
                  AND COALESCE(rule_polarity, 'DEFENSIVE_GUARDRAIL') = 'DEFENSIVE_GUARDRAIL'
                  AND COALESCE(times_injected, 0) >= ?
                  AND (COALESCE(post_injection_wins, 0) + COALESCE(post_injection_losses, 0)) > 0
                  AND (1.0 * COALESCE(post_injection_wins, 0) / (COALESCE(post_injection_wins, 0) + COALESCE(post_injection_losses, 0))) < ?;
                """,
                (min_injections, min_win_rate),
            )
            pruned_efficacy = cursor.rowcount

        pruned_aged = 0
        max_id = cursor.execute("SELECT COALESCE(MAX(id), 0) FROM trade_post_mortems;").fetchone()[0]
        if max_trade_age > 0 and max_id > max_trade_age:
            cutoff_id = max_id - max_trade_age
            cursor.execute(
                "UPDATE trade_post_mortems SET is_active = 0 WHERE COALESCE(is_active, 1) = 1 AND id <= ?;",
                (cutoff_id,),
            )
            pruned_aged = cursor.rowcount

        conn.commit()
        if pruned_efficacy or pruned_aged:
            logger.info(f"[Rule Deprecation] Archived {pruned_efficacy} low-efficacy guardrails (<{min_win_rate*100:.0f}% WR) and {pruned_aged} rules older than {max_trade_age} trades.")
        return {"pruned_low_efficacy": pruned_efficacy, "pruned_aged": pruned_aged}


def prune_stale_or_invalid_rules(max_age_days: int = 180, max_false_vetoes: int = 3) -> Dict[str, int]:
    """Deactivates rules exceeding false-veto threshold, low post-injection win rate, or trade age."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(trade_post_mortems);")
        cols = [c[1] for c in cursor.fetchall()]
        if "is_active" not in cols:
            return {"pruned_false_vetoes": 0, "pruned_stale": 0, "pruned_low_efficacy": 0, "pruned_aged": 0}

        # 1. Prune rules with >= max_false_vetoes
        cursor.execute(
            "UPDATE trade_post_mortems SET is_active = 0 WHERE is_active = 1 AND false_veto_count >= ?;",
            (max_false_vetoes,)
        )
        pruned_false = cursor.rowcount

        # 2. Deactivate obsolete blanket bans & legacy cap-violating sizing rules
        cursor.execute(
            """
            UPDATE trade_post_mortems
            SET is_active = 0
            WHERE is_active = 1 AND (
                actionable_rule LIKE '%all long positions must be liquidated%'
                OR actionable_rule LIKE '%prohibit new long positions if%'
                OR actionable_rule LIKE '%50% position sizing%'
                OR actionable_rule LIKE '%allow 50%%'
            );
            """
        )
        pruned_stale = cursor.rowcount

        # 3. Deactivate exact/near-duplicate active rules within the same (regime, polarity) bucket
        has_app = "applicable_regime" in cols
        has_pol = "rule_polarity" in cols
        dup_sql = "SELECT id, actionable_rule"
        dup_sql += ", COALESCE(applicable_regime, market_regime, 'ALL_REGIMES') AS reg" if has_app else ", COALESCE(market_regime, 'ALL_REGIMES') AS reg"
        dup_sql += ", COALESCE(rule_polarity, rule_type, 'DEFENSIVE_GUARDRAIL') AS pol" if has_pol else ", COALESCE(rule_type, 'DEFENSIVE_GUARDRAIL') AS pol"
        dup_sql += " FROM trade_post_mortems WHERE COALESCE(is_active, 1) = 1 ORDER BY id DESC;"
        kept_by_bucket: Dict[tuple, List[str]] = {}
        dup_ids: List[int] = []
        for row in cursor.execute(dup_sql).fetchall():
            bucket = (str(row["reg"]), str(row["pol"]))
            txt = str(row["actionable_rule"] or "").strip()
            prior_txts = kept_by_bucket.setdefault(bucket, [])
            if any(txt.lower() == p.lower() or _jaccard_similarity(txt, p) >= 0.78 for p in prior_txts):
                dup_ids.append(int(row["id"]))
            else:
                prior_txts.append(txt)
        if dup_ids:
            ph = ",".join("?" for _ in dup_ids)
            cursor.execute(f"UPDATE trade_post_mortems SET is_active = 0 WHERE id IN ({ph});", tuple(dup_ids))
            pruned_stale += len(dup_ids)

        conn.commit()

    obs = prune_obsolete_rules()
    logger.info(
        f"[Rule Pruning] Deactivated {pruned_false} false-veto, {pruned_stale} blanket, "
        f"{obs['pruned_low_efficacy']} low-efficacy, and {obs['pruned_aged']} aged rules."
    )
    return {
        "pruned_false_vetoes": pruned_false,
        "pruned_stale": pruned_stale,
        "pruned_low_efficacy": obs["pruned_low_efficacy"],
        "pruned_aged": obs["pruned_aged"],
    }


def get_all_post_mortems(limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves chronological post-mortem history for the Institutional Memory Bank."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM trade_post_mortems ORDER BY id DESC LIMIT ?;",
            (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_agent_scorecard() -> Dict[str, Any]:
    """Computes rolling 30-trade accuracy percentages across agents.

    Win Attribution: accurate_count / (accurate_count + failed_count)
    """
    agents = ["TECHNICAL", "FUNDAMENTAL", "NEWS_MACRO", "BULL_BEAR_DEBATE", "RISK_COMMITTEE"]
    stats = {a: {"accurate": 0, "failed": 0, "accuracy_pct": 50.0} for a in agents}

    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT accurate_agent, failed_agent FROM trade_post_mortems ORDER BY id DESC LIMIT 30;"
        ).fetchall()

    for r in rows:
        acc = r["accurate_agent"]
        fld = r["failed_agent"]
        if acc in stats:
            stats[acc]["accurate"] += 1
        if fld in stats:
            stats[fld]["failed"] += 1

    for a, data in stats.items():
        total = data["accurate"] + data["failed"]
        if total > 0:
            data["accuracy_pct"] = round((data["accurate"] / total) * 100.0, 1)
        else:
            data["accuracy_pct"] = 50.0  # Prior default when no history

    return stats


def format_agent_scorecard_str() -> str:
    """Formats rolling 30-trade scorecard into concise prompt string."""
    scorecard = get_agent_scorecard()
    lines = []
    for agent, d in scorecard.items():
        lines.append(f"{agent}: {d['accuracy_pct']}% accuracy ({d['accurate']}W / {d['failed']}L)")
    return "; ".join(lines)


def get_scheduler_meta(key: str) -> Optional[str]:
    """Reads a scheduler state value by key safely."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT value FROM scheduler_meta WHERE key = ?;", (key,)).fetchone()
        return str(row["value"]) if row else None


def set_scheduler_meta(key: str, value: str) -> None:
    """Upserts a scheduler state key-value pair safely."""
    with get_db_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO scheduler_meta (key, value) VALUES (?, ?);",
            (key, str(value)),
        )
        conn.commit()


# ---------------------------------------------------------
# Daily NSE Sector Rotation History Helpers
# ---------------------------------------------------------

def checkpoint_sqlite_wal() -> None:
    """Flushes SQLite WAL sidecar files so single-file DB commits never desync on GitHub Actions."""
    try:
        with get_db_connection() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    except Exception as e:
        logger.debug(f"[DB] WAL checkpoint skipped: {e}")


SECTOR_SYMBOL_NAMES: Dict[str, str] = {
    "^NSEBANK": "Financials / Bank",
    "^CNXIT": "IT",
    "^CNXAUTO": "Auto",
    "^CNXPHARMA": "Pharma & Health",
    "^CNXFMCG": "FMCG",
    "^CNXCONSUM": "Consumer Disc",
    "^CNXMETAL": "Metals & Chem",
    "^CNXENERGY": "Energy & Power",
    "^CNXINFRA": "Infra & CapGoods",
    "^CNXREALTY": "Realty & Telecom",
}


def map_sector_name_to_symbol(sector_name: Optional[str]) -> str:
    """Maps yfinance/NSE sector strings to the matching NSE sector index symbol."""
    s = str(sector_name or "").strip().lower()
    if any(k in s for k in ("bank", "financ", "nbfc", "lending", "insur")):
        return "^NSEBANK"
    if any(k in s for k in ("tech", "information", "software", "it ")):
        return "^CNXIT"
    if s == "it":
        return "^CNXIT"
    if any(k in s for k in ("auto", "vehicle", "mobility")):
        return "^CNXAUTO"
    if any(k in s for k in ("pharma", "health", "hospital", "biotech")):
        return "^CNXPHARMA"
    if any(k in s for k in ("fmcg", "staple", "consumer defensive", "fast moving")):
        return "^CNXFMCG"
    if any(k in s for k in ("consumer cyclical", "discretionary", "retail", "hotel", "durable", "media", "textile", "qsr", "consum")):
        return "^CNXCONSUM"
    if any(k in s for k in ("metal", "mining", "basic material", "chemical", "steel")):
        return "^CNXMETAL"
    if any(k in s for k in ("energy", "oil", "gas", "power", "utilit")):
        return "^CNXENERGY"
    if any(k in s for k in ("real estate", "realty", "telecom", "communication")):
        return "^CNXREALTY"
    return "^CNXINFRA"


def upsert_daily_sector_history(records: List[Dict[str, Any]]) -> int:
    """Idempotently inserts/replaces daily NSE sector rotation snapshots keyed by (date, sector_symbol)."""
    if not records:
        return 0
    with get_db_connection() as conn:
        for r in records:
            conn.execute(
                """
                INSERT OR REPLACE INTO daily_sector_history (
                    date, sector_symbol, sector_name, close_price,
                    ret_1d, ret_5d, ret_21d, ret_63d,
                    alpha_vs_nifty_5d, alpha_vs_nifty_21d,
                    rank_21d, leading_streak_days, catalyst_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(r["date"])[:10],
                    str(r["sector_symbol"]),
                    str(r.get("sector_name") or SECTOR_SYMBOL_NAMES.get(r["sector_symbol"], r["sector_symbol"])),
                    round(float(r.get("close_price") or 0.0), 2),
                    round(float(r.get("ret_1d") or 0.0), 2),
                    round(float(r.get("ret_5d") or 0.0), 2),
                    round(float(r.get("ret_21d") or 0.0), 2),
                    round(float(r.get("ret_63d") or 0.0), 2),
                    round(float(r.get("alpha_vs_nifty_5d") or 0.0), 2),
                    round(float(r.get("alpha_vs_nifty_21d") or 0.0), 2),
                    int(r.get("rank_21d") or 5),
                    int(r.get("leading_streak_days") or 0),
                    str(r.get("catalyst_summary") or "")[:300],
                ),
            )
        conn.commit()
    return len(records)


def get_previous_sector_streaks(before_date: str) -> Dict[str, int]:
    """Reads leading_streak_days from the most recent date strictly before before_date."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT MAX(date) AS d FROM daily_sector_history WHERE date < ?;",
            (str(before_date)[:10],),
        ).fetchone()
        prev_d = row["d"] if row and row["d"] else None
        if not prev_d:
            return {}
        rows = conn.execute(
            "SELECT sector_symbol, leading_streak_days FROM daily_sector_history WHERE date = ?;",
            (prev_d,),
        ).fetchall()
        return {str(r["sector_symbol"]): int(r["leading_streak_days"] or 0) for r in rows}


def get_latest_sector_leaderboard(limit_top: int = 3, limit_bottom: int = 3) -> Dict[str, Any]:
    """Returns the latest recorded date's ranked NSE sector indices (top N leading, bottom N lagging)."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT MAX(date) AS d FROM daily_sector_history;").fetchone()
        latest_date = row["d"] if row and row["d"] else None
        if not latest_date:
            return {"as_of_date": None, "top": [], "bottom": [], "all_sectors": []}
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_sector_history WHERE date = ? ORDER BY rank_21d ASC, sector_symbol ASC;",
                (latest_date,),
            ).fetchall()
        ]
    return {
        "as_of_date": latest_date,
        "top": rows[:limit_top],
        "bottom": rows[-limit_bottom:] if len(rows) >= limit_bottom else rows,
        "all_sectors": rows,
    }


def get_sector_window_comparison(
    entry_date: str,
    exit_date: str,
    target_sector_symbol: str,
) -> Dict[str, Any]:
    """Computes sector returns and top/bottom 3 sectors over [entry_date, exit_date].

    Reads from daily_sector_history first; falls back to live yfinance if the window
    precedes stored sector snapshots.
    """
    e_str = str(entry_date)[:10]
    x_str = str(exit_date)[:10]
    target_sym = target_sector_symbol if target_sector_symbol in SECTOR_SYMBOL_NAMES else map_sector_name_to_symbol(target_sector_symbol)

    out: Dict[str, Any] = {
        "entry_date": e_str,
        "exit_date": x_str,
        "target_sector_symbol": target_sym,
        "target_sector_name": SECTOR_SYMBOL_NAMES.get(target_sym, target_sym),
        "target_sector_ret": None,
        "nifty_ret": None,
        "top": [],
        "bottom": [],
        "source": "unavailable",
    }

    # 1. Try SQLite daily_sector_history snapshots covering [entry_date, exit_date]
    with get_db_connection() as conn:
        start_rows = {
            r["sector_symbol"]: dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_sector_history WHERE date = (SELECT MIN(date) FROM daily_sector_history WHERE date >= ? AND date <= ?);",
                (e_str, x_str),
            ).fetchall()
        }
        end_rows = {
            r["sector_symbol"]: dict(r)
            for r in conn.execute(
                "SELECT * FROM daily_sector_history WHERE date = (SELECT MAX(date) FROM daily_sector_history WHERE date >= ? AND date <= ?);",
                (e_str, x_str),
            ).fetchall()
        }

    ranked = []
    if start_rows and end_rows and len(start_rows) >= 5 and len(end_rows) >= 5:
        first_d = next(iter(start_rows.values()))["date"]
        last_d = next(iter(end_rows.values()))["date"]
        if first_d != last_d:
            for sym, s_row in start_rows.items():
                e_row = end_rows.get(sym)
                if e_row and float(s_row["close_price"]) > 0:
                    ret_pct = round(((float(e_row["close_price"]) / float(s_row["close_price"])) - 1.0) * 100.0, 2)
                    ranked.append({
                        "sector_symbol": sym,
                        "sector_name": SECTOR_SYMBOL_NAMES.get(sym, sym),
                        "ret_pct": ret_pct,
                    })
            if ranked:
                out["source"] = "daily_sector_history"

    # 2. Fallback to yfinance when dates precede table history
    if not ranked:
        try:
            from datetime import datetime as _dt, timedelta as _td
            import yfinance as yf
            import pandas as pd
            from data_tools import get_yf_session

            s_dl = (_dt.fromisoformat(e_str) - _td(days=4)).strftime("%Y-%m-%d")
            e_dl = (_dt.fromisoformat(x_str) + _td(days=2)).strftime("%Y-%m-%d")
            syms = ["^NSEI"] + list(SECTOR_SYMBOL_NAMES.keys())
            raw = yf.download(syms, start=s_dl, end=e_dl, interval="1d", group_by="ticker", session=get_yf_session(), progress=False)
            lvl0 = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()

            if "^NSEI" in lvl0:
                nc = raw["^NSEI"]["Close"].dropna()
                nc = nc[nc.index.strftime("%Y-%m-%d") >= e_str]
                if len(nc) >= 2:
                    out["nifty_ret"] = round(((float(nc.iloc[-1]) / float(nc.iloc[0])) - 1.0) * 100.0, 2)

            for sym, name in SECTOR_SYMBOL_NAMES.items():
                if sym not in lvl0:
                    continue
                sc = raw[sym]["Close"].dropna()
                sc = sc[sc.index.strftime("%Y-%m-%d") >= e_str]
                if len(sc) >= 2 and float(sc.iloc[0]) > 0:
                    ret_pct = round(((float(sc.iloc[-1]) / float(sc.iloc[0])) - 1.0) * 100.0, 2)
                    ranked.append({"sector_symbol": sym, "sector_name": name, "ret_pct": ret_pct})
            if ranked:
                out["source"] = "yfinance"
        except Exception as e:
            logger.debug(f"[Sector Window] Fallback fetch failed ({e}).")

    if ranked:
        ranked.sort(key=lambda x: x["ret_pct"], reverse=True)
        out["top"] = ranked[:3]
        out["bottom"] = ranked[-3:] if len(ranked) >= 3 else ranked
        tgt = next((x for x in ranked if x["sector_symbol"] == target_sym), None)
        if tgt:
            out["target_sector_ret"] = tgt["ret_pct"]

    return out

