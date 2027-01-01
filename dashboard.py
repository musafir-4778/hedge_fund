"""dashboard.py — Live Web Monitoring Server & Static Export for Autonomous Hedge Fund.

Zero-dependency (stdlib ThreadingHTTPServer + SQLite + yfinance) dashboard backend
serving real-time portfolio MTM telemetry, open positions, trade & tax ledgers,
AI Committee thesis debates, counterfactual vetoes, post-mortem rules, V3 ML
model health, inter-stock peer graphs, and GitHub Actions run status.

Usage:
  python dashboard.py                  # Start server on http://127.0.0.1:8050 & open browser
  python dashboard.py --port 8080      # Custom port without auto-open via --no-open
  python dashboard.py --export-static  # Export standalone dashboard snapshot into docs/
"""

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import config
from config import BENCHMARK_TICKER, BROAD_BENCHMARK_TICKER, INITIAL_CAPITAL_INR, TIMEZONE, VIX_TICKER
from data_tools import get_yf_session
from database import get_ist_now, init_db
from ml_ranker import (
    MANIFEST_FILENAME,
    MODELS_DIR,
    load_v3_graph_resources,
    predict_hmm_regime,
)

logger = logging.getLogger("wealth_agent_office.dashboard")

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(REPO_DIR, "frontend")
DOCS_DIR = os.path.join(REPO_DIR, "docs")
GITHUB_REPO_SLUG = "musafir-4778/hedge_fund"

_CACHE_LOCK = threading.Lock()
_QUOTE_CACHE: Dict[str, Any] = {"ts": 0.0, "key": None, "data": None}
_CLOUD_RUNS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_REMOTE_DB_CACHE: Dict[str, Any] = {"ts": 0.0, "path": None, "commit": None}

QUOTE_TTL_SECONDS = 45.0
CLOUD_RUNS_TTL_SECONDS = 120.0
REMOTE_DB_TTL_SECONDS = 120.0


def _read_manifest(models_dir: str = MODELS_DIR) -> Dict[str, Any]:
    """Loads active ML feature_manifest.json metrics safely."""
    manifest_path = os.path.join(models_dir, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {
            "dataset": raw.get("dataset"),
            "ensemble_mode": raw.get("ensemble_mode"),
            "feature_count": len(raw.get("feature_names") or []),
            "universe_stocks": raw.get("universe_stocks"),
            "date_range": raw.get("date_range"),
            "train_rows": raw.get("train_rows"),
            "val_rows": raw.get("val_rows"),
            "val_start_date": raw.get("val_start_date"),
            "validation_ic": raw.get("validation_ic"),
            "validation_icir": raw.get("validation_icir"),
            "pooled_ic": raw.get("pooled_ic"),
            "logreg_baseline_ic": raw.get("logreg_baseline_ic"),
            "lgbm_ic": raw.get("lgbm_ic"),
            "xgb_ic": raw.get("xgb_ic"),
            "xgb5_ic": raw.get("xgb5_ic"),
            "catboost_ic": raw.get("catboost_ic"),
            "neural_committee_ic": raw.get("neural_committee_ic"),
            "liq10_ic": raw.get("liq10_ic"),
            "nifty500_ic": raw.get("nifty500_ic"),
            "val_auc": raw.get("val_auc"),
            "top_decile_excess_ret": raw.get("top_decile_excess_ret"),
            "bottom_decile_excess_ret": raw.get("bottom_decile_excess_ret"),
            "decile_spread": raw.get("decile_spread"),
            "top_decile_win_rate": raw.get("top_decile_win_rate"),
            "gates_passed": raw.get("gates_passed"),
            "expert_weights": raw.get("expert_weights") or {},
            "top_feature_importances": raw.get("top_feature_importances") or {},
            "trained_at_utc": raw.get("trained_at_utc"),
        }
    except Exception as e:
        logger.debug(f"[Dashboard] Could not parse feature_manifest.json: {e}")
        return {}


def _get_origin_main_db(force_fetch: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """Extracts origin/main:paper_portfolio_india.db into a temporary read-only copy."""
    now = time.time()
    with _CACHE_LOCK:
        if (
            not force_fetch
            and _REMOTE_DB_CACHE["path"]
            and os.path.exists(_REMOTE_DB_CACHE["path"])
            and (now - _REMOTE_DB_CACHE["ts"]) < REMOTE_DB_TTL_SECONDS
        ):
            return _REMOTE_DB_CACHE["path"], _REMOTE_DB_CACHE["commit"]

    try:
        if force_fetch:
            subprocess.run(
                ["git", "fetch", "origin"],
                cwd=REPO_DIR,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        sha_res = subprocess.run(
            ["git", "rev-parse", "--short", "origin/main"],
            cwd=REPO_DIR,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit_sha = sha_res.stdout.strip() if sha_res.returncode == 0 else None
        raw_res = subprocess.run(
            ["git", "show", "origin/main:paper_portfolio_india.db"],
            cwd=REPO_DIR,
            capture_output=True,
            timeout=10,
            check=False,
        )
        if raw_res.returncode != 0 or not raw_res.stdout:
            return None, commit_sha

        tmp_path = os.path.join(tempfile.gettempdir(), "wealth_agent_origin_main.db")
        with open(tmp_path, "wb") as f:
            f.write(raw_res.stdout)

        with _CACHE_LOCK:
            _REMOTE_DB_CACHE.update({"ts": now, "path": tmp_path, "commit": commit_sha})
        return tmp_path, commit_sha
    except Exception as e:
        logger.debug(f"[Dashboard] Could not read origin/main DB: {e}")
        return None, None


def _db_freshness_key(db_path: str) -> Tuple[str, int, str]:
    """Returns comparable (latest_nav_date, max_trade_id, updated_at) tuple for source comparison."""
    if not db_path or not os.path.exists(db_path):
        return ("", 0, "")
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        cur = conn.cursor()
        nav_dt = cur.execute("SELECT MAX(trade_date) FROM daily_nav_history;").fetchone()[0] or ""
        max_tr = cur.execute("SELECT COALESCE(MAX(id), 0) FROM trade_log;").fetchone()[0] or 0
        upd = cur.execute("SELECT updated_at FROM portfolio_account WHERE id = 1;").fetchone()
        conn.close()
        return (str(nav_dt), int(max_tr), str(upd[0] if upd else ""))
    except Exception:
        return ("", 0, "")


def resolve_db_source(source: str = "auto", db_path: Optional[str] = None, force_fetch: bool = False) -> Tuple[str, str, Dict[str, Any]]:
    """Selects which SQLite DB file to read and returns sync metadata between local and cloud."""
    local_path = os.path.abspath(db_path or config.DB_PATH)
    if db_path is not None:
        return local_path, "custom", {"active_source": "custom", "cloud_ahead": False, "origin_commit": None}

    cloud_path, origin_sha = _get_origin_main_db(force_fetch=force_fetch)
    local_key = _db_freshness_key(local_path)
    cloud_key = _db_freshness_key(cloud_path) if cloud_path else ("", 0, "")
    cloud_ahead = bool(cloud_path and cloud_key > local_key)

    eff = source.lower().strip()
    if eff == "cloud" and cloud_path:
        chosen = cloud_path
        label = "cloud"
    elif eff == "local":
        chosen = local_path
        label = "local"
    else:
        if cloud_ahead and cloud_path:
            chosen = cloud_path
            label = "cloud"
        else:
            chosen = local_path
            label = "local"

    meta = {
        "active_source": label,
        "local_latest_date": local_key[0],
        "cloud_latest_date": cloud_key[0],
        "cloud_ahead": cloud_ahead,
        "origin_commit": origin_sha,
    }
    return chosen, label, meta


def _fetch_live_quotes(tickers: List[str], force_refresh: bool = False) -> Dict[str, Any]:
    """Fetches batch NSE daily/latest prices and computes HMM regime with short TTL cache."""
    syms = sorted(set(list(tickers) + [BENCHMARK_TICKER, BROAD_BENCHMARK_TICKER, VIX_TICKER]))
    cache_key = tuple(syms)
    now = time.time()
    with _CACHE_LOCK:
        if (
            not force_refresh
            and _QUOTE_CACHE["data"] is not None
            and _QUOTE_CACHE["key"] == cache_key
            and (now - _QUOTE_CACHE["ts"]) < QUOTE_TTL_SECONDS
        ):
            return _QUOTE_CACHE["data"]

    quotes: Dict[str, Dict[str, Any]] = {}
    hmm_info: Optional[Dict[str, Any]] = None
    det_regime: str = "UNKNOWN"

    try:
        sess = get_yf_session()
        raw = yf.download(
            syms,
            period="6mo",
            interval="1d",
            group_by="ticker",
            session=sess,
            threads=True,
            progress=False,
        )
        if not raw.empty:
            is_multi = isinstance(raw.columns, pd.MultiIndex)
            lvl0 = set(raw.columns.get_level_values(0)) if is_multi else set()
            for sym in syms:
                try:
                    sub = raw[sym] if (is_multi and sym in lvl0) else (raw if not is_multi else None)
                    if sub is None or "Close" not in sub.columns:
                        continue
                    s = sub["Close"].dropna().astype(float)
                    if s.empty:
                        continue
                    last_c = float(s.iloc[-1])
                    prev_c = float(s.iloc[-2]) if len(s) >= 2 else last_c
                    chg_pct = ((last_c / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0
                    quotes[sym] = {
                        "price": round(last_c, 2),
                        "prev_close": round(prev_c, 2),
                        "change_pct": round(chg_pct, 2),
                        "last_date": str(pd.Timestamp(s.index[-1]).date()),
                        "prev_date": str(pd.Timestamp(s.index[-2]).date()) if len(s) >= 2 else None,
                    }
                except Exception:
                    continue

            # Deterministic Market Regime + HMM Posterior Regime
            nifty_s = (
                raw[BENCHMARK_TICKER]["Close"].dropna().astype(float)
                if (is_multi and BENCHMARK_TICKER in lvl0)
                else pd.Series(dtype=float)
            )
            vix_s = (
                raw[VIX_TICKER]["Close"].dropna().astype(float)
                if (is_multi and VIX_TICKER in lvl0)
                else None
            )
            if len(nifty_s) >= 50:
                sma50 = float(nifty_s.rolling(50).mean().iloc[-1])
                nc = float(nifty_s.iloc[-1])
                ret21 = float((nc / nifty_s.iloc[-22]) - 1.0) if len(nifty_s) >= 22 else 0.0
                if nc >= sma50 and ret21 >= -0.02:
                    det_regime = "BULL_STAGE2"
                elif nc < sma50 * 0.98:
                    det_regime = "BEAR_RISK_OFF"
                else:
                    det_regime = "CHOPPY_RANGE"
                hmm_info = predict_hmm_regime(nifty_s, vix_close=vix_s)
    except Exception as e:
        logger.debug(f"[Dashboard] Live quote refresh error: {e}")

    payload = {
        "quotes": quotes,
        "hmm": hmm_info,
        "deterministic_regime": det_regime,
        "fetched_at_ist": get_ist_now(),
    }
    with _CACHE_LOCK:
        _QUOTE_CACHE.update({"ts": now, "key": cache_key, "data": payload})
    return payload


def _fetch_cloud_runs(force_refresh: bool = False) -> List[Dict[str, Any]]:
    """Queries public GitHub Actions workflow runs with caching."""
    now = time.time()
    with _CACHE_LOCK:
        if not force_refresh and _CLOUD_RUNS_CACHE["data"] is not None and (now - _CLOUD_RUNS_CACHE["ts"]) < CLOUD_RUNS_TTL_SECONDS:
            return _CLOUD_RUNS_CACHE["data"]

    runs: List[Dict[str, Any]] = []
    try:
        resp = requests.get(
            f"https://api.github.com/repos/{GITHUB_REPO_SLUG}/actions/runs?per_page=8",
            timeout=6,
        )
        if resp.ok:
            for item in resp.json().get("workflow_runs", []):
                runs.append({
                    "id": item.get("id"),
                    "event": item.get("event"),
                    "status": item.get("status"),
                    "conclusion": item.get("conclusion"),
                    "created_at": item.get("created_at"),
                    "updated_at": item.get("updated_at"),
                    "head_sha": (item.get("head_sha") or "")[:7],
                    "html_url": item.get("html_url"),
                })
    except Exception as e:
        logger.debug(f"[Dashboard] GitHub Actions query skipped: {e}")

    with _CACHE_LOCK:
        _CLOUD_RUNS_CACHE.update({"ts": now, "data": runs})
    return runs


def get_interstock_peers(ticker: str, top_n: int = 8) -> Dict[str, Any]:
    """Returns V3 supply-chain NLP KNN peers, thematic peers, and conglomerate house peers."""
    clean_tk = ticker.strip().upper()
    if clean_tk and not clean_tk.endswith((".NS", ".BO")):
        clean_tk = f"{clean_tk}.NS"

    res = load_v3_graph_resources()
    if not res:
        return {"ticker": clean_tk, "available": False, "supply_chain_peers": [], "thematic_peers": [], "same_house_peers": []}

    t2i = res["ticker_to_idx"]
    tickers = res["tickers"]
    fine_map = res["fine_industry"]
    cap_map = res["market_cap_tier"]
    house_map = res["conglomerate_house"]

    def _row_neighbors(W_mat: Any, idx: int) -> List[Dict[str, Any]]:
        if idx < 0 or W_mat is None:
            return []
        row = W_mat[idx]
        cols = row.indices
        vals = row.data
        pairs = sorted(zip(cols, vals), key=lambda x: -float(x[1]))[:top_n]
        out = []
        for col_i, weight in pairs:
            ptk = tickers[int(col_i)]
            out.append({
                "ticker": ptk,
                "weight": round(float(weight), 4),
                "fine_industry": fine_map.get(ptk, "Other"),
                "conglomerate_house": house_map.get(ptk, "INDEPENDENT"),
            })
        return out

    idx = t2i.get(clean_tk, -1)
    house = house_map.get(clean_tk, "INDEPENDENT")
    same_house = []
    if house and house != "INDEPENDENT":
        same_house = sorted([tk for tk, h in house_map.items() if h == house and tk != clean_tk])[:top_n]

    return {
        "ticker": clean_tk,
        "available": idx >= 0,
        "fine_industry": fine_map.get(clean_tk, "Other"),
        "market_cap_tier": cap_map.get(clean_tk, "MICRO_OTHER"),
        "conglomerate_house": house,
        "supply_chain_peers": _row_neighbors(res["W_text"], idx),
        "thematic_peers": _row_neighbors(res["W_theme"], idx),
        "same_house_peers": same_house,
    }


def _safe_query_all(conn: sqlite3.Connection, sql: str, params: Tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
    """Executes SQL SELECT safely returning list of dicts even if table is missing."""
    try:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def build_dashboard_payload(
    source: str = "auto",
    db_path: Optional[str] = None,
    include_live_quotes: bool = True,
    force_refresh: bool = False,
    include_cloud_runs: bool = True,
) -> Dict[str, Any]:
    """Assembles complete structured portfolio, trading, cognitive memory & ML telemetry JSON."""
    if db_path is None and not os.path.exists(config.DB_PATH):
        init_db()

    resolved_path, active_label, sync_meta = resolve_db_source(
        source=source, db_path=db_path, force_fetch=force_refresh
    )
    if not os.path.exists(resolved_path):
        init_db()

    conn = sqlite3.connect(resolved_path, timeout=15.0)
    conn.row_factory = sqlite3.Row

    acct_rows = _safe_query_all(conn, "SELECT * FROM portfolio_account WHERE id = 1;")
    account = acct_rows[0] if acct_rows else {
        "cash": float(INITIAL_CAPITAL_INR),
        "initial_capital": float(INITIAL_CAPITAL_INR),
        "currency": "INR",
        "liquid_fund_balance": 0.0,
        "total_interest_earned": 0.0,
        "total_tax_paid": 0.0,
        "fy_stcl_carryforward": 0.0,
        "current_fy": "FY2026-27",
        "updated_at": get_ist_now(),
    }

    positions = _safe_query_all(conn, "SELECT * FROM positions ORDER BY opened_at ASC;")
    trades = _safe_query_all(conn, "SELECT * FROM trade_log ORDER BY id DESC LIMIT 200;")
    nav_history = _safe_query_all(conn, "SELECT * FROM daily_nav_history ORDER BY trade_date ASC LIMIT 252;")
    post_mortems = _safe_query_all(conn, "SELECT * FROM trade_post_mortems ORDER BY id DESC LIMIT 120;")
    vetoes = _safe_query_all(conn, "SELECT * FROM veto_log ORDER BY id DESC LIMIT 100;")
    tax_rows = _safe_query_all(conn, "SELECT * FROM tax_ledger ORDER BY id DESC LIMIT 100;")
    snapshots = _safe_query_all(conn, "SELECT * FROM thesis_snapshots ORDER BY id DESC LIMIT 60;")
    sector_latest_rows = _safe_query_all(conn, "SELECT MAX(date) AS d FROM daily_sector_history;")
    sector_as_of = sector_latest_rows[0]["d"] if sector_latest_rows and sector_latest_rows[0].get("d") else None
    sector_history = (
        _safe_query_all(
            conn,
            "SELECT * FROM daily_sector_history WHERE date = ? ORDER BY rank_21d ASC, sector_symbol ASC;",
            (sector_as_of,),
        )
        if sector_as_of
        else []
    )

    # Agent Accuracy Scorecard across last 30 post-mortems (mirrors database.get_agent_scorecard)
    agents = ["TECHNICAL", "FUNDAMENTAL", "NEWS_MACRO", "BULL_BEAR_DEBATE", "RISK_COMMITTEE"]
    scorecard = {a: {"accurate": 0, "failed": 0, "accuracy_pct": 50.0} for a in agents}
    for pm in post_mortems[:30]:
        acc_ag = pm.get("accurate_agent")
        fld_ag = pm.get("failed_agent")
        if acc_ag in scorecard:
            scorecard[acc_ag]["accurate"] += 1
        if fld_ag in scorecard:
            scorecard[fld_ag]["failed"] += 1
    for a, d in scorecard.items():
        tot = d["accurate"] + d["failed"]
        if tot > 0:
            d["accuracy_pct"] = round((d["accurate"] / tot) * 100.0, 1)

    conn.close()

    snap_by_id = {int(s["id"]): s for s in snapshots if s.get("id") is not None}
    open_snap_by_ticker = {s["ticker"]: s for s in snapshots if s.get("status") == "OPEN"}

    held_tickers = [p["ticker"] for p in positions]
    live_feed = (
        _fetch_live_quotes(held_tickers, force_refresh=force_refresh)
        if include_live_quotes
        else {"quotes": {}, "hmm": None, "deterministic_regime": "UNKNOWN", "fetched_at_ist": get_ist_now()}
    )
    quotes = live_feed.get("quotes") or {}

    v3_res = load_v3_graph_resources()
    fine_map = (v3_res or {}).get("fine_industry", {})
    house_map = (v3_res or {}).get("conglomerate_house", {})

    enriched_positions: List[Dict[str, Any]] = []
    live_holdings_val = 0.0
    prev_holdings_val = 0.0
    cost_holdings_val = 0.0
    sector_totals: Dict[str, float] = {}

    now_utc_date = datetime.now(timezone.utc).date()
    for pos in positions:
        tk = pos["ticker"]
        qty = int(pos["qty"])
        avg_p = float(pos["avg_price"])
        sl = float(pos["stop_loss"])
        tp = float(pos["target_price"])
        qinfo = quotes.get(tk) or {}
        last_p = float(qinfo.get("price") or avg_p)
        prev_p = float(qinfo.get("prev_close") or avg_p)

        # For positions opened on the latest quote date, day baseline vs cost avoids phantom prior-day drift
        opened_str = str(pos.get("opened_at") or "")[:10]
        last_quote_dt = qinfo.get("last_date") or ""
        day_base = avg_p if (last_quote_dt and opened_str == last_quote_dt) else prev_p

        mkt_val = last_p * qty
        cost_val = avg_p * qty
        day_pnl = (last_p - day_base) * qty
        day_pct = ((last_p / day_base) - 1.0) * 100.0 if day_base > 0 else 0.0
        tot_pnl = (last_p - avg_p) * qty
        tot_pct = ((last_p / avg_p) - 1.0) * 100.0 if avg_p > 0 else 0.0

        dist_stop_pct = ((last_p - sl) / last_p) * 100.0 if last_p > 0 else 0.0
        dist_target_pct = ((tp - last_p) / last_p) * 100.0 if last_p > 0 else 0.0
        span = tp - sl
        range_prog = ((last_p - sl) / span) * 100.0 if span > 0 else 50.0

        days_held = 0
        try:
            d0 = datetime.fromisoformat(opened_str[:10]).date()
            days_held = max(0, (now_utc_date - d0).days)
        except Exception:
            pass

        live_holdings_val += mkt_val
        prev_holdings_val += day_base * qty
        cost_holdings_val += cost_val
        sec_lbl = pos.get("sector") or "Other"
        sector_totals[sec_lbl] = sector_totals.get(sec_lbl, 0.0) + mkt_val

        sid = pos.get("snapshot_id")
        snap = snap_by_id.get(int(sid)) if sid else open_snap_by_ticker.get(tk)
        enriched_positions.append({
            **pos,
            "last_price": round(last_p, 2),
            "prev_close": round(day_base, 2),
            "last_quote_date": last_quote_dt or None,
            "market_value": round(mkt_val, 2),
            "cost_value": round(cost_val, 2),
            "day_pnl": round(day_pnl, 2),
            "day_pct": round(day_pct, 2),
            "total_pnl": round(tot_pnl, 2),
            "total_pct": round(tot_pct, 2),
            "dist_to_stop_pct": round(dist_stop_pct, 2),
            "dist_to_target_pct": round(dist_target_pct, 2),
            "range_progress_pct": round(float(np.clip(range_prog, 0.0, 100.0)), 1),
            "days_held": days_held,
            "fine_industry": fine_map.get(tk, "Other"),
            "conglomerate_house": house_map.get(tk, "INDEPENDENT"),
            "has_thesis": snap is not None,
            "thesis": snap,
        })

    cash = float(account.get("cash") or 0.0)
    liquid_bal = float(account.get("liquid_fund_balance") or 0.0)
    init_cap = float(account.get("initial_capital") or INITIAL_CAPITAL_INR)
    live_nav = cash + liquid_bal + live_holdings_val
    prev_nav = cash + liquid_bal + prev_holdings_val

    day_pnl_total = live_nav - prev_nav
    day_ret_pct = ((live_nav / prev_nav) - 1.0) * 100.0 if prev_nav > 0 else 0.0
    tot_ret_inr = live_nav - init_cap
    tot_ret_pct = ((live_nav / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0
    unrealized_pnl = live_holdings_val - cost_holdings_val

    # Alpha, Beta, Sharpe & Max Drawdown from real NAV history (filter legacy 24000/22000 dummy rows)
    alpha_pct, excess_ret_pct, beta_val, sharpe_val, max_dd_pct = 0.0, 0.0, 1.0, 0.0, 0.0
    valid_nav_history = [
        r for r in nav_history
        if float(r.get("nifty50_close") or 0.0) > 0.0
        and not (abs(float(r.get("nifty50_close") or 0.0) - 24000.0) < 1e-6 and abs(float(r.get("nifty500_close") or 0.0) - 22000.0) < 1e-6)
    ]
    if len(valid_nav_history) >= 2:
        ndf = pd.DataFrame(valid_nav_history)
        ndf["port_ret"] = ndf["total_nav"].pct_change()
        ndf["nifty_ret"] = ndf["nifty50_close"].pct_change()
        clean = ndf.dropna()
        if len(clean) >= 2:
            daily_rf = 0.065 / 252.0
            ex = clean["port_ret"] - daily_rf
            sd = float(ex.std())
            if sd > 0:
                sharpe_val = round(float(ex.mean() / sd) * float(np.sqrt(252.0)), 2)
            var_n = float(np.var(clean["nifty_ret"]))
            if var_n > 0:
                beta_val = round(float(np.cov(clean["port_ret"], clean["nifty_ret"])[0][1] / var_n), 2)
            n_sessions = max(len(ndf) - 1, 1)
            period_rf = 0.065 * (n_sessions / 252.0)
            p_cum = (ndf["total_nav"].iloc[-1] / ndf["total_nav"].iloc[0]) - 1.0
            n_cum = (ndf["nifty50_close"].iloc[-1] / ndf["nifty50_close"].iloc[0]) - 1.0
            excess_ret_pct = round((p_cum - n_cum) * 100.0, 2)
            alpha_pct = round((p_cum - (period_rf + beta_val * (n_cum - period_rf))) * 100.0, 2)
        nav_s = ndf["total_nav"]
        rmax = nav_s.cummax()
        max_dd_pct = round(float(((nav_s - rmax) / rmax).min()) * 100.0, 2)

    # Normalized Base-100 equity curve for SVG visualization
    nav_series_norm: List[Dict[str, Any]] = []
    if valid_nav_history:
        b_nav = float(valid_nav_history[0].get("total_nav") or 1.0)
        b_n50 = float(valid_nav_history[0].get("nifty50_close") or 1.0)
        b_n500 = float(valid_nav_history[0].get("nifty500_close") or 1.0)
        for row in valid_nav_history:
            nav_series_norm.append({
                **row,
                "port_idx": round((float(row["total_nav"]) / b_nav) * 100.0, 2) if b_nav > 0 else 100.0,
                "nifty50_idx": round((float(row["nifty50_close"]) / b_n50) * 100.0, 2) if b_n50 > 0 else 100.0,
                "nifty500_idx": round((float(row["nifty500_close"]) / b_n500) * 100.0, 2) if b_n500 > 0 else 100.0,
            })

    # Sector allocation breakdown
    allocations = [
        {"label": sec, "value": round(val, 2), "pct": round((val / live_nav) * 100.0, 1) if live_nav > 0 else 0.0}
        for sec, val in sorted(sector_totals.items(), key=lambda x: -x[1])
    ]
    if cash + liquid_bal > 0:
        allocations.append({
            "label": "Cash & Liquid Fund",
            "value": round(cash + liquid_bal, 2),
            "pct": round(((cash + liquid_bal) / live_nav) * 100.0, 1) if live_nav > 0 else 0.0,
        })

    # Benchmarks snapshot
    n50_q = quotes.get(BENCHMARK_TICKER) or {}
    n500_q = quotes.get(BROAD_BENCHMARK_TICKER) or {}
    vix_q = quotes.get(VIX_TICKER) or {}
    latest_nav_row = nav_history[-1] if nav_history else {}
    benchmarks = {
        "nifty50": {
            "price": n50_q.get("price") or latest_nav_row.get("nifty50_close") or 0.0,
            "change_pct": n50_q.get("change_pct") or 0.0,
            "last_date": n50_q.get("last_date") or latest_nav_row.get("trade_date"),
        },
        "nifty500": {
            "price": n500_q.get("price") or latest_nav_row.get("nifty500_close") or 0.0,
            "change_pct": n500_q.get("change_pct") or 0.0,
            "last_date": n500_q.get("last_date") or latest_nav_row.get("trade_date"),
        },
        "india_vix": {
            "price": vix_q.get("price") or latest_nav_row.get("india_vix") or 0.0,
            "change_pct": vix_q.get("change_pct") or 0.0,
        },
        "deterministic_regime": live_feed.get("deterministic_regime") or "UNKNOWN",
        "hmm": live_feed.get("hmm"),
    }

    # Tax summary
    stcg_tax = sum(float(r.get("tax_deducted") or 0.0) for r in tax_rows if r.get("term_type") == "STCG")
    ltcg_tax = sum(float(r.get("tax_deducted") or 0.0) for r in tax_rows if r.get("term_type") == "LTCG")
    gross_realized = sum(float(r.get("gross_pnl") or 0.0) for r in tax_rows)
    tax_summary = {
        "trade_count": len(tax_rows),
        "gross_realized_pnl": round(gross_realized, 2),
        "stcg_tax_paid": round(stcg_tax, 2),
        "ltcg_tax_paid": round(ltcg_tax, 2),
        "total_tax_paid": round(stcg_tax + ltcg_tax, 2),
        "stcl_carryforward": round(float(account.get("fy_stcl_carryforward") or 0.0), 2),
        "current_fy": account.get("current_fy") or "FY2026-27",
    }

    return {
        "generated_at_ist": get_ist_now(),
        "source_meta": sync_meta,
        "summary": {
            "initial_capital": round(init_cap, 2),
            "live_nav": round(live_nav, 2),
            "cash": round(cash, 2),
            "liquid_fund_balance": round(liquid_bal, 2),
            "invested_value": round(live_holdings_val, 2),
            "cost_value": round(cost_holdings_val, 2),
            "day_pnl": round(day_pnl_total, 2),
            "day_return_pct": round(day_ret_pct, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "total_return_inr": round(tot_ret_inr, 2),
            "total_return_pct": round(tot_ret_pct, 2),
            "alpha_pct": alpha_pct,
            "excess_return_pct": excess_ret_pct,
            "beta": beta_val,
            "sharpe_ratio": sharpe_val,
            "max_drawdown_pct": max_dd_pct,
            "open_positions_count": len(enriched_positions),
            "total_trades_count": len(trades),
            "active_rules_count": sum(1 for pm in post_mortems if pm.get("is_active", 1) == 1),
            "vetoes_count": len(vetoes),
            "quotes_fetched_at": live_feed.get("fetched_at_ist"),
        },
        "benchmarks": benchmarks,
        "positions": enriched_positions,
        "allocations": allocations,
        "nav_history": nav_series_norm,
        "trades": trades,
        "tax_summary": tax_summary,
        "tax_ledger": tax_rows,
        "vetoes": vetoes,
        "post_mortems": post_mortems,
        "agent_scorecard": scorecard,
        "thesis_snapshots": snapshots,
        "sector_trends": {"as_of_date": sector_as_of, "rows": sector_history},
        "ml_model": _read_manifest(),
        "cloud_runs": _fetch_cloud_runs(force_refresh=force_refresh) if include_cloud_runs else [],
        "source_label": active_label,
    }


def _apply_cloud_db_to_local() -> Dict[str, Any]:
    """Safely updates local paper_portfolio_india.db from origin/main when requested by the user."""
    cloud_path, origin_sha = _get_origin_main_db(force_fetch=True)
    if not cloud_path or not os.path.exists(cloud_path):
        return {"ok": False, "error": "Could not fetch origin/main:paper_portfolio_india.db"}
    target = os.path.abspath(config.DB_PATH)
    for ext in ("-wal", "-shm"):
        p_wal = target + ext
        if os.path.exists(p_wal):
            try:
                os.remove(p_wal)
            except Exception:
                pass
    shutil.copy2(cloud_path, target)
    return {"ok": True, "synced_commit": origin_sha, "target": target}


class DashboardHandler(BaseHTTPRequestHandler):
    """Thread-safe HTTP request handler serving frontend assets and JSON endpoints."""

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: str) -> None:
        if not os.path.isfile(file_path):
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        mime, _ = mimetypes.guess_type(file_path)
        with open(file_path, "rb") as f:
            raw = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/dashboard":
            src = (qs.get("source") or ["auto"])[0]
            ref = (qs.get("refresh") or ["0"])[0] == "1"
            try:
                data = build_dashboard_payload(source=src, include_live_quotes=True, force_refresh=ref)
                self._send_json(data)
            except Exception as e:
                self._send_json({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/peers":
            tk = (qs.get("ticker") or ["HAL.NS"])[0]
            self._send_json(get_interstock_peers(tk))
            return

        if path == "/api/health":
            self._send_json({"status": "ok", "time_ist": get_ist_now()})
            return

        rel = "index.html" if path in ("/", "/index.html") else path.strip("/")
        safe_target = os.path.abspath(os.path.join(FRONTEND_DIR, rel))
        if not safe_target.startswith(os.path.abspath(FRONTEND_DIR)):
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        if not os.path.isfile(safe_target) and os.path.isfile(safe_target + ".html"):
            safe_target += ".html"
        self._send_file(safe_target)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/sync-cloud":
            try:
                res = _apply_cloud_db_to_local()
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")


def create_server(host: str = "127.0.0.1", port: int = 8050) -> ThreadingHTTPServer:
    """Instantiates the dashboard ThreadingHTTPServer cleanly."""
    return ThreadingHTTPServer((host, port), DashboardHandler)


def export_static_site(
    output_dir: str = DOCS_DIR,
    source: str = "local",
    include_live_quotes: bool = True,
    include_cloud_runs: bool = False,
) -> str:
    """Exports standalone dashboard HTML/CSS/JS + pre-built data.json snapshot into docs/."""
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(FRONTEND_DIR):
        if fname.endswith((".html", ".css", ".js")):
            src_p = os.path.join(FRONTEND_DIR, fname)
            if os.path.isfile(src_p):
                shutil.copy2(src_p, os.path.join(output_dir, fname))

    payload = build_dashboard_payload(
        source=source,
        include_live_quotes=include_live_quotes,
        force_refresh=False,
        include_cloud_runs=include_cloud_runs,
    )
    sample_tickers = list(dict.fromkeys([p["ticker"] for p in payload.get("positions", [])] + ["HAL.NS", "BEL.NS", "TCS.NS", "TATASTEEL.NS"]))
    payload["static_peers"] = {tk: get_interstock_peers(tk) for tk in sample_tickers}
    out_json = os.path.join(output_dir, "data.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, default=str, indent=2)
    logger.info(f"[Dashboard Export] Exported static monitoring bundle to {output_dir}")
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Indian Wealth Management Web Dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="HTTP port (default 8050)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab")
    parser.add_argument("--export-static", action="store_true", help="Generate static snapshot in docs/ and exit")
    parser.add_argument("--source", type=str, default="local", help="DB source for static export (local/cloud/auto)")
    args = parser.parse_args()

    if args.export_static:
        export_static_site(source=args.source, include_live_quotes=True, include_cloud_runs=True)
        return

    server = create_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    logger.info(f"[Dashboard] Serving live NSE portfolio monitor at {url}")
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("[Dashboard] Shutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
