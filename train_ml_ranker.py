"""train_ml_ranker.py — Offline Max-Scale Parallel ML Ranker & Cross-Stock Spillover Trainer.

Downloads the largest clean multi-sector Indian equity dataset online:
- All active NSE equities (~2,600+ EQ/BE stocks from NSE `EQUITY_L.csv` + `ind_niftytotalmarket_list.csv`)
- Full max available multi-decade OHLCV history (`period="max"`, aligned >= 2007-10-01)
- All 9 official NSE Sectoral Indices (^NSEBANK, ^CNXIT, ^CNXAUTO, ^CNXPHARMA, ^CNXFMCG,
  ^CNXMETAL, ^CNXENERGY, ^CNXINFRA, ^CNXREALTY) + Nifty 50 (^NSEI) + India VIX (^INDIAVIX)
- Cross-market global lead-lag factors (^IXIC Nasdaq, BZ=F Brent Crude, USDINR=X)

Engineers multi-stock sector peer spillover & rolling empirical covariance features across
all 28 CPU threads (`joblib.Parallel`), trains RTX 4060 CUDA (`XGBoost` + `CatBoost`) alongside
28-thread OpenMP (`LightGBM`) & scaled 4-state `GaussianHMM`, validates strict 20-day purged
out-of-sample gates, and exports CPU-safe `.joblib` artifacts to `models/`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import io
import json
import logging
import os
import shutil
import warnings
from typing import Any, Dict, List, Optional, Tuple

import joblib
from joblib import Parallel, delayed
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from hmmlearn.hmm import GaussianHMM
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
import xgboost as xgb
import yfinance as yf

from config import BENCHMARK_TICKER, VIX_TICKER
from data_tools import compute_atr, get_yf_session
from discovery_engine import load_nifty500_tickers
from ml_ranker import (
    BASE_FEATURE_COLUMNS,
    CATBOOST_FILENAME,
    CHAMP_AUX_FILENAME,
    FEATURE_COLUMNS,
    GLOBAL_FACTOR_TICKERS,
    V3_DOMAIN_GLOBAL_GROUPS,
    V3_GLOBAL_FACTOR_TICKERS,
    V3_NONRANK_GRAPH_FEATURES,
    V3_RANK_SOURCE_ADDITIONS,
    load_v3_graph_resources,
    HMM_FILENAME,
    LGBM_FILENAME,
    MANIFEST_FILENAME,
    MODELS_DIR,
    NSE_SECTOR_INDEX_TICKERS,
    PEER_INTERACTION_FEATURES,
    RANK_SOURCE_COLUMNS,
    REGIME_FEATURE_COLUMNS,
    XGB_FILENAME,
    _zscore_expert_output,
    add_cross_sectional_ranks,
    compute_auxiliary_factor_context,
    compute_benchmark_context_series,
    compute_ticker_feature_frame,
    map_industry_to_sector_group,
    reset_ml_cache,
)

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    _HAS_CATBOOST = True
except ImportError:
    CatBoostClassifier = None
    CatBoostRegressor = None
    _HAS_CATBOOST = False

warnings.filterwarnings("ignore", category=FutureWarning)
logger = logging.getLogger("wealth_agent_office.train_ml")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")

N_CORES = os.cpu_count() or 28
FEATURE_WORKERS = min(10, N_CORES)
NIFTY500_CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "ind_nifty500list.csv")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_PARQUET_PATH = os.path.join(DATA_DIR, "training_cache_nse_max.parquet")
FEATURES_PARQUET_PATH = os.path.join(DATA_DIR, "training_features_nse_max.parquet")
BENCH_PARQUET_PATH = os.path.join(DATA_DIR, "training_bench_nse_max.parquet")
MACRO_V3_PARQUET_PATH = os.path.join(DATA_DIR, "global_macro_factors_v3.parquet")
TOTAL_MARKET_CSV_PATH = os.path.join(DATA_DIR, "ind_niftytotalmarket_list.csv")
SECTOR_MAP_CSV_PATH = os.path.join(DATA_DIR, "nse_sector_map.csv")
TMP_BATCH_DIR = os.path.join(DATA_DIR, "_tmp_batches")

NSE_TOTAL_MARKET_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv"
NSE_EQUITY_L_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"


def fetch_full_nse_universe(universe_limit: Optional[int] = None) -> Tuple[List[str], Dict[str, str]]:
    """Fetches complete active NSE Equity list + official Nifty Total Market & Nifty 500 Industry tags."""
    known_sectors: Dict[str, str] = {}

    # 1. Seed from local Nifty 500 CSV
    for item in load_nifty500_tickers():
        known_sectors[item["ticker"]] = map_industry_to_sector_group(item.get("industry"))

    sess = requests.Session()
    sess.headers["User-Agent"] = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )

    # 2. Fetch official Nifty Total Market (750+ stocks with Industry tags)
    try:
        r_tm = sess.get(NSE_TOTAL_MARKET_URL, timeout=15)
        if r_tm.status_code == 200 and "Symbol" in r_tm.text:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(TOTAL_MARKET_CSV_PATH, "w", encoding="utf-8", newline="") as f:
                f.write(r_tm.text)
            df_tm = pd.read_csv(io.StringIO(r_tm.text))
            for _, row in df_tm.iterrows():
                sym = str(row["Symbol"]).strip()
                if sym:
                    known_sectors[f"{sym}.NS"] = map_industry_to_sector_group(str(row.get("Industry", "")))
            logger.info(f"[Universe] Loaded {len(df_tm)} Nifty Total Market stocks with official Industry labels.")
    except Exception as e:
        logger.warning(f"[Universe] Nifty Total Market fetch skipped ({e}).")
        if os.path.exists(TOTAL_MARKET_CSV_PATH):
            df_tm = pd.read_csv(TOTAL_MARKET_CSV_PATH)
            for _, row in df_tm.iterrows():
                sym = str(row["Symbol"]).strip()
                if sym:
                    known_sectors[f"{sym}.NS"] = map_industry_to_sector_group(str(row.get("Industry", "")))

    # 3. Fetch complete NSE active EQUITY_L universe (~2,600+ EQ/BE equities)
    equity_tickers: List[str] = list(known_sectors.keys())
    try:
        r_eq = sess.get(NSE_EQUITY_L_URL, timeout=15)
        if r_eq.status_code == 200 and "SYMBOL" in r_eq.text:
            df_eq = pd.read_csv(io.StringIO(r_eq.text))
            df_eq.columns = [c.strip() for c in df_eq.columns]
            active_eq = df_eq[df_eq["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
            for sym in active_eq["SYMBOL"].astype(str).str.strip():
                if sym and sym.isascii():
                    t_ns = f"{sym}.NS"
                    if t_ns not in equity_tickers:
                        equity_tickers.append(t_ns)
            logger.info(f"[Universe] Merged complete NSE EQUITY_L list -> {len(equity_tickers)} total active NSE equities.")
    except Exception as e:
        logger.warning(f"[Universe] NSE EQUITY_L fetch skipped ({e}); using {len(equity_tickers)} tickers.")

    if universe_limit:
        equity_tickers = equity_tickers[:universe_limit]

    return equity_tickers, known_sectors


def download_or_load_max_nse_panel(
    parquet_path: str = DEFAULT_PARQUET_PATH,
    refresh_data: bool = False,
    universe_limit: Optional[int] = None,
    min_start_date: str = "2007-10-01",
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Resumable max-history download of all NSE equities + 9 NSE Sector Indices + Global Factors."""
    equity_tickers, known_sectors = fetch_full_nse_universe(universe_limit=universe_limit)

    if not refresh_data and os.path.exists(parquet_path):
        logger.info(f"[Data] Loading cached max-history NSE panel from {parquet_path}...")
        panel = pd.read_parquet(parquet_path)
        panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
        logger.info(
            f"[Data] Loaded {len(panel):,} bars across {panel['ticker'].nunique()} symbols "
            f"({panel['date'].min().date()} -> {panel['date'].max().date()})."
        )
        return panel, known_sectors

    sector_idx_syms = list(dict.fromkeys(NSE_SECTOR_INDEX_TICKERS.values()))
    all_symbols = list(
        dict.fromkeys([BENCHMARK_TICKER, VIX_TICKER] + sector_idx_syms + GLOBAL_FACTOR_TICKERS + equity_tickers)
    )

    os.makedirs(TMP_BATCH_DIR, exist_ok=True)
    sess = get_yf_session()
    chunk_size = 60
    total_batches = (len(all_symbols) - 1) // chunk_size + 1
    logger.info(
        f"[Data] Downloading period='max' daily bars for {len(all_symbols):,} symbols "
        f"({len(equity_tickers):,} equities + {len(sector_idx_syms)} NSE Sector Indices + Global Factors) "
        f"in {total_batches} resumable batches..."
    )

    min_ts = pd.Timestamp(min_start_date)
    batch_files: List[str] = []

    for b_idx, start_i in enumerate(range(0, len(all_symbols), chunk_size)):
        batch_path = os.path.join(TMP_BATCH_DIR, f"batch_{b_idx:03d}.parquet")
        batch_files.append(batch_path)
        if not refresh_data and os.path.exists(batch_path):
            continue

        chunk = all_symbols[start_i : start_i + chunk_size]
        logger.info(f"[Data] Batch {b_idx + 1}/{total_batches} ({len(chunk)} symbols)...")

        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(
                    chunk,
                    period="max",
                    interval="1d",
                    auto_adjust=True,
                    group_by="ticker",
                    session=sess,
                    threads=True,
                    progress=False,
                )
                if raw is not None and not raw.empty:
                    break
            except Exception as e:
                logger.warning(f"[Data] Batch {b_idx + 1} attempt {attempt + 1} failed: {e}")

        if raw is None or raw.empty:
            continue

        batch_records: List[pd.DataFrame] = []
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            for sym in chunk:
                if sym not in lvl0:
                    continue
                sub = raw[sym].dropna(subset=["Close"]).copy()
                if sub.empty:
                    continue
                sub = sub.reset_index().rename(columns={"Date": "date", "index": "date"})
                dcol = "date" if "date" in sub.columns else sub.columns[0]
                sub = sub.rename(columns={dcol: "date"})
                keep = [c for c in ["date", "Open", "High", "Low", "Close", "Volume"] if c in sub.columns]
                sub = sub[keep].copy()
                sub["date"] = pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize()
                sub = sub[sub["date"] >= min_ts]
                if sub.empty:
                    continue
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    if col in sub.columns:
                        sub[col] = pd.to_numeric(sub[col], errors="coerce").astype("float32")
                sub["ticker"] = sym
                batch_records.append(sub)
        elif len(chunk) == 1:
            sub = raw.dropna(subset=["Close"]).copy().reset_index()
            dcol = "Date" if "Date" in sub.columns else sub.columns[0]
            sub = sub.rename(columns={dcol: "date"})
            keep = [c for c in ["date", "Open", "High", "Low", "Close", "Volume"] if c in sub.columns]
            sub = sub[keep].copy()
            sub["date"] = pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize()
            sub = sub[sub["date"] >= min_ts]
            if not sub.empty:
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    if col in sub.columns:
                        sub[col] = pd.to_numeric(sub[col], errors="coerce").astype("float32")
                sub["ticker"] = chunk[0]
                batch_records.append(sub)

        if batch_records:
            pd.concat(batch_records, ignore_index=True).to_parquet(batch_path, index=False)

    valid_batch_dfs = [pd.read_parquet(bp) for bp in batch_files if os.path.exists(bp)]
    if not valid_batch_dfs:
        raise RuntimeError("No historical OHLCV data downloaded across NSE batches.")

    panel = pd.concat(valid_batch_dfs, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    panel = panel.dropna(subset=["date", "Close"]).sort_values(["ticker", "date"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    panel.to_parquet(parquet_path, index=False)
    shutil.rmtree(TMP_BATCH_DIR, ignore_errors=True)
    logger.info(
        f"[Data] Saved {len(panel):,} bars across {panel['ticker'].nunique():,} symbols "
        f"({panel['date'].min().date()} -> {panel['date'].max().date()}) to {parquet_path}."
    )
    return panel, known_sectors


def assign_causal_sector_groups(
    raw_panel: pd.DataFrame,
    known_sectors: Dict[str, str],
    pre_oos_cutoff: str = "2024-06-20",
) -> Dict[str, str]:
    """Maps non-Total-Market NSE equities to their highest-correlated NSE Sector Index pre-OOS."""
    sector_map = dict(known_sectors)
    rev_idx_to_sector = {
        "^NSEBANK": "FINANCIALS",
        "^CNXIT": "IT",
        "^CNXAUTO": "AUTO",
        "^CNXPHARMA": "PHARMA_HEALTH",
        "^CNXFMCG": "FMCG",
        "^CNXMETAL": "METALS_CHEM",
        "^CNXENERGY": "ENERGY_POWER",
        "^CNXINFRA": "INFRA_CAPGOODS",
        "^CNXREALTY": "REALTY_TELECOM",
    }
    sec_idx_syms = list(rev_idx_to_sector.keys())
    sec_ret_cols: Dict[str, pd.Series] = {}
    for s_sym in sec_idx_syms:
        sdf = raw_panel[raw_panel["ticker"] == s_sym].sort_values("date")
        if len(sdf) >= 60:
            s = pd.Series(sdf["Close"].to_numpy(dtype=np.float64), index=pd.to_datetime(sdf["date"]))
            s = s[~s.index.duplicated(keep="last")].pct_change()
            sec_ret_cols[s_sym] = s

    if not sec_ret_cols:
        return sector_map

    sec_ret_df = pd.DataFrame(sec_ret_cols).loc[:pd.Timestamp(pre_oos_cutoff)]
    macro_and_idx = set([BENCHMARK_TICKER, VIX_TICKER] + sec_idx_syms + GLOBAL_FACTOR_TICKERS)
    unmapped = [
        t for t in raw_panel["ticker"].unique()
        if t not in macro_and_idx and t not in sector_map
    ]
    if unmapped:
        logger.info(f"[Sector Graph] Empirically clustering {len(unmapped)} unlisted-industry NSE equities via pre-OOS NSE Sector Index correlations...")
        sub_df = raw_panel[raw_panel["ticker"].isin(unmapped)][["date", "ticker", "Close"]].copy()
        for t, grp in sub_df.groupby("ticker", sort=False):
            grp = grp.sort_values("date")
            ts_cutoff = pd.Timestamp(pre_oos_cutoff)
            g_pre = grp[grp["date"] <= ts_cutoff]
            # For newer IPOs listed after cutoff, use only first 126 trading days as structural affinity
            g_use = g_pre if len(g_pre) >= 60 else grp.head(126)
            if len(g_use) < 30:
                sector_map[t] = "INFRA_CAPGOODS"
                continue
            r_s = pd.Series(g_use["Close"].to_numpy(dtype=np.float64), index=pd.to_datetime(g_use["date"]))
            r_s = r_s[~r_s.index.duplicated(keep="last")].pct_change().dropna()
            aligned = sec_ret_df.reindex(r_s.index).corrwith(r_s).dropna()
            if not aligned.empty:
                best_idx = str(aligned.idxmax())
                sector_map[t] = rev_idx_to_sector.get(best_idx, "INFRA_CAPGOODS")
            else:
                sector_map[t] = "INFRA_CAPGOODS"

    # Persist lightweight sector lookup so live single-ticker scoring shares exact clusters
    try:
        rows_out = [{"ticker": k, "sector_group": v} for k, v in sorted(sector_map.items())]
        pd.DataFrame(rows_out).to_csv(SECTOR_MAP_CSV_PATH, index=False)
        logger.info(f"[Sector Graph] Saved {len(rows_out):,} ticker->sector_group mappings to {SECTOR_MAP_CSV_PATH}.")
    except Exception as e:
        logger.debug(f"[Sector Graph] CSV export skipped: {e}")

    return sector_map


def _label_single_ticker_triple_barrier(
    df_ticker: pd.DataFrame,
    nifty_close: pd.Series,
    horizon_days: int = 20,
    atr_mult: float = 2.5,
) -> pd.DataFrame:
    """Vectorized Triple-Barrier labeling (+2.5x ATR / -2.5x ATR / 20d Nifty Excess Return)."""
    if len(df_ticker) < 63 + horizon_days:
        return pd.DataFrame()

    df = df_ticker.sort_index()
    close = df["Close"].to_numpy(dtype=np.float64)
    high = df["High"].to_numpy(dtype=np.float64)
    low = df["Low"].to_numpy(dtype=np.float64)
    atr_arr = compute_atr(df, period=14).fillna(df["Close"] * 0.02).to_numpy(dtype=np.float64)
    nifty_arr = nifty_close.reindex(df.index, method="ffill").to_numpy(dtype=np.float64)

    n = len(df)
    valid_n = n - horizon_days
    if valid_n <= 0:
        return pd.DataFrame()

    h_win = np.lib.stride_tricks.sliding_window_view(high[1:], horizon_days)[:valid_n]
    l_win = np.lib.stride_tricks.sliding_window_view(low[1:], horizon_days)[:valid_n]

    p0 = close[:valid_n]
    a0 = atr_arr[:valid_n]
    upper_barrier = p0 + atr_mult * a0
    lower_barrier = p0 - atr_mult * a0

    up_hits = h_win >= upper_barrier[:, None]
    dn_hits = l_win <= lower_barrier[:, None]

    any_up = up_hits.any(axis=1)
    any_dn = dn_hits.any(axis=1)
    first_up = np.where(any_up, np.argmax(up_hits, axis=1), horizon_days + 10)
    first_dn = np.where(any_dn, np.argmax(dn_hits, axis=1), horizon_days + 10)

    fwd_stock_ret = (close[horizon_days : horizon_days + valid_n] / np.where(p0 > 0, p0, np.nan)) - 1.0
    n0 = nifty_arr[:valid_n]
    n1 = nifty_arr[horizon_days : horizon_days + valid_n]
    fwd_nifty_ret = (n1 / np.where(n0 > 0, n0, np.nan)) - 1.0
    fwd_excess_ret = fwd_stock_ret - fwd_nifty_ret

    vertical_win = (fwd_excess_ret > 0.0).astype(np.int32)
    target = np.where(
        first_up < first_dn,
        1,
        np.where(first_dn < horizon_days + 10, 0, vertical_win),
    )

    out = pd.DataFrame(
        {
            "date": df.index[:valid_n],
            "target": target.astype(np.int32),
            "fwd_excess_ret_20d": fwd_excess_ret.astype(np.float32),
        }
    )
    valid_mask = (
        np.isfinite(p0)
        & (p0 > 5.0)
        & np.isfinite(a0)
        & (a0 > 0.0)
        & np.isfinite(fwd_excess_ret)
        & (np.abs(fwd_excess_ret) <= 3.0)
    )
    return out.loc[valid_mask].copy()


def _process_single_ticker_task(
    ticker: str,
    df_sub: pd.DataFrame,
    bench_ctx: pd.DataFrame,
    nifty_close: pd.Series,
    sector_group: str,
    aux_ctx: Dict[str, Dict[str, pd.DataFrame]],
    horizon_days: int,
    min_turnover_log: float,
) -> Optional[pd.DataFrame]:
    """Worker unit for parallel feature, cross-market coupling, and triple-barrier extraction."""
    try:
        df = df_sub.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df = df.set_index("date").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        if len(df) < 63 + horizon_days:
            return None

        feat_df = compute_ticker_feature_frame(
            ticker=ticker,
            df_ticker=df,
            nifty_close=nifty_close,
            bench_ctx=bench_ctx,
            sector_group=sector_group,
            aux_ctx=aux_ctx,
            latest_only=False,
        )
        if feat_df.empty:
            return None

        # Filter illiquid penny-stock/zero-volume bars while keeping full mid/small/large history
        feat_df = feat_df[feat_df["turnover_log"] >= min_turnover_log].copy()
        if feat_df.empty:
            return None

        lbl_df = _label_single_ticker_triple_barrier(
            df_ticker=df,
            nifty_close=nifty_close,
            horizon_days=horizon_days,
            atr_mult=2.5,
        )
        if lbl_df.empty:
            return None

        merged = feat_df.reset_index(drop=True).merge(lbl_df.reset_index(drop=True), on="date", how="inner")
        if merged.empty:
            return None

        # Multi-horizon 5d & 10d Nifty excess return targets for CHAMP_A training
        close_s = df["Close"].astype(np.float64).to_numpy()
        bm_s = nifty_close.reindex(df.index, method="ffill").to_numpy(dtype=np.float64)
        m_len = len(df)
        fwd5 = np.full(m_len, np.nan, dtype=np.float64)
        fwd10 = np.full(m_len, np.nan, dtype=np.float64)
        if m_len > 5:
            s5 = (close_s[5:] / np.where(close_s[:-5] > 0.0, close_s[:-5], np.nan)) - 1.0
            n5 = (bm_s[5:] / np.where(bm_s[:-5] > 0.0, bm_s[:-5], np.nan)) - 1.0
            fwd5[:-5] = s5 - n5
        if m_len > 10:
            s10 = (close_s[10:] / np.where(close_s[:-10] > 0.0, close_s[:-10], np.nan)) - 1.0
            n10 = (bm_s[10:] / np.where(bm_s[:-10] > 0.0, bm_s[:-10], np.nan)) - 1.0
            fwd10[:-10] = s10 - n10

        mh_df = pd.DataFrame({"date": df.index, "fwd_excess_ret_5d": fwd5, "fwd_excess_ret_10d": fwd10})
        merged = merged.merge(mh_df, on="date", how="inner").dropna(subset=["fwd_excess_ret_5d", "fwd_excess_ret_10d", "fwd_excess_ret_20d"])
        if merged.empty:
            return None
        merged["fwd_excess_ret_5d"] = merged["fwd_excess_ret_5d"].astype("float32")
        merged["fwd_excess_ret_10d"] = merged["fwd_excess_ret_10d"].astype("float32")
        return merged
    except Exception as e:
        logger.debug(f"[Features] Ticker {ticker} skipped: {e}")
        return None


def build_training_panel(
    raw_panel: pd.DataFrame,
    sector_map: Dict[str, str],
    horizon_days: int = 20,
    min_turnover_inr: float = 1e7,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Builds parallel float32 feature+cross-stock spillover+label panel and benchmark regime DataFrame."""
    bm_df = raw_panel[raw_panel["ticker"] == BENCHMARK_TICKER].dropna(subset=["Close"]).sort_values("date")
    if bm_df.empty:
        raise RuntimeError(f"Benchmark {BENCHMARK_TICKER} missing from OHLCV cache.")
    nifty_close = pd.Series(bm_df["Close"].to_numpy(dtype=np.float64), index=pd.to_datetime(bm_df["date"]))
    nifty_close = nifty_close[~nifty_close.index.duplicated(keep="last")].sort_index()

    vix_df = raw_panel[raw_panel["ticker"] == VIX_TICKER].dropna(subset=["Close"]).sort_values("date")
    vix_close = (
        pd.Series(vix_df["Close"].to_numpy(dtype=np.float64), index=pd.to_datetime(vix_df["date"]))
        if not vix_df.empty
        else None
    )

    sector_idx_syms = list(dict.fromkeys(NSE_SECTOR_INDEX_TICKERS.values()))
    sec_series_map: Dict[str, pd.Series] = {}
    for s_sym in sector_idx_syms:
        sdf = raw_panel[raw_panel["ticker"] == s_sym].dropna(subset=["Close"]).sort_values("date")
        if not sdf.empty:
            sec_series_map[s_sym] = pd.Series(sdf["Close"].to_numpy(dtype=np.float64), index=pd.to_datetime(sdf["date"]))

    glob_series_map: Dict[str, pd.Series] = {}
    for g_sym in GLOBAL_FACTOR_TICKERS:
        gdf = raw_panel[raw_panel["ticker"] == g_sym].dropna(subset=["Close"]).sort_values("date")
        if not gdf.empty:
            glob_series_map[g_sym] = pd.Series(gdf["Close"].to_numpy(dtype=np.float64), index=pd.to_datetime(gdf["date"]))

    bench_ctx = compute_benchmark_context_series(nifty_close, vix_close=vix_close)
    aux_ctx = compute_auxiliary_factor_context(sec_series_map, glob_series_map)

    exclude_syms = set([BENCHMARK_TICKER, VIX_TICKER] + sector_idx_syms + GLOBAL_FACTOR_TICKERS)
    equity_df = raw_panel[~raw_panel["ticker"].isin(exclude_syms)]
    ticker_slices = [
        (t, grp[["date", "Open", "High", "Low", "Close", "Volume"]].copy())
        for t, grp in equity_df.groupby("ticker", sort=False)
        if len(grp) >= 63 + horizon_days
    ]

    min_tlog = float(np.log1p(max(0.0, min_turnover_inr)))
    logger.info(
        f"[Features] Computing 83-feature V2 microstructure, VCP & factor-coupling features across "
        f"{len(ticker_slices):,} stocks using {FEATURE_WORKERS} worker processes..."
    )
    results = Parallel(n_jobs=FEATURE_WORKERS, backend="loky", batch_size=24)(
        delayed(_process_single_ticker_task)(
            t,
            grp,
            bench_ctx,
            nifty_close,
            sector_map.get(t, "INFRA_CAPGOODS"),
            aux_ctx,
            horizon_days,
            min_tlog,
        )
        for t, grp in ticker_slices
    )
    valid_parts = [r for r in results if r is not None and not r.empty]
    if not valid_parts:
        raise RuntimeError("Feature engineering produced 0 valid rows.")

    del ticker_slices, results
    gc.collect()

    full_panel = pd.concat(valid_parts, ignore_index=True)
    del valid_parts
    gc.collect()

    full_panel["date"] = pd.to_datetime(full_panel["date"]).dt.tz_localize(None).dt.normalize()

    logger.info(f"[Peer Graph] Computing V2 cross-stock spillover, liquid-leader diffusion & ranks across {len(full_panel):,} rows...")
    full_panel = add_cross_sectional_ranks(full_panel)

    # Filter sparse calendar holidays where fewer than 25 liquid stocks traded
    date_counts = full_panel.groupby("date")["date"].transform("count")
    full_panel = full_panel[date_counts >= 25].sort_values(["date", "ticker"]).reset_index(drop=True)

    # Leave-one-out within-sector forward residual targets (5d & 10d) + Nifty500 indicator
    sg = full_panel.groupby(["date", "sector_group"], sort=False)
    cnt_sec = sg["fwd_excess_ret_10d"].transform("count").to_numpy(dtype=np.float64)
    has_peers = cnt_sec >= 3.0
    for hor in (5, 10):
        f_arr = full_panel[f"fwd_excess_ret_{hor}d"].to_numpy(dtype=np.float64)
        s_arr = sg[f"fwd_excess_ret_{hor}d"].transform("sum").to_numpy(dtype=np.float64)
        sec_mean = np.where(has_peers, (s_arr - f_arr) / np.maximum(cnt_sec - 1.0, 1.0), 0.0)
        full_panel[f"fwd_sec_neut_{hor}d"] = (f_arr - sec_mean).astype("float32")

    denom_vol = np.clip(full_panel["volatility_21d"].to_numpy(dtype=np.float64) * np.sqrt(20.0), 0.04, 0.50)
    full_panel["fwd_risk_adj_20d"] = (full_panel["fwd_excess_ret_20d"].to_numpy(dtype=np.float64) / denom_vol).clip(-8.0, 8.0).astype("float32")

    n500_set = {item["ticker"] for item in load_nifty500_tickers()}
    full_panel["is_nifty500"] = full_panel["ticker"].isin(n500_set).astype("int8")

    for col in FEATURE_COLUMNS:
        full_panel[col] = full_panel[col].astype("float32")
    full_panel["target"] = full_panel["target"].astype("int32")
    for tc in ("fwd_excess_ret_20d", "fwd_excess_ret_10d", "fwd_excess_ret_5d", "fwd_sec_neut_10d", "fwd_sec_neut_5d", "fwd_risk_adj_20d"):
        full_panel[tc] = full_panel[tc].astype("float32")

    logger.info(
        f"[Features] Built complete V2 cross-stock panel: {len(full_panel):,} rows | "
        f"{full_panel['ticker'].nunique():,} stocks ({full_panel['date'].min().date()} -> {full_panel['date'].max().date()}) | "
        f"Features: {len(FEATURE_COLUMNS)} | Positive Rate: {full_panel['target'].mean():.2%}"
    )
    return full_panel, bench_ctx


def _zscore_by_date(df: pd.DataFrame, col: str, clip_val: float = 3.5) -> np.ndarray:
    """Computes cross-sectional z-score per date cleanly for regression training."""
    s = df[col].astype(np.float64)
    g = s.groupby(df["date"])
    m = g.transform("mean")
    sd = g.transform("std").replace(0.0, np.nan).fillna(1.0)
    return ((s - m) / sd).clip(-clip_val, clip_val).fillna(0.0).to_numpy(dtype=np.float32)


def _train_xgb_rmse_gpu(
    X_fit_f32: np.ndarray,
    y_fit: np.ndarray,
    X_es_f32: np.ndarray,
    y_es: np.ndarray,
    label: str = "sec10",
) -> xgb.XGBRegressor:
    """Trains RMSE + Heavy-L2 XGBoost on RTX 4060 CUDA and resets device='cpu' for headless CI."""
    min_cw = max(500, min(3000, len(X_fit_f32) // 800))
    xgb_kwargs = dict(
        objective="reg:squarederror",
        n_estimators=2400,
        learning_rate=0.02,
        max_depth=5,
        subsample=0.65,
        colsample_bytree=0.25,
        colsample_bynode=0.50,
        min_child_weight=min_cw,
        reg_alpha=20.0,
        reg_lambda=250.0,
        max_bin=128,
        tree_method="hist",
        n_jobs=N_CORES,
        eval_metric="rmse",
        early_stopping_rounds=100,
        random_state=42,
    )
    try:
        xgb_model = xgb.XGBRegressor(device="cuda", **xgb_kwargs)
        xgb_model.fit(X_fit_f32, y_fit, eval_set=[(X_es_f32, y_es)], verbose=False)
        logger.info(f"[XGBoost-{label}] Trained on RTX 4060 CUDA (best_iteration={xgb_model.best_iteration}).")
    except Exception as e:
        logger.warning(f"[XGBoost-{label}] CUDA unavailable ({e}); falling back to CPU histogram training.")
        xgb_model = xgb.XGBRegressor(device="cpu", **xgb_kwargs)
        xgb_model.fit(X_fit_f32, y_fit, eval_set=[(X_es_f32, y_es)], verbose=False)

    xgb_model.set_params(device="cpu")
    return xgb_model


def _train_catboost_rmse_gpu(
    X_fit_f32: np.ndarray,
    y_fit: np.ndarray,
    X_es_f32: np.ndarray,
    y_es: np.ndarray,
    label: str = "sec5",
) -> Optional[Any]:
    """Trains stochastic Bernoulli RMSE CatBoost oblivious trees on RTX 4060 GPU (with CPU fallback)."""
    if not _HAS_CATBOOST or CatBoostRegressor is None:
        return None
    cb_kwargs = dict(
        loss_function="RMSE",
        eval_metric="RMSE",
        iterations=2200,
        learning_rate=0.025,
        depth=6,
        l2_leaf_reg=120.0,
        bootstrap_type="Bernoulli",
        subsample=0.60,
        random_strength=3.0,
        random_seed=42,
        early_stopping_rounds=100,
        allow_writing_files=False,
        verbose=False,
    )
    try:
        cb_model = CatBoostRegressor(task_type="GPU", **cb_kwargs)
        cb_model.fit(X_fit_f32, y_fit, eval_set=(X_es_f32, y_es), use_best_model=True)
        logger.info(f"[CatBoost-{label}] Trained on RTX 4060 GPU (best_iteration={cb_model.get_best_iteration()}).")
        return cb_model
    except Exception as e:
        logger.warning(f"[CatBoost-{label}] GPU unavailable ({e}); falling back to CPU training.")
        cb_model = CatBoostRegressor(task_type="CPU", thread_count=N_CORES, **cb_kwargs)
        cb_model.fit(X_fit_f32, y_fit, eval_set=(X_es_f32, y_es), use_best_model=True)
        return cb_model


def _train_lgbm_rmse_cpu(
    X_fit_f32: pd.DataFrame,
    y_fit: np.ndarray,
    X_es_f32: pd.DataFrame,
    y_es: np.ndarray,
) -> lgb.LGBMRegressor:
    """Trains Heavy-L2 ColSub LightGBM RMSE across CPU threads (OpenMP)."""
    min_cs = max(500, min(3000, len(X_fit_f32) // 800))
    lgbm_model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=2400,
        learning_rate=0.02,
        max_depth=5,
        num_leaves=24,
        subsample=0.65,
        subsample_freq=1,
        colsample_bytree=0.25,
        min_child_samples=min_cs,
        reg_alpha=20.0,
        reg_lambda=250.0,
        n_jobs=-1,
        force_col_wise=True,
        random_state=42,
        verbose=-1,
    )
    lgbm_model.fit(
        X_fit_f32,
        y_fit,
        eval_set=[(X_es_f32, y_es)],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    logger.info(f"[LightGBM-sec10] Trained on {N_CORES} CPU threads (best_iteration={lgbm_model.best_iteration_}).")
    return lgbm_model


def _train_hmm_regime(
    bench_ctx: pd.DataFrame,
    train_cutoff: pd.Timestamp,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Trains scaled 4-state Gaussian HMM strictly up to train_cutoff and maps states deterministically."""
    reg_df = bench_ctx.loc[bench_ctx.index <= train_cutoff, REGIME_FEATURE_COLUMNS].dropna()
    X_raw = reg_df.astype("float64").to_numpy()
    scaler = StandardScaler()
    X_reg = scaler.fit_transform(X_raw)

    best_model: Optional[GaussianHMM] = None
    best_score = -np.inf
    for seed in range(5):
        hmm = GaussianHMM(n_components=4, covariance_type="full", n_iter=300, tol=1e-3, random_state=seed)
        hmm.fit(X_reg)
        score = hmm.score(X_reg)
        if score > best_score:
            best_score = score
            best_model = hmm

    assert best_model is not None
    states = best_model.predict(X_reg)
    state_scores: List[Tuple[int, float]] = []
    for s_id in range(4):
        mask = states == s_id
        if np.any(mask):
            mean_ret = float(reg_df.iloc[mask]["nifty_ret_21d"].mean())
            mean_vix = float(reg_df.iloc[mask]["india_vix"].mean())
            score_val = mean_ret - (0.002 * max(0.0, mean_vix - 15.0))
        else:
            score_val = 0.0
        state_scores.append((s_id, score_val))

    state_scores.sort(key=lambda x: x[1])
    ordered_labels = [
        "BEAR_RISK_OFF",
        "CHOPPY_RANGE",
        "EARLY_RECOVERY_PIVOT",
        "BULL_STAGE2",
    ]
    state_map = {str(s_id): ordered_labels[idx] for idx, (s_id, _) in enumerate(state_scores)}
    logger.info(f"[HMM Regime] Converged (logL={best_score:.1f}, rows={len(X_reg):,}) | State map: {state_map}")
    return {"scaler": scaler, "hmm": best_model}, state_map


def _compute_daily_rank_ic(
    val_meta: pd.DataFrame,
    scores: np.ndarray,
) -> Tuple[float, float]:
    """Computes mean daily cross-sectional Spearman Rank IC and annualized ICIR."""
    eval_df = val_meta[["date", "fwd_excess_ret_20d"]].copy()
    eval_df["pred"] = np.asarray(scores, dtype=np.float64)

    ics: List[float] = []
    for _, grp in eval_df.groupby("date", sort=False):
        if len(grp) < 20 or grp["pred"].nunique() < 2 or grp["fwd_excess_ret_20d"].nunique() < 2:
            continue
        rho, _ = spearmanr(grp["pred"], grp["fwd_excess_ret_20d"])
        if np.isfinite(rho):
            ics.append(float(rho))

    if not ics:
        return 0.0, 0.0
    mean_ic = float(np.mean(ics))
    std_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    icir = (mean_ic / std_ic * np.sqrt(252.0)) if std_ic > 1e-9 else 0.0
    return round(mean_ic, 5), round(icir, 3)


def _compute_decile_spread(
    val_meta: pd.DataFrame,
    scores: np.ndarray,
) -> Dict[str, float]:
    """Computes top-decile vs bottom-decile 20d excess return and win rate."""
    eval_df = val_meta[["date", "target", "fwd_excess_ret_20d"]].copy()
    eval_df["pred"] = np.asarray(scores, dtype=np.float64)

    top_rets: List[float] = []
    bot_rets: List[float] = []
    top_wins: List[float] = []

    for _, grp in eval_df.groupby("date", sort=False):
        if len(grp) < 30:
            continue
        ranks = grp["pred"].rank(pct=True)
        top_grp = grp[ranks >= 0.90]
        bot_grp = grp[ranks <= 0.10]
        if not top_grp.empty and not bot_grp.empty:
            top_rets.append(float(top_grp["fwd_excess_ret_20d"].mean()))
            bot_rets.append(float(bot_grp["fwd_excess_ret_20d"].mean()))
            top_wins.append(float(top_grp["target"].mean()))

    top_ret = float(np.mean(top_rets)) if top_rets else 0.0
    bot_ret = float(np.mean(bot_rets)) if bot_rets else 0.0
    top_wr = float(np.mean(top_wins)) if top_wins else 0.5
    return {
        "top_decile_excess_ret": round(top_ret, 5),
        "bottom_decile_excess_ret": round(bot_ret, 5),
        "decile_spread": round(top_ret - bot_ret, 5),
        "top_decile_win_rate": round(top_wr, 4),
    }


def _log_top_feature_importances(
    trained_lgbm: lgb.LGBMClassifier,
    trained_xgb: xgb.XGBClassifier,
    trained_cat: Optional[Any],
    feature_names: List[str],
    top_k: int = 12,
) -> Dict[str, float]:
    """Aggregates normalized feature importance across models to inspect sector & cross-stock effects."""
    def _norm(arr: np.ndarray) -> np.ndarray:
        s = float(np.sum(arr))
        return (arr / s) if s > 0 else arr

    parts = [
        _norm(np.asarray(trained_lgbm.feature_importances_, dtype=np.float64)),
        _norm(np.asarray(trained_xgb.feature_importances_, dtype=np.float64)),
    ]
    if trained_cat is not None:
        parts.append(_norm(np.asarray(trained_cat.get_feature_importance(), dtype=np.float64)))

    avg_imp = np.mean(parts, axis=0)
    pairs = sorted(zip(feature_names, avg_imp), key=lambda x: x[1], reverse=True)
    logger.info(" Top Cross-Stock & Technical Drivers (Normalized Ensemble Gain Importance):")
    for rank_i, (fname, val) in enumerate(pairs[:top_k], 1):
        if fname in V3_NONRANK_GRAPH_FEATURES or fname in {f"rank_{c}" for c in V3_RANK_SOURCE_ADDITIONS}:
            tag = "[V3_GRAPH]"
        elif (
            fname in PEER_INTERACTION_FEATURES
            or "sector" in fname
            or "nifty" in fname
            or "global" in fname
            or "idio" in fname
            or "corr" in fname
            or "beta" in fname
        ):
            tag = "[PEER/SPILLOVER]"
        else:
            tag = "[STOCK/TECH]"
        logger.info(f"   #{rank_i:02d} {fname:28s}: {val*100:5.2f}%  {tag}")
    return {k: round(float(v), 5) for k, v in pairs[:15]}


def download_or_load_global_macro_v3(
    macro_path: str = MACRO_V3_PARQUET_PATH,
    refresh_data: bool = False,
) -> pd.DataFrame:
    """Loads or fetches domain-separated global ADRs, Tech/Semis, Commodities, Rates & ^NSMIDCP."""
    req_tickers = list(dict.fromkeys(V3_GLOBAL_FACTOR_TICKERS + ["NIFTY_FIN_SERVICE.NS", "^CNXPSUBANK", "^CNXPSE", "^CNXCONSUM", "^CNXMNC"]))
    if not refresh_data and os.path.exists(macro_path):
        df = pd.read_parquet(macro_path)
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        return df

    logger.info(f"[V3 Macro] Downloading {len(req_tickers)} global/domestic cross-asset series...")
    sess = get_yf_session()
    raw = yf.download(req_tickers, period="max", interval="1d", group_by="ticker", session=sess, threads=True, progress=False)
    frames = []
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        for sym in req_tickers:
            if sym not in lvl0:
                continue
            sub = raw[sym][["Close"]].dropna().copy()
            if sub.empty:
                continue
            idx = pd.to_datetime(sub.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            sub["date"] = idx.normalize()
            sub["ticker"] = sym
            frames.append(sub[["date", "ticker", "Close"]].drop_duplicates(subset=["date"]))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "ticker", "Close"])
    if not out.empty:
        os.makedirs(os.path.dirname(macro_path), exist_ok=True)
        out.to_parquet(macro_path, index=False)
    return out


def add_v3_interstock_training_features(
    panel_df: pd.DataFrame,
    raw_ohlcv_df: pd.DataFrame,
    macro_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Computes Multi-Layer V3 Inter-Stock Causal Graph features across the training panel cleanly."""
    from scipy import sparse

    out = panel_df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    res = load_v3_graph_resources()

    raw = raw_ohlcv_df[["date", "ticker", "Close", "Volume"]].copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None).dt.normalize()
    bm = raw[raw["ticker"] == BENCHMARK_TICKER].dropna(subset=["Close"]).sort_values("date")
    all_dates = pd.DatetimeIndex(np.sort(np.union1d(bm["date"].unique(), out["date"].unique())))
    T = len(all_dates)
    tickers = sorted(out["ticker"].unique().tolist())
    N = len(tickers)
    t2i = {t: idx for idx, t in enumerate(tickers)}
    d2i = {d: idx for idx, d in enumerate(all_dates)}
    logger.info(f"[V3 Graph] Aligning T={T:,} days x N={N:,} stocks for causal inter-stock graph build...")

    if res is not None:
        stat_t2i = res["ticker_to_idx"]
        idx_map = np.array([stat_t2i.get(t, -1) for t in tickers], dtype=np.int32)
        valid_stat = idx_map >= 0

        def _remap(W_src):
            if np.all(valid_stat):
                return W_src[idx_map][:, idx_map].tocsr()
            W_dense = np.zeros((N, N), dtype=np.float32)
            vp = np.flatnonzero(valid_stat)
            if len(vp) > 0:
                W_dense[np.ix_(vp, vp)] = W_src[idx_map[vp]][:, idx_map[vp]].toarray()
            return sparse.csr_matrix(W_dense)

        W_text = _remap(res["W_text"])
        W_text2 = _remap(res["W_text2"])
        W_theme = _remap(res["W_theme"])
        fine_map = res["fine_industry"]
        cap_map = res["market_cap_tier"]
        house_map = res["conglomerate_house"]
    else:
        W_text = W_text2 = W_theme = sparse.csr_matrix((N, N), dtype=np.float32)
        fine_map, cap_map, house_map = {}, {}, {}

    eq_raw = raw[raw["ticker"].isin(t2i) & raw["date"].isin(d2i)].copy()
    eq_raw["ti"] = eq_raw["ticker"].map(t2i).astype(np.int32)
    eq_raw["di"] = eq_raw["date"].map(d2i).astype(np.int32)
    C = np.full((T, N), np.nan, dtype=np.float32)
    V = np.zeros((T, N), dtype=np.float32)
    di_a, ti_a = eq_raw["di"].to_numpy(), eq_raw["ti"].to_numpy()
    C[di_a, ti_a] = eq_raw["Close"].to_numpy(dtype=np.float32)
    V[di_a, ti_a] = np.where(np.isfinite(eq_raw["Volume"].to_numpy(dtype=np.float32)), eq_raw["Volume"].to_numpy(dtype=np.float32), 0.0)
    del eq_raw, raw

    act = np.isfinite(C) & (C > 0.0)
    C_ff = pd.DataFrame(C).ffill(limit=1)
    R1 = ((C_ff / C_ff.shift(1).replace(0.0, np.nan)) - 1.0).clip(-0.35, 0.35).to_numpy(dtype=np.float32)
    R3 = ((C_ff / C_ff.shift(3).replace(0.0, np.nan)) - 1.0).clip(-0.6, 0.6).to_numpy(dtype=np.float32)
    R5 = ((C_ff / C_ff.shift(5).replace(0.0, np.nan)) - 1.0).clip(-0.8, 1.5).to_numpy(dtype=np.float32)
    R21 = ((C_ff / C_ff.shift(20).replace(0.0, np.nan)) - 1.0).clip(-0.9, 3.0).to_numpy(dtype=np.float32)
    del C_ff
    act_r1 = act & np.isfinite(R1)
    act_r5 = act & np.isfinite(R5)
    act_r21 = act & np.isfinite(R21)

    vol_sma20 = pd.DataFrame(np.where(act, V, np.nan)).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        VR20 = np.where(act & (vol_sma20 > 0), np.clip(V / vol_sma20, 0.0, 10.0), 1.0).astype(np.float32)
    tv20 = pd.DataFrame(np.where(act, C * V, np.nan)).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    BEL = act & (tv20 >= 5e7)
    LEAD_BEL = act & (tv20 >= 2e8)
    del vol_sma20, tv20, C, V

    bm_c = bm.drop_duplicates("date").set_index("date")["Close"].reindex(all_dates, method="ffill").bfill().to_numpy(dtype=np.float64)
    r_bm = np.zeros(T, dtype=np.float64)
    r_bm[1:] = (bm_c[1:] / np.where(bm_c[:-1] > 0, bm_c[:-1], np.nan)) - 1.0
    r_bm = np.where(np.isfinite(r_bm), r_bm, 0.0)
    r_bm3 = pd.Series(bm_c).pct_change(3).fillna(0.0).to_numpy(dtype=np.float32)

    R1_z = np.where(act_r1, R1, 0.0).astype(np.float64)
    M_z = act_r1.astype(np.float64)
    c_xy = np.vstack([np.zeros((1, N)), np.cumsum(R1_z * r_bm[:, None], axis=0)])
    c_x = np.vstack([np.zeros((1, N)), np.cumsum(R1_z, axis=0)])
    c_m = np.vstack([np.zeros((1, N)), np.cumsum(M_z, axis=0)])
    c_y = np.concatenate([[0.0], np.cumsum(r_bm)])
    c_y2 = np.concatenate([[0.0], np.cumsum(r_bm * r_bm)])
    beta_causal = np.ones((T, N), dtype=np.float32)
    for t in range(25, T):
        s = max(0, t - 63)
        cnt_t = np.maximum(c_m[t] - c_m[s], 1.0)
        mx = (c_x[t] - c_x[s]) / cnt_t
        my = (c_y[t] - c_y[s]) / max(t - s, 1)
        cov = ((c_xy[t] - c_xy[s]) / cnt_t) - (mx * my)
        vary = ((c_y2[t] - c_y2[s]) / max(t - s, 1)) - (my * my)
        if vary > 1e-8:
            beta_causal[t] = np.clip(np.where(cnt_t >= 20, cov / vary, 1.0), -1.0, 3.0).astype(np.float32)

    E1 = np.where(act_r1, R1 - beta_causal * r_bm[:, None].astype(np.float32), 0.0).astype(np.float32)
    E3 = np.where(act & np.isfinite(R3), R3 - beta_causal * r_bm3[:, None], 0.0).astype(np.float32)
    E1_lag = np.vstack([np.zeros((1, N), dtype=np.float32), E1[:-1]])

    R1_safe = np.where(np.isfinite(R1), R1, 0.0).astype(np.float32)
    R3_safe = np.where(np.isfinite(R3), R3, 0.0).astype(np.float32)
    R5_safe = np.where(np.isfinite(R5), R5, 0.0).astype(np.float32)
    R21_safe = np.where(np.isfinite(R21), R21, 0.0).astype(np.float32)

    def _csr_prop(W_m, X_v, a_m):
        WT = W_m.T.tocsr()
        num = np.where(a_m, X_v, 0.0).astype(np.float32) @ WT
        den = a_m.astype(np.float32) @ WT
        return np.where(den > 1e-4, num / np.maximum(den, 1e-5), 0.0).astype(np.float32)

    act_lag = np.vstack([np.zeros((1, N), dtype=bool), act_r1[:-1]])
    f_text_1d = _csr_prop(W_text, R1_safe, act_r1)
    f_text_5d = _csr_prop(W_text, R5_safe, act_r5)
    f_text_21d = _csr_prop(W_text, R21_safe, act_r21)
    f_text_lag1d = _csr_prop(W_text, E1_lag, act_lag)
    f_text_vol = _csr_prop(W_text, VR20, act)
    f_text_2hop5d = _csr_prop(W_text2, R5_safe, act_r5)
    f_theme_5d = _csr_prop(W_theme, R5_safe, act_r5)
    f_theme_lag1d = _csr_prop(W_theme, E1_lag, act_lag)

    f_ec_1d = np.zeros((T, N), dtype=np.float32)
    f_ec_5d = np.zeros((T, N), dtype=np.float32)
    f_ec_21d = np.zeros((T, N), dtype=np.float32)
    f_ec_lag1d = np.zeros((T, N), dtype=np.float32)
    f_ec_z21 = np.zeros((T, N), dtype=np.float32)
    f_ec_vol = np.zeros((T, N), dtype=np.float32)
    f_ec_neg5d = np.zeros((T, N), dtype=np.float32)
    f_ec_str = np.zeros((T, N), dtype=np.float32)
    f_ec_2hop5d = np.zeros((T, N), dtype=np.float32)
    f_lead1d = np.zeros((T, N), dtype=np.float32)
    f_lead3d = np.zeros((T, N), dtype=np.float32)
    f_lead_in = np.zeros((T, N), dtype=np.float32)
    f_lead_out = np.zeros((T, N), dtype=np.float32)

    win_len, step_days = 126, 20
    for tk in range(win_len, T, step_days):
        tk_end = min(T, tk + step_days)
        m_w = act_r1[tk - win_len:tk]
        obs_cnt = m_w.sum(axis=0)
        send_idx = np.flatnonzero((obs_cnt >= 75) & BEL[tk - 1])
        if len(send_idx) < 25:
            continue

        e_w = E1[tk - win_len:tk].astype(np.float64)
        e_m = m_w.astype(np.float64)
        cnt_f = np.maximum(obs_cnt.astype(np.float64), 1.0)
        mu = (e_w * e_m).sum(axis=0) / cnt_f
        centered = (e_w - mu[None, :]) * e_m
        sd = np.sqrt(np.maximum((centered * centered).sum(axis=0) / cnt_f, 1e-8))
        Z = (centered / sd[None, :]).astype(np.float32)
        M_f = e_m.astype(np.float32)
        ov = np.maximum(M_f.T @ M_f[:, send_idx], 1.0)
        C_mat = ((Z.T @ Z[:, send_idx]) / ov) * np.clip(ov / 90.0, 0.0, 1.0)
        for ck, si in enumerate(send_idx):
            C_mat[si, ck] = 0.0

        k_pos = min(12, len(send_idx) - 1)
        k_neg = min(5, len(send_idx) - 1)
        rows_ar = np.arange(N)[:, None]
        W_pos = np.zeros((N, len(send_idx)), dtype=np.float32)
        W_neg = np.zeros((N, len(send_idx)), dtype=np.float32)

        itop = np.argpartition(C_mat, -k_pos, axis=1)[:, -k_pos:]
        vtop = np.maximum(C_mat[rows_ar, itop] - 0.12, 0.0)
        hp = vtop.sum(axis=1) > 0
        W_pos[rows_ar, itop] = np.where(hp[:, None], vtop / np.maximum(vtop.sum(axis=1, keepdims=True), 1e-6), 0.0)
        str_pos = np.where(hp, np.mean(C_mat[rows_ar, itop], axis=1), 0.0).astype(np.float32)

        ibot = np.argpartition(C_mat, k_neg, axis=1)[:, :k_neg]
        vbot = np.maximum(-C_mat[rows_ar, ibot] - 0.10, 0.0)
        W_neg[rows_ar, ibot] = np.where(
            vbot.sum(axis=1, keepdims=True) > 0,
            vbot / np.maximum(vbot.sum(axis=1, keepdims=True), 1e-6),
            0.0,
        )

        lw0 = max(0, tk - 252)
        lm_w = act_r1[lw0:tk]
        l_obs = lm_w.sum(axis=0)
        l_send = np.flatnonzero((l_obs >= 140) & LEAD_BEL[tk - 1])
        if len(l_send) < 20:
            l_send = send_idx

        le_w = E1[lw0:tk].astype(np.float64)
        le_m = lm_w.astype(np.float64)
        lcnt = np.maximum(l_obs.astype(np.float64), 1.0)
        lmu = (le_w * le_m).sum(axis=0) / lcnt
        lcent = (le_w - lmu[None, :]) * le_m
        lsd = np.sqrt(np.maximum((lcent * lcent).sum(axis=0) / lcnt, 1e-8))
        Zl = (lcent / lsd[None, :]).astype(np.float32)
        Mlf = le_m.astype(np.float32)
        ov1 = np.maximum(Mlf[1:].T @ Mlf[:-1, l_send], 1.0)
        L1 = ((Zl[1:].T @ Zl[:-1, l_send]) / ov1) * np.clip(ov1 / 160.0, 0.0, 1.0)

        e3_w = E3[lw0:tk].astype(np.float64)
        e3_mu = e3_w.mean(axis=0)
        e3_sd = np.sqrt(np.maximum(np.var(e3_w, axis=0), 1e-8))
        Z3 = ((e3_w - e3_mu[None, :]) / e3_sd[None, :]).astype(np.float32)
        ov3 = np.maximum(Mlf[3:].T @ Mlf[:-3, l_send], 1.0)
        L3 = ((Z3[3:].T @ Z3[:-3, l_send]) / ov3) * np.clip(ov3 / 150.0, 0.0, 1.0)
        for ck, si in enumerate(l_send):
            L1[si, ck] = 0.0
            L3[si, ck] = 0.0

        kl = min(10, len(l_send) - 1)
        al1 = np.abs(L1)
        il1 = np.argpartition(al1, -kl, axis=1)[:, -kl:]
        vl1 = L1[rows_ar, il1]
        vl1s = np.sign(vl1) * np.maximum(np.abs(vl1) - 0.11, 0.0)
        W_l1 = np.zeros((N, len(l_send)), dtype=np.float32)
        W_l1[rows_ar, il1] = np.where(np.abs(vl1s).sum(axis=1, keepdims=True) > 0, vl1s / np.maximum(np.abs(vl1s).sum(axis=1, keepdims=True), 1e-6), 0.0)

        al3 = np.abs(L3)
        il3 = np.argpartition(al3, -kl, axis=1)[:, -kl:]
        vl3 = L3[rows_ar, il3]
        vl3s = np.sign(vl3) * np.maximum(np.abs(vl3) - 0.11, 0.0)
        W_l3 = np.zeros((N, len(l_send)), dtype=np.float32)
        W_l3[rows_ar, il3] = np.where(np.abs(vl3s).sum(axis=1, keepdims=True) > 0, vl3s / np.maximum(np.abs(vl3s).sum(axis=1, keepdims=True), 1e-6), 0.0)

        in_str = np.mean(np.sort(al1, axis=1)[:, -kl:], axis=1).astype(np.float32)
        out_str = np.zeros(N, dtype=np.float32)
        out_str[l_send] = np.mean(np.maximum(al1 - 0.10, 0.0), axis=0).astype(np.float32)

        W_posT, W_negT, W_l1T, W_l3T = W_pos.T, W_neg.T, W_l1.T, W_l3.T
        A1 = act_r1[tk:tk_end][:, send_idx].astype(np.float32)
        A5 = act_r5[tk:tk_end][:, send_idx].astype(np.float32)
        A21 = act_r21[tk:tk_end][:, send_idx].astype(np.float32)

        def _nmm(Sm, Am, WT):
            den = Am @ WT
            return np.where(den > 1e-4, (Sm * Am) @ WT / np.maximum(den, 1e-5), 0.0)

        S_r21 = R21_safe[tk:tk_end][:, send_idx]
        p5 = _nmm(R5_safe[tk:tk_end][:, send_idx], A5, W_posT)
        p21 = _nmm(S_r21, A21, W_posT)
        sd21 = np.sqrt(np.maximum(_nmm(S_r21 * S_r21, A21, W_posT) - p21 * p21, 0.0)).clip(min=0.02)

        f_ec_1d[tk:tk_end] = _nmm(R1_safe[tk:tk_end][:, send_idx], A1, W_posT)
        f_ec_5d[tk:tk_end] = p5
        f_ec_21d[tk:tk_end] = p21
        f_ec_z21[tk:tk_end] = np.clip((R21_safe[tk:tk_end] - p21) / sd21, -4.0, 4.0)
        f_ec_lag1d[tk:tk_end] = E1_lag[tk:tk_end][:, send_idx] @ W_posT
        f_ec_vol[tk:tk_end] = VR20[tk:tk_end][:, send_idx] @ W_posT
        f_ec_neg5d[tk:tk_end] = _nmm(R5_safe[tk:tk_end][:, send_idx], A5, W_negT)
        f_ec_str[tk:tk_end] = str_pos[None, :]
        f_ec_2hop5d[tk:tk_end] = p5[:, send_idx] @ W_posT
        f_lead1d[tk:tk_end] = E1[tk:tk_end][:, l_send] @ W_l1T
        f_lead3d[tk:tk_end] = R3_safe[tk:tk_end][:, l_send] @ W_l3T
        f_lead_in[tk:tk_end] = in_str[None, :]
        f_lead_out[tk:tk_end] = out_str[None, :]

    # Layer D global domain spillovers & ^NSMIDCP relative rotations
    adr1 = np.zeros((T, N), dtype=np.float32)
    adr5 = np.zeros((T, N), dtype=np.float32)
    tech5 = np.zeros((T, N), dtype=np.float32)
    comm5 = np.zeros((T, N), dtype=np.float32)
    rates5 = np.zeros((T, N), dtype=np.float32)
    nsm_r5 = np.zeros(T, dtype=np.float32)
    nsm_r21 = np.zeros(T, dtype=np.float32)
    if macro_df is not None and not macro_df.empty:
        mp = macro_df.copy()
        mp["date"] = pd.to_datetime(mp["date"]).dt.tz_localize(None).dt.normalize()
        mpiv = mp.pivot(index="date", columns="ticker", values="Close").sort_index()

        def _rbv(gv: np.ndarray, win: int = 63) -> np.ndarray:
            g = gv.astype(np.float64)[:, None]
            c_gxy = np.vstack([np.zeros((1, N)), np.cumsum(R1_z * g, axis=0)])
            c_gx = np.vstack([np.zeros((1, N)), np.cumsum(R1_z, axis=0)])
            c_gg = np.concatenate([[0.0], np.cumsum(g[:, 0])])
            c_gg2 = np.concatenate([[0.0], np.cumsum((g * g)[:, 0])])
            w_s = np.maximum(np.arange(T) - win, 0)
            ei = np.arange(T)
            ml = np.maximum(ei - w_s, 1).astype(np.float64)[:, None]
            cov = ((c_gxy[ei] - c_gxy[w_s]) / ml) - ((c_gx[ei] - c_gx[w_s]) / ml) * ((c_gg[ei] - c_gg[w_s])[:, None] / ml)
            vg = ((c_gg2[ei] - c_gg2[w_s])[:, None] / ml) - np.square((c_gg[ei] - c_gg[w_s])[:, None] / ml)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.clip(np.where(vg > 1e-8, cov / vg, 0.0), -1.5, 1.5).astype(np.float32)

        for grp_k, tgt in [("adr_india", adr5), ("us_tech", tech5), ("comm_china", comm5), ("rates_fx", rates5)]:
            for sym in V3_DOMAIN_GLOBAL_GROUPS[grp_k]:
                if sym not in mpiv.columns:
                    continue
                sc = mpiv[sym].dropna()
                if len(sc) < 30:
                    continue
                sc_l = sc.shift(1)
                gr1 = sc_l.pct_change().clip(-0.25, 0.25).reindex(all_dates, method="ffill").fillna(0.0).to_numpy(dtype=np.float32)
                gr5 = ((sc_l / sc_l.shift(5).replace(0.0, np.nan)) - 1.0).clip(-0.4, 0.4).reindex(all_dates, method="ffill").fillna(0.0).to_numpy(dtype=np.float32)
                bg = _rbv(gr1)
                if grp_k == "adr_india":
                    adr1 += bg * gr1[:, None]
                tgt += bg * gr5[:, None]

        if "^NSMIDCP" in mpiv.columns:
            ns = mpiv["^NSMIDCP"].dropna()
            if len(ns) >= 25:
                nsm_r5 = ((ns / ns.shift(5).replace(0.0, np.nan)) - 1.0).reindex(all_dates, method="ffill").fillna(0.0).to_numpy(dtype=np.float32)
                nsm_r21 = ((ns / ns.shift(20).replace(0.0, np.nan)) - 1.0).reindex(all_dates, method="ffill").fillna(0.0).to_numpy(dtype=np.float32)

    p_di = out["date"].map(d2i).to_numpy(dtype=np.int32)
    p_ti = out["ticker"].map(t2i).to_numpy(dtype=np.int32)
    r1_row = R1_safe[p_di, p_ti]
    r5_row = out["ret_5d"].to_numpy(dtype=np.float32)
    r21_row = out["ret_21d"].to_numpy(dtype=np.float32)

    out["text_knn_ret_1d"] = f_text_1d[p_di, p_ti]
    out["text_knn_ret_5d"] = f_text_5d[p_di, p_ti]
    out["text_knn_ret_21d"] = f_text_21d[p_di, p_ti]
    out["text_knn_gap_5d"] = (out["text_knn_ret_5d"].to_numpy() - r5_row).clip(-0.6, 0.6).astype(np.float32)
    out["text_knn_lag1d"] = f_text_lag1d[p_di, p_ti]
    out["text_knn_vol_shock"] = f_text_vol[p_di, p_ti]
    out["text_2hop_ret_5d"] = f_text_2hop5d[p_di, p_ti]
    out["theme_knn_ret_5d"] = f_theme_5d[p_di, p_ti]
    out["theme_knn_gap_5d"] = (out["theme_knn_ret_5d"].to_numpy() - r5_row).clip(-0.6, 0.6).astype(np.float32)
    out["theme_knn_lag1d"] = f_theme_lag1d[p_di, p_ti]

    out["ecorr_pos_ret_1d"] = f_ec_1d[p_di, p_ti]
    out["ecorr_pos_ret_5d"] = f_ec_5d[p_di, p_ti]
    out["ecorr_pos_ret_21d"] = f_ec_21d[p_di, p_ti]
    out["ecorr_pos_gap_5d"] = (out["ecorr_pos_ret_5d"].to_numpy() - r5_row).clip(-0.6, 0.6).astype(np.float32)
    out["ecorr_pos_zscore_21d"] = f_ec_z21[p_di, p_ti]
    out["ecorr_pos_lag1d"] = f_ec_lag1d[p_di, p_ti]
    out["ecorr_pos_volshock"] = f_ec_vol[p_di, p_ti]
    out["ecorr_neg_ret_5d"] = f_ec_neg5d[p_di, p_ti]
    out["ecorr_strength_mean"] = f_ec_str[p_di, p_ti]
    out["ecorr_decouple_1d"] = (r1_row - out["ecorr_pos_ret_1d"].to_numpy()).clip(-0.3, 0.3).astype(np.float32)
    out["ecorr_2hop_ret_5d"] = f_ec_2hop5d[p_di, p_ti]

    out["causal_lead1d_imp"] = np.clip(f_lead1d[p_di, p_ti], -0.2, 0.2)
    out["causal_lead3d_imp"] = np.clip(f_lead3d[p_di, p_ti], -0.4, 0.4)
    out["causal_in_strength"] = f_lead_in[p_di, p_ti]
    out["causal_out_influence"] = f_lead_out[p_di, p_ti]
    out["causal_net_leadership"] = (out["causal_out_influence"] - out["causal_in_strength"]).astype(np.float32)

    out["adr_india_spill_1d"] = np.clip(adr1[p_di, p_ti], -0.25, 0.25)
    out["adr_india_spill_5d"] = np.clip(adr5[p_di, p_ti], -0.40, 0.40)
    out["us_tech_semi_spill_5d"] = np.clip(tech5[p_di, p_ti], -0.40, 0.40)
    out["comm_china_spill_5d"] = np.clip(comm5[p_di, p_ti], -0.40, 0.40)
    out["rates_fx_spill_5d"] = np.clip(rates5[p_di, p_ti], -0.40, 0.40)
    out["nsmidcp_rel_5d"] = (r5_row - nsm_r5[p_di]).astype(np.float32)
    out["nsmidcp_rel_21d"] = (r21_row - nsm_r21[p_di]).astype(np.float32)

    # Layer B: Leave-One-Out 65 Fine-Industry, Cap-Tier & Business-House Spillover
    out["fine_industry"] = out["ticker"].map(fine_map).fillna("Other").astype(str)
    out["market_cap_tier"] = out["ticker"].map(cap_map).fillna("MICRO_OTHER").astype(str)
    out["conglomerate_house"] = out["ticker"].map(house_map).fillna("INDEPENDENT").astype(str)
    out["_r1"] = r1_row.astype(np.float64)
    out["_w"] = np.square(np.maximum(out["turnover_log"].to_numpy(dtype=np.float64) - 14.0, 0.25))
    out["_wr5"] = out["_w"] * r5_row.astype(np.float64)

    fg = out.groupby(["date", "fine_industry"], sort=False)
    fcnt = fg["ret_5d"].transform("count").to_numpy(dtype=np.float64)
    fhas = fcnt >= 3.0
    fden = np.maximum(fcnt - 1.0, 1.0)
    sub_r1 = np.where(fhas, (fg["_r1"].transform("sum").to_numpy() - r1_row) / fden, out["peer_ret_5d_mean"].to_numpy() * 0.2)
    sub_r5 = np.where(fhas, (fg["ret_5d"].transform("sum").to_numpy() - r5_row) / fden, out["peer_ret_5d_mean"].to_numpy())
    sub_r21 = np.where(fhas, (fg["ret_21d"].transform("sum").to_numpy() - r21_row) / fden, out["peer_ret_21d_mean"].to_numpy())
    sub_br = np.where(fhas, (fg["above_sma50"].transform("sum").to_numpy() - out["above_sma50"].to_numpy()) / fden, out["peer_breadth_sma50"].to_numpy())
    sub_ldr = np.where(fhas, (fg["_wr5"].transform("sum").to_numpy() - out["_wr5"].to_numpy()) / np.maximum(fg["_w"].transform("sum").to_numpy() - out["_w"].to_numpy(), 1e-6), sub_r5)

    out["subind_ret_1d_mean"] = np.clip(sub_r1, -0.25, 0.25).astype(np.float32)
    out["subind_ret_5d_mean"] = np.clip(sub_r5, -0.5, 0.5).astype(np.float32)
    out["subind_ret_21d_mean"] = np.clip(sub_r21, -0.7, 1.0).astype(np.float32)
    out["stock_vs_subind_rel_5d"] = (r5_row - out["subind_ret_5d_mean"].to_numpy()).clip(-0.6, 0.6).astype(np.float32)
    out["stock_vs_subind_rel_21d"] = (r21_row - out["subind_ret_21d_mean"].to_numpy()).clip(-1.0, 1.0).astype(np.float32)
    out["subind_leader_ret_5d"] = np.clip(sub_ldr, -0.5, 0.5).astype(np.float32)
    out["stock_vs_subind_leader_5d"] = (out["subind_leader_ret_5d"].to_numpy() - r5_row).clip(-0.6, 0.6).astype(np.float32)
    out["subind_breadth_sma50"] = np.clip(sub_br, 0.0, 1.0).astype(np.float32)

    cg = out.groupby(["date", "market_cap_tier"], sort=False)
    ccnt = cg["ret_5d"].transform("count").to_numpy(dtype=np.float64)
    out["captier_ret_5d_mean"] = np.clip(np.where(ccnt >= 3.0, (cg["ret_5d"].transform("sum").to_numpy() - r5_row) / np.maximum(ccnt - 1.0, 1.0), 0.0), -0.4, 0.4).astype(np.float32)
    out["stock_vs_captier_rel_5d"] = (r5_row - out["captier_ret_5d_mean"].to_numpy()).clip(-0.6, 0.6).astype(np.float32)

    hg = out.groupby(["date", "conglomerate_house"], sort=False)
    hcnt = hg["ret_5d"].transform("count").to_numpy(dtype=np.float64)
    h_mask = (out["conglomerate_house"].to_numpy() != "INDEPENDENT") & (hcnt >= 2.0)
    out["house_peer_ret_5d"] = np.clip(np.where(h_mask, (hg["ret_5d"].transform("sum").to_numpy() - r5_row) / np.maximum(hcnt - 1.0, 1.0), 0.0), -0.5, 0.5).astype(np.float32)
    out["house_peer_gap_5d"] = np.where(h_mask, out["house_peer_ret_5d"].to_numpy() - r5_row, 0.0).clip(-0.6, 0.6).astype(np.float32)

    dg = out.groupby("date", sort=False)
    for rc in V3_RANK_SOURCE_ADDITIONS:
        out[f"rank_{rc}"] = dg[rc].rank(pct=True).fillna(0.5).astype(np.float32)

    out = out.drop(columns=["_r1", "_w", "_wr5"])
    for col in V3_NONRANK_GRAPH_FEATURES + [f"rank_{c}" for c in V3_RANK_SOURCE_ADDITIONS]:
        vals = out[col].to_numpy(dtype=np.float32)
        out[col] = np.where(np.isfinite(vals), vals, np.float32(0.5 if (col.startswith("rank_") or col == "subind_breadth_sma50") else 0.0)).astype(np.float32)

    logger.info(f"[V3 Graph] Computed {len(V3_NONRANK_GRAPH_FEATURES) + len(V3_RANK_SOURCE_ADDITIONS)} V3 inter-stock graph features cleanly.")
    return out


def train_and_export(
    parquet_path: str = DEFAULT_PARQUET_PATH,
    models_dir: str = MODELS_DIR,
    refresh_data: bool = False,
    refresh_features: bool = False,
    universe_limit: Optional[int] = None,
    horizon_days: int = 20,
    purge_days: int = 20,
    min_turnover_inr: float = 1e7,
    force_save: bool = False,
) -> Dict[str, Any]:
    """Full end-to-end parallel training pipeline across multi-decade NSE & cross-stock data."""
    use_cached_features = (
        not refresh_data
        and not refresh_features
        and universe_limit is None
        and os.path.exists(FEATURES_PARQUET_PATH)
        and os.path.exists(BENCH_PARQUET_PATH)
    )
    req_target_cols = ["fwd_sec_neut_10d", "fwd_sec_neut_5d", "fwd_excess_ret_10d", "fwd_excess_ret_5d", "fwd_risk_adj_20d", "is_nifty500"]
    v2_base_cols = [c for c in FEATURE_COLUMNS if c not in V3_NONRANK_GRAPH_FEATURES and c not in {f"rank_{r}" for r in V3_RANK_SOURCE_ADDITIONS}]
    if use_cached_features:
        logger.info(f"[Features] Checking pre-computed V3 panel {FEATURES_PARQUET_PATH}...")
        full_panel = pd.read_parquet(FEATURES_PARQUET_PATH)
        if all(c in full_panel.columns for c in FEATURE_COLUMNS + req_target_cols):
            full_panel["date"] = pd.to_datetime(full_panel["date"]).dt.tz_localize(None).dt.normalize()
            bench_ctx = pd.read_parquet(BENCH_PARQUET_PATH)
            idx_col = "date" if "date" in bench_ctx.columns else bench_ctx.columns[0]
            bench_ctx[idx_col] = pd.to_datetime(bench_ctx[idx_col]).dt.tz_localize(None).dt.normalize()
            bench_ctx = bench_ctx.set_index(idx_col).sort_index()
        elif all(c in full_panel.columns for c in v2_base_cols + req_target_cols) and os.path.exists(parquet_path):
            logger.info("[Features] Upgrading existing V2 cached panel -> 133-feature V3 Inter-Stock Graph panel...")
            raw_for_v3 = pd.read_parquet(parquet_path, columns=["date", "ticker", "Close", "Volume"])
            macro_v3 = download_or_load_global_macro_v3(refresh_data=False)
            full_panel = add_v3_interstock_training_features(full_panel, raw_for_v3, macro_v3)
            del raw_for_v3, macro_v3
            gc.collect()
            bench_ctx = pd.read_parquet(BENCH_PARQUET_PATH)
            idx_col = "date" if "date" in bench_ctx.columns else bench_ctx.columns[0]
            bench_ctx[idx_col] = pd.to_datetime(bench_ctx[idx_col]).dt.tz_localize(None).dt.normalize()
            bench_ctx = bench_ctx.set_index(idx_col).sort_index()
            full_panel.to_parquet(FEATURES_PARQUET_PATH, index=False)
        else:
            logger.info("[Features] Rebuilding panel for upgraded 133-feature V3 schema...")
            use_cached_features = False
            del full_panel
            gc.collect()

    if not use_cached_features:
        raw_panel, known_sectors = download_or_load_max_nse_panel(
            parquet_path=parquet_path,
            refresh_data=refresh_data,
            universe_limit=universe_limit,
        )

        # Determine date boundaries cleanly before causal sector assignment so OOS dates remain unseen
        raw_dates = np.sort(raw_panel[raw_panel["ticker"] == BENCHMARK_TICKER]["date"].unique())
        if len(raw_dates) < 300:
            raise RuntimeError(f"Insufficient benchmark trading days ({len(raw_dates)}).")

        es_start_date = str(pd.Timestamp(raw_dates[int(len(raw_dates) * 0.85)]).date())
        sector_map = assign_causal_sector_groups(raw_panel, known_sectors, pre_oos_cutoff=es_start_date)

        full_panel, bench_ctx = build_training_panel(
            raw_panel,
            sector_map=sector_map,
            horizon_days=horizon_days,
            min_turnover_inr=min_turnover_inr,
        )
        macro_v3 = download_or_load_global_macro_v3(refresh_data=refresh_data)
        full_panel = add_v3_interstock_training_features(full_panel, raw_panel, macro_v3)
        del raw_panel, macro_v3
        gc.collect()
        if universe_limit is None:
            full_panel.to_parquet(FEATURES_PARQUET_PATH, index=False)
            bench_ctx.reset_index().to_parquet(BENCH_PARQUET_PATH, index=False)

    unique_dates = np.sort(full_panel["date"].unique())
    if len(unique_dates) < 300:
        raise RuntimeError(f"Insufficient unique trading days ({len(unique_dates)}) for purged walk-forward split.")

    # Use fixed trailing holdout (~350 trading days ~= 1.4y OOS, ~250d ES) so max multi-decade fit stays huge
    oos_len = min(360, int(len(unique_dates) * 0.15))
    es_len = min(260, int(len(unique_dates) * 0.12))
    split_oos = len(unique_dates) - oos_len
    split_es = split_oos - purge_days - es_len
    if split_es <= purge_days + 120:
        raise RuntimeError("Train window too small relative to ES/OOS windows.")

    fit_cutoff = pd.Timestamp(unique_dates[split_es - purge_days])
    es_start = pd.Timestamp(unique_dates[split_es])
    es_cutoff = pd.Timestamp(unique_dates[split_oos - purge_days])
    val_start = pd.Timestamp(unique_dates[split_oos])

    fit_df = full_panel[full_panel["date"] <= fit_cutoff].reset_index(drop=True)
    es_df = full_panel[(full_panel["date"] >= es_start) & (full_panel["date"] <= es_cutoff)].reset_index(drop=True)
    pre_oos_df = full_panel[full_panel["date"] <= es_cutoff].reset_index(drop=True)
    val_df = full_panel[full_panel["date"] >= val_start].reset_index(drop=True)

    logger.info(
        f"[Split] Fit: {len(fit_df):,} ({full_panel['date'].min().date()}..{fit_cutoff.date()}) | "
        f"ES: {len(es_df):,} ({es_start.date()}..{es_cutoff.date()}) | "
        f"Purge: {purge_days}d | OOS Holdout: {len(val_df):,} (>= {val_start.date()})"
    )

    X_fit_df = fit_df[FEATURE_COLUMNS].astype("float32")
    X_es_df = es_df[FEATURE_COLUMNS].astype("float32")
    X_pre_df = pre_oos_df[FEATURE_COLUMNS].astype("float32")
    X_val_df = val_df[FEATURE_COLUMNS].astype("float32")

    X_fit_arr = np.ascontiguousarray(X_fit_df.to_numpy(dtype=np.float32))
    X_es_arr = np.ascontiguousarray(X_es_df.to_numpy(dtype=np.float32))
    X_pre_arr = np.ascontiguousarray(X_pre_df.to_numpy(dtype=np.float32))
    X_val_arr = np.ascontiguousarray(X_val_df.to_numpy(dtype=np.float32))

    # Cross-sectionally standardized targets per date (strictly leak-free per date)
    fit_df["y_z_ex5"] = _zscore_by_date(fit_df, "fwd_excess_ret_5d")
    fit_df["y_z_ex10"] = _zscore_by_date(fit_df, "fwd_excess_ret_10d")
    fit_df["y_z_sec5"] = _zscore_by_date(fit_df, "fwd_sec_neut_5d")
    fit_df["y_z_sec10"] = _zscore_by_date(fit_df, "fwd_sec_neut_10d")
    fit_df["y_z_sh20"] = _zscore_by_date(fit_df, "fwd_risk_adj_20d")

    es_df["y_z_ex5"] = _zscore_by_date(es_df, "fwd_excess_ret_5d")
    es_df["y_z_ex10"] = _zscore_by_date(es_df, "fwd_excess_ret_10d")
    es_df["y_z_sec5"] = _zscore_by_date(es_df, "fwd_sec_neut_5d")
    es_df["y_z_sec10"] = _zscore_by_date(es_df, "fwd_sec_neut_10d")
    es_df["y_z_sh20"] = _zscore_by_date(es_df, "fwd_risk_adj_20d")

    y_fit_sec10 = fit_df["y_z_sec10"].to_numpy(dtype=np.float32)
    y_es_sec10 = es_df["y_z_sec10"].to_numpy(dtype=np.float32)
    y_fit_sec5 = fit_df["y_z_sec5"].to_numpy(dtype=np.float32)
    y_es_sec5 = es_df["y_z_sec5"].to_numpy(dtype=np.float32)

    y_pre_bin = pre_oos_df["target"].to_numpy(dtype=np.int32)
    y_val = val_df["target"].to_numpy(dtype=np.int32)

    # Fit LogisticRegression linear baseline on combined pre-OOS data
    logreg_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.1, random_state=42)),
        ]
    )
    logreg_pipe.fit(X_pre_arr, y_pre_bin)
    logreg_probs = logreg_pipe.predict_proba(X_val_arr)[:, 1]
    logreg_ic, logreg_icir = _compute_daily_rank_ic(val_df, logreg_probs)
    del logreg_pipe

    # Memory-safe GPU + CPU CHAMP_A Heterogeneous Training:
    # 1. GBDT RMSE Experts on RTX 4060 CUDA & OpenMP CPU + 4-state Gaussian HMM
    trained_lgbm = _train_lgbm_rmse_cpu(X_fit_df, y_fit_sec10, X_es_df, y_es_sec10)
    trained_xgb = _train_xgb_rmse_gpu(X_fit_arr, y_fit_sec10, X_es_arr, y_es_sec10, label="sec10")
    trained_xgb5 = _train_xgb_rmse_gpu(X_fit_arr, y_fit_sec5, X_es_arr, y_es_sec5, label="sec5")
    trained_cat = _train_catboost_rmse_gpu(X_fit_arr, y_fit_sec5, X_es_arr, y_es_sec5, label="sec5")
    trained_hmm, hmm_state_map = _train_hmm_regime(bench_ctx, es_cutoff)

    # 2. Rank-Gaussian Neural MLP Committee trained on strided pre-OOS dates (CPU multi-core BLAS)
    pre_df_comb = pd.concat([fit_df, es_df], ignore_index=True)
    pre_dates_u = np.sort(pre_df_comb["date"].unique())
    stride_dates = set(pre_dates_u[::2]) if len(pre_dates_u) > 40 else set(pre_dates_u)
    stride_mask = pre_df_comb["date"].isin(stride_dates).to_numpy()

    X_mlp_raw = np.ascontiguousarray(pre_df_comb.loc[stride_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    Y_sec4 = pre_df_comb.loc[stride_mask, ["y_z_ex5", "y_z_ex10", "y_z_sec5", "y_z_sec10"]].to_numpy(dtype=np.float32)
    Y_sh4 = pre_df_comb.loc[stride_mask, ["y_z_ex5", "y_z_ex10", "y_z_sec10", "y_z_sh20"]].to_numpy(dtype=np.float32)
    del pre_df_comb
    gc.collect()

    qt = QuantileTransformer(n_quantiles=512, output_distribution="normal", subsample=150000, random_state=42)
    X_mlp_q = qt.fit_transform(X_mlp_raw).astype(np.float32)
    del X_mlp_raw
    gc.collect()

    max_it = 28 if len(X_mlp_q) > 50000 else 60
    al_160 = 14.0 if len(X_mlp_q) > 50000 else 1.5
    al_deep = 18.0 if len(X_mlp_q) > 50000 else 2.0
    bs_mlp = min(8192, max(128, len(X_mlp_q) // 20))
    mlp_160_a = MLPRegressor(
        hidden_layer_sizes=(160, 80), activation="relu", alpha=al_160, batch_size=bs_mlp,
        learning_rate="adaptive", learning_rate_init=1e-3, max_iter=max_it,
        early_stopping=True, n_iter_no_change=5, validation_fraction=0.1, tol=5e-4, random_state=42,
    ).fit(X_mlp_q, Y_sec4)
    mlp_160_b = MLPRegressor(
        hidden_layer_sizes=(160, 80), activation="relu", alpha=al_160, batch_size=bs_mlp,
        learning_rate="adaptive", learning_rate_init=1e-3, max_iter=max_it,
        early_stopping=True, n_iter_no_change=5, validation_fraction=0.1, tol=5e-4, random_state=77,
    ).fit(X_mlp_q, Y_sec4)
    mlp_256_tanh = MLPRegressor(
        hidden_layer_sizes=(256, 64), activation="tanh", alpha=al_deep, batch_size=bs_mlp,
        learning_rate="adaptive", learning_rate_init=1e-3, max_iter=max_it,
        early_stopping=True, n_iter_no_change=5, validation_fraction=0.1, tol=5e-4, random_state=42,
    ).fit(X_mlp_q, Y_sh4)
    mlp_256_128_relu = MLPRegressor(
        hidden_layer_sizes=(256, 128, 64), activation="relu", alpha=al_deep, batch_size=bs_mlp,
        learning_rate="adaptive", learning_rate_init=1e-3, max_iter=max(26, max_it - 2) if len(X_mlp_q) > 50000 else 60,
        early_stopping=True, n_iter_no_change=5, validation_fraction=0.1, tol=5e-4, random_state=42,
    ).fit(X_mlp_q, Y_sec4)
    logger.info("[Neural Committee] Trained 4 Rank-Gaussian Multi-Task MLPs (ReLU-160 2seed, Tanh-256, Pyramid-256-128-64 ReLU).")
    del X_mlp_q, Y_sec4, Y_sh4
    gc.collect()

    # Compute ES stats (for single-ticker fallback standardization & probability calibration) + OOS Predictions
    expert_weights = {
        "mlp_160_80_2seed": 0.22,
        "mlp_256_64_tanh": 0.14,
        "mlp_256_128_relu": 0.12,
        "lgb_rmse_sec10": 0.18,
        "xgb_rmse_sec10": 0.16,
        "xgb_rmse_sec5": 0.10,
        "cat_rmse_sec5": 0.08,
    }
    expert_stats: Dict[str, Dict[str, float]] = {}

    def _raw_preds_dict(X_df_in: pd.DataFrame, X_arr_in: np.ndarray) -> Dict[str, np.ndarray]:
        out_r = {
            "lgb_rmse_sec10": np.asarray(trained_lgbm.predict(X_df_in), dtype=np.float64),
            "xgb_rmse_sec10": np.asarray(trained_xgb.predict(X_arr_in), dtype=np.float64),
            "xgb_rmse_sec5": np.asarray(trained_xgb5.predict(X_arr_in), dtype=np.float64),
            "cat_rmse_sec5": np.asarray(trained_cat.predict(X_arr_in), dtype=np.float64) if trained_cat is not None else np.zeros(len(X_arr_in), dtype=np.float64),
        }
        Xq_in = qt.transform(X_arr_in).astype(np.float32)
        for mobj, mname in [(mlp_160_a, "mlp_160_a"), (mlp_160_b, "mlp_160_b"), (mlp_256_tanh, "mlp_256_64_tanh"), (mlp_256_128_relu, "mlp_256_128_relu")]:
            pm = np.asarray(mobj.predict(Xq_in), dtype=np.float64)
            if pm.ndim == 1:
                pm = pm[:, None]
            for j in range(pm.shape[1]):
                out_r[f"{mname}_col{j}"] = pm[:, j]
        return out_r

    es_raw = _raw_preds_dict(X_es_df, X_es_arr)
    for k, arr in es_raw.items():
        expert_stats[k] = {"mean": round(float(np.mean(arr)), 6), "std": round(float(np.std(arr)) or 1.0, 6)}

    def _stack_from_raw(raw_map: Dict[str, np.ndarray], dates_arr: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        z_map: Dict[str, np.ndarray] = {}
        for k in ("lgb_rmse_sec10", "xgb_rmse_sec10", "xgb_rmse_sec5", "cat_rmse_sec5"):
            z_map[k] = _zscore_expert_output(raw_map[k], dates_arr)
        for base_k, comb_k in [("mlp_160_a", "mlp_160_a"), ("mlp_160_b", "mlp_160_b"), ("mlp_256_64_tanh", "mlp_256_64_tanh"), ("mlp_256_128_relu", "mlp_256_128_relu")]:
            cols_z = [_zscore_expert_output(raw_map[f"{base_k}_col{j}"], dates_arr) for j in range(4)]
            z_map[comb_k] = _zscore_expert_output(np.mean(cols_z, axis=0), dates_arr)
        z_map["mlp_160_80_2seed"] = _zscore_expert_output(0.5 * (z_map["mlp_160_a"] + z_map["mlp_160_b"]), dates_arr)

        w_sum = sum(expert_weights.values())
        ens_z = np.zeros(len(dates_arr), dtype=np.float64)
        for k, w in expert_weights.items():
            ens_z += (w / w_sum) * z_map[k]
        return ens_z, z_map

    es_dates = es_df["date"].to_numpy()
    es_ens_z, _ = _stack_from_raw(es_raw, es_dates)
    y_es_bin = (es_df["fwd_excess_ret_20d"].to_numpy() > 0.0).astype(np.int32)
    cal_lr = LogisticRegression(C=1.0)
    cal_lr.fit(es_ens_z[:, None], y_es_bin)
    cal_a = float(cal_lr.coef_[0][0])
    cal_b = float(cal_lr.intercept_[0])
    if cal_a <= 0.05:
        cal_a, cal_b = 0.45, -0.05

    val_dates = val_df["date"].to_numpy()
    val_raw = _raw_preds_dict(X_val_df, X_val_arr)
    ens_z_val, val_z_map = _stack_from_raw(val_raw, val_dates)
    ensemble_probs = np.clip(1.0 / (1.0 + np.exp(-(cal_a * ens_z_val + cal_b))), 0.01, 0.99)

    lgbm_ic, _ = _compute_daily_rank_ic(val_df, val_z_map["lgb_rmse_sec10"])
    xgb_ic, _ = _compute_daily_rank_ic(val_df, val_z_map["xgb_rmse_sec10"])
    xgb5_ic, _ = _compute_daily_rank_ic(val_df, val_z_map["xgb_rmse_sec5"])
    cat_ic, _ = _compute_daily_rank_ic(val_df, val_z_map["cat_rmse_sec5"])
    mlp_ic, _ = _compute_daily_rank_ic(val_df, 0.46 * val_z_map["mlp_160_80_2seed"] + 0.29 * val_z_map["mlp_256_64_tanh"] + 0.25 * val_z_map["mlp_256_128_relu"])
    ens_ic, ens_icir = _compute_daily_rank_ic(val_df, ens_z_val)

    pooled_ic_val = spearmanr(ens_z_val, val_df["fwd_excess_ret_20d"]).statistic
    pooled_ic = round(float(pooled_ic_val) if np.isfinite(pooled_ic_val) else 0.0, 5)
    val_auc = round(float(roc_auc_score(y_val, ensemble_probs)), 4)
    val_brier = round(float(brier_score_loss(y_val, ensemble_probs)), 4)
    deciles = _compute_decile_spread(val_df, ens_z_val)

    # Also measure Practical Live Sub-Universes: Liquid (>=10Cr) & Nifty 500
    liq10_df = val_df[val_df["turnover_log"] >= np.log1p(1e8)]
    n500_df = val_df[val_df["is_nifty500"] == 1]
    liq10_ic, _ = _compute_daily_rank_ic(liq10_df, ens_z_val[val_df["turnover_log"].to_numpy() >= np.log1p(1e8)])
    n500_ic, _ = _compute_daily_rank_ic(n500_df, ens_z_val[val_df["is_nifty500"].to_numpy() == 1])

    logger.info("=" * 78)
    logger.info(
        f" Strict Unseen OOS Evaluation (>= {val_start.date()}, {len(val_df):,} rows across "
        f"{val_df['ticker'].nunique():,} stocks)"
    )
    logger.info(f" - LogisticRegression Baseline IC : {logreg_ic:+.5f} (ICIR={logreg_icir:+.2f})")
    logger.info(f" - LightGBM RMSE (sec10) Daily IC : {lgbm_ic:+.5f}")
    logger.info(f" - XGBoost CUDA (sec10/sec5) IC   : {xgb_ic:+.5f} / {xgb5_ic:+.5f}")
    logger.info(f" - CatBoost GPU (sec5) Daily IC   : {cat_ic:+.5f}")
    logger.info(f" - Rank-Gauss Neural Committee IC : {mlp_ic:+.5f}")
    logger.info(f" - CHAMP_A 7-Expert Stack IC      : {ens_ic:+.5f} (ICIR={ens_icir:+.2f}) | Pooled IC: {pooled_ic:+.5f}")
    logger.info(f" - Liquid (>=10Cr) IC / Nifty500  : {liq10_ic:+.5f} / {n500_ic:+.5f}")
    logger.info(f" - Ensemble AUC / Brier Score     : {val_auc:.4f} / {val_brier:.4f}")
    logger.info(
        f" - Top-Decile 20d Excess Ret      : {deciles['top_decile_excess_ret']*100:+.2f}% "
        f"(WinRate {deciles['top_decile_win_rate']:.1%}) | "
        f"Bottom-Decile: {deciles['bottom_decile_excess_ret']*100:+.2f}% | "
        f"Spread: {deciles['decile_spread']*100:+.2f}%"
    )
    logger.info("=" * 78)
    top_importances = _log_top_feature_importances(trained_lgbm, trained_xgb, trained_cat, FEATURE_COLUMNS)

    gate_ic = ens_ic > 0.02
    gate_beats_linear = ens_ic > logreg_ic
    gate_decile = (
        deciles["top_decile_excess_ret"] > 0.005
        and deciles["top_decile_excess_ret"] > deciles["bottom_decile_excess_ret"]
    )
    gates_passed = gate_ic and gate_beats_linear and gate_decile

    logger.info(
        f"[Acceptance Gates] IC>0.02={gate_ic} | BeatsLogReg={gate_beats_linear} | "
        f"TopDecile>0.5%&>Bot={gate_decile} -> PASSED={gates_passed}"
    )

    if not gates_passed and not force_save:
        raise RuntimeError(
            "Model validation did NOT clear all out-of-sample acceptance gates. "
            "Existing models were preserved untouched."
        )

    # Empirical quantile anchors so single-ticker inference aligns with full NSE cross-sectional distributions
    q_grid = np.linspace(0.0, 1.0, 21)
    rank_quantiles: Dict[str, Dict[str, List[float]]] = {}
    for col in RANK_SOURCE_COLUMNS:
        vals = pre_oos_df[col].dropna().to_numpy(dtype=np.float64)
        q_vals = np.quantile(vals, q_grid).tolist()
        rank_quantiles[col] = {
            "probs": [round(float(p), 4) for p in q_grid],
            "values": [round(float(v), 6) for v in q_vals],
        }

    wp_vals = np.quantile(ensemble_probs, q_grid).tolist()
    win_prob_quantiles = {
        "probs": [round(float(p), 4) for p in q_grid],
        "values": [round(float(v), 6) for v in wp_vals],
    }

    os.makedirs(models_dir, exist_ok=True)
    lgbm_path = os.path.join(models_dir, LGBM_FILENAME)
    xgb_path = os.path.join(models_dir, XGB_FILENAME)
    cat_path = os.path.join(models_dir, CATBOOST_FILENAME)
    aux_path = os.path.join(models_dir, CHAMP_AUX_FILENAME)
    hmm_path = os.path.join(models_dir, HMM_FILENAME)
    manifest_path = os.path.join(models_dir, MANIFEST_FILENAME)

    joblib.dump(trained_lgbm, lgbm_path, compress=3)
    joblib.dump(trained_xgb, xgb_path, compress=3)
    if trained_cat is not None:
        joblib.dump(trained_cat, cat_path, compress=3)
    aux_bundle = {
        "xgb_sec5": trained_xgb5,
        "qt": qt,
        "mlp_160_a": mlp_160_a,
        "mlp_160_b": mlp_160_b,
        "mlp_256_tanh": mlp_256_tanh,
        "mlp_256_128_relu": mlp_256_128_relu,
    }
    joblib.dump(aux_bundle, aux_path, compress=3)
    joblib.dump(trained_hmm, hmm_path, compress=3)

    manifest = {
        "dataset": "NSE_COMPLETE_MAX_HISTORY_V3_INTERSTOCK_GRAPH",
        "ensemble_mode": "champion_zstack_v3",
        "expert_weights": expert_weights,
        "expert_stats": expert_stats,
        "win_prob_cal_a": round(cal_a, 6),
        "win_prob_cal_b": round(cal_b, 6),
        "universe_stocks": int(full_panel["ticker"].nunique()),
        "date_range": f"{full_panel['date'].min().date()} -> {full_panel['date'].max().date()}",
        "feature_names": FEATURE_COLUMNS,
        "base_features": BASE_FEATURE_COLUMNS,
        "rank_source_features": RANK_SOURCE_COLUMNS,
        "regime_features": REGIME_FEATURE_COLUMNS,
        "horizon_days": horizon_days,
        "purge_days": purge_days,
        "train_rows": int(len(pre_oos_df)),
        "fit_rows": int(len(fit_df)),
        "es_rows": int(len(es_df)),
        "val_rows": int(len(val_df)),
        "train_end_date": str(es_cutoff.date()),
        "val_start_date": str(val_start.date()),
        "validation_ic": ens_ic,
        "validation_icir": ens_icir,
        "pooled_ic": pooled_ic,
        "logreg_baseline_ic": logreg_ic,
        "lgbm_ic": lgbm_ic,
        "xgb_ic": xgb_ic,
        "xgb5_ic": xgb5_ic,
        "catboost_ic": cat_ic if trained_cat is not None else None,
        "neural_committee_ic": mlp_ic,
        "liq10_ic": liq10_ic,
        "nifty500_ic": n500_ic,
        "val_auc": val_auc,
        "val_brier": val_brier,
        "top_decile_excess_ret": deciles["top_decile_excess_ret"],
        "bottom_decile_excess_ret": deciles["bottom_decile_excess_ret"],
        "decile_spread": deciles["decile_spread"],
        "top_decile_win_rate": deciles["top_decile_win_rate"],
        "top_feature_importances": top_importances,
        "gates_passed": bool(gates_passed),
        "hmm_state_map": hmm_state_map,
        "rank_quantiles": rank_quantiles,
        "win_prob_quantiles": win_prob_quantiles,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    reset_ml_cache()
    cat_kb = f", {CATBOOST_FILENAME} ({os.path.getsize(cat_path)/1024:.0f} KB)" if trained_cat is not None else ""
    logger.info(
        f"[Export] Saved V3 CHAMP_A artifacts to {models_dir}: "
        f"{LGBM_FILENAME} ({os.path.getsize(lgbm_path)/1024:.0f} KB), "
        f"{XGB_FILENAME} ({os.path.getsize(xgb_path)/1024:.0f} KB){cat_kb}, "
        f"{CHAMP_AUX_FILENAME} ({os.path.getsize(aux_path)/1024:.0f} KB), "
        f"{HMM_FILENAME} ({os.path.getsize(hmm_path)/1024:.0f} KB), "
        f"{MANIFEST_FILENAME}"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Train Offline Max-Scale NSE Multi-Sector ML Swing Ranker + HMM")
    parser.add_argument("--refresh-data", action="store_true", help="Force fresh max-history OHLCV download to Parquet")
    parser.add_argument("--refresh-features", action="store_true", help="Force recompute cross-stock feature cache")
    parser.add_argument("--universe-limit", type=int, default=None, help="Optional limit on NSE stocks")
    parser.add_argument("--horizon-days", type=int, default=20, help="Triple-barrier horizon trading days")
    parser.add_argument("--purge-days", type=int, default=20, help="Walk-forward embargo gap in trading days")
    parser.add_argument("--min-turnover-inr", type=float, default=1e7, help="Min 20d avg daily INR turnover (default ₹1 Cr)")
    parser.add_argument("--force-save", action="store_true", help="Save artifacts even if acceptance gates fail")
    args = parser.parse_args()

    train_and_export(
        refresh_data=args.refresh_data,
        refresh_features=args.refresh_features,
        universe_limit=args.universe_limit,
        horizon_days=args.horizon_days,
        purge_days=args.purge_days,
        min_turnover_inr=args.min_turnover_inr,
        force_save=args.force_save,
    )


if __name__ == "__main__":
    main()
