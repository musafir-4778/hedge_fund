"""ml_ranker.py — Fast CPU Inference & Shared Feature Engine for Stage -1 ML Ranking.

Loads lightweight offline-trained `.joblib` artifacts (`lgbm_swing_ranker.joblib`,
`xgb_swing_ranker.joblib`, `hmm_regime_model.joblib`, `feature_manifest.json`) in
~150ms on CPU, ensures zero train/serve skew by sharing exact feature computation
with `train_ml_ranker.py`, and falls back cleanly when models are absent.
"""

import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import BENCHMARK_TICKER, VIX_TICKER
from data_tools import compute_atr, compute_wilder_rsi, get_yf_session

logger = logging.getLogger("wealth_agent_office.ml_ranker")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
LGBM_FILENAME = "lgbm_swing_ranker.joblib"
XGB_FILENAME = "xgb_swing_ranker.joblib"
CATBOOST_FILENAME = "catboost_swing_ranker.joblib"
CHAMP_AUX_FILENAME = "champ_auxiliary_experts.joblib"
HMM_FILENAME = "hmm_regime_model.joblib"
MANIFEST_FILENAME = "feature_manifest.json"

NSE_SECTOR_INDEX_TICKERS: Dict[str, str] = {
    "FINANCIALS": "^NSEBANK",
    "IT": "^CNXIT",
    "AUTO": "^CNXAUTO",
    "PHARMA_HEALTH": "^CNXPHARMA",
    "FMCG": "^CNXFMCG",
    "CONSUMER_DISC": "^CNXFMCG",
    "METALS_CHEM": "^CNXMETAL",
    "ENERGY_POWER": "^CNXENERGY",
    "INFRA_CAPGOODS": "^CNXINFRA",
    "REALTY_TELECOM": "^CNXREALTY",
}

INDUSTRY_TO_SECTOR_GROUP: Dict[str, str] = {
    "Financial Services": "FINANCIALS",
    "Information Technology": "IT",
    "Automobile and Auto Components": "AUTO",
    "Automobile": "AUTO",
    "Healthcare": "PHARMA_HEALTH",
    "Pharmaceuticals": "PHARMA_HEALTH",
    "Fast Moving Consumer Goods": "FMCG",
    "Consumer Durables": "CONSUMER_DISC",
    "Consumer Services": "CONSUMER_DISC",
    "Consumer Cyclical": "CONSUMER_DISC",
    "Textiles": "CONSUMER_DISC",
    "Media Entertainment & Publication": "CONSUMER_DISC",
    "Metals & Mining": "METALS_CHEM",
    "Chemicals": "METALS_CHEM",
    "Oil Gas & Consumable Fuels": "ENERGY_POWER",
    "Power": "ENERGY_POWER",
    "Utilities": "ENERGY_POWER",
    "Capital Goods": "INFRA_CAPGOODS",
    "Construction": "INFRA_CAPGOODS",
    "Construction Materials": "INFRA_CAPGOODS",
    "Services": "INFRA_CAPGOODS",
    "Industrials": "INFRA_CAPGOODS",
    "Diversified": "INFRA_CAPGOODS",
    "Forest Materials": "INFRA_CAPGOODS",
    "Realty": "REALTY_TELECOM",
    "Telecommunication": "REALTY_TELECOM",
}

GLOBAL_FACTOR_TICKERS: List[str] = ["^IXIC", "BZ=F", "USDINR=X"]

RANK_SOURCE_COLUMNS: List[str] = [
    "rs_alpha_21d",
    "rs_alpha_63d",
    "volume_ratio_20d",
    "dist_52w_high_pct",
    "atr_14_pct",
    "turnover_log",
    "stock_vs_peer_rel_21d",
    "sector_idx_rel_21d",
    "idiosyncratic_rs_21d",
    "corr_nifty_63d",
    "sharpe_21d",
    "kaufman_eff_21d",
    "up_vol_share_20d",
    "clv_20d_mean",
    "bb_squeeze_20_63",
    "idio_vol_21d",
]

# Raw continuous columns computed per ticker before cross-sectional & peer calculations
BASE_FEATURE_COLUMNS: List[str] = [
    "rs_alpha_21d",
    "rs_alpha_63d",
    "ret_5d",
    "ret_21d",
    "dist_sma20_pct",
    "dist_sma50_pct",
    "dist_sma200_pct",
    "dist_52w_high_pct",
    "dist_52w_low_pct",
    "sma50_above_sma200",
    "sma20_vs_sma50_pct",
    "atr_14_pct",
    "volume_ratio_20d",
    "rsi_14",
    "rsi_2",
    "volatility_21d",
    "turnover_log",
    "nifty_dist_sma50_pct",
    "nifty_trend_63d",
    "india_vix",
    "above_sma50",
    "corr_nifty_63d",
    "beta_nifty_63d",
    "idiosyncratic_rs_21d",
    "sector_idx_rel_5d",
    "sector_idx_rel_21d",
    "corr_sector_idx_63d",
    "global_spillover_5d",
    # V2 overnight/intraday microstructure, VCP geometry, volume-price accumulation & asymmetric betas
    "overnight_gap_5d",
    "intraday_ret_5d",
    "overnight_vs_intraday_20d",
    "clv_5d_mean",
    "clv_20d_mean",
    "atr_contraction_5_20",
    "bb_width_20d",
    "bb_squeeze_20_63",
    "dist_20d_high_pct",
    "drawdown_63d",
    "up_down_vol_ratio_21d",
    "ret_skew_21d",
    "up_vol_share_20d",
    "vol_trend_5_20",
    "pv_corr_20d",
    "amihud_illiq_20d",
    "rs_alpha_5d",
    "rs_alpha_126d",
    "mom_6_1",
    "mom_accel_21_63",
    "kaufman_eff_21d",
    "pos_days_frac_21d",
    "sharpe_21d",
    "sharpe_63d",
    "beta_up_63d",
    "beta_down_63d",
    "idio_vol_21d",
]

# Multi-stock peer spillover columns computed via leave-one-out sector peer grouping & date breadth
PEER_INTERACTION_FEATURES: List[str] = [
    "peer_ret_5d_mean",
    "peer_ret_21d_mean",
    "stock_vs_peer_rel_5d",
    "stock_vs_peer_rel_21d",
    "peer_leader_gap_5d",
    "peer_breadth_sma50",
    "sector_rank_21d",
    "sector_dispersion_21d",
    "peer_topliq_ret_5d",
    "stock_vs_liq_leader_5d",
    "peer_up_vol_mean",
    "within_sec_rank_rs21",
    "within_sec_rank_clv20",
    "within_sec_rank_sharpe21",
    "mkt_breadth_sma50",
    "mkt_dispersion_21d",
]

# Stationary stock + liquidity cue + microstructure + cross-stock peer + empirical covariance features (83 total)
STATIONARY_STOCK_FEATURES: List[str] = [
    "rs_alpha_21d",
    "rs_alpha_63d",
    "ret_5d",
    "ret_21d",
    "dist_sma20_pct",
    "dist_sma50_pct",
    "dist_sma200_pct",
    "dist_52w_high_pct",
    "dist_52w_low_pct",
    "sma50_above_sma200",
    "sma20_vs_sma50_pct",
    "atr_14_pct",
    "volume_ratio_20d",
    "rsi_14",
    "rsi_2",
    "volatility_21d",
    "turnover_log",
    "corr_nifty_63d",
    "beta_nifty_63d",
    "idiosyncratic_rs_21d",
    "sector_idx_rel_5d",
    "sector_idx_rel_21d",
    "corr_sector_idx_63d",
    "global_spillover_5d",
    "overnight_gap_5d",
    "intraday_ret_5d",
    "overnight_vs_intraday_20d",
    "clv_5d_mean",
    "clv_20d_mean",
    "atr_contraction_5_20",
    "bb_width_20d",
    "bb_squeeze_20_63",
    "dist_20d_high_pct",
    "drawdown_63d",
    "up_down_vol_ratio_21d",
    "ret_skew_21d",
    "up_vol_share_20d",
    "vol_trend_5_20",
    "pv_corr_20d",
    "amihud_illiq_20d",
    "rs_alpha_5d",
    "rs_alpha_126d",
    "mom_6_1",
    "mom_accel_21_63",
    "kaufman_eff_21d",
    "pos_days_frac_21d",
    "sharpe_21d",
    "sharpe_63d",
    "beta_up_63d",
    "beta_down_63d",
    "idio_vol_21d",
] + PEER_INTERACTION_FEATURES

CROSS_SECTIONAL_RANK_COLUMNS: List[str] = [f"rank_{c}" for c in RANK_SOURCE_COLUMNS]
FEATURE_COLUMNS: List[str] = STATIONARY_STOCK_FEATURES + CROSS_SECTIONAL_RANK_COLUMNS
REGIME_FEATURE_COLUMNS: List[str] = [
    "nifty_ret_5d",
    "nifty_ret_21d",
    "nifty_vol_21d",
    "nifty_dist_sma50_pct",
    "india_vix",
]

_CACHE_LOCK = threading.Lock()
_ARTIFACT_CACHE: Dict[str, Dict[str, Any]] = {}


def reset_ml_cache() -> None:
    """Clears in-memory cached `.joblib` artifacts (primarily for unit tests or hot-reloads)."""
    with _CACHE_LOCK:
        _ARTIFACT_CACHE.clear()


def map_industry_to_sector_group(industry: Optional[str]) -> str:
    """Maps raw NSE Industry or ticker sector label into a canonical peer sector group."""
    raw = (industry or "").strip()
    if raw in INDUSTRY_TO_SECTOR_GROUP:
        return INDUSTRY_TO_SECTOR_GROUP[raw]
    low = raw.lower()
    if any(k in low for k in ("bank", "finan", "nbfc", "insur", "capital market")):
        return "FINANCIALS"
    if any(k in low for k in ("tech", "software", "it ", "computer")):
        return "IT"
    if any(k in low for k in ("auto", "tyre", "tractor")):
        return "AUTO"
    if any(k in low for k in ("pharma", "health", "hospital", "medic")):
        return "PHARMA_HEALTH"
    if "fmcg" in low or "food" in low or "beverage" in low or "agri" in low:
        return "FMCG"
    if any(k in low for k in ("metal", "steel", "chem", "alumin", "mining", "cement")):
        return "METALS_CHEM"
    if any(k in low for k in ("oil", "gas", "power", "energy", "petro", "utilit")):
        return "ENERGY_POWER"
    if any(k in low for k in ("realty", "real estate", "telecom")):
        return "REALTY_TELECOM"
    if any(k in low for k in ("retail", "consumer", "textile", "media", "hotel")):
        return "CONSUMER_DISC"
    return "INFRA_CAPGOODS"


def load_nse_sector_lookup() -> Dict[str, str]:
    """Loads ticker->sector_group lookup from cached NSE CSVs (`TotalMarket`, `Nifty500`, `nse_sector_map`)."""
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    mapping: Dict[str, str] = {}
    for fname in ("nse_sector_map.csv", "ind_nifty500list.csv", "ind_niftytotalmarket_list.csv"):
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_csv(fpath)
            if "Symbol" in df.columns and "Industry" in df.columns:
                for _, row in df.iterrows():
                    sym = str(row["Symbol"]).strip()
                    if not sym:
                        continue
                    t_ns = sym if sym.endswith((".NS", ".BO")) else f"{sym}.NS"
                    mapping[t_ns] = map_industry_to_sector_group(str(row["Industry"]))
            elif "ticker" in df.columns and "sector_group" in df.columns:
                for _, row in df.iterrows():
                    t_ns = str(row["ticker"]).strip()
                    if t_ns:
                        mapping[t_ns] = str(row["sector_group"]).strip()
        except Exception:
            pass
    return mapping


def _normalize_dt_index(obj: Any) -> Any:
    """Sorts index ascending, strips tz, normalizes calendar dates, and removes duplicate dates."""
    if obj is None or len(obj) == 0:
        return obj
    out = obj.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def compute_benchmark_context_series(
    nifty_close: pd.Series,
    vix_close: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Computes strictly backward-looking daily benchmark and VIX regime features on Nifty dates."""
    nc = _normalize_dt_index(pd.Series(nifty_close).dropna().astype(float))
    if nc.empty:
        return pd.DataFrame(
            columns=["nifty_close", "nifty_ret_5d", "nifty_ret_20d", "nifty_ret_21d", "nifty_ret_62d",
                     "nifty_trend_63d", "nifty_dist_sma50_pct", "nifty_vol_21d", "india_vix"]
        )

    nifty_sma50 = nc.rolling(50, min_periods=20).mean()
    ret_1d = nc.pct_change()
    ctx = pd.DataFrame(index=nc.index)
    ctx["nifty_close"] = nc
    ctx["nifty_ret_1d"] = ret_1d
    ctx["nifty_ret_5d"] = (nc / nc.shift(5)) - 1.0
    ctx["nifty_ret_20d"] = (nc / nc.shift(20)) - 1.0
    ctx["nifty_ret_21d"] = ctx["nifty_ret_20d"]
    ctx["nifty_ret_62d"] = (nc / nc.shift(62)) - 1.0
    ctx["nifty_ret_125d"] = (nc / nc.shift(125)) - 1.0
    ctx["nifty_trend_63d"] = ctx["nifty_ret_62d"]
    ctx["nifty_dist_sma50_pct"] = (nc / nifty_sma50.replace(0.0, np.nan)) - 1.0
    ctx["nifty_vol_21d"] = ret_1d.rolling(21, min_periods=10).std() * np.sqrt(252.0)

    if vix_close is not None and len(vix_close) > 0:
        vc = _normalize_dt_index(pd.Series(vix_close).dropna().astype(float))
        ctx["india_vix"] = vc.reindex(ctx.index).ffill().bfill().fillna(15.5)
    else:
        ctx["india_vix"] = 15.5

    return ctx.replace([np.inf, -np.inf], np.nan)


def compute_auxiliary_factor_context(
    sector_series_map: Optional[Dict[str, pd.Series]] = None,
    global_series_map: Optional[Dict[str, pd.Series]] = None,
) -> Dict[str, pd.DataFrame]:
    """Precomputes causal 1d/5d/21d returns for NSE Sectoral Indices and timezone-safe Global Factors.

    Global benchmarks (^IXIC, BZ=F, USDINR=X) are shifted forward 1 trading bar so US close on date T
    (which settles early morning IST before NSE open on T+1) never leaks future info into NSE Close_T.
    """
    sector_ctx: Dict[str, pd.DataFrame] = {}
    for sym, s in (sector_series_map or {}).items():
        sc = _normalize_dt_index(pd.Series(s).dropna().astype(float))
        if len(sc) < 25:
            continue
        sdf = pd.DataFrame(index=sc.index)
        sdf["ret_1d"] = sc.pct_change()
        sdf["ret_5d"] = (sc / sc.shift(5).replace(0.0, np.nan)) - 1.0
        sdf["ret_21d"] = (sc / sc.shift(20).replace(0.0, np.nan)) - 1.0
        sector_ctx[sym] = sdf.replace([np.inf, -np.inf], np.nan)

    global_ctx: Dict[str, pd.DataFrame] = {}
    for sym, s in (global_series_map or {}).items():
        gc = _normalize_dt_index(pd.Series(s).dropna().astype(float))
        if len(gc) < 25:
            continue
        # Shift by 1 bar so NSE day T observes strictly prior global session closes (T-1)
        gc_lag = gc.shift(1)
        gdf = pd.DataFrame(index=gc.index)
        gdf["ret_1d"] = gc_lag.pct_change()
        gdf["ret_5d"] = (gc_lag / gc_lag.shift(5).replace(0.0, np.nan)) - 1.0
        global_ctx[sym] = gdf.replace([np.inf, -np.inf], np.nan)

    return {"sectors": sector_ctx, "globals": global_ctx}


def compute_ticker_feature_frame(
    ticker: str,
    df_ticker: pd.DataFrame,
    nifty_close: pd.Series,
    vix_close: Optional[pd.Series] = None,
    bench_ctx: Optional[pd.DataFrame] = None,
    sector_group: Optional[str] = None,
    aux_ctx: Optional[Dict[str, Dict[str, pd.DataFrame]]] = None,
    latest_only: bool = False,
) -> pd.DataFrame:
    """Computes strictly backward-looking daily ML, cross-market covariance, and index-relative features."""
    if df_ticker is None or df_ticker.empty or len(df_ticker) < 63:
        return pd.DataFrame()

    df = df_ticker.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = _normalize_dt_index(df)
    required_cols = {"High", "Low", "Close", "Volume"}
    if not required_cols.issubset(set(df.columns)):
        return pd.DataFrame()

    df = df.dropna(subset=["Close", "High", "Low"]).copy()
    if len(df) < 63:
        return pd.DataFrame()

    if bench_ctx is None:
        bench_ctx = compute_benchmark_context_series(nifty_close, vix_close=vix_close)

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    open_p = df["Open"].fillna(close).astype(float) if "Open" in df.columns else close.copy()
    open_p = open_p.where(open_p > 0.0, close)
    vol = df["Volume"].fillna(0.0).astype(float).clip(lower=0.0)

    if bench_ctx is not None and not bench_ctx.empty:
        aligned_bm = bench_ctx.reindex(df.index, method="ffill")
        bm_ret1d = aligned_bm["nifty_ret_1d"].fillna(0.0)
        bm_ret5 = aligned_bm["nifty_ret_5d"].fillna(0.0)
        bm_ret20 = aligned_bm["nifty_ret_20d"].fillna(0.0)
        bm_ret62 = aligned_bm["nifty_ret_62d"].fillna(0.0)
        bm_ret125 = aligned_bm["nifty_ret_125d"].fillna(bm_ret62) if "nifty_ret_125d" in aligned_bm.columns else bm_ret62
        nifty_dist_sma50 = aligned_bm["nifty_dist_sma50_pct"].fillna(0.0)
        nifty_trend_63 = aligned_bm["nifty_trend_63d"].fillna(0.0)
        india_vix = aligned_bm["india_vix"].fillna(15.5)
    else:
        bm_ret1d = pd.Series(0.0, index=df.index)
        bm_ret5 = pd.Series(0.0, index=df.index)
        bm_ret20 = pd.Series(0.0, index=df.index)
        bm_ret62 = pd.Series(0.0, index=df.index)
        bm_ret125 = pd.Series(0.0, index=df.index)
        nifty_dist_sma50 = pd.Series(0.0, index=df.index)
        nifty_trend_63 = pd.Series(0.0, index=df.index)
        india_vix = pd.Series(15.5, index=df.index)

    sma_20 = close.rolling(20, min_periods=20).mean()
    std_20 = close.rolling(20, min_periods=20).std()
    sma_50 = close.rolling(50, min_periods=50).mean()
    sma_200 = close.rolling(200, min_periods=60).mean()
    high_20d = high.rolling(20, min_periods=15).max()
    high_63d = close.rolling(63, min_periods=20).max()
    high_52w = high.rolling(252, min_periods=63).max()
    low_52w = low.rolling(252, min_periods=63).min()

    ret_1d = close.pct_change()
    ret_5d = (close / close.shift(5).replace(0.0, np.nan)) - 1.0
    ret_21d = (close / close.shift(20).replace(0.0, np.nan)) - 1.0
    ret_63d = (close / close.shift(62).replace(0.0, np.nan)) - 1.0
    ret_126d = (close / close.shift(125).replace(0.0, np.nan)) - 1.0

    # Empirical 63d Nifty market coupling, upside/downside betas & idiosyncratic residual alpha
    bm_var = bm_ret1d.rolling(63, min_periods=20).var()
    cov_bm = ret_1d.rolling(63, min_periods=20).cov(bm_ret1d)
    beta_nifty = (cov_bm / bm_var.replace(0.0, np.nan)).clip(-1.0, 3.0).fillna(1.0)
    corr_nifty = ret_1d.rolling(63, min_periods=20).corr(bm_ret1d).fillna(0.0)
    idio_rs_21d = ret_21d - (beta_nifty * bm_ret20)

    up_bm = bm_ret1d.where(bm_ret1d > 0.0)
    dn_bm = bm_ret1d.where(bm_ret1d < 0.0)
    up_stk = ret_1d.where(bm_ret1d > 0.0)
    dn_stk = ret_1d.where(bm_ret1d < 0.0)
    beta_up = (
        up_stk.rolling(63, min_periods=10).cov(up_bm)
        / up_bm.rolling(63, min_periods=10).var().replace(0.0, np.nan)
    ).clip(-1.5, 3.5).fillna(beta_nifty)
    beta_dn = (
        dn_stk.rolling(63, min_periods=10).cov(dn_bm)
        / dn_bm.rolling(63, min_periods=10).var().replace(0.0, np.nan)
    ).clip(-1.5, 3.5).fillna(beta_nifty)
    idio_ret_1d = ret_1d - (beta_nifty * bm_ret1d)
    idio_vol_21d = idio_ret_1d.rolling(21, min_periods=15).std().fillna(0.0)

    # Sector Index coupling & relative strength vs own NSE Sectoral Index
    eff_sector_group = sector_group or "INFRA_CAPGOODS"
    sec_idx_sym = NSE_SECTOR_INDEX_TICKERS.get(eff_sector_group, "^NSEI")
    sec_ctx = (aux_ctx or {}).get("sectors", {}).get(sec_idx_sym)
    if sec_ctx is not None and not sec_ctx.empty:
        aligned_sec = sec_ctx.reindex(df.index, method="ffill")
        sec_rel_5d = ret_5d - aligned_sec["ret_5d"].fillna(ret_5d)
        sec_rel_21d = ret_21d - aligned_sec["ret_21d"].fillna(ret_21d)
        corr_sec_63d = ret_1d.rolling(63, min_periods=20).corr(aligned_sec["ret_1d"].fillna(0.0)).fillna(0.0)
    else:
        sec_rel_5d = ret_5d - bm_ret5
        sec_rel_21d = ret_21d - bm_ret20
        corr_sec_63d = corr_nifty

    # Global cross-asset rolling 63d empirical factor spillover (lagged 1 bar cleanly)
    global_spillover_5d = pd.Series(0.0, index=df.index)
    globals_map = (aux_ctx or {}).get("globals", {})
    for g_sym, g_df in globals_map.items():
        if g_df is None or g_df.empty:
            continue
        aligned_g = g_df.reindex(df.index, method="ffill")
        g_r1 = aligned_g["ret_1d"].fillna(0.0)
        g_r5 = aligned_g["ret_5d"].fillna(0.0)
        g_var = g_r1.rolling(63, min_periods=20).var()
        g_cov = ret_1d.rolling(63, min_periods=20).cov(g_r1)
        g_beta = (g_cov / g_var.replace(0.0, np.nan)).clip(-1.5, 1.5).fillna(0.0)
        global_spillover_5d = global_spillover_5d + (g_beta * g_r5)

    atr_14 = compute_atr(df, period=14).fillna(close * 0.02)
    atr_5 = compute_atr(df, period=5).fillna(atr_14)
    atr_20 = compute_atr(df, period=20).fillna(atr_14)
    vol_sma5 = vol.rolling(5, min_periods=5).mean()
    vol_sma20 = vol.rolling(20, min_periods=20).mean()
    rsi_14 = compute_wilder_rsi(close, period=14)
    rsi_2 = compute_wilder_rsi(close, period=2)
    rupee_vol = (close * vol).clip(lower=0.0)
    turnover_20d = rupee_vol.rolling(20, min_periods=20).mean().clip(lower=0.0)

    # Overnight vs Intraday Microstructure & Close Location Value (CLV)
    prev_close = close.shift(1).replace(0.0, np.nan)
    on_ret = ((open_p / prev_close) - 1.0).clip(-0.25, 0.25).fillna(0.0)
    id_ret = ((close / open_p) - 1.0).clip(-0.25, 0.25).fillna(0.0)
    overnight_gap_5d = on_ret.rolling(5, min_periods=3).mean()
    intraday_ret_5d = id_ret.rolling(5, min_periods=3).mean()
    overnight_vs_intraday_20d = (
        id_ret.rolling(20, min_periods=10).mean() - on_ret.rolling(20, min_periods=10).mean()
    )
    hl_span = (high - low).replace(0.0, np.nan)
    clv = (((2.0 * close) - high - low) / hl_span).clip(-1.0, 1.0).fillna(0.0)
    clv_5d_mean = clv.rolling(5, min_periods=3).mean()
    clv_20d_mean = clv.rolling(20, min_periods=10).mean()

    # Minervini VCP Volatility Contraction, Bollinger Squeeze, Up/Down Semivol & Return Skew
    vol_21d = ret_1d.rolling(21, min_periods=15).std()
    vol_63d = ret_1d.rolling(63, min_periods=20).std()
    bb_width_20d = (4.0 * std_20 / sma_20.replace(0.0, np.nan)).clip(0.0, 2.0)
    bb_width_63 = (
        4.0
        * close.rolling(63, min_periods=25).std()
        / close.rolling(63, min_periods=25).mean().replace(0.0, np.nan)
    ).replace(0.0, np.nan)
    bb_squeeze_20_63 = (bb_width_20d / bb_width_63).clip(0.1, 4.0).fillna(1.0)
    atr_contraction_5_20 = (atr_5 / atr_20.replace(0.0, np.nan)).clip(0.1, 4.0).fillna(1.0)

    up_sq = np.square(np.maximum(ret_1d.fillna(0.0), 0.0))
    dn_sq = np.square(np.minimum(ret_1d.fillna(0.0), 0.0))
    up_rms = np.sqrt(pd.Series(up_sq, index=df.index).rolling(21, min_periods=10).mean())
    dn_rms = np.sqrt(pd.Series(dn_sq, index=df.index).rolling(21, min_periods=10).mean())
    up_down_vol_ratio_21d = np.log((up_rms + 1e-4) / (dn_rms + 1e-4)).clip(-3.0, 3.0)
    ret_skew_21d = ret_1d.rolling(21, min_periods=15).skew().clip(-3.0, 3.0).fillna(0.0)

    # Institutional Up-Volume Accumulation, Price-Volume Correlation & Amihud Illiquidity
    up_rv = rupee_vol.where(ret_1d > 0.0, 0.0).rolling(20, min_periods=10).sum()
    tot_rv = rupee_vol.rolling(20, min_periods=10).sum().replace(0.0, np.nan)
    up_vol_share_20d = (up_rv / tot_rv).clip(0.0, 1.0).fillna(0.5)
    vol_trend_5_20 = (vol_sma5 / vol_sma20.replace(0.0, np.nan)).clip(0.0, 10.0).fillna(1.0)
    pv_corr_20d = ret_1d.rolling(20, min_periods=12).corr(np.log1p(vol)).fillna(0.0)
    amihud_raw = (ret_1d.abs() / rupee_vol.clip(lower=1e5)) * 1e8
    amihud_illiq_20d = np.log1p(amihud_raw.rolling(20, min_periods=10).mean().clip(lower=0.0, upper=1e6)).fillna(0.0)

    # Frog-in-the-Pan Trend Smoothness & Multi-Scale Risk-Adjusted Momentum
    abs_diff_sum = close.diff().abs().rolling(20, min_periods=15).sum().replace(0.0, np.nan)
    kaufman_eff_21d = ((close - close.shift(20)).abs() / abs_diff_sum).clip(0.0, 1.0).fillna(0.0)
    pos_days_frac_21d = (ret_1d > 0.0).astype(float).rolling(21, min_periods=15).mean().fillna(0.5)
    sharpe_21d = (ret_21d / (vol_21d * np.sqrt(20.0)).clip(lower=0.02)).clip(-5.0, 5.0).fillna(0.0)
    sharpe_63d = (ret_63d / (vol_63d * np.sqrt(62.0)).clip(lower=0.03)).clip(-5.0, 5.0).fillna(0.0)

    out = pd.DataFrame(
        {
            "date": df.index,
            "ticker": ticker,
            "sector_group": eff_sector_group,
            "rs_alpha_21d": ret_21d - bm_ret20,
            "rs_alpha_63d": ret_63d - bm_ret62,
            "ret_5d": ret_5d,
            "ret_21d": ret_21d,
            "dist_sma20_pct": (close / sma_20.replace(0.0, np.nan)) - 1.0,
            "dist_sma50_pct": (close / sma_50.replace(0.0, np.nan)) - 1.0,
            "dist_sma200_pct": (close / sma_200.replace(0.0, np.nan)) - 1.0,
            "dist_52w_high_pct": (close / high_52w.replace(0.0, np.nan)) - 1.0,
            "dist_52w_low_pct": (close / low_52w.replace(0.0, np.nan)) - 1.0,
            "sma50_above_sma200": (sma_50 > sma_200).astype("float32"),
            "sma20_vs_sma50_pct": (sma_20 / sma_50.replace(0.0, np.nan)) - 1.0,
            "atr_14_pct": atr_14 / close.replace(0.0, np.nan),
            "volume_ratio_20d": (vol / vol_sma20.replace(0.0, np.nan)).clip(upper=20.0),
            "rsi_14": rsi_14,
            "rsi_2": rsi_2,
            "volatility_21d": vol_21d,
            "turnover_log": np.log1p(turnover_20d),
            "nifty_dist_sma50_pct": nifty_dist_sma50,
            "nifty_trend_63d": nifty_trend_63,
            "india_vix": india_vix,
            "above_sma50": (close > sma_50).astype("float32"),
            "corr_nifty_63d": corr_nifty,
            "beta_nifty_63d": beta_nifty,
            "idiosyncratic_rs_21d": idio_rs_21d,
            "sector_idx_rel_5d": sec_rel_5d,
            "sector_idx_rel_21d": sec_rel_21d,
            "corr_sector_idx_63d": corr_sec_63d,
            "global_spillover_5d": global_spillover_5d.clip(-0.30, 0.30),
            "overnight_gap_5d": overnight_gap_5d,
            "intraday_ret_5d": intraday_ret_5d,
            "overnight_vs_intraday_20d": overnight_vs_intraday_20d,
            "clv_5d_mean": clv_5d_mean,
            "clv_20d_mean": clv_20d_mean,
            "atr_contraction_5_20": atr_contraction_5_20,
            "bb_width_20d": bb_width_20d,
            "bb_squeeze_20_63": bb_squeeze_20_63,
            "dist_20d_high_pct": (close / high_20d.replace(0.0, np.nan)) - 1.0,
            "drawdown_63d": (close / high_63d.replace(0.0, np.nan)) - 1.0,
            "up_down_vol_ratio_21d": up_down_vol_ratio_21d,
            "ret_skew_21d": ret_skew_21d,
            "up_vol_share_20d": up_vol_share_20d,
            "vol_trend_5_20": vol_trend_5_20,
            "pv_corr_20d": pv_corr_20d,
            "amihud_illiq_20d": amihud_illiq_20d,
            "rs_alpha_5d": ret_5d - bm_ret5,
            "rs_alpha_126d": (ret_126d - bm_ret125).fillna(ret_63d - bm_ret62),
            "mom_6_1": (ret_126d - ret_21d).fillna(ret_63d - ret_21d),
            "mom_accel_21_63": (ret_21d - (ret_63d * (20.0 / 62.0))),
            "kaufman_eff_21d": kaufman_eff_21d,
            "pos_days_frac_21d": pos_days_frac_21d,
            "sharpe_21d": sharpe_21d,
            "sharpe_63d": sharpe_63d,
            "beta_up_63d": beta_up,
            "beta_down_63d": beta_dn,
            "idio_vol_21d": idio_vol_21d,
        }
    )

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["rs_alpha_63d", "dist_sma50_pct", "atr_14_pct", "volume_ratio_20d"])
    if out.empty:
        return pd.DataFrame()

    if latest_only:
        out = out.iloc[[-1]].copy()

    out = out.reset_index(drop=True)
    for col in BASE_FEATURE_COLUMNS:
        out[col] = out[col].astype("float32")
    return out


def add_peer_spillover_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized leave-one-out sector peer interactions per (date, sector_group)."""
    out = feature_df.copy()
    if out.empty:
        for col in PEER_INTERACTION_FEATURES:
            out[col] = np.float32(0.0)
        return out

    if "date" not in out.columns:
        out["date"] = pd.Timestamp.today().normalize()
    if "sector_group" not in out.columns:
        out["sector_group"] = "INFRA_CAPGOODS"

    grp = out.groupby(["date", "sector_group"], sort=False)
    cnt = grp["ret_5d"].transform("count").astype("float64")
    has_peers = cnt >= 3.0

    # Exact Leave-One-Out sums (stock i excluded from its own peer sector averages)
    sum_5d = grp["ret_5d"].transform("sum").astype("float64")
    sum_21d = grp["ret_21d"].transform("sum").astype("float64")
    above_col = out["above_sma50"] if "above_sma50" in out.columns else pd.Series(0.5, index=out.index)
    sum_sma50 = out.assign(_above=above_col).groupby(["date", "sector_group"], sort=False)["_above"].transform("sum").astype("float64")

    denom = np.maximum(cnt - 1.0, 1.0)
    peer_5d = np.where(has_peers, (sum_5d - out["ret_5d"].astype("float64")) / denom, 0.0)
    peer_21d = np.where(has_peers, (sum_21d - out["ret_21d"].astype("float64")) / denom, 0.0)
    peer_breadth = np.where(has_peers, (sum_sma50 - above_col.astype("float64")) / denom, 0.5)

    q90_map = grp["ret_5d"].quantile(0.90)
    q90_5d = (
        out.set_index(["date", "sector_group"])
        .index.map(q90_map)
        .to_numpy(dtype=np.float64)
    )
    disp_21d = grp["ret_21d"].transform("std").fillna(0.0).to_numpy(dtype=np.float64)

    out["peer_ret_5d_mean"] = pd.Series(peer_5d, index=out.index).fillna(0.0).astype("float32")
    out["peer_ret_21d_mean"] = pd.Series(peer_21d, index=out.index).fillna(0.0).astype("float32")
    out["stock_vs_peer_rel_5d"] = np.where(has_peers, out["ret_5d"].astype("float64") - peer_5d, 0.0).astype("float32")
    out["stock_vs_peer_rel_21d"] = np.where(has_peers, out["ret_21d"].astype("float64") - peer_21d, 0.0).astype("float32")
    out["peer_leader_gap_5d"] = np.where(has_peers, q90_5d - out["ret_5d"].astype("float64"), 0.0).astype("float32")
    out["peer_breadth_sma50"] = pd.Series(peer_breadth, index=out.index).clip(0.0, 1.0).astype("float32")
    out["sector_dispersion_21d"] = pd.Series(np.where(has_peers, disp_21d, 0.0), index=out.index).astype("float32")

    # Cross-sectional sector rotation rank across dates (0.5 if single/insufficient sector diversity)
    date_sec_counts = out.groupby("date")["sector_group"].transform("nunique")
    raw_sec_rank = out.groupby("date")["peer_ret_21d_mean"].rank(pct=True).fillna(0.5)
    out["sector_rank_21d"] = np.where(date_sec_counts >= 2, raw_sec_rank, 0.5).astype("float32")

    # V2 Date-wide causal market breadth & cross-sectional dispersion
    date_n = out.groupby("date")["ret_21d"].transform("count")
    has_mkt = date_n >= 5
    raw_mb = out.groupby("date")["above_sma50"].transform("mean").fillna(0.5) if "above_sma50" in out.columns else pd.Series(0.5, index=out.index)
    raw_md = out.groupby("date")["ret_21d"].transform("std").fillna(0.05) if "ret_21d" in out.columns else pd.Series(0.05, index=out.index)
    out["mkt_breadth_sma50"] = np.where(has_mkt, raw_mb, 0.5).astype("float32")
    out["mkt_dispersion_21d"] = np.where(has_mkt, raw_md, 0.05).astype("float32")

    # V2 Leave-one-out turnover-weighted sector liquid-leader spillover + peer up-volume + within-sector ranks
    tlog_arr = out["turnover_log"].fillna(15.0).to_numpy(dtype=np.float64) if "turnover_log" in out.columns else np.full(len(out), 15.0)
    w_liq = np.square(np.maximum(tlog_arr - 14.0, 0.25))
    r5_arr = out["ret_5d"].fillna(0.0).to_numpy(dtype=np.float64)
    uv_col = out["up_vol_share_20d"].fillna(0.5) if "up_vol_share_20d" in out.columns else pd.Series(0.5, index=out.index)
    out["_w"] = w_liq
    out["_wr5"] = w_liq * r5_arr
    out["_uv"] = uv_col.to_numpy(dtype=np.float64)

    sg = out.groupby(["date", "sector_group"], sort=False)
    cnt_np = cnt.to_numpy(dtype=np.float64)
    has_p_np = cnt_np >= 3.0
    sum_w = sg["_w"].transform("sum").to_numpy(dtype=np.float64)
    sum_wr5 = sg["_wr5"].transform("sum").to_numpy(dtype=np.float64)
    sum_uv = sg["_uv"].transform("sum").to_numpy(dtype=np.float64)

    denom_w = np.maximum(sum_w - w_liq, 1e-6)
    peer_topliq_r5 = np.where(has_p_np, (sum_wr5 - (w_liq * r5_arr)) / denom_w, 0.0)
    peer_uv = np.where(has_p_np, (sum_uv - out["_uv"].to_numpy(dtype=np.float64)) / np.maximum(cnt_np - 1.0, 1.0), 0.5)

    out["peer_topliq_ret_5d"] = pd.Series(peer_topliq_r5, index=out.index).fillna(0.0).clip(-0.5, 0.5).astype("float32")
    out["stock_vs_liq_leader_5d"] = np.where(has_p_np, peer_topliq_r5 - r5_arr, 0.0)
    out["stock_vs_liq_leader_5d"] = out["stock_vs_liq_leader_5d"].clip(-0.6, 0.6).astype("float32")
    out["peer_up_vol_mean"] = pd.Series(peer_uv, index=out.index).fillna(0.5).clip(0.0, 1.0).astype("float32")

    for src_c, dst_c in [
        ("rs_alpha_21d", "within_sec_rank_rs21"),
        ("clv_20d_mean", "within_sec_rank_clv20"),
        ("sharpe_21d", "within_sec_rank_sharpe21"),
    ]:
        if src_c in out.columns:
            ws = sg[src_c].rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
            out[dst_c] = np.where(has_p_np, ws, 0.5).astype("float32")
        else:
            out[dst_c] = np.float32(0.5)

    out = out.drop(columns=["_w", "_wr5", "_uv"])
    return out


def add_cross_sectional_ranks(
    feature_df: pd.DataFrame,
    rank_quantiles: Optional[Dict[str, Dict[str, List[float]]]] = None,
) -> pd.DataFrame:
    """Computes peer spillover features and cross-sectional percentile ranks per date."""
    out = add_peer_spillover_features(feature_df)
    if out.empty:
        for col in CROSS_SECTIONAL_RANK_COLUMNS:
            out[col] = np.nan
        return out

    date_counts = out.groupby("date")["date"].transform("count")
    use_group_rank = date_counts >= 5

    for col in RANK_SOURCE_COLUMNS:
        rank_col = f"rank_{col}"
        if col not in out.columns:
            out[rank_col] = np.float32(0.5)
            continue

        group_ranks = out.groupby("date")[col].rank(pct=True)
        if use_group_rank.all():
            out[rank_col] = group_ranks.fillna(0.5).astype("float32")
        else:
            q_info = (rank_quantiles or {}).get(col)
            if q_info and q_info.get("values") and q_info.get("probs"):
                interp_vals = np.interp(
                    out[col].fillna(0.0).to_numpy(dtype=np.float64),
                    np.asarray(q_info["values"], dtype=np.float64),
                    np.asarray(q_info["probs"], dtype=np.float64),
                )
                fallback_series = pd.Series(interp_vals, index=out.index)
            else:
                fallback_series = pd.Series(0.5, index=out.index)

            combined = np.where(use_group_rank, group_ranks.fillna(0.5), fallback_series)
            out[rank_col] = pd.Series(combined, index=out.index).astype("float32")

    return out


def load_ml_artifacts(
    models_dir: Optional[str] = None,
    force_reload: bool = False,
) -> Optional[Dict[str, Any]]:
    """Loads `.joblib` models and `feature_manifest.json` cleanly once per directory."""
    target_dir = os.path.abspath(models_dir or MODELS_DIR)
    with _CACHE_LOCK:
        if not force_reload and target_dir in _ARTIFACT_CACHE:
            return _ARTIFACT_CACHE[target_dir]

        lgbm_path = os.path.join(target_dir, LGBM_FILENAME)
        xgb_path = os.path.join(target_dir, XGB_FILENAME)
        cat_path = os.path.join(target_dir, CATBOOST_FILENAME)
        aux_path = os.path.join(target_dir, CHAMP_AUX_FILENAME)
        hmm_path = os.path.join(target_dir, HMM_FILENAME)
        manifest_path = os.path.join(target_dir, MANIFEST_FILENAME)

        if not (os.path.exists(lgbm_path) and os.path.exists(xgb_path) and os.path.exists(manifest_path)):
            return None

        try:
            import joblib

            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

            lgbm_model = joblib.load(lgbm_path)
            xgb_model = joblib.load(xgb_path)
            # Guarantee CPU inference on headless runners
            try:
                if hasattr(xgb_model, "set_params"):
                    xgb_model.set_params(device="cpu", n_jobs=1)
            except Exception:
                pass
            try:
                if hasattr(lgbm_model, "set_params"):
                    lgbm_model.set_params(n_jobs=1)
            except Exception:
                pass

            cat_model = None
            if os.path.exists(cat_path):
                try:
                    cat_model = joblib.load(cat_path)
                except Exception as ce:
                    logger.debug(f"[ML Ranker] Optional CatBoost load skipped: {ce}")

            aux_experts = None
            if os.path.exists(aux_path):
                try:
                    aux_experts = joblib.load(aux_path)
                    if isinstance(aux_experts, dict):
                        x5 = aux_experts.get("xgb_sec5")
                        if x5 is not None and hasattr(x5, "set_params"):
                            x5.set_params(device="cpu", n_jobs=1)
                except Exception as ae:
                    logger.debug(f"[ML Ranker] Optional auxiliary experts load skipped: {ae}")

            hmm_model = joblib.load(hmm_path) if os.path.exists(hmm_path) else None

            bundle = {
                "lgbm": lgbm_model,
                "xgb": xgb_model,
                "catboost": cat_model,
                "aux_experts": aux_experts,
                "hmm": hmm_model,
                "manifest": manifest,
                "models_dir": target_dir,
            }
            _ARTIFACT_CACHE[target_dir] = bundle
            return bundle
        except Exception as e:
            logger.warning(f"[ML Ranker] Failed to load ML artifacts from {target_dir}: {e}")
            return None


def _zscore_expert_output(
    raw_arr: np.ndarray,
    dates_arr: np.ndarray,
    fallback_mean: float = 0.0,
    fallback_std: float = 1.0,
) -> np.ndarray:
    """Standardizes expert output cross-sectionally per date, or via stored manifest stats for single rows."""
    arr = np.asarray(raw_arr, dtype=np.float64)
    if len(arr) >= 5:
        s = pd.Series(arr)
        g = s.groupby(dates_arr)
        m = g.transform("mean").to_numpy(dtype=np.float64)
        sd = g.transform("std").fillna(fallback_std).to_numpy(dtype=np.float64)
        sd = np.where(sd > 1e-8, sd, fallback_std if fallback_std > 1e-8 else 1.0)
        return np.clip((arr - m) / sd, -4.0, 4.0)
    sd = fallback_std if fallback_std > 1e-8 else 1.0
    return np.clip((arr - fallback_mean) / sd, -4.0, 4.0)


def score_candidates(
    feature_df: pd.DataFrame,
    models_dir: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Scores candidate rows using the V2 CHAMP_A Neural+GBDT ensemble (or legacy binary classifiers)."""
    if feature_df is None or feature_df.empty:
        return None

    bundle = load_ml_artifacts(models_dir=models_dir)
    if bundle is None:
        return None

    manifest = bundle["manifest"]
    feature_names: List[str] = manifest.get("feature_names") or FEATURE_COLUMNS
    rank_quantiles = manifest.get("rank_quantiles")

    try:
        df_scored = add_cross_sectional_ranks(feature_df, rank_quantiles=rank_quantiles)
        for col in feature_names:
            if col not in df_scored.columns:
                df_scored[col] = np.float32(0.0)

        X_f32 = (
            df_scored[feature_names]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype("float32")
        )
        dates_arr = pd.to_datetime(df_scored["date"]).to_numpy()
        X_np = np.ascontiguousarray(X_f32.to_numpy(dtype=np.float32))

        if manifest.get("ensemble_mode") == "champion_zstack_v2" and bundle.get("aux_experts"):
            aux = bundle["aux_experts"]
            weights = manifest.get("expert_weights", {})
            stats = manifest.get("expert_stats", {})

            def _norm_exp(key: str, raw: np.ndarray) -> np.ndarray:
                st = stats.get(key, {})
                return _zscore_expert_output(raw, dates_arr, float(st.get("mean", 0.0)), float(st.get("std", 1.0)))

            z_lgb = _norm_exp("lgb_rmse_sec10", bundle["lgbm"].predict(X_f32))
            z_xgb = _norm_exp("xgb_rmse_sec10", bundle["xgb"].predict(X_np))
            z_cat = (
                _norm_exp("cat_rmse_sec5", bundle["catboost"].predict(X_np))
                if bundle.get("catboost") is not None
                else np.zeros(len(df_scored), dtype=np.float64)
            )
            z_xgb5 = (
                _norm_exp("xgb_rmse_sec5", aux["xgb_sec5"].predict(X_np))
                if aux.get("xgb_sec5") is not None
                else np.zeros(len(df_scored), dtype=np.float64)
            )

            qt = aux.get("qt")
            z_mlp_parts: Dict[str, np.ndarray] = {}
            if qt is not None:
                X_q = qt.transform(X_np).astype(np.float32)

                def _mlp_score(mdl, key_name: str) -> np.ndarray:
                    pm = mdl.predict(X_q)
                    if pm.ndim == 1:
                        pm = pm[:, None]
                    col_zs = []
                    for j in range(pm.shape[1]):
                        cst = stats.get(f"{key_name}_col{j}", {})
                        col_zs.append(_zscore_expert_output(pm[:, j], dates_arr, float(cst.get("mean", 0.0)), float(cst.get("std", 1.0))))
                    return _norm_exp(key_name, np.mean(col_zs, axis=0))

                if aux.get("mlp_160_a") is not None and aux.get("mlp_160_b") is not None:
                    z160_a = _mlp_score(aux["mlp_160_a"], "mlp_160_a")
                    z160_b = _mlp_score(aux["mlp_160_b"], "mlp_160_b")
                    z_mlp_parts["mlp_160_80_2seed"] = _norm_exp("mlp_160_80_2seed", 0.5 * (z160_a + z160_b))
                if aux.get("mlp_256_tanh") is not None:
                    z_mlp_parts["mlp_256_64_tanh"] = _mlp_score(aux["mlp_256_tanh"], "mlp_256_64_tanh")
                if aux.get("mlp_128_relu") is not None:
                    z_mlp_parts["mlp_128_64_relu"] = _mlp_score(aux["mlp_128_relu"], "mlp_128_64_relu")

            expert_vecs = {
                "lgb_rmse_sec10": z_lgb,
                "xgb_rmse_sec10": z_xgb,
                "xgb_rmse_sec5": z_xgb5,
                "cat_rmse_sec5": z_cat,
                **z_mlp_parts,
            }
            w_sum = sum(float(weights.get(k, 0.0)) for k in expert_vecs) or 1.0
            ensemble_z = np.zeros(len(df_scored), dtype=np.float64)
            for k, vec in expert_vecs.items():
                ensemble_z += (float(weights.get(k, 0.0)) / w_sum) * vec

            cal_a = float(manifest.get("win_prob_cal_a", 0.45))
            cal_b = float(manifest.get("win_prob_cal_b", -0.05))
            ensemble_probs = np.clip(1.0 / (1.0 + np.exp(-(cal_a * ensemble_z + cal_b))), 0.01, 0.99)

            df_scored["ml_alpha_z"] = np.round(ensemble_z, 4)
            df_scored["lgbm_win_prob"] = np.round(1.0 / (1.0 + np.exp(-(cal_a * z_lgb + cal_b))), 4)
            df_scored["xgb_win_prob"] = np.round(1.0 / (1.0 + np.exp(-(cal_a * z_xgb + cal_b))), 4)
            df_scored["ml_win_prob"] = np.round(ensemble_probs, 4)
        else:
            lgbm_probs = np.asarray(bundle["lgbm"].predict_proba(X_f32)[:, 1], dtype=np.float64)
            xgb_probs = np.asarray(bundle["xgb"].predict_proba(X_f32)[:, 1], dtype=np.float64)
            prob_parts = [lgbm_probs, xgb_probs]
            if bundle.get("catboost") is not None:
                cat_probs = np.asarray(bundle["catboost"].predict_proba(X_f32)[:, 1], dtype=np.float64)
                prob_parts.append(cat_probs)
                df_scored["catboost_win_prob"] = np.round(cat_probs, 4)
            ensemble_probs = np.clip(np.mean(prob_parts, axis=0), 0.0, 1.0)

            df_scored["lgbm_win_prob"] = np.round(lgbm_probs, 4)
            df_scored["xgb_win_prob"] = np.round(xgb_probs, 4)
            df_scored["ml_win_prob"] = np.round(ensemble_probs, 4)

        if len(df_scored) > 1:
            df_scored["ml_rank_percentile"] = (
                df_scored["ml_win_prob"].rank(pct=True).round(4)
            )
        else:
            wp_q = manifest.get("win_prob_quantiles")
            if wp_q and wp_q.get("values") and wp_q.get("probs"):
                pct = float(
                    np.interp(
                        float(ensemble_probs[0]),
                        np.asarray(wp_q["values"], dtype=np.float64),
                        np.asarray(wp_q["probs"], dtype=np.float64),
                    )
                )
            else:
                pct = float(ensemble_probs[0])
            df_scored["ml_rank_percentile"] = round(float(np.clip(pct, 0.0, 1.0)), 4)

        return df_scored
    except Exception as e:
        logger.warning(f"[ML Ranker] Candidate scoring failed ({e}); falling back to deterministic score.")
        return None


def score_single_ticker(
    ticker: str,
    stock_df: Optional[pd.DataFrame] = None,
    nifty_close: Optional[pd.Series] = None,
    vix_close: Optional[pd.Series] = None,
    models_dir: Optional[str] = None,
) -> Optional[Dict[str, float]]:
    """Scores one ticker cleanly using loaded ML ensemble artifacts; returns None on failure/mock."""
    if load_ml_artifacts(models_dir=models_dir) is None:
        return None
    if not ticker or ticker.startswith(("TEST_", "MOCK_")):
        return None

    try:
        sector_lookup = load_nse_sector_lookup()
        sec_grp = sector_lookup.get(ticker, "INFRA_CAPGOODS")
        sec_idx_sym = NSE_SECTOR_INDEX_TICKERS.get(sec_grp, "^NSEI")
        sec_series_map: Dict[str, pd.Series] = {}
        glob_series_map: Dict[str, pd.Series] = {}

        if stock_df is None or nifty_close is None:
            sess = get_yf_session()
            import yfinance as yf

            dl_syms = list(
                dict.fromkeys([ticker, BENCHMARK_TICKER, VIX_TICKER, sec_idx_sym] + GLOBAL_FACTOR_TICKERS)
            )
            raw = yf.download(
                dl_syms,
                period="1y",
                interval="1d",
                group_by="ticker",
                session=sess,
                threads=True,
                progress=False,
            )
            if isinstance(raw.columns, pd.MultiIndex):
                lvl0 = set(raw.columns.get_level_values(0))
                if stock_df is None and ticker in lvl0:
                    stock_df = raw[ticker].dropna(how="all")
                if nifty_close is None and BENCHMARK_TICKER in lvl0:
                    nifty_close = raw[BENCHMARK_TICKER]["Close"].dropna()
                if vix_close is None and VIX_TICKER in lvl0:
                    vix_close = raw[VIX_TICKER]["Close"].dropna()
                if sec_idx_sym in lvl0:
                    sec_series_map[sec_idx_sym] = raw[sec_idx_sym]["Close"].dropna()
                for g_sym in GLOBAL_FACTOR_TICKERS:
                    if g_sym in lvl0:
                        glob_series_map[g_sym] = raw[g_sym]["Close"].dropna()

        if stock_df is None or stock_df.empty or nifty_close is None or nifty_close.empty:
            return None

        aux_ctx = compute_auxiliary_factor_context(sec_series_map, glob_series_map)
        feat = compute_ticker_feature_frame(
            ticker=ticker,
            df_ticker=stock_df,
            nifty_close=nifty_close,
            vix_close=vix_close,
            sector_group=sec_grp,
            aux_ctx=aux_ctx,
            latest_only=True,
        )
        if feat.empty:
            return None

        scored = score_candidates(feat, models_dir=models_dir)
        if scored is None or scored.empty:
            return None

        row = scored.iloc[-1]
        return {
            "ml_win_prob": float(row["ml_win_prob"]),
            "ml_rank_percentile": float(row["ml_rank_percentile"]),
        }
    except Exception as e:
        logger.debug(f"[ML Ranker] Single-ticker scoring skipped for {ticker}: {e}")
        return None


def predict_hmm_regime(
    nifty_close: pd.Series,
    vix_close: Optional[pd.Series] = None,
    models_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Infers current regime label and posterior confidence from trained 4-state Gaussian HMM."""
    bundle = load_ml_artifacts(models_dir=models_dir)
    if bundle is None or bundle.get("hmm") is None:
        return None

    try:
        ctx = compute_benchmark_context_series(nifty_close, vix_close=vix_close)
        reg_df = ctx[REGIME_FEATURE_COLUMNS].dropna()
        if len(reg_df) < 10:
            return None

        X_reg = reg_df.astype("float64").to_numpy()
        hmm_obj = bundle["hmm"]
        if isinstance(hmm_obj, dict) and "hmm" in hmm_obj:
            scaler = hmm_obj.get("scaler")
            hmm = hmm_obj["hmm"]
            if scaler is not None:
                X_reg = scaler.transform(X_reg)
        else:
            hmm = hmm_obj
        probs = hmm.predict_proba(X_reg)[-1]
        state_id = int(np.argmax(probs))
        state_map = bundle["manifest"].get("hmm_state_map", {})
        regime_label = state_map.get(str(state_id), "CHOPPY_RANGE")
        return {
            "hmm_state": state_id,
            "hmm_regime": regime_label,
            "hmm_confidence": round(float(probs[state_id]), 4),
        }
    except Exception as e:
        logger.debug(f"[ML Ranker] HMM regime inference skipped: {e}")
        return None
