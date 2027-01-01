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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import BENCHMARK_TICKER, VIX_TICKER
from data_tools import compute_atr, compute_wilder_rsi, get_yf_session

logger = logging.getLogger("wealth_agent_office.ml_ranker")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
LGBM_FILENAME = "lgbm_swing_ranker.joblib"
XGB_FILENAME = "xgb_swing_ranker.joblib"
CATBOOST_FILENAME = "catboost_swing_ranker.joblib"
CHAMP_AUX_FILENAME = "champ_auxiliary_experts.joblib"
HMM_FILENAME = "hmm_regime_model.joblib"
MANIFEST_FILENAME = "feature_manifest.json"
STOCK_GAT_PT_FILENAME = "stock_gat.pt"
STOCK_GAT_NPZ_FILENAME = "stock_gat_weights.npz"
V3_STATIC_TEXT_FILE = "nse_static_graph_v3_text.npz"
V3_STATIC_TEXT2_FILE = "nse_static_graph_v3_text2.npz"
V3_STATIC_THEME_FILE = "nse_static_graph_v3_theme.npz"
V3_LOOKUP_FILE = "nse_interstock_lookup.json"

V3_DOMAIN_GLOBAL_GROUPS: Dict[str, List[str]] = {
    "adr_india": ["HDB", "IBN", "INFY", "WIT", "RDY", "MMYT", "INDA", "EPI"],
    "us_tech": ["ACN", "CTSH", "^SOX", "TSM", "XLK"],
    "comm_china": ["HG=F", "GC=F", "SI=F", "NG=F", "XME", "FXI"],
    "rates_fx": ["^TNX", "DX-Y.NYB"],
}
V3_GLOBAL_FACTOR_TICKERS: List[str] = (
    [sym for grp in V3_DOMAIN_GLOBAL_GROUPS.values() for sym in grp] + ["^NSMIDCP"]
)
V3_NONRANK_GRAPH_FEATURES: List[str] = [
    "text_knn_ret_1d", "text_knn_ret_5d", "text_knn_ret_21d", "text_knn_gap_5d",
    "text_knn_lag1d", "text_knn_vol_shock", "text_2hop_ret_5d",
    "theme_knn_ret_5d", "theme_knn_gap_5d", "theme_knn_lag1d",
    "ecorr_pos_ret_1d", "ecorr_pos_ret_5d", "ecorr_pos_ret_21d", "ecorr_pos_gap_5d",
    "ecorr_pos_zscore_21d", "ecorr_pos_lag1d", "ecorr_pos_volshock", "ecorr_neg_ret_5d",
    "ecorr_strength_mean", "ecorr_decouple_1d", "ecorr_2hop_ret_5d",
    "causal_lead1d_imp", "causal_lead3d_imp", "causal_in_strength",
    "causal_out_influence", "causal_net_leadership",
    "adr_india_spill_1d", "adr_india_spill_5d", "us_tech_semi_spill_5d",
    "comm_china_spill_5d", "rates_fx_spill_5d", "nsmidcp_rel_5d", "nsmidcp_rel_21d",
    "subind_ret_1d_mean", "subind_ret_5d_mean", "subind_ret_21d_mean",
    "stock_vs_subind_rel_5d", "stock_vs_subind_rel_21d", "subind_leader_ret_5d",
    "stock_vs_subind_leader_5d", "subind_breadth_sma50",
    "captier_ret_5d_mean", "stock_vs_captier_rel_5d",
    "house_peer_ret_5d", "house_peer_gap_5d",
]
V3_RANK_SOURCE_ADDITIONS: List[str] = [
    "text_knn_gap_5d",
    "ecorr_pos_gap_5d",
    "ecorr_pos_zscore_21d",
    "causal_lead1d_imp",
    "stock_vs_subind_rel_21d",
]

NSE_SECTOR_INDEX_TICKERS: Dict[str, str] = {
    "FINANCIALS": "^NSEBANK",
    "IT": "^CNXIT",
    "AUTO": "^CNXAUTO",
    "PHARMA_HEALTH": "^CNXPHARMA",
    "FMCG": "^CNXFMCG",
    "CONSUMER_DISC": "^CNXCONSUM",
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
    *V3_RANK_SOURCE_ADDITIONS,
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
] + PEER_INTERACTION_FEATURES + V3_NONRANK_GRAPH_FEATURES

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
        _V3_GRAPH_CACHE.clear()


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

    # Global cross-asset rolling 63d empirical factor spillover (lagged 1 bar cleanly; restricted to core V2 tickers)
    global_spillover_5d = pd.Series(0.0, index=df.index)
    core_globals = set(GLOBAL_FACTOR_TICKERS)
    globals_map = (aux_ctx or {}).get("globals", {})
    for g_sym, g_df in globals_map.items():
        if g_sym not in core_globals or g_df is None or g_df.empty:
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


_V3_GRAPH_CACHE: Dict[str, Any] = {}


def load_v3_graph_resources(data_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Loads and caches lightweight static NLP/Thematic CSR graphs and fine-industry lookups."""
    base_dir = os.path.abspath(data_dir or DATA_DIR)
    with _CACHE_LOCK:
        if base_dir in _V3_GRAPH_CACHE:
            return _V3_GRAPH_CACHE[base_dir]

    lookup_path = os.path.join(base_dir, V3_LOOKUP_FILE)
    text_path = os.path.join(base_dir, V3_STATIC_TEXT_FILE)
    text2_path = os.path.join(base_dir, V3_STATIC_TEXT2_FILE)
    theme_path = os.path.join(base_dir, V3_STATIC_THEME_FILE)
    if not all(os.path.exists(p) for p in (lookup_path, text_path, text2_path, theme_path)):
        return None

    try:
        from scipy import sparse

        with open(lookup_path, "r", encoding="utf-8") as f:
            lookup = json.load(f)
        stat_tickers = lookup.get("tickers", [])
        res = {
            "W_text": sparse.load_npz(text_path).tocsr(),
            "W_text2": sparse.load_npz(text2_path).tocsr(),
            "W_theme": sparse.load_npz(theme_path).tocsr(),
            "tickers": stat_tickers,
            "ticker_to_idx": {t: i for i, t in enumerate(stat_tickers)},
            "fine_industry": lookup.get("fine_industry", {}),
            "market_cap_tier": lookup.get("market_cap_tier", {}),
            "conglomerate_house": lookup.get("conglomerate_house", {}),
        }
        with _CACHE_LOCK:
            _V3_GRAPH_CACHE[base_dir] = res
        return res
    except Exception as e:
        logger.debug(f"[ML Ranker] V3 static graph resources unavailable: {e}")
        return None


def _v3_zero_fill_defaults(out: pd.DataFrame) -> pd.DataFrame:
    """Populates safe deterministic defaults for all V3 non-rank inter-stock graph columns."""
    fallback_br = (
        out["peer_breadth_sma50"].astype("float32")
        if "peer_breadth_sma50" in out.columns
        else np.float32(0.5)
    )
    for col in V3_NONRANK_GRAPH_FEATURES:
        if col not in out.columns:
            out[col] = fallback_br if col == "subind_breadth_sma50" else np.float32(0.0)
        else:
            vals = out[col].to_numpy(dtype=np.float32)
            out[col] = np.where(np.isfinite(vals), vals, np.float32(0.5 if col == "subind_breadth_sma50" else 0.0)).astype("float32")
    return out


def _v3_remap_csr_matrix(W_src: Any, stat_t2i: Dict[str, int], tickers: List[str]) -> Any:
    """Subsets a static sparse CSR graph onto the ordered `tickers` list cleanly."""
    from scipy import sparse

    n = len(tickers)
    idx_map = np.array([stat_t2i.get(t, -1) for t in tickers], dtype=np.int32)
    valid = idx_map >= 0
    if np.all(valid):
        return W_src[idx_map][:, idx_map].tocsr()
    v_pos = np.flatnonzero(valid)
    if len(v_pos) == 0:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    sub_block = W_src[idx_map[v_pos]][:, idx_map[v_pos]].toarray()
    dense = np.zeros((n, n), dtype=np.float32)
    dense[np.ix_(v_pos, v_pos)] = sub_block
    return sparse.csr_matrix(dense)


def _v3_apply_layer_b_group_peers(
    out: pd.DataFrame,
    r1_all: Optional[np.ndarray],
    r5_all: np.ndarray,
    r21_all: np.ndarray,
    ab50_all: np.ndarray,
    tlog_all: np.ndarray,
    all_tickers: List[str],
    eval_date: pd.Timestamp,
    lookup: Dict[str, Dict[str, str]],
) -> None:
    """Computes Layer B leave-one-out 65 fine-industry, cap-tier & conglomerate-house features in place."""
    n_out = len(out)
    t2pos = {t: i for i, t in enumerate(all_tickers)}
    fine_map = lookup.get("fine_industry", {})
    cap_map = lookup.get("market_cap_tier", {})
    house_map = lookup.get("conglomerate_house", {})

    r5_row = out["ret_5d"].to_numpy(dtype=np.float64)
    r21_row = out["ret_21d"].to_numpy(dtype=np.float64)
    ab_row = out["above_sma50"].to_numpy(dtype=np.float64) if "above_sma50" in out.columns else np.full(n_out, 0.5)
    tlog_row = out["turnover_log"].to_numpy(dtype=np.float64) if "turnover_log" in out.columns else np.full(n_out, 15.0)
    r1_row = np.zeros(n_out, dtype=np.float64)
    if r1_all is not None:
        for i, tk in enumerate(out["ticker"].astype(str)):
            pi = t2pos.get(tk)
            if pi is not None and np.isfinite(r1_all[pi]):
                r1_row[i] = float(r1_all[pi])

    # Build combined cross-section: use full universe tickers on eval_date overridden with exact survivor values
    surv_map = {str(tk): i for i, tk in enumerate(out["ticker"].astype(str))}
    peer_rows = []
    seen = set()
    for pos, tk in enumerate(all_tickers):
        seen.add(tk)
        if tk in surv_map:
            si = surv_map[tk]
            rv1, rv5, rv21, abv, tl = r1_row[si], r5_row[si], r21_row[si], ab_row[si], tlog_row[si]
        else:
            if not np.isfinite(r5_all[pos]):
                continue
            rv1 = float(r1_all[pos]) if (r1_all is not None and np.isfinite(r1_all[pos])) else 0.0
            rv5 = float(r5_all[pos])
            rv21 = float(r21_all[pos]) if np.isfinite(r21_all[pos]) else 0.0
            abv = float(ab50_all[pos]) if np.isfinite(ab50_all[pos]) else 0.5
            tl = float(tlog_all[pos]) if np.isfinite(tlog_all[pos]) else 15.0
        w_val = float(np.square(max(tl - 14.0, 0.25)))
        peer_rows.append((
            tk,
            fine_map.get(tk, "Other"),
            cap_map.get(tk, "MICRO_OTHER"),
            house_map.get(tk, "INDEPENDENT"),
            rv1, rv5, rv21, abv, w_val, w_val * rv5,
        ))
    for tk, si in surv_map.items():
        if tk not in seen:
            w_val = float(np.square(max(tlog_row[si] - 14.0, 0.25)))
            peer_rows.append((
                tk,
                fine_map.get(tk, "Other"),
                cap_map.get(tk, "MICRO_OTHER"),
                house_map.get(tk, "INDEPENDENT"),
                r1_row[si], r5_row[si], r21_row[si], ab_row[si], w_val, w_val * r5_row[si],
            ))

    if not peer_rows:
        return
    pdf = pd.DataFrame(
        peer_rows,
        columns=["ticker", "fine_industry", "market_cap_tier", "conglomerate_house", "r1", "r5", "r21", "ab", "w", "wr5"],
    )
    fg = pdf.groupby("fine_industry", sort=False)
    pdf["f_cnt"] = fg["r5"].transform("count").astype(np.float64)
    pdf["f_r1_s"] = fg["r1"].transform("sum").astype(np.float64)
    pdf["f_r5_s"] = fg["r5"].transform("sum").astype(np.float64)
    pdf["f_r21_s"] = fg["r21"].transform("sum").astype(np.float64)
    pdf["f_ab_s"] = fg["ab"].transform("sum").astype(np.float64)
    pdf["f_w_s"] = fg["w"].transform("sum").astype(np.float64)
    pdf["f_wr5_s"] = fg["wr5"].transform("sum").astype(np.float64)

    cg = pdf.groupby("market_cap_tier", sort=False)
    pdf["c_cnt"] = cg["r5"].transform("count").astype(np.float64)
    pdf["c_r5_s"] = cg["r5"].transform("sum").astype(np.float64)

    hg = pdf.groupby("conglomerate_house", sort=False)
    pdf["h_cnt"] = hg["r5"].transform("count").astype(np.float64)
    pdf["h_r5_s"] = hg["r5"].transform("sum").astype(np.float64)
    pdf_lu = pdf.set_index("ticker")

    mask_date = (out["date"] == eval_date).to_numpy() if "date" in out.columns else np.ones(n_out, dtype=bool)
    pos_idx = np.flatnonzero(mask_date)
    t_sub = out["ticker"].iloc[pos_idx].astype(str).tolist()
    sub = pdf_lu.reindex(t_sub)

    fcnt = sub["f_cnt"].to_numpy(dtype=np.float64)
    fhas = fcnt >= 3.0
    fden = np.maximum(fcnt - 1.0, 1.0)
    pr5 = out["peer_ret_5d_mean"].to_numpy(dtype=np.float64) if "peer_ret_5d_mean" in out.columns else np.zeros(n_out)
    pr21 = out["peer_ret_21d_mean"].to_numpy(dtype=np.float64) if "peer_ret_21d_mean" in out.columns else np.zeros(n_out)
    pbr = out["peer_breadth_sma50"].to_numpy(dtype=np.float64) if "peer_breadth_sma50" in out.columns else np.full(n_out, 0.5)

    r1_s, r5_s, r21_s, ab_s = r1_row[pos_idx], r5_row[pos_idx], r21_row[pos_idx], ab_row[pos_idx]
    w_s = sub["w"].to_numpy(dtype=np.float64)
    wr5_s = sub["wr5"].to_numpy(dtype=np.float64)

    sub_r1 = np.where(fhas, (sub["f_r1_s"].to_numpy(dtype=np.float64) - r1_s) / fden, pr5[pos_idx] * 0.2)
    sub_r5 = np.where(fhas, (sub["f_r5_s"].to_numpy(dtype=np.float64) - r5_s) / fden, pr5[pos_idx])
    sub_r21 = np.where(fhas, (sub["f_r21_s"].to_numpy(dtype=np.float64) - r21_s) / fden, pr21[pos_idx])
    sub_br = np.where(fhas, (sub["f_ab_s"].to_numpy(dtype=np.float64) - ab_s) / fden, pbr[pos_idx])
    sub_ldr = np.where(
        fhas,
        (sub["f_wr5_s"].to_numpy(dtype=np.float64) - wr5_s) / np.maximum(sub["f_w_s"].to_numpy(dtype=np.float64) - w_s, 1e-6),
        sub_r5,
    )
    ccnt = sub["c_cnt"].to_numpy(dtype=np.float64)
    c_r5 = np.where(ccnt >= 3.0, (sub["c_r5_s"].to_numpy(dtype=np.float64) - r5_s) / np.maximum(ccnt - 1.0, 1.0), 0.0)
    hcnt = sub["h_cnt"].to_numpy(dtype=np.float64)
    hmask = (sub["conglomerate_house"].fillna("INDEPENDENT").to_numpy() != "INDEPENDENT") & (hcnt >= 2.0)
    h_r5 = np.where(hmask, (sub["h_r5_s"].to_numpy(dtype=np.float64) - r5_s) / np.maximum(hcnt - 1.0, 1.0), 0.0)

    out.iloc[pos_idx, out.columns.get_loc("subind_ret_1d_mean")] = np.clip(np.where(np.isfinite(sub_r1), sub_r1, 0.0), -0.25, 0.25).astype(np.float32)
    out.iloc[pos_idx, out.columns.get_loc("subind_ret_5d_mean")] = np.clip(np.where(np.isfinite(sub_r5), sub_r5, 0.0), -0.5, 0.5).astype(np.float32)
    out.iloc[pos_idx, out.columns.get_loc("subind_ret_21d_mean")] = np.clip(np.where(np.isfinite(sub_r21), sub_r21, 0.0), -0.7, 1.0).astype(np.float32)
    out.iloc[pos_idx, out.columns.get_loc("stock_vs_subind_rel_5d")] = np.clip(r5_s - np.where(np.isfinite(sub_r5), sub_r5, 0.0), -0.6, 0.6).astype(np.float32)
    out.iloc[pos_idx, out.columns.get_loc("stock_vs_subind_rel_21d")] = np.clip(r21_s - np.where(np.isfinite(sub_r21), sub_r21, 0.0), -1.0, 1.0).astype(np.float32)
    ldr_c = np.clip(np.where(np.isfinite(sub_ldr), sub_ldr, 0.0), -0.5, 0.5)
    out.iloc[pos_idx, out.columns.get_loc("subind_leader_ret_5d")] = ldr_c.astype(np.float32)
    out.iloc[pos_idx, out.columns.get_loc("stock_vs_subind_leader_5d")] = np.clip(ldr_c - r5_s, -0.6, 0.6).astype(np.float32)
    out.iloc[pos_idx, out.columns.get_loc("subind_breadth_sma50")] = np.clip(np.where(np.isfinite(sub_br), sub_br, 0.5), 0.0, 1.0).astype(np.float32)
    cap_c = np.clip(np.where(np.isfinite(c_r5), c_r5, 0.0), -0.4, 0.4)
    out.iloc[pos_idx, out.columns.get_loc("captier_ret_5d_mean")] = cap_c.astype(np.float32)
    out.iloc[pos_idx, out.columns.get_loc("stock_vs_captier_rel_5d")] = np.clip(r5_s - cap_c, -0.6, 0.6).astype(np.float32)
    h_c = np.clip(np.where(np.isfinite(h_r5), h_r5, 0.0), -0.5, 0.5)
    out.iloc[pos_idx, out.columns.get_loc("house_peer_ret_5d")] = h_c.astype(np.float32)
    out.iloc[pos_idx, out.columns.get_loc("house_peer_gap_5d")] = np.where(hmask, np.clip(h_c - r5_s, -0.6, 0.6), 0.0).astype(np.float32)


def compute_v3_batch_interstock_features(
    feature_df: pd.DataFrame,
    universe_frames: Optional[Dict[str, pd.DataFrame]] = None,
    nifty_close: Optional[pd.Series] = None,
    global_series_map: Optional[Dict[str, pd.Series]] = None,
    data_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Computes live causal V3 Multi-Layer Inter-Stock Graph features matching `panel_v3` with ~35ms CPU overhead."""
    out = _v3_zero_fill_defaults(feature_df.copy())
    if out.empty:
        return out
    if "date" not in out.columns:
        out["date"] = pd.Timestamp.today().normalize()

    res = load_v3_graph_resources(data_dir=data_dir)
    if not universe_frames or nifty_close is None or len(nifty_close) < 30:
        return out

    try:
        bm_s = _normalize_dt_index(pd.Series(nifty_close).dropna().astype(float))
        if bm_s.empty:
            return out
        eval_dates = sorted(pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize().unique())
        max_eval = eval_dates[-1]
        min_eval = eval_dates[0]

        cal = bm_s.index[bm_s.index <= max_eval]
        if len(eval_dates) == 1 and len(cal) > 320:
            cal = cal[-320:]
        elif len(cal) > 320:
            cut_pos = max(0, int(np.searchsorted(cal, min_eval)) - 280)
            cal = cal[cut_pos:]
        if len(cal) < 25:
            return out

        T = len(cal)
        all_tickers = sorted(set(universe_frames.keys()) | set(out["ticker"].astype(str)))
        N = len(all_tickers)
        t2i = {t: i for i, t in enumerate(all_tickers)}
        d2i = {d: i for i, d in enumerate(cal)}

        C = np.full((T, N), np.nan, dtype=np.float32)
        V = np.zeros((T, N), dtype=np.float32)
        for j, tk in enumerate(all_tickers):
            df_t = universe_frames.get(tk)
            if df_t is None or df_t.empty or "Close" not in df_t.columns:
                continue
            df_n = _normalize_dt_index(df_t)
            df_n = df_n[df_n.index.isin(d2i)]
            if df_n.empty:
                continue
            di = np.array([d2i[d] for d in df_n.index], dtype=np.int32)
            C[di, j] = df_n["Close"].to_numpy(dtype=np.float32)
            if "Volume" in df_n.columns:
                V[di, j] = np.nan_to_num(df_n["Volume"].to_numpy(dtype=np.float32), nan=0.0)

        act = np.isfinite(C) & (C > 0.0)
        C_ff = pd.DataFrame(C).ffill(limit=1)
        R1 = ((C_ff / C_ff.shift(1).replace(0.0, np.nan)) - 1.0).clip(-0.35, 0.35).to_numpy(dtype=np.float32)
        R3 = ((C_ff / C_ff.shift(3).replace(0.0, np.nan)) - 1.0).clip(-0.6, 0.6).to_numpy(dtype=np.float32)
        R5 = ((C_ff / C_ff.shift(5).replace(0.0, np.nan)) - 1.0).clip(-0.8, 1.5).to_numpy(dtype=np.float32)
        R21 = ((C_ff / C_ff.shift(20).replace(0.0, np.nan)) - 1.0).clip(-0.9, 3.0).to_numpy(dtype=np.float32)
        sma50 = C_ff.rolling(50, min_periods=20).mean().to_numpy(dtype=np.float32)
        ab50_mat = np.where(act & np.isfinite(sma50), (C > sma50).astype(np.float32), np.nan)
        del C_ff, sma50

        act_r1 = act & np.isfinite(R1)
        act_r5 = act & np.isfinite(R5)
        act_r21 = act & np.isfinite(R21)

        V_df = pd.DataFrame(np.where(act, V, np.nan))
        vol_sma20 = V_df.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            VR20 = np.where(act & (vol_sma20 > 0.0), np.clip(V / vol_sma20, 0.0, 10.0), 1.0).astype(np.float32)
        tv20 = pd.DataFrame(np.where(act, C * V, np.nan)).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        BEL = act & (tv20 >= 5e7)
        LEAD_BEL = act & (tv20 >= 2e8)
        tlog_mat = np.where(np.isfinite(tv20) & (tv20 > 0.0), np.log1p(tv20), 15.0).astype(np.float32)

        bm_c = bm_s.reindex(cal, method="ffill").bfill().to_numpy(dtype=np.float64)
        r_bm = np.zeros(T, dtype=np.float64)
        r_bm[1:] = (bm_c[1:] / np.where(bm_c[:-1] > 0.0, bm_c[:-1], np.nan)) - 1.0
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

        # Static graph maps for Layer A & Layer B
        if res is not None:
            W_text = _v3_remap_csr_matrix(res["W_text"], res["ticker_to_idx"], all_tickers)
            W_text2 = _v3_remap_csr_matrix(res["W_text2"], res["ticker_to_idx"], all_tickers)
            W_theme = _v3_remap_csr_matrix(res["W_theme"], res["ticker_to_idx"], all_tickers)
        else:
            W_text = W_text2 = W_theme = None

        # Precompute Layer D domain spillovers over cal
        adr1 = np.zeros((T, N), dtype=np.float32)
        adr5 = np.zeros((T, N), dtype=np.float32)
        tech5 = np.zeros((T, N), dtype=np.float32)
        comm5 = np.zeros((T, N), dtype=np.float32)
        rates5 = np.zeros((T, N), dtype=np.float32)
        nsm_r5 = np.zeros(T, dtype=np.float32)
        nsm_r21 = np.zeros(T, dtype=np.float32)

        if global_series_map:
            def _rolling_beta_vec(g_vec: np.ndarray, win: int = 63) -> np.ndarray:
                g = g_vec.astype(np.float64)[:, None]
                c_gxy = np.vstack([np.zeros((1, N)), np.cumsum(R1_z * g, axis=0)])
                c_gx = np.vstack([np.zeros((1, N)), np.cumsum(R1_z, axis=0)])
                c_gg = np.concatenate([[0.0], np.cumsum(g[:, 0])])
                c_gg2 = np.concatenate([[0.0], np.cumsum((g * g)[:, 0])])
                w_s = np.maximum(np.arange(T) - win, 0)
                e_i = np.arange(T)
                m_l = np.maximum(e_i - w_s, 1).astype(np.float64)[:, None]
                cov_g = ((c_gxy[e_i] - c_gxy[w_s]) / m_l) - ((c_gx[e_i] - c_gx[w_s]) / m_l) * ((c_gg[e_i] - c_gg[w_s])[:, None] / m_l)
                var_g = ((c_gg2[e_i] - c_gg2[w_s])[:, None] / m_l) - np.square((c_gg[e_i] - c_gg[w_s])[:, None] / m_l)
                with np.errstate(divide="ignore", invalid="ignore"):
                    return np.clip(np.where(var_g > 1e-8, cov_g / var_g, 0.0), -1.5, 1.5).astype(np.float32)

            for grp_key, target_5 in [("adr_india", adr5), ("us_tech", tech5), ("comm_china", comm5), ("rates_fx", rates5)]:
                for sym in V3_DOMAIN_GLOBAL_GROUPS[grp_key]:
                    s_raw = global_series_map.get(sym)
                    if s_raw is None or len(s_raw) < 30:
                        continue
                    sc = _normalize_dt_index(pd.Series(s_raw).dropna().astype(float))
                    sc_lag = sc.shift(1)
                    gr1 = sc_lag.pct_change().clip(-0.25, 0.25).reindex(cal, method="ffill").fillna(0.0).to_numpy(dtype=np.float32)
                    gr5 = ((sc_lag / sc_lag.shift(5).replace(0.0, np.nan)) - 1.0).clip(-0.4, 0.4).reindex(cal, method="ffill").fillna(0.0).to_numpy(dtype=np.float32)
                    b_g = _rolling_beta_vec(gr1)
                    if grp_key == "adr_india":
                        adr1 += b_g * gr1[:, None]
                    target_5 += b_g * gr5[:, None]

            if "^NSMIDCP" in global_series_map and global_series_map["^NSMIDCP"] is not None:
                ns = _normalize_dt_index(pd.Series(global_series_map["^NSMIDCP"]).dropna().astype(float))
                if len(ns) >= 25:
                    nsm_r5 = ((ns / ns.shift(5).replace(0.0, np.nan)) - 1.0).reindex(cal, method="ffill").fillna(0.0).to_numpy(dtype=np.float32)
                    nsm_r21 = ((ns / ns.shift(20).replace(0.0, np.nan)) - 1.0).reindex(cal, method="ffill").fillna(0.0).to_numpy(dtype=np.float32)

        def _csr_day(W_mat: Any, vec_val: np.ndarray, vec_act: np.ndarray) -> np.ndarray:
            if W_mat is None:
                return np.zeros(N, dtype=np.float32)
            v = np.where(vec_act, vec_val, 0.0).astype(np.float32)
            a = vec_act.astype(np.float32)
            num = W_mat.dot(v)
            den = W_mat.dot(a)
            return np.where(den > 1e-4, num / np.maximum(den, 1e-5), 0.0).astype(np.float32)

        for ev_dt in eval_dates:
            if ev_dt in d2i:
                t_idx = d2i[ev_dt]
            else:
                earlier = cal[cal <= ev_dt]
                if len(earlier) == 0:
                    continue
                t_idx = d2i[earlier[-1]]

            # Layer A on t_idx
            a_lag = act_r1[t_idx - 1] if t_idx > 0 else np.zeros(N, dtype=bool)
            e_lag = E1_lag[t_idx]
            tx1 = _csr_day(W_text, R1_safe[t_idx], act_r1[t_idx])
            tx5 = _csr_day(W_text, R5_safe[t_idx], act_r5[t_idx])
            tx21 = _csr_day(W_text, R21_safe[t_idx], act_r21[t_idx])
            txlag = _csr_day(W_text, e_lag, a_lag)
            txvol = _csr_day(W_text, VR20[t_idx], act[t_idx])
            tx2h = _csr_day(W_text2, R5_safe[t_idx], act_r5[t_idx])
            th5 = _csr_day(W_theme, R5_safe[t_idx], act_r5[t_idx])
            thlag = _csr_day(W_theme, e_lag, a_lag)

            # Layer C Dynamic Causal Rolling Empirical Co-Movement & Lead-Lag on [t_idx-win, t_idx)
            ec1 = np.zeros(N, dtype=np.float32)
            ec5 = np.zeros(N, dtype=np.float32)
            ec21 = np.zeros(N, dtype=np.float32)
            ecz21 = np.zeros(N, dtype=np.float32)
            eclag = np.zeros(N, dtype=np.float32)
            ecvol = np.zeros(N, dtype=np.float32)
            ecneg = np.zeros(N, dtype=np.float32)
            ecstr = np.zeros(N, dtype=np.float32)
            ec2h = np.zeros(N, dtype=np.float32)
            ld1 = np.zeros(N, dtype=np.float32)
            ld3 = np.zeros(N, dtype=np.float32)
            ld_in = np.zeros(N, dtype=np.float32)
            ld_out = np.zeros(N, dtype=np.float32)

            if t_idx >= 90 and N >= 10:
                w0 = max(0, t_idx - 126)
                m_w = act_r1[w0:t_idx]
                obs_cnt = m_w.sum(axis=0)
                min_obs = 75 if (t_idx - w0) >= 115 else max(50, int(0.60 * (t_idx - w0)))
                bel_ref = BEL[t_idx - 1]
                if not np.any(bel_ref):
                    bel_ref = act[t_idx - 1]
                send_idx = np.flatnonzero((obs_cnt >= min_obs) & bel_ref)
                if len(send_idx) >= 10:
                    e_w = E1[w0:t_idx].astype(np.float64)
                    e_m = m_w.astype(np.float64)
                    cnt_f = np.maximum(obs_cnt.astype(np.float64), 1.0)
                    mu = (e_w * e_m).sum(axis=0) / cnt_f
                    cent = (e_w - mu[None, :]) * e_m
                    sd = np.sqrt(np.maximum((cent * cent).sum(axis=0) / cnt_f, 1e-8))
                    Z = (cent / sd[None, :]).astype(np.float32)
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
                    ecstr = np.where(hp, np.mean(C_mat[rows_ar, itop], axis=1), 0.0).astype(np.float32)

                    ibot = np.argpartition(C_mat, k_neg, axis=1)[:, :k_neg]
                    vbot = np.maximum(-C_mat[rows_ar, ibot] - 0.10, 0.0)
                    W_neg[rows_ar, ibot] = np.where(
                        vbot.sum(axis=1, keepdims=True) > 0,
                        vbot / np.maximum(vbot.sum(axis=1, keepdims=True), 1e-6),
                        0.0,
                    )

                    a1s = act_r1[t_idx, send_idx].astype(np.float32)
                    a5s = act_r5[t_idx, send_idx].astype(np.float32)
                    a21s = act_r21[t_idx, send_idx].astype(np.float32)

                    def _nvec(sv: np.ndarray, av: np.ndarray, W_p: np.ndarray) -> np.ndarray:
                        den = W_p @ av
                        return np.where(den > 1e-4, (W_p @ (sv * av)) / np.maximum(den, 1e-5), 0.0).astype(np.float32)

                    ec1 = _nvec(R1_safe[t_idx, send_idx], a1s, W_pos)
                    ec5 = _nvec(R5_safe[t_idx, send_idx], a5s, W_pos)
                    ec21 = _nvec(R21_safe[t_idx, send_idx], a21s, W_pos)
                    msq = _nvec(np.square(R21_safe[t_idx, send_idx]), a21s, W_pos)
                    sd21 = np.sqrt(np.maximum(msq - ec21 * ec21, 0.0)).clip(min=0.02)
                    ecz21 = np.clip((R21_safe[t_idx] - ec21) / sd21, -4.0, 4.0).astype(np.float32)
                    eclag = (W_pos @ E1_lag[t_idx, send_idx]).astype(np.float32)
                    ecvol = (W_pos @ VR20[t_idx, send_idx]).astype(np.float32)
                    ecneg = _nvec(R5_safe[t_idx, send_idx], a5s, W_neg)
                    ec2h = (W_pos @ ec5[send_idx]).astype(np.float32)

                    # Asymmetric Causal Granger Lead-Lag over up to 252d trailing bellwethers
                    lw0 = max(0, t_idx - 252)
                    lm_w = act_r1[lw0:t_idx]
                    l_obs = lm_w.sum(axis=0)
                    l_min_obs = 140 if (t_idx - lw0) >= 200 else max(60, int(0.55 * (t_idx - lw0)))
                    l_bel_ref = LEAD_BEL[t_idx - 1]
                    if not np.any(l_bel_ref):
                        l_bel_ref = bel_ref
                    l_send = np.flatnonzero((l_obs >= l_min_obs) & l_bel_ref)
                    if len(l_send) < 10:
                        l_send = send_idx
                    if len(l_send) >= 5 and (t_idx - lw0) >= 30:
                        le_w = E1[lw0:t_idx].astype(np.float64)
                        le_m = lm_w.astype(np.float64)
                        lcnt = np.maximum(l_obs.astype(np.float64), 1.0)
                        lmu = (le_w * le_m).sum(axis=0) / lcnt
                        lcent = (le_w - lmu[None, :]) * le_m
                        lsd = np.sqrt(np.maximum((lcent * lcent).sum(axis=0) / lcnt, 1e-8))
                        Zl = (lcent / lsd[None, :]).astype(np.float32)
                        Mlf = le_m.astype(np.float32)
                        ov1 = np.maximum(Mlf[1:].T @ Mlf[:-1, l_send], 1.0)
                        L1 = ((Zl[1:].T @ Zl[:-1, l_send]) / ov1) * np.clip(ov1 / 160.0, 0.0, 1.0)

                        e3_w = E3[lw0:t_idx].astype(np.float64)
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
                        W_l1[rows_ar, il1] = np.where(
                            np.abs(vl1s).sum(axis=1, keepdims=True) > 0,
                            vl1s / np.maximum(np.abs(vl1s).sum(axis=1, keepdims=True), 1e-6),
                            0.0,
                        )

                        al3 = np.abs(L3)
                        il3 = np.argpartition(al3, -kl, axis=1)[:, -kl:]
                        vl3 = L3[rows_ar, il3]
                        vl3s = np.sign(vl3) * np.maximum(np.abs(vl3) - 0.11, 0.0)
                        W_l3 = np.zeros((N, len(l_send)), dtype=np.float32)
                        W_l3[rows_ar, il3] = np.where(
                            np.abs(vl3s).sum(axis=1, keepdims=True) > 0,
                            vl3s / np.maximum(np.abs(vl3s).sum(axis=1, keepdims=True), 1e-6),
                            0.0,
                        )
                        ld1 = (W_l1 @ E1[t_idx, l_send]).astype(np.float32)
                        ld3 = (W_l3 @ R3_safe[t_idx, l_send]).astype(np.float32)
                        ld_in = np.mean(np.sort(al1, axis=1)[:, -kl:], axis=1).astype(np.float32)
                        ld_out[l_send] = np.mean(np.maximum(al1 - 0.10, 0.0), axis=0).astype(np.float32)

            # Write Layer A, C, D onto matching (date == ev_dt) rows
            dmask = (pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize() == ev_dt).to_numpy()
            pos_out = np.flatnonzero(dmask)
            r5_vec = out["ret_5d"].iloc[pos_out].to_numpy(dtype=np.float32)
            r21_vec = out["ret_21d"].iloc[pos_out].to_numpy(dtype=np.float32)
            ti_arr = np.array([t2i.get(str(tk), -1) for tk in out["ticker"].iloc[pos_out]], dtype=np.int32)
            ok = ti_arr >= 0
            oi = pos_out[ok]
            mi = ti_arr[ok]
            if len(oi) > 0:
                r5_ok = r5_vec[ok]
                r21_ok = r21_vec[ok]
                r1_ok = R1_safe[t_idx, mi]

                out.iloc[oi, out.columns.get_loc("text_knn_ret_1d")] = tx1[mi]
                out.iloc[oi, out.columns.get_loc("text_knn_ret_5d")] = tx5[mi]
                out.iloc[oi, out.columns.get_loc("text_knn_ret_21d")] = tx21[mi]
                out.iloc[oi, out.columns.get_loc("text_knn_gap_5d")] = np.clip(tx5[mi] - r5_ok, -0.6, 0.6)
                out.iloc[oi, out.columns.get_loc("text_knn_lag1d")] = txlag[mi]
                out.iloc[oi, out.columns.get_loc("text_knn_vol_shock")] = txvol[mi]
                out.iloc[oi, out.columns.get_loc("text_2hop_ret_5d")] = tx2h[mi]
                out.iloc[oi, out.columns.get_loc("theme_knn_ret_5d")] = th5[mi]
                out.iloc[oi, out.columns.get_loc("theme_knn_gap_5d")] = np.clip(th5[mi] - r5_ok, -0.6, 0.6)
                out.iloc[oi, out.columns.get_loc("theme_knn_lag1d")] = thlag[mi]

                out.iloc[oi, out.columns.get_loc("ecorr_pos_ret_1d")] = ec1[mi]
                out.iloc[oi, out.columns.get_loc("ecorr_pos_ret_5d")] = ec5[mi]
                out.iloc[oi, out.columns.get_loc("ecorr_pos_ret_21d")] = ec21[mi]
                out.iloc[oi, out.columns.get_loc("ecorr_pos_gap_5d")] = np.clip(ec5[mi] - r5_ok, -0.6, 0.6)
                out.iloc[oi, out.columns.get_loc("ecorr_pos_zscore_21d")] = ecz21[mi]
                out.iloc[oi, out.columns.get_loc("ecorr_pos_lag1d")] = eclag[mi]
                out.iloc[oi, out.columns.get_loc("ecorr_pos_volshock")] = ecvol[mi]
                out.iloc[oi, out.columns.get_loc("ecorr_neg_ret_5d")] = ecneg[mi]
                out.iloc[oi, out.columns.get_loc("ecorr_strength_mean")] = ecstr[mi]
                out.iloc[oi, out.columns.get_loc("ecorr_decouple_1d")] = np.clip(r1_ok - ec1[mi], -0.3, 0.3)
                out.iloc[oi, out.columns.get_loc("ecorr_2hop_ret_5d")] = ec2h[mi]

                out.iloc[oi, out.columns.get_loc("causal_lead1d_imp")] = np.clip(ld1[mi], -0.2, 0.2)
                out.iloc[oi, out.columns.get_loc("causal_lead3d_imp")] = np.clip(ld3[mi], -0.4, 0.4)
                out.iloc[oi, out.columns.get_loc("causal_in_strength")] = ld_in[mi]
                out.iloc[oi, out.columns.get_loc("causal_out_influence")] = ld_out[mi]
                out.iloc[oi, out.columns.get_loc("causal_net_leadership")] = ld_out[mi] - ld_in[mi]

                out.iloc[oi, out.columns.get_loc("adr_india_spill_1d")] = np.clip(adr1[t_idx, mi], -0.25, 0.25)
                out.iloc[oi, out.columns.get_loc("adr_india_spill_5d")] = np.clip(adr5[t_idx, mi], -0.40, 0.40)
                out.iloc[oi, out.columns.get_loc("us_tech_semi_spill_5d")] = np.clip(tech5[t_idx, mi], -0.40, 0.40)
                out.iloc[oi, out.columns.get_loc("comm_china_spill_5d")] = np.clip(comm5[t_idx, mi], -0.40, 0.40)
                out.iloc[oi, out.columns.get_loc("rates_fx_spill_5d")] = np.clip(rates5[t_idx, mi], -0.40, 0.40)
                out.iloc[oi, out.columns.get_loc("nsmidcp_rel_5d")] = r5_ok - nsm_r5[t_idx]
                out.iloc[oi, out.columns.get_loc("nsmidcp_rel_21d")] = r21_ok - nsm_r21[t_idx]

            # Layer B over universe cross-section on ev_dt
            if res is not None:
                _v3_apply_layer_b_group_peers(
                    out=out,
                    r1_all=R1[t_idx],
                    r5_all=R5[t_idx],
                    r21_all=R21[t_idx],
                    ab50_all=ab50_mat[t_idx],
                    tlog_all=tlog_mat[t_idx],
                    all_tickers=all_tickers,
                    eval_date=ev_dt,
                    lookup=res,
                )

        return _v3_zero_fill_defaults(out)
    except Exception as e:
        logger.debug(f"[ML Ranker] Batch V3 inter-stock computation skipped: {e}")
        return _v3_zero_fill_defaults(out)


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
                        l5 = aux_experts.get("lgb_sec5")
                        if l5 is not None and hasattr(l5, "set_params"):
                            l5.set_params(n_jobs=1)
                except Exception as ae:
                    logger.debug(f"[ML Ranker] Optional auxiliary experts load skipped: {ae}")

            hmm_model = joblib.load(hmm_path) if os.path.exists(hmm_path) else None

            stock_gat_weights = None
            gat_npz_path = os.path.join(target_dir, STOCK_GAT_NPZ_FILENAME)
            if os.path.exists(gat_npz_path):
                try:
                    with np.load(gat_npz_path, allow_pickle=True) as zf:
                        stock_gat_weights = {k: zf[k] for k in zf.files}
                except Exception as ge:
                    logger.debug(f"[ML Ranker] Optional StockGAT weights load skipped: {ge}")

            bundle = {
                "lgbm": lgbm_model,
                "xgb": xgb_model,
                "catboost": cat_model,
                "aux_experts": aux_experts,
                "hmm": hmm_model,
                "stock_gat": stock_gat_weights,
                "manifest": manifest,
                "models_dir": target_dir,
            }
            _ARTIFACT_CACHE[target_dir] = bundle
            return bundle
        except Exception as e:
            logger.warning(f"[ML Ranker] Failed to load ML artifacts from {target_dir}: {e}")
            return None


def build_static_graph_edges(
    tickers: List[str],
    sector_groups: Optional[List[str]] = None,
    data_dir: Optional[str] = None,
    text_k: int = 8,
    theme_k: int = 6,
    fine_k: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds sparse directed static peer edges (`src -> dst`) matching `StockGAT` training topology."""
    n = len(tickers)
    if n < 2:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    t2i = {t: i for i, t in enumerate(tickers)}
    res = load_v3_graph_resources(data_dir=data_dir)
    src_parts: List[np.ndarray] = []
    dst_parts: List[np.ndarray] = []

    def _add_csr_topk(W_csr: Any, k: int) -> None:
        indptr = W_csr.indptr
        indices = W_csr.indices
        data = W_csr.data
        for dst_i in range(n):
            p0, p1 = int(indptr[dst_i]), int(indptr[dst_i + 1])
            if p1 <= p0:
                continue
            cols = indices[p0:p1]
            vals = data[p0:p1]
            if len(cols) > k:
                top_pos = np.argpartition(vals, -k)[-k:]
                cols = cols[top_pos]
                vals = vals[top_pos]
            keep = cols[vals > 0.0]
            if len(keep) > 0:
                src_parts.append(keep.astype(np.int32))
                dst_parts.append(np.full(len(keep), dst_i, dtype=np.int32))

    if res is not None:
        W_text = _v3_remap_csr_matrix(res["W_text"], res["ticker_to_idx"], tickers)
        W_theme = _v3_remap_csr_matrix(res["W_theme"], res["ticker_to_idx"], tickers)
        _add_csr_topk(W_text, text_k)
        _add_csr_topk(W_theme, theme_k)

        fine_map = res.get("fine_industry", {})
        by_ind: Dict[str, List[int]] = {}
        for tk, idx in t2i.items():
            ind = fine_map.get(tk, "Other")
            if ind and ind != "Other":
                by_ind.setdefault(ind, []).append(idx)
        for members in by_ind.values():
            if len(members) < 2:
                continue
            arr = np.asarray(members, dtype=np.int32)
            for pos, dst_i in enumerate(arr):
                peers = np.delete(arr, pos)
                if len(peers) > fine_k:
                    peers = peers[:fine_k]
                src_parts.append(peers)
                dst_parts.append(np.full(len(peers), dst_i, dtype=np.int32))

    if not src_parts and sector_groups and len(sector_groups) == n:
        by_sec: Dict[str, List[int]] = {}
        for idx, sg in enumerate(sector_groups):
            by_sec.setdefault(str(sg or "Other"), []).append(idx)
        for members in by_sec.values():
            if len(members) < 2:
                continue
            arr = np.asarray(members, dtype=np.int32)
            for pos, dst_i in enumerate(arr):
                peers = np.delete(arr, pos)[:fine_k]
                src_parts.append(peers)
                dst_parts.append(np.full(len(peers), dst_i, dtype=np.int32))

    if not src_parts:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

    s_all = np.concatenate(src_parts)
    d_all = np.concatenate(dst_parts)
    keep = s_all != d_all
    if not np.any(keep):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    pairs = (s_all[keep].astype(np.int64) * n) + d_all[keep].astype(np.int64)
    uniq = np.unique(pairs)
    return (uniq // n).astype(np.int32), (uniq % n).astype(np.int32)


def _layer_norm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Applies exact PyTorch LayerNorm over the trailing axis."""
    mu = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)).astype(np.float32) * weight + bias


def _elu_np(x: np.ndarray) -> np.ndarray:
    """Applies exact ELU(alpha=1.0) nonlinearity."""
    return np.where(x > 0.0, x, np.expm1(np.clip(x, -20.0, 0.0))).astype(np.float32)


def _gatv2_conv_np(
    x: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    lin_l_w: np.ndarray,
    lin_l_b: np.ndarray,
    lin_r_w: np.ndarray,
    lin_r_b: np.ndarray,
    att: np.ndarray,
    gat_bias: np.ndarray,
    heads: int,
    concat: bool = True,
    negative_slope: float = 0.2,
) -> np.ndarray:
    """Zero-PyTorch CPU forward pass mathematically identical to PyG GATv2Conv(add_self_loops=True)."""
    n = x.shape[0]
    out_c = lin_l_w.shape[0] // heads
    x_l = (x @ lin_l_w.T + lin_l_b).reshape(n, heads, out_c)
    x_r = (x @ lin_r_w.T + lin_r_b).reshape(n, heads, out_c)

    keep = src != dst
    self_idx = np.arange(n, dtype=np.int32)
    s_all = np.concatenate([src[keep], self_idx])
    d_all = np.concatenate([dst[keep], self_idx])

    msg = x_l[s_all] + x_r[d_all]
    msg_act = np.where(msg >= 0.0, msg, negative_slope * msg)
    att_scores = (msg_act * att).sum(axis=-1)

    max_dst = np.full((n, heads), -1e30, dtype=np.float32)
    np.maximum.at(max_dst, d_all, att_scores)
    exp_s = np.exp(att_scores - max_dst[d_all]).astype(np.float32)
    sum_dst = np.zeros((n, heads), dtype=np.float32)
    np.add.at(sum_dst, d_all, exp_s)
    alpha = exp_s / np.maximum(sum_dst[d_all], 1e-12)

    out = np.zeros((n, heads, out_c), dtype=np.float32)
    np.add.at(out, d_all, x_l[s_all] * alpha[:, :, None])
    out = out.reshape(n, heads * out_c) if concat else out.mean(axis=1)
    return (out + gat_bias).astype(np.float32)


def predict_stock_gat_np(
    gat_weights: Dict[str, Any],
    df_features: pd.DataFrame,
    edge_index: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    data_dir: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Runs dependency-free CPU StockGAT forward pass across a daily snapshot of stocks."""
    if not gat_weights or df_features is None or df_features.empty:
        return None
    try:
        feat_names = [str(c) for c in gat_weights["__feature_names__"].tolist()]
        meta = gat_weights["__meta__"]
        heads = int(meta[2])
        fb_mean = np.asarray(gat_weights["__fallback_mean__"], dtype=np.float32)
        fb_std = np.maximum(np.asarray(gat_weights["__fallback_std__"], dtype=np.float32), 1e-6)

        X_df = df_features.copy()
        for col in feat_names:
            if col not in X_df.columns:
                X_df[col] = np.float32(0.5 if (col.startswith("rank_") or col == "subind_breadth_sma50") else 0.0)
        raw = (
            X_df[feat_names]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )

        is_rank_like = np.array(
            [c.startswith(("rank_", "within_sec_rank_")) or c.endswith("_breadth_sma50") or c == "sma50_above_sma200" for c in feat_names],
            dtype=bool,
        )
        dates_arr = pd.to_datetime(X_df["date"]).to_numpy() if "date" in X_df.columns else np.zeros(len(X_df), dtype=np.int64)
        X_norm = np.empty_like(raw, dtype=np.float32)
        for d_val in np.unique(dates_arr):
            mask = dates_arr == d_val
            blk = raw[mask]
            if len(blk) >= 5:
                mu = blk.mean(axis=0, keepdims=True)
                sd = np.maximum(blk.std(axis=0, keepdims=True), 1e-6)
                z = np.clip((blk - mu) / sd, -4.0, 4.0)
            else:
                z = np.clip((blk - fb_mean[None, :]) / fb_std[None, :], -4.0, 4.0)
            if np.any(is_rank_like):
                z[:, is_rank_like] = np.clip((blk[:, is_rank_like] - 0.5) * 2.0, -2.0, 2.0)
            X_norm[mask] = z

        preds = np.zeros(len(X_df), dtype=np.float32)
        for d_val in np.unique(dates_arr):
            mask = dates_arr == d_val
            idx_pos = np.flatnonzero(mask)
            x_d = X_norm[idx_pos]
            if edge_index is not None and len(np.unique(dates_arr)) == 1:
                src_d, dst_d = edge_index[0].astype(np.int32), edge_index[1].astype(np.int32)
            else:
                tickers_d = X_df.iloc[idx_pos]["ticker"].astype(str).tolist() if "ticker" in X_df.columns else [str(i) for i in range(len(idx_pos))]
                secs_d = X_df.iloc[idx_pos]["sector_group"].astype(str).tolist() if "sector_group" in X_df.columns else None
                src_d, dst_d = build_static_graph_edges(tickers_d, sector_groups=secs_d, data_dir=data_dir)

            h0 = _elu_np(
                _layer_norm_np(
                    x_d @ gat_weights["in_proj.weight"].T + gat_weights["in_proj.bias"],
                    gat_weights["in_norm.weight"],
                    gat_weights["in_norm.bias"],
                )
            )
            g1 = _gatv2_conv_np(
                h0, src_d, dst_d,
                gat_weights["gat1.lin_l.weight"], gat_weights["gat1.lin_l.bias"],
                gat_weights["gat1.lin_r.weight"], gat_weights["gat1.lin_r.bias"],
                gat_weights["gat1.att"], gat_weights["gat1.bias"],
                heads=heads, concat=True,
            )
            h1 = _elu_np(_layer_norm_np(g1, gat_weights["norm1.weight"], gat_weights["norm1.bias"]))
            g2 = _gatv2_conv_np(
                h1, src_d, dst_d,
                gat_weights["gat2.lin_l.weight"], gat_weights["gat2.lin_l.bias"],
                gat_weights["gat2.lin_r.weight"], gat_weights["gat2.lin_r.bias"],
                gat_weights["gat2.att"], gat_weights["gat2.bias"],
                heads=1, concat=False,
            )
            h2 = _layer_norm_np(_elu_np(g2), gat_weights["norm2.weight"], gat_weights["norm2.bias"])
            fused = np.concatenate([h0, h2], axis=-1)
            preds[idx_pos] = (fused @ gat_weights["score_head.weight"].T + gat_weights["score_head.bias"]).reshape(-1)
        return preds
    except Exception as ge:
        logger.debug(f"[ML Ranker] StockGAT CPU inference skipped ({ge}).")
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
    """Scores candidate rows using the V3/V2 CHAMP_A Neural+GBDT ensemble (or legacy binary classifiers)."""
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
                default_val = 0.5 if (col.startswith("rank_") or col == "subind_breadth_sma50") else 0.0
                df_scored[col] = np.float32(default_val)

        X_f32 = (
            df_scored[feature_names]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype("float32")
        )
        dates_arr = pd.to_datetime(df_scored["date"]).to_numpy()
        X_np = np.ascontiguousarray(X_f32.to_numpy(dtype=np.float32))

        if manifest.get("ensemble_mode") in ("champion_zstack_v2", "champion_zstack_v3") and bundle.get("aux_experts"):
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
                if aux.get("mlp_256_128_relu") is not None:
                    z_mlp_parts["mlp_256_128_relu"] = _mlp_score(aux["mlp_256_128_relu"], "mlp_256_128_relu")

            expert_vecs = {
                "lgb_rmse_sec10": z_lgb,
                "xgb_rmse_sec10": z_xgb,
                "xgb_rmse_sec5": z_xgb5,
                "cat_rmse_sec5": z_cat,
                **z_mlp_parts,
            }
            if aux.get("lgb_sec5") is not None:
                expert_vecs["lgb_rmse_sec5"] = _norm_exp("lgb_rmse_sec5", aux["lgb_sec5"].predict(X_f32))
            w_sum = sum(float(weights.get(k, 0.0)) for k in expert_vecs) or 1.0
            ensemble_z = np.zeros(len(df_scored), dtype=np.float64)
            for k, vec in expert_vecs.items():
                ensemble_z += (float(weights.get(k, 0.0)) / w_sum) * vec

            gat_weights = bundle.get("stock_gat")
            gnn_cfg = manifest.get("gnn_model") or {}
            if gat_weights is not None:
                gat_raw = predict_stock_gat_np(gat_weights, df_scored)
                if gat_raw is not None:
                    gnn_z = _zscore_expert_output(
                        gat_raw,
                        dates_arr,
                        float(gnn_cfg.get("gnn_z_mean", 0.0)),
                        float(gnn_cfg.get("gnn_z_std", 1.0)),
                    )
                    df_scored["graph_peer_score"] = np.round(gnn_z, 4)
                    gnn_w = float(gnn_cfg.get("blend_weight", 0.0) or 0.0)
                    if gnn_w > 0.0 and len(df_scored) >= 5:
                        ensemble_z = (1.0 - gnn_w) * ensemble_z + gnn_w * gnn_z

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


def compute_ml_drift_health(
    models_dir: Optional[str] = None,
    min_samples: int = 5,
    max_age_days: int = 45,
    historical_returns: Optional[Dict[str, float]] = None,
    now_utc: Optional[Any] = None,
) -> Dict[str, Any]:
    """Monitors ML Ranker artifact age and rolling 20-day Spearman Rank IC vs realized excess returns."""
    import json as _json
    from datetime import datetime as _dt, timedelta as _td, timezone as _tz
    from database import get_db_connection, get_scheduler_meta, set_scheduler_meta

    target_dir = models_dir or os.path.join(os.path.dirname(__file__), "models")
    manifest_path = os.path.join(target_dir, MANIFEST_FILENAME)
    ref_now = now_utc or _dt.now(_tz.utc)

    age_days: Optional[int] = None
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = _json.load(f)
            ts_raw = manifest.get("trained_at_utc")
            if ts_raw:
                trained_dt = _dt.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                if trained_dt.tzinfo is None:
                    trained_dt = trained_dt.replace(tzinfo=_tz.utc)
                age_days = max(0, int((ref_now - trained_dt).days))
        except Exception as e:
            logger.debug(f"[ML Drift] Manifest age read failed: {e}")

    # Gather recent thesis snapshots that persisted ml_win_prob (last 20 trading / ~35 calendar days)
    cutoff_date = (ref_now - _td(days=35)).strftime("%Y-%m-%d")
    preds: List[Tuple[str, str, float]] = []
    try:
        with get_db_connection() as conn:
            rows = conn.execute(
                "SELECT ticker, opened_at, indicators_json FROM thesis_snapshots WHERE substr(opened_at, 1, 10) >= ? ORDER BY id DESC LIMIT 120;",
                (cutoff_date,),
            ).fetchall()
        for r in rows:
            ij = r["indicators_json"]
            if not ij:
                continue
            parsed = _json.loads(ij) if isinstance(ij, str) else ij
            p_val = parsed.get("ml_win_prob")
            if p_val is not None:
                preds.append((str(r["ticker"]), str(r["opened_at"])[:10], float(p_val)))
    except Exception as e:
        logger.debug(f"[ML Drift] Snapshot query failed: {e}")

    rolling_ic: Optional[float] = None
    realized_pairs: List[Tuple[float, float]] = []
    if historical_returns is not None:
        for tk, dt_s, prob in preds:
            key = f"{tk}@{dt_s}"
            if key in historical_returns:
                realized_pairs.append((prob, float(historical_returns[key])))
            elif tk in historical_returns:
                realized_pairs.append((prob, float(historical_returns[tk])))
    elif len(preds) >= min_samples:
        try:
            import yfinance as yf
            from data_tools import get_yf_session
            syms = list(dict.fromkeys([BENCHMARK_TICKER] + [p[0] for p in preds]))
            raw = yf.download(syms, period="3mo", interval="1d", group_by="ticker", session=get_yf_session(), progress=False)
            lvl0 = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
            if BENCHMARK_TICKER in lvl0:
                bm = raw[BENCHMARK_TICKER]["Close"].dropna()
                bm.index = bm.index.strftime("%Y-%m-%d")
                for tk, dt_s, prob in preds:
                    if tk not in lvl0:
                        continue
                    sc = raw[tk]["Close"].dropna()
                    sc.index = sc.index.strftime("%Y-%m-%d")
                    fwd_s = sc.loc[sc.index >= dt_s]
                    fwd_b = bm.loc[bm.index >= dt_s]
                    if len(fwd_s) >= 6 and len(fwd_b) >= 6 and float(fwd_s.iloc[0]) > 0 and float(fwd_b.iloc[0]) > 0:
                        h_idx = min(20, len(fwd_s) - 1, len(fwd_b) - 1)
                        ex_ret = ((float(fwd_s.iloc[h_idx]) / float(fwd_s.iloc[0])) - 1.0) - ((float(fwd_b.iloc[h_idx]) / float(fwd_b.iloc[0])) - 1.0)
                        realized_pairs.append((prob, ex_ret))
        except Exception as e:
            logger.debug(f"[ML Drift] Forward return check failed: {e}")

    if len(realized_pairs) >= min_samples:
        try:
            from scipy.stats import spearmanr
            xs = [p[0] for p in realized_pairs]
            ys = [p[1] for p in realized_pairs]
            corr, _ = spearmanr(xs, ys)
            if corr is not None and not np.isnan(corr):
                rolling_ic = round(float(corr), 4)
        except Exception:
            rolling_ic = None

    # Track consecutive negative-IC weekly checkpoints
    neg_weeks = int(get_scheduler_meta("ml_neg_ic_weeks") or "0")
    if historical_returns is None and rolling_ic is not None:
        wk_key = ref_now.strftime("%Y-W%W")
        if get_scheduler_meta("ml_last_ic_week") != wk_key:
            neg_weeks = (neg_weeks + 1) if rolling_ic <= 0.0 else 0
            set_scheduler_meta("ml_neg_ic_weeks", str(neg_weeks))
            set_scheduler_meta("ml_last_ic_week", wk_key)

    age_stale = (age_days is not None and age_days > max_age_days)
    ic_decay = (rolling_ic is not None and rolling_ic <= 0.0 and neg_weeks >= 2)
    alert_triggered = bool(age_stale or ic_decay)
    ic_txt = f"{rolling_ic:.3f}" if rolling_ic is not None else "N/A"
    age_txt = f"{age_days}" if age_days is not None else "N/A"
    alert_msg = (
        f"⚠️ ML Ranker Health Alert: Rolling 20d IC = {ic_txt} | Artifact age = {age_txt}d. "
        f"Schedule train_ml_ranker.py retrain."
    )
    return {
        "rolling_ic_20d": rolling_ic,
        "sample_count": len(realized_pairs),
        "artifact_age_days": age_days,
        "neg_ic_weeks": neg_weeks,
        "alert_triggered": alert_triggered,
        "alert_message": alert_msg if alert_triggered else None,
    }
