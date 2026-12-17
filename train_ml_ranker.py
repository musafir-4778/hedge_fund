"""train_ml_ranker.py — Offline Parallel ML Ranker & HMM Regime Trainer (i7-14700K + RTX 4060).

Trains a walk-forward purged ensemble (XGBoost on RTX 4060 CUDA + LightGBM on 28 CPU threads
+ 4-state Gaussian HMM regime detector) over 7 years of Nifty 500 daily OHLCV bars cached locally
to `data/training_cache_nifty500.parquet`.

Exports portable, CPU-safe artifacts to `models/`:
- `models/lgbm_swing_ranker.joblib`
- `models/xgb_swing_ranker.joblib`
- `models/hmm_regime_model.joblib`
- `models/feature_manifest.json`
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
import warnings
from typing import Any, Dict, List, Optional, Tuple

import joblib
from joblib import Parallel, delayed
import lightgbm as lgb
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import yfinance as yf

from config import BENCHMARK_TICKER, VIX_TICKER
from data_tools import compute_atr, get_yf_session
from discovery_engine import load_nifty500_tickers
from ml_ranker import (
    BASE_FEATURE_COLUMNS,
    CATBOOST_FILENAME,
    FEATURE_COLUMNS,
    HMM_FILENAME,
    LGBM_FILENAME,
    MANIFEST_FILENAME,
    MODELS_DIR,
    RANK_SOURCE_COLUMNS,
    REGIME_FEATURE_COLUMNS,
    XGB_FILENAME,
    add_cross_sectional_ranks,
    compute_benchmark_context_series,
    compute_ticker_feature_frame,
    reset_ml_cache,
)

try:
    from catboost import CatBoostClassifier
    _HAS_CATBOOST = True
except ImportError:
    CatBoostClassifier = None
    _HAS_CATBOOST = False

warnings.filterwarnings("ignore", category=FutureWarning)
logger = logging.getLogger("wealth_agent_office.train_ml")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")

N_CORES = os.cpu_count() or 28
DEFAULT_PARQUET_PATH = os.path.join(os.path.dirname(__file__), "data", "training_cache_nifty500.parquet")


def download_or_load_nifty500_panel(
    parquet_path: str = DEFAULT_PARQUET_PATH,
    refresh_data: bool = False,
    universe_limit: Optional[int] = None,
    period: str = "7y",
) -> pd.DataFrame:
    """Downloads 7y daily OHLCV for Nifty 500 + Nifty 50 + India VIX or loads Parquet cache."""
    if not refresh_data and os.path.exists(parquet_path):
        logger.info(f"[Data] Loading cached OHLCV panel from {parquet_path}...")
        panel = pd.read_parquet(parquet_path)
        panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
        logger.info(
            f"[Data] Loaded {len(panel):,} bars across {panel['ticker'].nunique()} symbols "
            f"({panel['date'].min().date()} -> {panel['date'].max().date()})."
        )
        return panel

    universe = load_nifty500_tickers(sample_limit=universe_limit)
    equity_tickers = [item["ticker"] for item in universe]
    all_symbols = list(dict.fromkeys([BENCHMARK_TICKER, VIX_TICKER] + equity_tickers))

    logger.info(f"[Data] Downloading {period} daily bars for {len(all_symbols)} symbols in chunks of 50...")
    sess = get_yf_session()
    records: List[pd.DataFrame] = []

    chunk_size = 50
    for idx in range(0, len(all_symbols), chunk_size):
        chunk = all_symbols[idx : idx + chunk_size]
        logger.info(
            f"[Data] Batch {idx // chunk_size + 1}/{(len(all_symbols) - 1) // chunk_size + 1} "
            f"({len(chunk)} symbols)..."
        )
        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(
                    chunk,
                    period=period,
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
                logger.warning(f"[Data] Batch download attempt {attempt + 1} failed: {e}")

        if raw is None or raw.empty:
            continue

        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            for sym in chunk:
                if sym not in lvl0:
                    continue
                sub = raw[sym].dropna(subset=["Close"]).copy()
                if sub.empty:
                    continue
                sub = sub.reset_index().rename(columns={"Date": "date", "index": "date"})
                date_col = "date" if "date" in sub.columns else sub.columns[0]
                sub = sub.rename(columns={date_col: "date"})
                keep_cols = [c for c in ["date", "Open", "High", "Low", "Close", "Volume"] if c in sub.columns]
                sub = sub[keep_cols].copy()
                sub["ticker"] = sym
                records.append(sub)
        elif len(chunk) == 1:
            sub = raw.dropna(subset=["Close"]).copy().reset_index()
            date_col = "Date" if "Date" in sub.columns else sub.columns[0]
            sub = sub.rename(columns={date_col: "date"})
            keep_cols = [c for c in ["date", "Open", "High", "Low", "Close", "Volume"] if c in sub.columns]
            sub = sub[keep_cols].copy()
            sub["ticker"] = chunk[0]
            records.append(sub)

    if not records:
        raise RuntimeError("No historical OHLCV data downloaded for training.")

    panel = pd.concat(records, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce").astype("float32")
    panel = panel.dropna(subset=["date", "Close"]).sort_values(["ticker", "date"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    panel.to_parquet(parquet_path, index=False)
    logger.info(
        f"[Data] Saved {len(panel):,} rows ({panel['ticker'].nunique()} symbols) to {parquet_path}."
    )
    return panel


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

    # Future forward H-day sliding windows over indices [t+1 .. t+H]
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
    # Conservative tie-break: same-bar upper & lower touch defaults to stop hit (0)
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
        & (p0 > 1.0)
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
    horizon_days: int,
) -> Optional[pd.DataFrame]:
    """Worker unit for parallel feature + triple-barrier extraction on one ticker."""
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
            latest_only=False,
        )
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
        return merged if not merged.empty else None
    except Exception as e:
        logger.debug(f"[Features] Ticker {ticker} skipped: {e}")
        return None


def build_training_panel(
    raw_panel: pd.DataFrame,
    horizon_days: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Builds parallel float32 feature+label panel and benchmark regime DataFrame."""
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

    bench_ctx = compute_benchmark_context_series(nifty_close, vix_close=vix_close)

    equity_df = raw_panel[~raw_panel["ticker"].isin([BENCHMARK_TICKER, VIX_TICKER])]
    ticker_slices = [
        (t, grp[["date", "Open", "High", "Low", "Close", "Volume"]].copy())
        for t, grp in equity_df.groupby("ticker", sort=False)
    ]

    logger.info(
        f"[Features] Computing features & triple-barrier labels across {len(ticker_slices)} tickers "
        f"using {N_CORES} CPU threads..."
    )
    results = Parallel(n_jobs=N_CORES, backend="loky", batch_size="auto")(
        delayed(_process_single_ticker_task)(t, grp, bench_ctx, nifty_close, horizon_days)
        for t, grp in ticker_slices
    )
    valid_parts = [r for r in results if r is not None and not r.empty]
    if not valid_parts:
        raise RuntimeError("Feature engineering produced 0 valid rows.")

    full_panel = pd.concat(valid_parts, ignore_index=True)
    full_panel["date"] = pd.to_datetime(full_panel["date"]).dt.tz_localize(None).dt.normalize()
    full_panel = add_cross_sectional_ranks(full_panel)

    # Filter sparse calendar holidays where fewer than 20 stocks traded
    date_counts = full_panel.groupby("date")["date"].transform("count")
    full_panel = full_panel[date_counts >= 20].sort_values(["date", "ticker"]).reset_index(drop=True)

    for col in FEATURE_COLUMNS:
        full_panel[col] = full_panel[col].astype("float32")
    full_panel["target"] = full_panel["target"].astype("int32")
    full_panel["fwd_excess_ret_20d"] = full_panel["fwd_excess_ret_20d"].astype("float32")

    logger.info(
        f"[Features] Built panel: {len(full_panel):,} rows | {full_panel['ticker'].nunique()} stocks | "
        f"Positive Label Rate: {full_panel['target'].mean():.2%}"
    )
    return full_panel, bench_ctx


def _train_xgb_gpu(
    X_fit_f32: np.ndarray,
    y_fit: np.ndarray,
    X_es_f32: np.ndarray,
    y_es: np.ndarray,
) -> xgb.XGBClassifier:
    """Trains shallow regularized XGBoost on RTX 4060 CUDA (CPU fallback) and resets device='cpu'."""
    xgb_kwargs = dict(
        n_estimators=1500,
        learning_rate=0.02,
        max_depth=3,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=500,
        reg_alpha=5.0,
        reg_lambda=25.0,
        tree_method="hist",
        n_jobs=N_CORES,
        eval_metric="auc",
        early_stopping_rounds=80,
        random_state=42,
    )
    try:
        xgb_model = xgb.XGBClassifier(device="cuda", **xgb_kwargs)
        xgb_model.fit(X_fit_f32, y_fit, eval_set=[(X_es_f32, y_es)], verbose=False)
        logger.info(f"[XGBoost] Trained on RTX 4060 CUDA (best_iteration={xgb_model.best_iteration}).")
    except Exception as e:
        logger.warning(f"[XGBoost] CUDA unavailable ({e}); falling back to CPU histogram training.")
        xgb_model = xgb.XGBClassifier(device="cpu", **xgb_kwargs)
        xgb_model.fit(X_fit_f32, y_fit, eval_set=[(X_es_f32, y_es)], verbose=False)

    # CRITICAL: Reset device to CPU so GitHub Actions loads without CUDA
    xgb_model.set_params(device="cpu")
    return xgb_model


def _train_catboost_gpu(
    X_fit_f32: np.ndarray,
    y_fit: np.ndarray,
    X_es_f32: np.ndarray,
    y_es: np.ndarray,
) -> Optional[Any]:
    """Trains CatBoost oblivious trees on RTX 4060 GPU (with automatic CPU fallback)."""
    if not _HAS_CATBOOST or CatBoostClassifier is None:
        return None
    cb_kwargs = dict(
        iterations=1500,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=15.0,
        random_seed=42,
        eval_metric="AUC",
        early_stopping_rounds=80,
        allow_writing_files=False,
        verbose=False,
    )
    try:
        cb_model = CatBoostClassifier(task_type="GPU", **cb_kwargs)
        cb_model.fit(X_fit_f32, y_fit, eval_set=(X_es_f32, y_es), use_best_model=True)
        logger.info(f"[CatBoost] Trained on RTX 4060 GPU (best_iteration={cb_model.get_best_iteration()}).")
        return cb_model
    except Exception as e:
        logger.warning(f"[CatBoost] GPU unavailable ({e}); falling back to CPU training.")
        cb_model = CatBoostClassifier(task_type="CPU", thread_count=N_CORES, **cb_kwargs)
        cb_model.fit(X_fit_f32, y_fit, eval_set=(X_es_f32, y_es), use_best_model=True)
        return cb_model


def _train_gpu_models(
    X_fit_f32: np.ndarray,
    y_fit: np.ndarray,
    X_es_f32: np.ndarray,
    y_es: np.ndarray,
) -> Tuple[xgb.XGBClassifier, Optional[Any]]:
    """Sequentially schedules RTX 4060 CUDA models (XGBoost -> CatBoost) alongside CPU threads."""
    xgb_model = _train_xgb_gpu(X_fit_f32, y_fit, X_es_f32, y_es)
    cb_model = _train_catboost_gpu(X_fit_f32, y_fit, X_es_f32, y_es)
    return xgb_model, cb_model


def _train_lgbm_cpu(
    X_fit_f32: pd.DataFrame,
    y_fit: np.ndarray,
    X_es_f32: pd.DataFrame,
    y_es: np.ndarray,
) -> lgb.LGBMClassifier:
    """Trains shallow regularized LightGBM across all CPU threads (OpenMP)."""
    lgbm_model = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.02,
        max_depth=3,
        num_leaves=8,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        min_child_samples=500,
        reg_alpha=5.0,
        reg_lambda=25.0,
        n_jobs=-1,
        force_col_wise=True,
        metric="auc",
        random_state=42,
        verbose=-1,
    )
    lgbm_model.fit(
        X_fit_f32,
        y_fit,
        eval_set=[(X_es_f32, y_es)],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    logger.info(f"[LightGBM] Trained on {N_CORES} CPU threads (best_iteration={lgbm_model.best_iteration_}).")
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
    logger.info(f"[HMM Regime] Converged (logL={best_score:.1f}) | State map: {state_map}")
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


def train_and_export(
    parquet_path: str = DEFAULT_PARQUET_PATH,
    models_dir: str = MODELS_DIR,
    refresh_data: bool = False,
    universe_limit: Optional[int] = None,
    horizon_days: int = 20,
    purge_days: int = 20,
    force_save: bool = False,
) -> Dict[str, Any]:
    """Full end-to-end parallel training pipeline with strict purged walk-forward gates."""
    raw_panel = download_or_load_nifty500_panel(
        parquet_path=parquet_path,
        refresh_data=refresh_data,
        universe_limit=universe_limit,
    )
    full_panel, bench_ctx = build_training_panel(raw_panel, horizon_days=horizon_days)

    unique_dates = np.sort(full_panel["date"].unique())
    if len(unique_dates) < 250:
        raise RuntimeError(f"Insufficient unique trading days ({len(unique_dates)}) for purged walk-forward split.")

    split_es = int(len(unique_dates) * 0.65)
    split_oos = int(len(unique_dates) * 0.80)
    if split_es <= purge_days + 60 or (split_oos - purge_days) <= split_es + 40:
        raise RuntimeError("Train/ES windows too small relative to purge window.")

    fit_cutoff = pd.Timestamp(unique_dates[split_es - purge_days])
    es_start = pd.Timestamp(unique_dates[split_es])
    es_cutoff = pd.Timestamp(unique_dates[split_oos - purge_days])
    val_start = pd.Timestamp(unique_dates[split_oos])

    fit_df = full_panel[full_panel["date"] <= fit_cutoff].reset_index(drop=True)
    es_df = full_panel[(full_panel["date"] >= es_start) & (full_panel["date"] <= es_cutoff)].reset_index(drop=True)
    pre_oos_df = full_panel[full_panel["date"] <= es_cutoff].reset_index(drop=True)
    val_df = full_panel[full_panel["date"] >= val_start].reset_index(drop=True)

    logger.info(
        f"[Split] Fit: {len(fit_df):,} (<= {fit_cutoff.date()}) | "
        f"ES: {len(es_df):,} ({es_start.date()}..{es_cutoff.date()}) | "
        f"Purge: {purge_days}d | OOS Holdout: {len(val_df):,} (>= {val_start.date()})"
    )

    X_fit_df = fit_df[FEATURE_COLUMNS].astype("float32")
    X_es_df = es_df[FEATURE_COLUMNS].astype("float32")
    X_pre_df = pre_oos_df[FEATURE_COLUMNS].astype("float32")
    X_val_df = val_df[FEATURE_COLUMNS].astype("float32")

    X_fit_arr = X_fit_df.to_numpy(dtype=np.float32)
    X_es_arr = X_es_df.to_numpy(dtype=np.float32)
    X_pre_arr = X_pre_df.to_numpy(dtype=np.float32)
    X_val_arr = X_val_df.to_numpy(dtype=np.float32)

    y_fit = fit_df["target"].to_numpy(dtype=np.int32)
    y_es = es_df["target"].to_numpy(dtype=np.int32)
    y_pre = pre_oos_df["target"].to_numpy(dtype=np.int32)
    y_val = val_df["target"].to_numpy(dtype=np.int32)

    # Fit LogisticRegression baseline on combined pre-OOS data for honest comparison
    logreg_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.1, random_state=42)),
        ]
    )
    logreg_pipe.fit(X_pre_arr, y_pre)
    logreg_probs = logreg_pipe.predict_proba(X_val_arr)[:, 1]
    logreg_ic, logreg_icir = _compute_daily_rank_ic(val_df, logreg_probs)

    # Simultaneous RTX 4060 GPU (XGBoost + CatBoost) + 28-Thread CPU (LightGBM) + Gaussian HMM
    with ThreadPoolExecutor(max_workers=3) as executor:
        f_gpu = executor.submit(_train_gpu_models, X_fit_arr, y_fit, X_es_arr, y_es)
        f_lgbm = executor.submit(_train_lgbm_cpu, X_fit_df, y_fit, X_es_df, y_es)
        f_hmm = executor.submit(_train_hmm_regime, bench_ctx, es_cutoff)

        trained_xgb, trained_cat = f_gpu.result()
        trained_lgbm = f_lgbm.result()
        trained_hmm, hmm_state_map = f_hmm.result()

    xgb_probs = trained_xgb.predict_proba(X_val_arr)[:, 1]
    lgbm_probs = trained_lgbm.predict_proba(X_val_df)[:, 1]
    prob_list = [lgbm_probs, xgb_probs]
    cat_ic = 0.0
    if trained_cat is not None:
        cat_probs = np.asarray(trained_cat.predict_proba(X_val_arr)[:, 1], dtype=np.float64)
        cat_ic, _ = _compute_daily_rank_ic(val_df, cat_probs)
        prob_list.append(cat_probs)
    ensemble_probs = np.mean(prob_list, axis=0)

    xgb_ic, _ = _compute_daily_rank_ic(val_df, xgb_probs)
    lgbm_ic, _ = _compute_daily_rank_ic(val_df, lgbm_probs)
    ens_ic, ens_icir = _compute_daily_rank_ic(val_df, ensemble_probs)

    pooled_ic_val = spearmanr(ensemble_probs, val_df["fwd_excess_ret_20d"]).statistic
    pooled_ic = round(float(pooled_ic_val) if np.isfinite(pooled_ic_val) else 0.0, 5)
    val_auc = round(float(roc_auc_score(y_val, ensemble_probs)), 4)
    val_brier = round(float(brier_score_loss(y_val, ensemble_probs)), 4)
    deciles = _compute_decile_spread(val_df, ensemble_probs)

    logger.info("=" * 72)
    logger.info(f" Strict Unseen OOS Evaluation (>= {val_start.date()}, {len(val_df):,} rows)")
    logger.info(f" - LogisticRegression Baseline IC : {logreg_ic:+.5f} (ICIR={logreg_icir:+.2f})")
    logger.info(f" - LightGBM Daily Spearman IC     : {lgbm_ic:+.5f}")
    logger.info(f" - XGBoost (GPU) Daily IC         : {xgb_ic:+.5f}")
    if trained_cat is not None:
        logger.info(f" - CatBoost (GPU) Daily IC        : {cat_ic:+.5f}")
    logger.info(f" - 3-Model Ensemble Daily IC      : {ens_ic:+.5f} (ICIR={ens_icir:+.2f}) | Pooled IC: {pooled_ic:+.5f}")
    logger.info(f" - Ensemble AUC / Brier Score     : {val_auc:.4f} / {val_brier:.4f}")
    logger.info(
        f" - Top-Decile 20d Excess Ret      : {deciles['top_decile_excess_ret']*100:+.2f}% "
        f"(WinRate {deciles['top_decile_win_rate']:.1%}) | "
        f"Bottom-Decile: {deciles['bottom_decile_excess_ret']*100:+.2f}% | "
        f"Spread: {deciles['decile_spread']*100:+.2f}%"
    )
    logger.info("=" * 72)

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

    # Empirical quantile anchors so single-ticker inference aligns with Nifty 500 cross-sectional ranks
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
    hmm_path = os.path.join(models_dir, HMM_FILENAME)
    manifest_path = os.path.join(models_dir, MANIFEST_FILENAME)

    joblib.dump(trained_lgbm, lgbm_path, compress=3)
    joblib.dump(trained_xgb, xgb_path, compress=3)
    if trained_cat is not None:
        joblib.dump(trained_cat, cat_path, compress=3)
    joblib.dump(trained_hmm, hmm_path, compress=3)

    manifest = {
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
        "catboost_ic": cat_ic if trained_cat is not None else None,
        "val_auc": val_auc,
        "val_brier": val_brier,
        "top_decile_excess_ret": deciles["top_decile_excess_ret"],
        "bottom_decile_excess_ret": deciles["bottom_decile_excess_ret"],
        "decile_spread": deciles["decile_spread"],
        "top_decile_win_rate": deciles["top_decile_win_rate"],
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
        f"[Export] Saved artifacts to {models_dir}: "
        f"{LGBM_FILENAME} ({os.path.getsize(lgbm_path)/1024:.0f} KB), "
        f"{XGB_FILENAME} ({os.path.getsize(xgb_path)/1024:.0f} KB){cat_kb}, "
        f"{HMM_FILENAME} ({os.path.getsize(hmm_path)/1024:.0f} KB), "
        f"{MANIFEST_FILENAME}"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Train Offline Nifty 500 ML Swing Ranker + HMM Regime Model")
    parser.add_argument("--refresh-data", action="store_true", help="Force fresh 7y OHLCV download to Parquet cache")
    parser.add_argument("--universe-limit", type=int, default=None, help="Optional limit on Nifty 500 stocks")
    parser.add_argument("--horizon-days", type=int, default=20, help="Triple-barrier horizon trading days")
    parser.add_argument("--purge-days", type=int, default=20, help="Walk-forward embargo gap in trading days")
    parser.add_argument("--force-save", action="store_true", help="Save artifacts even if acceptance gates fail")
    args = parser.parse_args()

    train_and_export(
        refresh_data=args.refresh_data,
        universe_limit=args.universe_limit,
        horizon_days=args.horizon_days,
        purge_days=args.purge_days,
        force_save=args.force_save,
    )


if __name__ == "__main__":
    main()
