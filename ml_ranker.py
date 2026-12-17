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
HMM_FILENAME = "hmm_regime_model.joblib"
MANIFEST_FILENAME = "feature_manifest.json"

RANK_SOURCE_COLUMNS: List[str] = [
    "rs_alpha_21d",
    "rs_alpha_63d",
    "volume_ratio_20d",
    "dist_52w_high_pct",
    "atr_14_pct",
    "turnover_log",
]

# Raw continuous columns computed per ticker before cross-sectional ranking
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
]

# Stationary stock + cross-sectional rank features used by Stage -1 ranker
# (Raw nominal turnover and global macro series are excluded here to prevent regime/inflation drift)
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
]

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
    ctx["nifty_ret_5d"] = (nc / nc.shift(5)) - 1.0
    ctx["nifty_ret_20d"] = (nc / nc.shift(20)) - 1.0
    ctx["nifty_ret_21d"] = ctx["nifty_ret_20d"]
    ctx["nifty_ret_62d"] = (nc / nc.shift(62)) - 1.0
    ctx["nifty_trend_63d"] = ctx["nifty_ret_62d"]
    ctx["nifty_dist_sma50_pct"] = (nc / nifty_sma50.replace(0.0, np.nan)) - 1.0
    ctx["nifty_vol_21d"] = ret_1d.rolling(21, min_periods=10).std() * np.sqrt(252.0)

    if vix_close is not None and len(vix_close) > 0:
        vc = _normalize_dt_index(pd.Series(vix_close).dropna().astype(float))
        ctx["india_vix"] = vc.reindex(ctx.index).ffill().bfill().fillna(15.5)
    else:
        ctx["india_vix"] = 15.5

    return ctx.replace([np.inf, -np.inf], np.nan)


def compute_ticker_feature_frame(
    ticker: str,
    df_ticker: pd.DataFrame,
    nifty_close: pd.Series,
    vix_close: Optional[pd.Series] = None,
    bench_ctx: Optional[pd.DataFrame] = None,
    latest_only: bool = False,
) -> pd.DataFrame:
    """Computes strictly backward-looking daily ML features at Close_t for a single ticker."""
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
    vol = df["Volume"].fillna(0.0).astype(float).clip(lower=0.0)

    if bench_ctx is not None and not bench_ctx.empty:
        aligned_bm = bench_ctx.reindex(df.index, method="ffill")
        bm_ret20 = aligned_bm["nifty_ret_20d"].fillna(0.0)
        bm_ret62 = aligned_bm["nifty_ret_62d"].fillna(0.0)
        nifty_dist_sma50 = aligned_bm["nifty_dist_sma50_pct"].fillna(0.0)
        nifty_trend_63 = aligned_bm["nifty_trend_63d"].fillna(0.0)
        india_vix = aligned_bm["india_vix"].fillna(15.5)
    else:
        bm_ret20 = pd.Series(0.0, index=df.index)
        bm_ret62 = pd.Series(0.0, index=df.index)
        nifty_dist_sma50 = pd.Series(0.0, index=df.index)
        nifty_trend_63 = pd.Series(0.0, index=df.index)
        india_vix = pd.Series(15.5, index=df.index)

    sma_20 = close.rolling(20, min_periods=20).mean()
    sma_50 = close.rolling(50, min_periods=50).mean()
    sma_200 = close.rolling(200, min_periods=60).mean()
    high_52w = high.rolling(252, min_periods=63).max()
    low_52w = low.rolling(252, min_periods=63).min()

    ret_1d = close.pct_change()
    ret_5d = (close / close.shift(5).replace(0.0, np.nan)) - 1.0
    ret_21d = (close / close.shift(20).replace(0.0, np.nan)) - 1.0
    ret_63d = (close / close.shift(62).replace(0.0, np.nan)) - 1.0

    atr_14 = compute_atr(df, period=14).fillna(close * 0.02)
    vol_sma20 = vol.rolling(20, min_periods=20).mean()
    rsi_14 = compute_wilder_rsi(close, period=14)
    rsi_2 = compute_wilder_rsi(close, period=2)
    turnover_20d = (close * vol).rolling(20, min_periods=20).mean().clip(lower=0.0)

    out = pd.DataFrame(
        {
            "date": df.index,
            "ticker": ticker,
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
            "volatility_21d": ret_1d.rolling(21, min_periods=15).std(),
            "turnover_log": np.log1p(turnover_20d),
            "nifty_dist_sma50_pct": nifty_dist_sma50,
            "nifty_trend_63d": nifty_trend_63,
            "india_vix": india_vix,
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


def add_cross_sectional_ranks(
    feature_df: pd.DataFrame,
    rank_quantiles: Optional[Dict[str, Dict[str, List[float]]]] = None,
) -> pd.DataFrame:
    """Computes cross-sectional percentile ranks per date (interpolating from training anchors on small batches)."""
    out = feature_df.copy()
    if out.empty:
        for col in CROSS_SECTIONAL_RANK_COLUMNS:
            out[col] = np.nan
        return out

    has_date = "date" in out.columns
    if not has_date:
        out["date"] = pd.Timestamp.today().normalize()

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

            hmm_model = joblib.load(hmm_path) if os.path.exists(hmm_path) else None

            bundle = {
                "lgbm": lgbm_model,
                "xgb": xgb_model,
                "catboost": cat_model,
                "hmm": hmm_model,
                "manifest": manifest,
                "models_dir": target_dir,
            }
            _ARTIFACT_CACHE[target_dir] = bundle
            return bundle
        except Exception as e:
            logger.warning(f"[ML Ranker] Failed to load ML artifacts from {target_dir}: {e}")
            return None


def score_candidates(
    feature_df: pd.DataFrame,
    models_dir: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Scores candidate rows using the LGBM + XGB ensemble, returning None cleanly if unavailable."""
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
        if stock_df is None or nifty_close is None:
            sess = get_yf_session()
            import yfinance as yf

            raw = yf.download(
                [ticker, BENCHMARK_TICKER, VIX_TICKER],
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

        if stock_df is None or stock_df.empty or nifty_close is None or nifty_close.empty:
            return None

        feat = compute_ticker_feature_frame(
            ticker=ticker,
            df_ticker=stock_df,
            nifty_close=nifty_close,
            vix_close=vix_close,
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
