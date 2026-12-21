"""train_stock_gnn.py — Tier 2 Cross-Stock Graph Attention Network (`StockGAT`) Trainer.

Trains a 2-layer PyTorch Geometric Graph Attention Network (`GATv2Conv`) on the RTX 4060
over daily sparse NSE multi-relational stock graphs (`W_text` supply-chain peers,
`W_theme` thematic index peers, `fine_industry` peers, strictly causal 63d rolling
correlation edges, and 1d lead-lag edges) using `data/training_features_nse_max.parquet`.

Follows strict chronological walk-forward discipline with a 20-trading-day purge gap,
tunes early stopping & optional ensemble blend strictly on the pre-OOS early-stop slice,
verifies out-of-sample acceptance gates against the V3 7-Expert baseline, and exports both:
  1. `models/stock_gat.pt` (CPU-safe PyTorch state dict & metadata)
  2. `models/stock_gat_weights.npz` (zero-PyTorch NumPy weights for GitHub Actions CPU inference)
"""

import argparse
from datetime import datetime, timezone
import gc
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import BENCHMARK_TICKER
from ml_ranker import (
    FEATURE_COLUMNS,
    MANIFEST_FILENAME,
    MODELS_DIR,
    STOCK_GAT_NPZ_FILENAME,
    STOCK_GAT_PT_FILENAME,
    _zscore_expert_output,
    build_static_graph_edges,
    load_ml_artifacts,
    reset_ml_cache,
)
from train_ml_ranker import (
    DEFAULT_PARQUET_PATH,
    FEATURES_PARQUET_PATH,
    _compute_daily_rank_ic,
    _compute_decile_spread,
    _zscore_by_date,
)

logger = logging.getLogger("wealth_agent_office.train_stock_gnn")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")


def _require_torch_pyg():
    import torch
    import torch.nn as nn
    from torch_geometric.nn import GATv2Conv

    return torch, nn, GATv2Conv


def build_stock_gat_model(
    in_channels: int,
    hidden_channels: int = 48,
    heads: int = 4,
    dropout: float = 0.25,
):
    """Instantiates `StockGAT` (`GATv2Conv` + residual self projection + LayerNorm)."""
    torch, nn, GATv2Conv = _require_torch_pyg()

    class StockGAT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.hidden_channels = hidden_channels
            self.heads = heads
            self.dropout_rate = dropout

            self.in_proj = nn.Linear(in_channels, hidden_channels)
            self.in_norm = nn.LayerNorm(hidden_channels)
            self.gat1 = GATv2Conv(
                hidden_channels,
                hidden_channels,
                heads=heads,
                dropout=dropout,
                add_self_loops=True,
                share_weights=False,
            )
            self.norm1 = nn.LayerNorm(hidden_channels * heads)
            self.gat2 = GATv2Conv(
                hidden_channels * heads,
                hidden_channels,
                heads=1,
                concat=False,
                dropout=dropout,
                add_self_loops=True,
                share_weights=False,
            )
            self.norm2 = nn.LayerNorm(hidden_channels)
            self.act = nn.ELU()
            self.drop = nn.Dropout(dropout)
            self.score_head = nn.Linear(hidden_channels * 2, 1)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            h0 = self.act(self.in_norm(self.in_proj(x)))
            h1 = self.drop(self.act(self.norm1(self.gat1(h0, edge_index))))
            h2 = self.norm2(self.act(self.gat2(h1, edge_index)))
            fused = torch.cat([h0, h2], dim=-1)
            return self.score_head(fused).squeeze(-1)

    return StockGAT()


def export_stock_gat_numpy_weights(
    model: Any,
    out_npz_path: str,
    feature_names: List[str],
    fallback_mean: np.ndarray,
    fallback_std: np.ndarray,
    hidden_channels: int,
    heads: int,
) -> None:
    """Exports exact trained StockGAT layer tensors to `.npz` for dependency-free CPU inference."""
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    sd["__feature_names__"] = np.asarray(feature_names, dtype=object)
    sd["__fallback_mean__"] = np.asarray(fallback_mean, dtype=np.float32)
    sd["__fallback_std__"] = np.asarray(fallback_std, dtype=np.float32)
    sd["__meta__"] = np.asarray([len(feature_names), hidden_channels, heads], dtype=np.int32)
    np.savez_compressed(out_npz_path, **sd)


def _normalize_day_features_matrix(
    df_panel: pd.DataFrame,
    feature_cols: List[str],
    fit_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-sectionally normalizes per-date features strictly inside each date without future leakage."""
    raw = (
        df_panel[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    fallback_mean = raw[fit_mask].mean(axis=0).astype(np.float32)
    fallback_std = np.maximum(raw[fit_mask].std(axis=0), 1e-6).astype(np.float32)

    is_rank_like = np.array(
        [c.startswith(("rank_", "within_sec_rank_")) or c.endswith("_breadth_sma50") or c == "sma50_above_sma200" for c in feature_cols],
        dtype=bool,
    )

    dates_int = df_panel["date"].to_numpy()
    _, starts, counts = np.unique(dates_int, return_index=True, return_counts=True)
    X_norm = np.empty_like(raw, dtype=np.float32)

    for s, c in zip(starts, counts):
        e = s + c
        blk = raw[s:e]
        if c >= 5:
            mu = blk.mean(axis=0, keepdims=True)
            sd = np.maximum(blk.std(axis=0, keepdims=True), 1e-6)
            z = np.clip((blk - mu) / sd, -4.0, 4.0)
        else:
            z = np.clip((blk - fallback_mean[None, :]) / fallback_std[None, :], -4.0, 4.0)
        if np.any(is_rank_like):
            z[:, is_rank_like] = np.clip((blk[:, is_rank_like] - 0.5) * 2.0, -2.0, 2.0)
        X_norm[s:e] = z

    return np.ascontiguousarray(X_norm, dtype=np.float32), fallback_mean, fallback_std


def _build_dynamic_block_edges(
    ohlcv_path: str,
    tickers: List[str],
    eval_dates: pd.DatetimeIndex,
    step_days: int = 20,
    corr_win: int = 63,
    corr_min: float = 0.55,
    corr_topk: int = 8,
    lead_topk: int = 4,
    lead_min: float = 0.25,
) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Builds strictly causal 63d correlation & 1d lead-lag edges updated every `step_days`."""
    if not os.path.exists(ohlcv_path):
        logger.warning(f"[GNN Graph] Raw cache missing ({ohlcv_path}); training with static graph edges only.")
        return {0: (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))}, np.zeros(len(eval_dates), dtype=np.int32)

    t2i = {t: i for i, t in enumerate(tickers)}
    N = len(tickers)
    raw = pd.read_parquet(ohlcv_path, columns=["date", "ticker", "Close", "Volume"])
    raw["date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None).dt.normalize()
    bm = raw[raw["ticker"] == BENCHMARK_TICKER].dropna(subset=["Close"]).sort_values("date")
    all_dates = pd.DatetimeIndex(np.sort(np.union1d(bm["date"].unique(), eval_dates.unique())))
    T = len(all_dates)
    d2i = {d: i for i, d in enumerate(all_dates)}

    eq = raw[raw["ticker"].isin(t2i) & raw["date"].isin(d2i)].copy()
    eq["ti"] = eq["ticker"].map(t2i).astype(np.int32)
    eq["di"] = eq["date"].map(d2i).astype(np.int32)
    C = np.full((T, N), np.nan, dtype=np.float32)
    V = np.zeros((T, N), dtype=np.float32)
    C[eq["di"].to_numpy(), eq["ti"].to_numpy()] = eq["Close"].to_numpy(dtype=np.float32)
    V[eq["di"].to_numpy(), eq["ti"].to_numpy()] = np.nan_to_num(eq["Volume"].to_numpy(dtype=np.float32), nan=0.0)
    del raw, eq

    act = np.isfinite(C) & (C > 0.0)
    C_ff = pd.DataFrame(C).ffill(limit=1)
    R1 = ((C_ff / C_ff.shift(1).replace(0.0, np.nan)) - 1.0).clip(-0.35, 0.35).to_numpy(dtype=np.float32)
    act_r1 = act & np.isfinite(R1)
    tv20 = pd.DataFrame(np.where(act, C * V, np.nan)).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    BEL = act & (tv20 >= 5e7)
    del C_ff, C, V, tv20

    bm_c = bm.drop_duplicates("date").set_index("date")["Close"].reindex(all_dates, method="ffill").bfill().to_numpy(dtype=np.float64)
    r_bm = np.zeros(T, dtype=np.float64)
    r_bm[1:] = (bm_c[1:] / np.where(bm_c[:-1] > 0, bm_c[:-1], np.nan)) - 1.0
    r_bm = np.where(np.isfinite(r_bm), r_bm, 0.0)
    E1 = np.where(act_r1, R1 - r_bm[:, None].astype(np.float32), 0.0).astype(np.float32)
    del R1

    block_edges: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
        -1: (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
    }
    date_block_map = np.full(T, -1, dtype=np.int32)

    for b_id, tk in enumerate(range(corr_win, T, step_days)):
        tk_end = min(T, tk + step_days)
        date_block_map[tk:tk_end] = b_id

        m_w = act_r1[tk - corr_win:tk]
        obs_cnt = m_w.sum(axis=0)
        send_idx = np.flatnonzero((obs_cnt >= 35) & BEL[tk - 1])
        if len(send_idx) < 20:
            block_edges[b_id] = (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
            continue

        e_w = E1[tk - corr_win:tk].astype(np.float64)
        e_m = m_w.astype(np.float64)
        cnt_f = np.maximum(obs_cnt.astype(np.float64), 1.0)
        mu = (e_w * e_m).sum(axis=0) / cnt_f
        centered = (e_w - mu[None, :]) * e_m
        sd = np.sqrt(np.maximum((centered * centered).sum(axis=0) / cnt_f, 1e-8))
        Z = (centered / sd[None, :]).astype(np.float32)
        Mf = e_m.astype(np.float32)

        ov = np.maximum(Mf.T @ Mf[:, send_idx], 1.0)
        C_mat = ((Z.T @ Z[:, send_idx]) / ov) * np.clip(ov / 45.0, 0.0, 1.0)
        for ck, si in enumerate(send_idx):
            C_mat[si, ck] = 0.0

        k_c = min(corr_topk, len(send_idx) - 1)
        absC = np.abs(C_mat)
        top_c = np.argpartition(absC, -k_c, axis=1)[:, -k_c:]
        rows_ar = np.arange(N)[:, None]
        mask_c = absC[rows_ar, top_c] >= corr_min
        r_idx, c_pos = np.nonzero(mask_c)
        c_src = send_idx[top_c[r_idx, c_pos]].astype(np.int32)
        c_dst = r_idx.astype(np.int32)

        # 1-day lead-lag edges over longer trailing window (up to 180d)
        lw0 = max(0, tk - 180)
        lm_w = act_r1[lw0:tk]
        l_obs = lm_w.sum(axis=0)
        l_send = np.flatnonzero((l_obs >= 80) & BEL[tk - 1])
        if len(l_send) >= 15:
            le_w = E1[lw0:tk].astype(np.float64)
            le_m = lm_w.astype(np.float64)
            lcnt = np.maximum(l_obs.astype(np.float64), 1.0)
            lmu = (le_w * le_m).sum(axis=0) / lcnt
            lcent = (le_w - lmu[None, :]) * le_m
            lsd = np.sqrt(np.maximum((lcent * lcent).sum(axis=0) / lcnt, 1e-8))
            Zl = (lcent / lsd[None, :]).astype(np.float32)
            Mlf = le_m.astype(np.float32)
            ov1 = np.maximum(Mlf[1:].T @ Mlf[:-1, l_send], 1.0)
            L1 = ((Zl[1:].T @ Zl[:-1, l_send]) / ov1) * np.clip(ov1 / 120.0, 0.0, 1.0)
            for ck, si in enumerate(l_send):
                L1[si, ck] = 0.0
            kl = min(lead_topk, len(l_send) - 1)
            absL = np.abs(L1)
            top_l = np.argpartition(absL, -kl, axis=1)[:, -kl:]
            rl, cl = np.nonzero(absL[rows_ar, top_l] >= lead_min)
            l_src = l_send[top_l[rl, cl]].astype(np.int32)
            l_dst = rl.astype(np.int32)
            s_blk = np.concatenate([c_src, l_src])
            d_blk = np.concatenate([c_dst, l_dst])
        else:
            s_blk, d_blk = c_src, c_dst

        block_edges[b_id] = (s_blk, d_blk)

    eval_blocks = np.array([date_block_map[d2i[d]] for d in eval_dates], dtype=np.int32)
    logger.info(f"[GNN Graph] Built {len(block_edges) - 1} causal 20-day dynamic edge snapshots across {N:,} tickers.")
    return block_edges, eval_blocks


def _assemble_day_edge_index(
    active_ti: np.ndarray,
    N: int,
    stat_src: np.ndarray,
    stat_dst: np.ndarray,
    dyn_src: np.ndarray,
    dyn_dst: np.ndarray,
) -> np.ndarray:
    """Filters global edges down to active stocks on a single trading day in O(E) time."""
    n_t = len(active_ti)
    g2l = np.full(N, -1, dtype=np.int32)
    g2l[active_ti] = np.arange(n_t, dtype=np.int32)

    s_cat = np.concatenate([stat_src, dyn_src])
    d_cat = np.concatenate([stat_dst, dyn_dst])
    if len(s_cat) == 0:
        return np.zeros((2, 0), dtype=np.int64)

    ls = g2l[s_cat]
    ld = g2l[d_cat]
    keep = (ls >= 0) & (ld >= 0) & (ls != ld)
    if not np.any(keep):
        return np.zeros((2, 0), dtype=np.int64)

    pairs = (ls[keep].astype(np.int64) * n_t) + ld[keep].astype(np.int64)
    uniq = np.unique(pairs)
    u_src = uniq // n_t
    u_dst = uniq % n_t
    return np.vstack([u_src, u_dst]).astype(np.int64)


def train_and_evaluate_gnn(
    features_parquet: str = FEATURES_PARQUET_PATH,
    ohlcv_parquet: str = DEFAULT_PARQUET_PATH,
    models_dir: str = MODELS_DIR,
    epochs: int = 24,
    hidden_channels: int = 48,
    heads: int = 4,
    dropout: float = 0.25,
    lr: float = 1.5e-3,
    batch_days: int = 16,
    purge_days: int = 20,
    seed: int = 42,
    force_save: bool = False,
) -> Dict[str, Any]:
    """Trains StockGAT on RTX 4060, evaluates unseen purged OOS IC & V3 ensemble lift, and exports."""
    torch, nn, _ = _require_torch_pyg()
    torch.manual_seed(seed)
    np.random.seed(seed)

    if not os.path.exists(features_parquet):
        raise FileNotFoundError(f"Cached V3 features parquet not found: {features_parquet}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[StockGAT] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    req_cols = list(dict.fromkeys([
        "date", "ticker", "is_nifty500", "turnover_log", "target",
        "fwd_excess_ret_20d", "fwd_excess_ret_10d", "fwd_sec_neut_10d",
        *FEATURE_COLUMNS,
    ]))
    df = pd.read_parquet(features_parquet, columns=req_cols)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    unique_dates = np.sort(df["date"].unique())
    oos_len = min(360, int(len(unique_dates) * 0.15))
    es_len = min(260, int(len(unique_dates) * 0.12))
    split_oos = len(unique_dates) - oos_len
    split_es = split_oos - purge_days - es_len

    fit_cutoff = pd.Timestamp(unique_dates[split_es - purge_days])
    es_start = pd.Timestamp(unique_dates[split_es])
    es_cutoff = pd.Timestamp(unique_dates[split_oos - purge_days])
    val_start = pd.Timestamp(unique_dates[split_oos])

    date_series = df["date"]
    fit_mask = (date_series <= fit_cutoff).to_numpy()
    es_mask = ((date_series >= es_start) & (date_series <= es_cutoff)).to_numpy()
    val_mask = (date_series >= val_start).to_numpy()

    logger.info(
        f"[Split] Fit: {fit_mask.sum():,} (<= {fit_cutoff.date()}) | "
        f"ES: {es_mask.sum():,} ({es_start.date()}..{es_cutoff.date()}) | "
        f"Purge: {purge_days}d | OOS: {val_mask.sum():,} (>= {val_start.date()})"
    )

    X_all, fallback_mean, fallback_std = _normalize_day_features_matrix(df, FEATURE_COLUMNS, fit_mask=fit_mask)
    y_sec10 = _zscore_by_date(df, "fwd_sec_neut_10d").astype(np.float32)
    y_ex10 = _zscore_by_date(df, "fwd_excess_ret_10d").astype(np.float32)
    y_all = (0.65 * y_sec10 + 0.35 * y_ex10).astype(np.float32)

    tickers = sorted(df["ticker"].unique().tolist())
    t2i = {t: i for i, t in enumerate(tickers)}
    ti_col = df["ticker"].map(t2i).to_numpy(dtype=np.int32)
    N = len(tickers)

    stat_src, stat_dst = build_static_graph_edges(tickers)
    eval_dates_idx = pd.DatetimeIndex(unique_dates)
    dyn_blocks, date_to_block = _build_dynamic_block_edges(ohlcv_parquet, tickers, eval_dates_idx)

    # Pre-index day slices (start, end, day_split, block_id)
    d_vals, d_starts, d_counts = np.unique(date_series.to_numpy(), return_index=True, return_counts=True)
    d2uidx = {pd.Timestamp(d): i for i, d in enumerate(unique_dates)}

    fit_days: List[int] = []
    es_days: List[int] = []
    val_days: List[int] = []
    day_graphs: List[Tuple[int, int, np.ndarray]] = []

    for d_raw, s, c in zip(d_vals, d_starts, d_counts):
        d_ts = pd.Timestamp(d_raw)
        uidx = d2uidx[d_ts]
        blk_id = int(date_to_block[uidx])
        dyn_s, dyn_d = dyn_blocks[blk_id]
        e_idx = _assemble_day_edge_index(ti_col[s:s + c], N, stat_src, stat_dst, dyn_s, dyn_d)
        day_id = len(day_graphs)
        day_graphs.append((int(s), int(s + c), e_idx))
        if c < 30:
            continue
        if d_ts <= fit_cutoff:
            fit_days.append(day_id)
        elif es_start <= d_ts <= es_cutoff:
            es_days.append(day_id)
        elif d_ts >= val_start:
            val_days.append(day_id)

    es_meta = df.loc[es_mask, ["date", "fwd_excess_ret_20d"]].reset_index(drop=True)
    val_meta = df.loc[val_mask, ["date", "ticker", "is_nifty500", "turnover_log", "target", "fwd_excess_ret_20d"]].reset_index(drop=True)
    es_feat_df = df.loc[es_mask, ["date", "ticker", *FEATURE_COLUMNS]].reset_index(drop=True)
    val_feat_df = df.loc[val_mask, ["date", "ticker", *FEATURE_COLUMNS]].reset_index(drop=True)

    del df, stat_src, stat_dst, dyn_blocks, ti_col, y_sec10, y_ex10
    gc.collect()

    model = build_stock_gat_model(
        in_channels=len(FEATURE_COLUMNS),
        hidden_channels=hidden_channels,
        heads=heads,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    huber = nn.SmoothL1Loss(beta=1.0)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    def _build_super_batch(dids: List[int]) -> Tuple[Any, Any, List[Tuple[int, int, int, int]]]:
        """Merges multiple independent daily graphs into one disjoint PyG super-graph."""
        x_parts = []
        ei_parts = []
        meta_slices = []
        node_off = 0
        for did in dids:
            s, e, e_np = day_graphs[did]
            n_d = e - s
            x_parts.append(X_all[s:e])
            if e_np.shape[1] > 0:
                ei_parts.append(e_np + node_off)
            meta_slices.append((s, e, node_off, node_off + n_d))
            node_off += n_d
        x_cat = np.concatenate(x_parts, axis=0)
        ei_cat = np.concatenate(ei_parts, axis=1) if ei_parts else np.zeros((2, 0), dtype=np.int64)
        return x_cat, ei_cat, meta_slices

    def _predict_day_subset(day_indices: List[int]) -> np.ndarray:
        model.eval()
        preds = np.zeros(len(X_all), dtype=np.float32)
        b_sz = max(16, batch_days)
        with torch.no_grad():
            for i0 in range(0, len(day_indices), b_sz):
                chunk = day_indices[i0:i0 + b_sz]
                x_cat, ei_cat, slices = _build_super_batch(chunk)
                x_t = torch.from_numpy(x_cat).to(device, non_blocking=True)
                ei_t = torch.from_numpy(ei_cat).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and use_bf16)):
                    out_t = model(x_t, ei_t)
                out_np = out_t.float().cpu().numpy()
                for s, e, b_s, b_e in slices:
                    preds[s:e] = out_np[b_s:b_e]
        return preds

    best_es_ic = -999.0
    best_state = None
    best_epoch = 0

    b_train = max(16, batch_days)
    logger.info(f"[StockGAT] Training {epochs} epochs on {len(fit_days):,} daily graphs (super-batch={b_train}, {device})...")
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train()
        order = np.array(fit_days, dtype=np.int32)
        rng.shuffle(order)
        ep_loss = 0.0
        steps = 0

        for i0 in range(0, len(order), b_train):
            chunk = order[i0:i0 + b_train].tolist()
            x_cat, ei_cat, slices = _build_super_batch(chunk)
            y_cat = np.concatenate([y_all[s:e] for s, e, _, _ in slices], axis=0)

            x_t = torch.from_numpy(x_cat).to(device, non_blocking=True)
            y_t = torch.from_numpy(y_cat).to(device, non_blocking=True)
            ei_t = torch.from_numpy(ei_cat).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and use_bf16)):
                pred = model(x_t, ei_t)
                ic_losses = []
                for _, _, b_s, b_e in slices:
                    p_d = pred[b_s:b_e]
                    y_d = y_t[b_s:b_e]
                    pc = p_d - p_d.mean()
                    yc = y_d - y_d.mean()
                    corr = (pc * yc).sum() / torch.sqrt((pc * pc).sum() * (yc * yc).sum() + 1e-8)
                    ic_losses.append(1.0 - corr)
                loss_ic = torch.stack(ic_losses).mean()
                loss = 0.70 * loss_ic + 0.30 * huber(pred, y_t)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            steps += 1

        scheduler.step()
        es_full_preds = _predict_day_subset(es_days)
        es_ic, es_icir = _compute_daily_rank_ic(es_meta, es_full_preds[es_mask])
        improved = es_ic > best_es_ic
        if improved:
            best_es_ic = es_ic
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        logger.info(
            f"[Epoch {ep:02d}/{epochs}] Loss={ep_loss/max(steps,1):.4f} | "
            f"ES Rank IC={es_ic:+.5f} (ICIR={es_icir:+.2f})" + (" *BEST*" if improved else "")
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Evaluate Strictly Unseen OOS Holdout (>= val_start)
    es_preds = _predict_day_subset(es_days)[es_mask]
    val_preds = _predict_day_subset(val_days)[val_mask]
    val_dates_arr = val_meta["date"].to_numpy()
    gnn_z_es = _zscore_expert_output(es_preds, es_meta["date"].to_numpy())
    gnn_z_val = _zscore_expert_output(val_preds, val_dates_arr)

    gnn_ic, gnn_icir = _compute_daily_rank_ic(val_meta, gnn_z_val)
    gnn_pooled_val = spearmanr(gnn_z_val, val_meta["fwd_excess_ret_20d"]).statistic
    gnn_pooled = round(float(gnn_pooled_val) if np.isfinite(gnn_pooled_val) else 0.0, 5)
    gnn_deciles = _compute_decile_spread(val_meta, gnn_z_val)

    liq_mask_val = val_meta["turnover_log"].to_numpy() >= np.log1p(1e8)
    n500_mask_val = val_meta["is_nifty500"].to_numpy() == 1
    gnn_liq_ic, _ = _compute_daily_rank_ic(val_meta[liq_mask_val], gnn_z_val[liq_mask_val])
    gnn_n500_ic, _ = _compute_daily_rank_ic(val_meta[n500_mask_val], gnn_z_val[n500_mask_val])

    # Check V3 7-Expert Ensemble Baseline & ES-tuned GNN Blend Lift
    v3_bundle = load_ml_artifacts(models_dir=models_dir, force_reload=True)
    v3_base_ic = None
    best_es_w = 0.0
    blended_oos_ic = None
    blended_liq_ic = None
    blended_n500_ic = None
    blended_deciles = None

    if v3_bundle and v3_bundle.get("aux_experts"):
        def _v3_z_on_subset(sub_df: pd.DataFrame) -> np.ndarray:
            manifest = v3_bundle["manifest"]
            aux = v3_bundle["aux_experts"]
            weights = manifest.get("expert_weights", {})
            dates_sub = sub_df["date"].to_numpy()
            X_sub = sub_df[FEATURE_COLUMNS].astype("float32")
            X_np = np.ascontiguousarray(X_sub.to_numpy(dtype=np.float32))
            z_parts = {
                "lgb_rmse_sec10": _zscore_expert_output(v3_bundle["lgbm"].predict(X_sub), dates_sub),
                "xgb_rmse_sec10": _zscore_expert_output(v3_bundle["xgb"].predict(X_np), dates_sub),
                "xgb_rmse_sec5": _zscore_expert_output(aux["xgb_sec5"].predict(X_np), dates_sub) if aux.get("xgb_sec5") is not None else np.zeros(len(dates_sub)),
                "cat_rmse_sec5": _zscore_expert_output(v3_bundle["catboost"].predict(X_np), dates_sub) if v3_bundle.get("catboost") is not None else np.zeros(len(dates_sub)),
            }
            qt = aux.get("qt")
            if qt is not None:
                Xq = qt.transform(X_np).astype(np.float32)
                for mkey, obj in [("mlp_160_a", aux.get("mlp_160_a")), ("mlp_160_b", aux.get("mlp_160_b")), ("mlp_256_64_tanh", aux.get("mlp_256_tanh")), ("mlp_256_128_relu", aux.get("mlp_256_128_relu"))]:
                    if obj is None:
                        continue
                    pm = obj.predict(Xq)
                    if pm.ndim == 1:
                        pm = pm[:, None]
                    cols = [_zscore_expert_output(pm[:, j], dates_sub) for j in range(pm.shape[1])]
                    z_parts[mkey] = _zscore_expert_output(np.mean(cols, axis=0), dates_sub)
                if "mlp_160_a" in z_parts and "mlp_160_b" in z_parts:
                    z_parts["mlp_160_80_2seed"] = _zscore_expert_output(0.5 * (z_parts["mlp_160_a"] + z_parts["mlp_160_b"]), dates_sub)

            w_sum = sum(float(weights.get(k, 0.0)) for k in z_parts if k in weights) or 1.0
            ens = np.zeros(len(dates_sub), dtype=np.float64)
            for k, v in z_parts.items():
                if k in weights:
                    ens += (float(weights[k]) / w_sum) * v
            return ens

        v3_z_es = _v3_z_on_subset(es_feat_df)
        v3_z_val = _v3_z_on_subset(val_feat_df)
        v3_base_ic, v3_base_icir = _compute_daily_rank_ic(val_meta, v3_z_val)

        # Pick optimal blend weight strictly on ES slice
        best_blend_es_ic = -999.0
        for cand_w in (0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25):
            cand_es = (1.0 - cand_w) * v3_z_es + cand_w * gnn_z_es
            c_ic, _ = _compute_daily_rank_ic(es_meta, cand_es)
            if c_ic > best_blend_es_ic:
                best_blend_es_ic = c_ic
                best_es_w = cand_w

        blended_val = (1.0 - best_es_w) * v3_z_val + best_es_w * gnn_z_val
        blended_oos_ic, blended_icir = _compute_daily_rank_ic(val_meta, blended_val)
        blended_liq_ic, _ = _compute_daily_rank_ic(val_meta[liq_mask_val], blended_val[liq_mask_val])
        blended_n500_ic, _ = _compute_daily_rank_ic(val_meta[n500_mask_val], blended_val[n500_mask_val])
        blended_deciles = _compute_decile_spread(val_meta, blended_val)

    logger.info("=" * 78)
    logger.info(f" Strict Purged OOS Evaluation — StockGAT (>= {val_start.date()}, best ES epoch={best_epoch})")
    logger.info(f" - Standalone StockGAT Daily IC  : {gnn_ic:+.5f} (ICIR={gnn_icir:+.2f}) | Pooled={gnn_pooled:+.5f}")
    logger.info(f" - Standalone Liquid>=10Cr / N500: {gnn_liq_ic:+.5f} / {gnn_n500_ic:+.5f}")
    logger.info(
        f" - Standalone Decile Spread      : {gnn_deciles['decile_spread']*100:+.2f}% "
        f"(Top={gnn_deciles['top_decile_excess_ret']*100:+.2f}%, Win={gnn_deciles['top_decile_win_rate']:.1%}, Bot={gnn_deciles['bottom_decile_excess_ret']*100:+.2f}%)"
    )
    if v3_base_ic is not None:
        logger.info(f" - Existing V3 7-Expert Stack IC : {v3_base_ic:+.5f}")
        logger.info(
            f" - V3 + StockGAT (ES w={best_es_w:.2f}) IC: {blended_oos_ic:+.5f} | "
            f"Liq={blended_liq_ic:+.5f} | N500={blended_n500_ic:+.5f} | Spread={blended_deciles['decile_spread']*100:+.2f}%"
        )
    logger.info("=" * 78)

    gate_ic = gnn_ic > 0.02
    gate_decile = (
        gnn_deciles["top_decile_excess_ret"] > 0.005
        and gnn_deciles["top_decile_excess_ret"] > gnn_deciles["bottom_decile_excess_ret"]
    )
    gates_passed = gate_ic and gate_decile
    if not gates_passed and not force_save:
        raise RuntimeError(f"StockGAT failed standalone OOS acceptance gates (IC={gnn_ic:+.5f}, deciles={gnn_deciles}).")

    os.makedirs(models_dir, exist_ok=True)
    pt_path = os.path.join(models_dir, STOCK_GAT_PT_FILENAME)
    npz_path = os.path.join(models_dir, STOCK_GAT_NPZ_FILENAME)

    model_cpu = model.cpu()
    torch.save(
        {
            "state_dict": model_cpu.state_dict(),
            "in_channels": len(FEATURE_COLUMNS),
            "hidden_channels": hidden_channels,
            "heads": heads,
            "dropout": dropout,
            "feature_names": FEATURE_COLUMNS,
            "fallback_mean": fallback_mean,
            "fallback_std": fallback_std,
            "val_ic": gnn_ic,
            "best_epoch": best_epoch,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        pt_path,
    )
    export_stock_gat_numpy_weights(
        model_cpu,
        out_npz_path=npz_path,
        feature_names=FEATURE_COLUMNS,
        fallback_mean=fallback_mean,
        fallback_std=fallback_std,
        hidden_channels=hidden_channels,
        heads=heads,
    )

    gnn_summary = {
        "architecture": f"StockGAT(GATv2Conv, hidden={hidden_channels}, heads={heads})",
        "pt_artifact": STOCK_GAT_PT_FILENAME,
        "npz_artifact": STOCK_GAT_NPZ_FILENAME,
        "best_epoch": best_epoch,
        "es_rank_ic": round(float(best_es_ic), 5),
        "oos_rank_ic": gnn_ic,
        "oos_icir": gnn_icir,
        "oos_pooled_ic": gnn_pooled,
        "oos_liq10_ic": gnn_liq_ic,
        "oos_nifty500_ic": gnn_n500_ic,
        "decile_spread": gnn_deciles["decile_spread"],
        "top_decile_excess_ret": gnn_deciles["top_decile_excess_ret"],
        "top_decile_win_rate": gnn_deciles["top_decile_win_rate"],
        "blend_weight": float(best_es_w if (blended_oos_ic is not None and v3_base_ic is not None and blended_oos_ic >= v3_base_ic) else 0.0),
        "v3_baseline_ic": v3_base_ic,
        "blended_oos_ic": blended_oos_ic,
        "blended_liq10_ic": blended_liq_ic,
        "blended_nifty500_ic": blended_n500_ic,
        "gnn_z_mean": round(float(np.mean(es_preds)), 6),
        "gnn_z_std": round(float(np.std(es_preds)) or 1.0, 6),
        "gates_passed": bool(gates_passed),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    manifest_path = os.path.join(models_dir, MANIFEST_FILENAME)
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        manifest["gnn_model"] = gnn_summary
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

    reset_ml_cache()
    logger.info(
        f"[StockGAT Export] Saved {STOCK_GAT_PT_FILENAME} ({os.path.getsize(pt_path)/1024:.0f} KB) & "
        f"{STOCK_GAT_NPZ_FILENAME} ({os.path.getsize(npz_path)/1024:.0f} KB)."
    )
    return gnn_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tier 2 StockGAT GNN on RTX 4060 GPU.")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--batch-days", type=int, default=16)
    parser.add_argument("--purge-days", type=int, default=20)
    parser.add_argument("--force-save", action="store_true")
    args = parser.parse_args()

    train_and_evaluate_gnn(
        epochs=args.epochs,
        hidden_channels=args.hidden,
        heads=args.heads,
        dropout=args.dropout,
        lr=args.lr,
        batch_days=args.batch_days,
        purge_days=args.purge_days,
        force_save=args.force_save,
    )


if __name__ == "__main__":
    main()
