# Institutional Trading Rule Book — v2.0 (NSE/BSE)

Effective: `2026-12-22`  
Scope: Autonomous Multi-Agent Wealth Management Office (`graph.py`, `agents.py`, `paper_broker.py`, `discovery_engine.py`, `reflection_engine.py`, `analytics.py`, `database.py`).

Every rule below was audited against the December 2026 live paper-trading forensic review and maps directly to deterministic Python enforcement — not prompt wishes alone.

---

## Article I — Capital Protection & Position Sizing Charter

| Parameter | Limit | Enforcement Point |
| --- | ---: | --- |
| Single-stock cap (normal NAV) | **15% NAV** | [config.py](file:///d:/gravity_proj/Hedge_fund/config.py) (`MAX_SINGLE_STOCK_PCT = 0.15`), [agents.py](file:///d:/gravity_proj/Hedge_fund/agents.py) |
| Small-account whole-share guard (`₹10k–₹50k`) | **22% NAV / share** | [graph.py](file:///d:/gravity_proj/Hedge_fund/graph.py) Hard Veto 0, [daemon.py](file:///d:/gravity_proj/Hedge_fund/daemon.py) screener cap |
| Sector exposure cap | **35% NAV** | [graph.py](file:///d:/gravity_proj/Hedge_fund/graph.py) Hard Veto 6, [paper_broker.py](file:///d:/gravity_proj/Hedge_fund/paper_broker.py) |
| Maximum risk per trade (entry → stop) | **1.5% NAV** | [paper_broker.py](file:///d:/gravity_proj/Hedge_fund/paper_broker.py) (`REFUSED_STOP_TOO_WIDE`) |
| Hard stop distance | **`Entry - 3.0 × ATR(14)`** | [data_tools.py](file:///d:/gravity_proj/Hedge_fund/data_tools.py), [agents.py](file:///d:/gravity_proj/Hedge_fund/agents.py) |
| Minimum Reward-to-Risk ratio | **2.5 : 1** | [agents.py](file:///d:/gravity_proj/Hedge_fund/agents.py) (`target >= min_valid_target`) |
| Pairwise 63d correlation cap | **`<= 0.75`** (else size `<= 8%`) | [graph.py](file:///d:/gravity_proj/Hedge_fund/graph.py), [agents.py](file:///d:/gravity_proj/Hedge_fund/agents.py) |
| Idle cash hurdle / sweep | **6.75% p.a. Liquid Fund** | [config.py](file:///d:/gravity_proj/Hedge_fund/config.py) (`LIQUID_SWEEP_CASH_RATIO = 0.30`) |

**Sizing tiers (no 1%–4% micro-trades):**
- **Tier 1 (High conviction + clean horizon fit):** `12%–15%` NAV
- **Tier 2 (Standard Bull / Early Recovery Pivot):** `8%–12%` NAV
- **Tier 3 (`CHOPPY_RANGE` / `CHOPPY_ROTATION`):** `8%–10%` NAV (max 4 positions)
- **Tier 4 (`BEAR_RISK_OFF` / `ACTIVE_LIQUIDATION_BEAR`):** `5%–6%` NAV strictly for decoupled leaders (max 3 positions), else **cash in 6.75% Liquid Fund**

---

## Article II — Zero-Token Deterministic Hard Vetoes (`graph.py`)

Evaluated **before** spending a single LLM token. Hard Vetoes 0 and 3–7 apply to **new entries only** so active holdings are never blocked from exit review.

| ID | Rule Name | Trigger Condition | Action | What It Prevents |
| --- | --- | --- | --- | --- |
| **V0** | Small-Account Granularity | `NAV <= ₹50k` and `1 share > 22% NAV` | `HOLD` | Legacy `TRENT.NS` (`33.2%` NAV lockup) |
| **V1** | Earnings Collapse | Non-financial, non-defensive-leader `earnings_growth < -20%` | `SELL` if held, else `HOLD` | Catching falling knives |
| **V2** | Benchmark Breakdown | `Nifty < 50-SMA` (or `BEAR_RISK_OFF`) and stock `< 50-SMA` with `RS <= 0` (or `< 0.97 × 50-SMA`) | `SELL` if held, else `HOLD` | Holding losers in drawdowns |
| **V3** | Cash-Flow Trap *(v2.0)* | Non-financial with `operating_cash_flow < 0` and `net_income > 0` | `HOLD` | Accounting profits without real cash |
| **V4** | Circuit / Blow-Off Spike *(v2.1)* | Locked circuit (`\|ret\| >= 4.9%` AND intraday range `< 0.8%`) OR spike `>= 14%` in last 5 sessions | `HOLD` | Chasing truly locked circuits / blow-offs *(stops false vetoes on normal 5–7% F&O swings)* |
| **V5** | Thin-Volume Drift Floor *(v2.1)* | Completed-day `volume_ratio_20d < 0.40x` (Nifty 50 / `>= ₹500 Cr` turnover) or `< 0.70x` (others) | `HOLD` | Unconfirmed thin-volume drift *(no longer distorts morning scans or blocks quiet Nifty 50 holiday weeks)* |
| **V6** | Sector Cap at Entry *(v2.0)* | Existing sector weight `>= 35%` NAV | `HOLD` | Financials crowding (`ICICIBANK + KOTAKBANK + ANGELONE > 31%`) |
| **V7** | Earnings Blackout *(v2.0)* | `0 <= earnings_blackout_days <= 3` | `HOLD` | Gap-down event risk before quarterly results |

---

## Article III — Horizon & Regime Entry Discipline

| Horizon | Target Hold | Preferred Setup | Mandatory Exit / Time Rule |
| --- | --- | --- | --- |
| `INTRADAY_O2C` | 1 session | Bull thrust (`Vol >= 1.3x`, `RSI <= 70`) or `>200-SMA` pullback (`RSI(2) < 25`) | Force flat by **`15:10 IST`** (`job_intraday_flat_close`) |
| `SWING_5D` | ~5 days | Near 52W High (`>= 0.90`), `Close > 20-SMA`, positive `21d RS Alpha`, `Vol >= 0.80x` (quiet accumulation) / `>= 1.15x` (breakout) | Hard stop / trailing ratchet / Committee review |
| `POSITIONAL_60D` | 30–90 days | Stage-2 mid/large-cap compounders (`Close > 50 > 150 > 200 SMA`), positive `21d & 63d RS Alpha` | Compounder trailing stop (`1.5× ATR` post-target) |

**Regime position caps:** `BULL_STAGE2`: `8` | `EARLY_RECOVERY_PIVOT`: `6` | `CHOPPY_RANGE`: `4` | `BEAR_RISK_OFF`: `3`

**Trading calendar:** Official 2026 NSE holidays skipped via `is_nse_trading_day()`.

---

## Article IV — Active Exit & Legacy Rotation Rules

Every active holding is reviewed at `09:00`, `12:00`, `15:00 IST` (or whenever intraday drawdown exceeds `1%` or price is within `1× ATR` of its stop).

Output **`SELL`** (never default to `HOLD`) when **any** of the following triggers:
1. Intraday stop-loss hit or target hit (`job_intraday_guard`, 0 LLM calls).
2. Price closes below `50-SMA` with negative `21d` or `63d` RS Alpha.
3. Price closes below `20-SMA` on `>= 1.2x` selling volume with negative `21d` RS Alpha.
4. **Oversized legacy holding rotation (`v2.0`):** Single position `> 25%` NAV trading below `20-SMA` with negative `21d` RS Alpha.
5. Risk Committee issues `recommended_action = "VETO"` / `risk_approved = False` citing thesis invalidation.

---

## Article V — Cloud Fail-Closed & Telemetry Integrity (`v2.0`)

1. **Mock-Mode Fail-Closed (`agents.py`):** If `GOOGLE_API_KEY` / `GOOGLE_API_KEYS` is missing in production, **live `BUY` orders are strictly blocked (`HOLD`)**. Deterministic defensive `SELL`s and stop-losses remain active to protect capital.
2. **No Synthetic Benchmarks (`analytics.py`, `dashboard.py`):** Hardcoded `24000.0 / 22000.0 / 15.0` fallbacks are banned. Primary `yfinance` → fallback Yahoo v8 chart JSON API → carry forward last **real** DB row → otherwise skip row.
3. **Honest Alpha Math (`analytics.py`, `dashboard.py`):** Jensen's Alpha prorates the `6.5%` annual Indian risk-free rate to the actual session window (`0.065 × sessions / 252`) and reports raw `excess_return_pct` (`Portfolio − Nifty 50`) alongside Alpha. Legacy `24000.0 / 22000.0` rows are filtered out automatically.
4. **ML Observability (`paper_broker.py`, `discovery_engine.py`):** `ml_win_prob`, `ml_rank_percentile`, `graph_peer_score`, and TimeMachine probabilities are persisted inside `thesis_snapshots.indicators_json`. ML integration fallbacks log at `WARNING` (never silently swallowed at `DEBUG`).

---

## Article VI — Episodic Rule-Book Hygiene (`database.py`, `reflection_engine.py`)

1. **No ticker names** inside `actionable_rule`.
2. **Never override sizing caps:** Any rule mentioning `50% position sizing` or exceeding `MAX_SINGLE_STOCK_PCT` (`15%`) is rejected and auto-deactivated by `prune_stale_or_invalid_rules()`.
3. **Zero duplicates:** `save_trade_post_mortem()` enforces exact and Jaccard (`>= 0.78`) deduplication within each `(applicable_regime, rule_polarity)` bucket.
4. **Zero mock spam:** In `_is_mock_mode()`, neither `audit_vetoed_opportunities()` nor `run_daily_portfolio_post_mortem()` writes synthetic placeholder rules into production `trade_post_mortems`.
5. **Balanced retrieval & auto-deprecation:** Committee prompts receive at most 5 active rules (`max 2` regime-matching defensive, `max 2` sector-specific, `min 1` opportunity leeway). Rules with `< 35%` win rate after `>= 5` injections or older than `90` trades are deactivated automatically.
