# agri-hedge

**Perishable-commodity price-guarantee & dynamic risk engine.** It quotes a farmer a guaranteed
buyout price $G_t$ for tomato, onion or potato delivered in τ ∈ {3, 7, 14} days, and keeps the
buyer's 95% tail loss inside an explicit risk budget.

> **Data disclosure:** all numbers below come from `data_source: "synthetic_fallback"` prices.
> These are a regime-switching tomato/onion/potato simulator driven by **real** Open-Meteo ERA5
> weather for Bengaluru/Kolar (2010–2018). No real mandi prices were available offline.
> To use real Agmarknet data, drop a Kaggle Agmarknet export at `data/raw/prices.csv`
> (columns `date, commodity, modal_price`; Agmarknet header spellings are auto-mapped) and run
> `uv run python scripts/run_pipeline.py`. The source tag flips to `real_csv` automatically.

## Why MSE fails on price guarantees

A guarantee is a short put on the farmer's harvest. Settlement P&L per unit is
$\Pi = (1-c_{\text{spoil}})P_{t+\tau} - G_t - c_{\text{ops}}$, so errors are asymmetric:

* **over-quote** → you are locked into paying $G_t$ when the price crashes: direct cash loss;
* **under-quote** → the farmer sells to the middleman instead: lost volume, not lost cash.

An MSE forecaster estimates the conditional *mean*. It says nothing about the left tail that
drives losses, and it cannot trade acceptance against risk. agri-hedge prices the whole
conditional distribution instead:

1. **Multi-quantile forecasts** of $y_{t,\tau}=\log(P_{t+\tau}/P_t)$ on $K=\{.05,.10,.25,.50,.75,.90\}$. The model averages a LightGBM booster per quantile with a PyTorch dilated causal TCN. The TCN's softplus head makes quantile crossing algebraically impossible.
2. **τ-Delayed Adaptive Conformal Inference (τ-DACI).** A contract quoted on day $s$ only settles on $s+\tau$, so feedback is delayed. The stream is split into τ interleaved phases, each running an ACI recursion with one-step feedback. Intervals widen when realised misses pile up, with no look-ahead.
3. **CVaR-constrained quoting.** $G^*=\arg\max\,p_{\text{accept}}(G)\,\mathbb E[\Pi(G)]$ s.t. $\text{CVaR}_{0.95}(-\Pi)\le B_{\text{risk}}$. The constraint is evaluated in closed form on a piecewise-linear / exponential-tail distribution rebuilt from the calibrated quantiles. Median solve time is **0.11 ms** (p99 0.13 ms).

The full derivation is in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

## Architecture

```
Open-Meteo ERA5 ─┐                                  ┌─ LightGBM × 6 quantiles ─┐
                 ├─► causal features (lags, vol, ───┤                          ├─► ensemble quantiles
prices.csv ──────┘   Fourier, rain/heat z-scores)   └─ dilated causal TCN ─────┘        │
 (or synthetic                                                                          ▼
  fallback)                         static split CP  ◄── calibration window ──►  τ-DACI (per commodity × τ)
                                                                                        │
                                               grid rescale → continuous return distribution
                                                                                        │
                                       CVaR_0.95-constrained optimizer (scipy bounded Brent)
                                                                                        │
             walk-forward backtester ◄──────────────┬───────────────► FastAPI ──► Postgres audit log
             (scripts/run_pipeline.py)              │                     │
                                                    └──── artifacts ──────┴──► Streamlit Risk Desk
```

| Module | Role |
|---|---|
| `data/fetch_weather.py` | ERA5 archive client: yearly chunks, retries with back-off, Parquet cache, tagged offline fallback |
| `data/ingest_prices.py` | Schema validation, Agmarknet header aliases, daily calendar, missing-price masks, forward-fill only |
| `data/features.py` | Strictly causal features; expanding past-only z-scores |
| `models/lgbm_quantile.py` | Multi-quantile LightGBM + MSE LightGBM baseline |
| `models/tcn_quantile.py` | Dilated causal TCN, non-crossing head, early stopping, deterministic seeding, CPU/CUDA auto-detect |
| `models/conformal.py` | Split CQR, τ-DACI, Winkler interval score, monotone grid rescaling |
| `pricing/cvar_pricer.py` | Exact VaR/CVaR, quote optimizer with safety caps / decline logic |
| `pricing/simulator.py` | Walk-forward refits, conformal streams, 4-strategy P&L book, metrics, Pareto sweep |
| `pricing/engine.py` | Serving-time engine: spot overrides and weather-shock stress tests |
| `api/` | FastAPI `/health /quote /stress-test /backtest /quotes`; SQLAlchemy audit log |
| `dashboard/app.py` | Streamlit + Plotly Risk Desk (3 tabs) |

## Walk-forward benchmark

Setup: the test period runs from 2012-12-31 to 2018-12-28 (17,550 quote opportunities = 3
commodities × 3 horizons × market days). Models are refit every 182 days (13 refits per
horizon). Each refit trains only on contracts that had **settled before the refit date**, with
a 180-day held-out calibration window and a τ-day purge gap. Economics: spoilage 8%, ops cost
3% of spot, farmer reservation price 0.85·spot, κ = 25, B_risk = 0.25·spot, α = 0.20 (80%
interval). P&L is expected-volume accounting: p_accept × realised per-unit settlement P&L, in Rs
per quintal-lot. Everything below is copied from `artifacts/backtest_summary.json` (full run:
763 s on CPU).

### Strategy scorecard (all commodities × horizons)

| Strategy | Acceptance | Total expected P&L (Rs) | Return on notional | Loss rate | ES95 loss (% spot) | Max drawdown (Rs) |
|---|---:|---:|---:|---:|---:|---:|
| `naive_spot_discount` | 77.7% | -254,408 | -1.09% | 58.8% | 19.10% | 254,296 |
| `mse_fixed_margin` | 15.1% | 513,210 | 13.86% | 8.5% | 8.14% | 548 |
| `static_quantile_cvar` | 37.1% | 764,947 | 7.60% | 17.0% | 10.95% | 2,776 |
| `daci_cvar` | 36.8% | 757,702 | 7.49% | 16.9% | 11.33% | 2,909 |

### Forecast & calibration quality (test period)

Pinball loss and RMSE are measured in log-return units. Coverage targets 0.80. "High-vol" means
quotes in the top quintile of trailing 30-day volatility, a condition known at quote time.
Widths are in log-return units.

| τ | Pinball LGBM | Pinball TCN | Pinball ensemble | RMSE MSE model | Coverage raw | Coverage split CP | Coverage τ-DACI | High-vol cov. split CP | High-vol cov. τ-DACI | Width split CP | Width τ-DACI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.0123 | 0.0122 | 0.0121 | 0.0550 | 0.774 | 0.823 | 0.802 | 0.804 | 0.819 | 0.128 | 0.127 |
| 7 | 0.0205 | 0.0207 | 0.0201 | 0.0936 | 0.764 | 0.814 | 0.810 | 0.766 | 0.790 | 0.214 | 0.220 |
| 14 | 0.0309 | 0.0315 | 0.0302 | 0.1380 | 0.743 | 0.781 | 0.826 | 0.715 | 0.779 | 0.318 | 0.359 |

### What the numbers say (and don't)

* **Naive spot discount loses money.** It has the highest acceptance (77.7%), but 0.90·P plus 8% spoilage plus 3% ops costs sits above the expected settlement value. It is a cash transfer to farmers: −254k Rs, with a drawdown equal to its whole loss.
* **Distribution-aware quoting beats MSE + margin.** At the default budget, both CVaR strategies earn 48–49% more expected P&L than `mse_fixed_margin` (765k / 758k vs 513k) at 2.4× the acceptance. The cost is a fatter tail (ES95 11% vs 8% of spot). On the Pareto sweep, at **B_risk = 0.05·P** both CVaR strategies beat MSE + margin on all three axes at once: `static_quantile_cvar` has 21.8% acceptance, ES95 3.70% and 551.6k P&L; `daci_cvar` has 21.1%, 3.67% and 546.3k. MSE + margin has 15.1%, 8.14% and 513.2k.
* **The ensemble beats each member** on pinball loss at every horizon. Raw quantiles under-cover (0.74–0.77), so calibration is necessary.
* **τ-DACI vs static split CP: better calibration under stress, no P&L edge.**
  * τ-DACI's high-volatility coverage is closer to target at every horizon (0.819 / 0.790 / 0.779 vs 0.804 / 0.766 / 0.715).
  * At τ = 14 static CP under-covers overall (0.781) while τ-DACI over-covers (0.826).
  * In the largest Tomato crash (window 2017-09-15 → 2018-03-14, τ = 7), static CP's rolling coverage fell to **0.43**; τ-DACI's bottomed at **0.60**. Window coverage was 0.68 for static CP and 0.77 for τ-DACI, as τ-DACI widened its interval from 28.5% to 36.1% of spot.
  * In P&L terms the two are effectively tied: static CP is about 1% ahead overall. Because the quote is CVaR-capped and the cap tracks the left tail, both already price most shocks.
  * τ-DACI's per-phase window of R = 60 settled residuals spans R·τ days (840 days at τ = 14). That makes it a long-memory calibrator, and its fast adaptation comes only from the α_t recursion.
  * The γ sweep in `daci_gamma_sensitivity` (γ ∈ {0.005 … 0.10}) moves total P&L by less than 1%. It is reported as a sensitivity check; γ = 0.03 was fixed beforehand, not tuned on the test set.
* **Weather stress tests are model-limited.** On the as-of date (31 Dec 2018, dry season), +150% 14-day rain with a +4 °C heatwave moves the Tomato τ = 14 interval by only about 3%. The learned weather effect is weak compared with price-momentum features. For Onion τ = 14 the CVaR cap binds, and the same shock lowers G* by ₹53 and acceptance by 19 pp.
* **Caveat:** with synthetic prices, absolute P&L levels depend on the simulator and the economics above. The rankings and calibration behaviour are the transferable result. Rerun on real Agmarknet data before drawing commercial conclusions.

### Figures

**τ-DACI vs static split CP on Tomato τ = 7.** The shaded band is the largest 60-day price
crash ±90 days.
![coverage and width](artifacts/coverage_and_width.png)

**Cumulative expected P&L and drawdown**
![pnl and drawdown](artifacts/pnl_and_drawdown.png)

**Acceptance vs realised tail loss across B_risk**
![pareto frontier](artifacts/pareto_frontier.png)

## Zero look-ahead, enforced by tests

* `tests/test_no_leakage.py` checks the following:
  * Mutating any price or weather row after *t* (or the whole future) leaves features at *t* **bit-identical** (IEEE-754 byte comparison).
  * τ-DACI at day *t* is byte-identical when every outcome after *t − τ* is replaced.
  * `TauDACI.settle()` rejects unsettled contracts.
  * The TCN scaler and predictions ignore post-training rows.
  * A walk-forward refit produces identical models when every price after the refit date is tripled.
* `tests/test_math_invariants.py` checks:
  * exact TCN quantile monotonicity on adversarial random weights and inputs;
  * TCN causality;
  * pinball gradient signs;
  * τ-DACI recovering 80% coverage where static split CP collapses to under 45% under a variance shift, for τ = 3/7/14;
  * closed-form E[Y] and tail means vs quadrature;
  * CVaR ≥ VaR;
  * G* monotone in B_risk, with the constraint honoured;
  * constrained optimality;
  * sub-5 ms quote latency.
* `tests/test_api.py` runs every endpoint on a miniature walk-forward built from the real code paths, TCN included.

## Quickstart

```bash
# uv (recommended)
uv sync --group dev
uv run python scripts/run_pipeline.py          # fetch weather, build data, walk-forward, artifacts (~13 min CPU)
uv run python scripts/run_pipeline.py --no-tcn # LightGBM-only, ~2.5 min
uv run python scripts/run_pipeline.py --replot # redraw figures from saved artifacts
uv run uvicorn agri_hedge.api.main:app --reload            # API on :8000 (SQLite audit log)
uv run streamlit run src/agri_hedge/dashboard/app.py       # Risk Desk on :8501

# pip
pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
```

```bash
# Docker: Postgres + API + dashboard (mounts ./artifacts and ./data)
cp .env.example .env
docker compose up -d --build          # API :8000/docs, dashboard :8501
docker compose --profile train run --rm pipeline   # optional: retrain inside the container
```

Example quote:

```bash
curl -s -X POST localhost:8000/quote -H 'content-type: application/json' \
  -d '{"commodity":"Tomato","tau":7,"spot_price":1800,"risk_budget":450}'
```

Tests:

```bash
uv run ruff check . && uv run pytest -v
```

## Configuration

All economics and hyper-parameters live in `src/agri_hedge/config.py` and can be overridden with
`AGRI_*` environment variables (see `.env.example`). `DATABASE_URL` defaults to SQLite and is
set to Postgres by `docker-compose.yml`.
