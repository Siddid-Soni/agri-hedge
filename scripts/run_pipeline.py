#!/usr/bin/env python
"""End-to-end: load data -> walk-forward train/calibrate -> price 4 strategies -> export artifacts.

Outputs (artifacts/):
    backtest_summary.json        scorecard, forecast/calibration metrics, Pareto points, metadata
    backtest_timeseries.parquet  per-quote time series (served by GET /backtest and the dashboard)
    models/bundle.joblib         last walk-forward models + live tau-DACI state (served by the API)
    coverage_and_width.png, pnl_and_drawdown.png, pareto_frontier.png
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agri_hedge.config import HORIZONS, QUANTILES, get_settings  # noqa: E402
from agri_hedge.models.conformal import coverage  # noqa: E402
from agri_hedge.pricing.cvar_pricer import ReturnDistribution, optimize_quote  # noqa: E402
from agri_hedge.pricing.engine import make_bundle  # noqa: E402
from agri_hedge.pricing.simulator import (  # noqa: E402
    HI_IDX,
    LO_IDX,
    QCOLS,
    STRATEGIES,
    apply_conformal,
    calibrated_grid,
    contract_params,
    forecast_metrics,
    load_dataset,
    pareto_curve,
    price_book,
    strategy_metrics,
    walk_forward_forecasts,
)

logger = logging.getLogger("run_pipeline")

# Validated categorical palette (dataviz reference instance, light mode), fixed order.
COLORS = {
    "naive_spot_discount": "#257de0",
    "mse_fixed_margin": "#f47230",
    "static_quantile_cvar": "#00b894",
    "daci_cvar": "#6a4ce2",
}
LABELS = {
    "naive_spot_discount": "Naive spot discount",
    "mse_fixed_margin": "MSE + fixed margin",
    "static_quantile_cvar": "Quantile + split CP + CVaR",
    "daci_cvar": "Quantile + τ-DACI + CVaR",
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BUDGETS = np.array([0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60, 1.00])


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9.5, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
        "axes.titleweight": "bold", "axes.titlesize": 10.5,
    })


# ----------------------------------------------------------------------------- figures
def fig_coverage(calibrated: pd.DataFrame, out: Path, commodity: str = "Tomato", tau: int = 7,
                 target: float = 0.8) -> dict:
    s = calibrated[(calibrated.index.get_level_values("commodity") == commodity) & (calibrated["tau"] == tau)]
    s = s.droplevel("commodity")
    s = s[(s["segment"] == "test") & s["observed"] & np.isfinite(s["y"])]
    y = s["y"]
    hit_d = ((y >= s["L_daci"]) & (y <= s["U_daci"])).astype(float)
    hit_s = ((y >= s["L_static"]) & (y <= s["U_static"])).astype(float)
    roll = 90
    cov_d = hit_d.rolling(roll, min_periods=30).mean()
    cov_s = hit_s.rolling(roll, min_periods=30).mean()
    width_d = 100 * (np.exp(s["U_daci"]) - np.exp(s["L_daci"]))
    width_s = 100 * (np.exp(s["U_static"]) - np.exp(s["L_static"]))
    # Showcase window = largest 60-day price crash: falling settlement prices are what make a
    # guaranteed buyout lose money. (Rule fixed in code; both windows are reported in the JSON.)
    logp = np.log(s["spot"])
    crash_end = (logp - logp.rolling(60, min_periods=20).max()).idxmin()
    runup_end = (logp - logp.rolling(60, min_periods=20).min()).idxmax()
    shock = (crash_end - pd.Timedelta(days=90), crash_end + pd.Timedelta(days=90))

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1, 1]})
    ax = axes[0]
    ax.plot(s.index, s["spot"], color=INK, lw=1.2)
    ax.set_ylabel("Modal price (Rs/quintal)")
    ax.set_title(f"{commodity}, τ = {tau} days: spot price")
    ax = axes[1]
    ax.axhline(target, color=INK2, lw=1, ls="--", label=f"target 1−α = {target:.0%}")
    ax.plot(cov_s.index, cov_s, color=COLORS["static_quantile_cvar"], label="Static split CP")
    ax.plot(cov_d.index, cov_d, color=COLORS["daci_cvar"], label="τ-DACI")
    ax.set_ylabel(f"Rolling {roll}-quote coverage")
    ax.set_ylim(0.3, 1.02)
    ax.legend(loc="lower left", ncol=3)
    ax.set_title("Realised coverage of the 80% interval")
    ax = axes[2]
    ax.plot(width_s.index, width_s, color=COLORS["static_quantile_cvar"], lw=1.1, label="Static split CP")
    ax.plot(width_d.index, width_d, color=COLORS["daci_cvar"], lw=1.1, label="τ-DACI")
    ax.set_ylabel("Interval width (% of spot)")
    ax.set_title("Width of the calibrated 80% interval")
    ax.legend(loc="upper left", ncol=2)
    for a in axes:
        a.axvspan(*shock, color="#ec4647", alpha=0.08, lw=0)
    axes[0].text(shock[0], axes[0].get_ylim()[0], "largest 60-day price crash ±90d ", va="bottom", ha="right",
                 color=INK2, fontsize=8.5)
    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    def window_stats(center: pd.Timestamp) -> dict:
        lo, hi = center - pd.Timedelta(days=90), center + pd.Timedelta(days=90)
        win = (s.index >= lo) & (s.index <= hi)
        return {
            "window": [str(lo.date()), str(hi.date())],
            "coverage_daci": coverage(y[win], s["L_daci"][win], s["U_daci"][win]),
            "coverage_static": coverage(y[win], s["L_static"][win], s["U_static"][win]),
            "mean_width_daci_pct": float(width_d[win].mean()),
            "mean_width_static_pct": float(width_s[win].mean()),
            "min_rolling_coverage_daci": float(cov_d[win].min()),
            "min_rolling_coverage_static": float(cov_s[win].min()),
        }

    return {"commodity": commodity, "tau": tau, "largest_crash": window_stats(crash_end),
            "largest_runup": window_stats(runup_end),
            "median_width_daci_pct_overall": float(width_d.median()),
            "median_width_static_pct_overall": float(width_s.median())}


def daily_pnl(book: pd.DataFrame, name: str) -> pd.Series:
    settle_dates = book.index.get_level_values("date") + pd.to_timedelta(book["tau"].to_numpy(), unit="D")
    return pd.Series(book[f"{name}__pnl"].to_numpy(), index=settle_dates).groupby(level=0).sum().sort_index()


def fig_pnl(book: pd.DataFrame, out: Path) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    finals = {}
    for name in STRATEGIES:
        d = daily_pnl(book, name)
        d = d.reindex(pd.date_range(d.index.min(), d.index.max()), fill_value=0.0)
        cum = d.cumsum() / 1e3
        dd = cum - cum.cummax()
        a1.plot(cum.index, cum, color=COLORS[name], label=LABELS[name])
        finals[name] = (cum.index[-1], cum.iloc[-1])
        if name != "naive_spot_discount":  # naive's drawdown == its cumulative loss (top panel)
            a2.plot(dd.index, dd, color=COLORS[name], lw=1.2, label=LABELS[name])
    # end-of-line value labels, nudged apart so close finishes stay legible
    gap = 0.035 * (a1.get_ylim()[1] - a1.get_ylim()[0])
    placed: list[float] = []
    for _name, (x, v) in sorted(finals.items(), key=lambda kv: -kv[1][1]):
        ypos = v if not placed else min(v, placed[-1] - gap)
        placed.append(ypos)
        a1.text(x, ypos, f" {v:,.0f}k", color=INK, fontsize=8, va="center")
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_ylabel("Cumulative expected P&L (Rs '000 / quintal-lot)")
    a1.set_title("Walk-forward P&L, all commodities × horizons (τ = 3, 7, 14)")
    a1.legend(loc="upper left")
    a2.set_ylabel("Drawdown (Rs '000)")
    a2.legend(loc="lower left", ncol=3)
    a2.set_title("Drawdown from running peak (naive omitted: it never recovers, see top panel)")
    a2.xaxis.set_major_locator(mdates.YearLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_pareto(points: list[dict], scorecard: dict, out: Path, current_budget: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.4))
    df = pd.DataFrame(points)
    for name in ("static_quantile_cvar", "daci_cvar"):
        d = df[df.strategy == name].sort_values("risk_budget_frac")
        ax.plot(d["es95_loss_pct_spot"], 100 * d["acceptance_rate"], color=COLORS[name], marker="o",
                ms=5, label=LABELS[name] + " (sweep B_risk)")
        for _, r in d.iterrows():
            if name == "daci_cvar" and r.risk_budget_frac in (0.05, 0.10, 0.25, 1.0):
                ax.annotate(f"B={r.risk_budget_frac:.2f}·P", (r.es95_loss_pct_spot, 100 * r.acceptance_rate),
                            textcoords="offset points", xytext=(6, -10), fontsize=8, color=INK2)
    for name in ("naive_spot_discount", "mse_fixed_margin"):
        m = scorecard[name]
        ax.scatter(m["es95_loss_pct_spot"], 100 * m["acceptance_rate"], s=70, color=COLORS[name],
                   marker="D", zorder=3, label=LABELS[name], edgecolor="white", linewidth=1.5)
    ax.set_xlabel("Realised 95% expected shortfall of per-unit loss (% of spot)  →  more tail risk")
    ax.set_ylabel("Farmer acceptance rate (%)")
    ax.set_title(f"Acceptance vs. tail-loss frontier (default B_risk = {current_budget:.2f}·P)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def latency_benchmark(calibrated: pd.DataFrame, settings, n: int = 2000) -> dict:
    t = calibrated[(calibrated["segment"] == "test") & calibrated["observed"]].iloc[:n]
    grid = calibrated_grid(t[QCOLS].to_numpy(), t["L_daci"].to_numpy(), t["U_daci"].to_numpy())
    ms = [optimize_quote(ReturnDistribution.from_grid(g), contract_params(p, settings)).solve_ms
          for g, p in zip(grid, t["spot"].to_numpy(), strict=True)]
    return {"n": len(ms), "median_ms": float(np.median(ms)), "p99_ms": float(np.percentile(ms, 99)),
            "max_ms": float(np.max(ms))}


def _round(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    return o


def replot() -> None:
    settings = get_settings()
    art = settings.artifacts_dir
    _style()
    summary = json.loads((art / "backtest_summary.json").read_text())
    ts = pd.read_parquet(art / "backtest_timeseries.parquet").set_index(["date", "commodity"])
    ts["segment"], ts["observed"] = "test", True
    summary["shock_case_study"] = fig_coverage(ts, art / "coverage_and_width.png",
                                              target=1 - summary["meta"]["settings"]["alpha"])
    fig_pnl(ts, art / "pnl_and_drawdown.png")
    fig_pareto(summary["pareto"], summary["scorecard"], art / "pareto_frontier.png",
               summary["meta"]["settings"]["risk_budget_frac"])
    (art / "backtest_summary.json").write_text(json.dumps(_round(summary), indent=2))
    print(json.dumps(_round(summary["shock_case_study"]), indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-tcn", action="store_true", help="LightGBM-only quantiles (fast)")
    parser.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    parser.add_argument("--replot", action="store_true",
                        help="redraw figures from saved artifacts without retraining")
    args = parser.parse_args()
    if args.replot:
        replot()
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("agri_hedge.models.tcn_quantile").setLevel(logging.WARNING)
    settings = get_settings()
    art = settings.artifacts_dir
    (art / "models").mkdir(parents=True, exist_ok=True)
    _style()
    t_start = time.perf_counter()

    ds = load_dataset(settings)
    streams, books, f_metrics, fit_log, raw_streams = [], [], {}, [], {}
    bundle_models, bundle_daci, bundle_start = {}, {}, {}
    for tau in args.horizons:
        stream, models, log = walk_forward_forecasts(ds, tau, settings, use_tcn=not args.no_tcn)
        raw_streams[tau] = stream
        calibrated, daci_states = apply_conformal(stream, tau, settings)
        book = price_book(calibrated, settings)
        streams.append(calibrated)
        books.append(book)
        fit_log += log
        f_metrics[f"tau_{tau}"] = forecast_metrics(calibrated, settings)
        bundle_models[tau] = models
        bundle_daci[tau] = daci_states
        bundle_start[tau] = str(calibrated.index.get_level_values("date").min().date())
    calibrated = pd.concat(streams)
    book = pd.concat(books)

    scorecard = {name: strategy_metrics(book, name) for name in STRATEGIES}
    per_tau = {f"tau_{tau}": {name: strategy_metrics(book[book["tau"] == tau], name) for name in STRATEGIES}
               for tau in args.horizons}
    per_commodity = {c: {name: strategy_metrics(book.xs(c, level="commodity", drop_level=False), name)
                         for name in STRATEGIES} for c in book.index.get_level_values("commodity").unique()}
    pareto = pareto_curve(book, settings, BUDGETS)

    # Sensitivity of tau-DACI to its step size. Reported, NOT used to pick the default (that
    # would be test-set snooping); the default gamma is fixed a priori in config.py.
    sensitivity = []
    for g in (0.005, 0.01, 0.03, 0.05, 0.10):
        s_g = settings.model_copy(update={"daci_gamma": g})
        bk, cv = [], []
        for tau, st in raw_streams.items():
            cal_g, _ = apply_conformal(st, tau, s_g)
            bk.append(price_book(cal_g, s_g))
            cv.append(forecast_metrics(cal_g, s_g))
        m = strategy_metrics(pd.concat(bk), "daci_cvar")
        sensitivity.append({
            "gamma": g, "coverage_daci_mean_over_tau": float(np.mean([c["coverage_daci"] for c in cv])),
            "coverage_daci_high_vol_mean_over_tau": float(np.mean([c["coverage_daci_high_vol"] for c in cv])),
            **{k: m[k] for k in ("acceptance_rate", "total_pnl", "es95_loss_pct_spot", "max_drawdown")},
        })

    shock = fig_coverage(calibrated, art / "coverage_and_width.png",
                         tau=7 if 7 in args.horizons else args.horizons[0], target=1 - settings.alpha)
    fig_pnl(book, art / "pnl_and_drawdown.png")
    fig_pareto(pareto, scorecard, art / "pareto_frontier.png", settings.risk_budget_frac)

    test_dates = book.index.get_level_values("date")
    summary = {
        "meta": {
            "data_source": ds.meta["data_source"], "weather_source": ds.meta["weather_source"],
            "data_start": ds.meta["start"], "data_end": ds.meta["end"],
            "test_start": str(test_dates.min().date()), "test_end": str(test_dates.max().date()),
            "horizons": args.horizons, "quantiles": list(QUANTILES),
            "quantile_model": "LightGBM" if args.no_tcn else "mean(LightGBM, TCN)",
            "refits_per_horizon": int(max(r["refit"] for r in fit_log) + 1),
            "runtime_seconds": round(time.perf_counter() - t_start, 1),
            "settings": json.loads(settings.model_dump_json(exclude={"database_url", "data_dir", "artifacts_dir"})),
        },
        "scorecard": scorecard,
        "scorecard_by_tau": per_tau,
        "scorecard_by_commodity": per_commodity,
        "forecast_metrics": f_metrics,
        "shock_case_study": shock,
        "pareto": pareto,
        "daci_gamma_sensitivity": sensitivity,
        "quote_latency": latency_benchmark(calibrated, settings),
        "fit_log": fit_log,
    }
    (art / "backtest_summary.json").write_text(json.dumps(_round(summary), indent=2))

    keep = ["tau", "spot", "settle", "y", QCOLS[LO_IDX], "q3", QCOLS[HI_IDX], "L_static", "U_static",
            "L_daci", "U_daci", "alpha_daci"] + [f"{s}__{k}" for s in STRATEGIES for k in ("G", "vol", "pnl")]
    book[keep].reset_index().to_parquet(art / "backtest_timeseries.parquet", index=False)

    bundle = make_bundle(bundle_models, bundle_daci, bundle_start, ds.prices.filled, ds.prices.mask,
                         ds.weather, summary["meta"])
    joblib.dump(bundle, art / "models" / "bundle.joblib", compress=3)

    logger.info("Done in %.1fs", time.perf_counter() - t_start)
    cols = ["acceptance_rate", "total_pnl", "return_on_notional_pct", "es95_loss_pct_spot", "max_drawdown",
            "daily_sharpe_annualized"]
    print(pd.DataFrame(scorecard).T[cols].round(3).to_string())
    print(json.dumps(_round(f_metrics), indent=1))
    print(json.dumps(_round(shock), indent=1))


if __name__ == "__main__":
    main()
