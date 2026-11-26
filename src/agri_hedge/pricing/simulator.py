"""Strict walk-forward P&L backtest comparing four guarantee-pricing strategies.

Timeline for each horizon tau and each refit date T (every ``refit_every_days``):

    train:  quote dates s with s + tau < cal_start - tau          (labels settled, purged)
    cal:    s in [cal_start, T - tau),  cal_start = T - tau - calibration_days
    deploy: s in [T, T_next)   <- quotes priced by the models fit at T, never refit on them

tau-DACI runs online over the continuous out-of-sample stream (first calibration window + all
deploy windows) per (commodity, tau), receiving each outcome only tau days after quoting.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from agri_hedge.config import COMMODITIES, QUANTILES, Settings, get_settings
from agri_hedge.data.features import build_features, feature_columns, make_targets
from agri_hedge.data.fetch_weather import load_weather
from agri_hedge.data.ingest_prices import PriceData, load_prices
from agri_hedge.models.conformal import (
    SplitConformal,
    TauDACI,
    coverage,
    pinball_loss,
    rescale_grid,
    run_daci,
    winkler_score,
)
from agri_hedge.models.lgbm_quantile import LGBMPointModel, LGBMQuantileModel
from agri_hedge.models.tcn_quantile import TCNQuantileModel
from agri_hedge.pricing.cvar_pricer import (
    ContractParams,
    ReturnDistribution,
    acceptance_prob,
    quote_from_surface,
    solve_surface,
)

logger = logging.getLogger(__name__)

STRATEGIES = ("naive_spot_discount", "mse_fixed_margin", "static_quantile_cvar", "daci_cvar")
K = len(QUANTILES)
LO_IDX, MED_IDX, HI_IDX = QUANTILES.index(0.10), QUANTILES.index(0.50), QUANTILES.index(0.90)
QCOLS = [f"q{i}" for i in range(K)]


@dataclass
class Dataset:
    prices: PriceData
    weather: pd.DataFrame
    panel: pd.DataFrame
    targets: pd.DataFrame
    meta: dict = field(default_factory=dict)


def load_dataset(settings: Settings | None = None) -> Dataset:
    settings = settings or get_settings()
    weather = load_weather(settings.weather_cache_path)
    prices = load_prices(settings.raw_prices_path)
    panel = build_features(prices.filled, prices.mask, weather)
    targets = make_targets(prices.filled)
    meta = {**prices.meta, "weather_source": weather.attrs.get("weather_source", "unknown")}
    return Dataset(prices, weather, panel, targets, meta)


# =============================================================================== forecasting
@dataclass
class HorizonModels:
    tau: int
    lgbm: LGBMQuantileModel
    mse: LGBMPointModel
    tcn: TCNQuantileModel | None
    features: list[str]
    refit_date: pd.Timestamp
    static_cp: dict[str, tuple[float, float]]


def predict_quantiles(models: HorizonModels, panel: pd.DataFrame, keys: pd.MultiIndex) -> dict[str, np.ndarray]:
    X = panel.loc[keys, models.features]
    q_lgbm = models.lgbm.predict(X)
    out = {"lgbm": q_lgbm, "mse": models.mse.predict(X)}
    if models.tcn is not None:
        q_tcn = models.tcn.predict(panel, keys)
        out["tcn"] = q_tcn
        out["ens"] = 0.5 * (q_lgbm + q_tcn)  # convex combo of monotone rows stays monotone
    else:
        out["ens"] = q_lgbm
    return out


def fit_horizon_models(ds: Dataset, tau: int, refit_date: pd.Timestamp, settings: Settings,
                       use_tcn: bool = True) -> tuple[HorizonModels, pd.MultiIndex]:
    """Fit on settled history before ``refit_date``; returns models and calibration keys."""
    y = ds.targets[f"y_{tau}"]
    dates = y.index.get_level_values("date")
    observed = ds.prices.mask.stack().reindex(y.index).fillna(False).to_numpy(bool)
    valid = np.isfinite(y.to_numpy()) & observed
    cal_start = refit_date - pd.Timedelta(days=tau + settings.calibration_days)
    cal_end = refit_date - pd.Timedelta(days=tau)  # exclusive: s + tau < T
    train_end = cal_start - pd.Timedelta(days=tau)  # purge overlapping labels
    tr = valid & (dates < train_end)
    cal = valid & (dates >= cal_start) & (dates < cal_end)
    tr_keys, cal_keys = y.index[tr], y.index[cal]
    feats = feature_columns(ds.panel)
    X_tr, y_tr = ds.panel.loc[tr_keys, feats], y[tr_keys]
    lgbm = LGBMQuantileModel().fit(X_tr, y_tr)
    mse = LGBMPointModel().fit(X_tr, y_tr)
    tcn = None
    if use_tcn:
        tcn = TCNQuantileModel(window=settings.tcn_window, channels=settings.tcn_channels,
                               epochs=settings.tcn_epochs, patience=settings.tcn_patience,
                               purge=tau, seed=settings.seed).fit(ds.panel, y_tr, feats)
    models = HorizonModels(tau, lgbm, mse, tcn, feats, refit_date, {})
    # static split CP per commodity on the held-out calibration window
    preds = predict_quantiles(models, ds.panel, cal_keys)["ens"]
    comm = cal_keys.get_level_values("commodity")
    for c in COMMODITIES:
        sel = comm == c
        sc = SplitConformal(alpha=settings.alpha).fit(preds[sel, LO_IDX], preds[sel, HI_IDX], y[cal_keys].to_numpy()[sel])
        models.static_cp[c] = (sc.delta_low, sc.delta_high)
    return models, cal_keys


def walk_forward_forecasts(ds: Dataset, tau: int, settings: Settings, use_tcn: bool = True
                           ) -> tuple[pd.DataFrame, HorizonModels, list[dict]]:
    all_dates = ds.prices.filled.index
    start_test = all_dates[0] + pd.Timedelta(days=settings.initial_train_days)
    refits = list(pd.date_range(start_test, all_dates[-1], freq=f"{settings.refit_every_days}D"))
    pieces, log = [], []
    models = None
    for i, T in enumerate(refits):
        t0 = time.perf_counter()
        T_next = refits[i + 1] if i + 1 < len(refits) else all_dates[-1] + pd.Timedelta(days=1)
        models, cal_keys = fit_horizon_models(ds, tau, T, settings, use_tcn)
        d = ds.panel.index.get_level_values("date")
        deploy_keys = ds.panel.index[(d >= T) & (d < T_next)]
        segments = [("test", deploy_keys)]
        if i == 0:  # first calibration window warms tau-DACI up (all days, out-of-sample)
            warm_keys = ds.panel.index[(d >= cal_keys.get_level_values("date").min()) & (d < T)]
            segments.insert(0, ("warmup", warm_keys))
        for seg, keys in segments:
            pr = predict_quantiles(models, ds.panel, keys)
            frame = pd.DataFrame(pr["ens"], index=keys, columns=QCOLS)
            for name in ("lgbm", "tcn"):
                if name in pr:
                    frame[[f"{name}_{c}" for c in QCOLS]] = pr[name]
            frame["mse"] = pr["mse"]
            frame["segment"] = seg
            frame["refit"] = i
            comm = keys.get_level_values("commodity")
            frame["cp_low"] = [models.static_cp[c][0] for c in comm]
            frame["cp_high"] = [models.static_cp[c][1] for c in comm]
            pieces.append(frame)
        log.append({"tau": tau, "refit": i, "date": str(T.date()), "seconds": round(time.perf_counter() - t0, 2)})
        logger.info("tau=%d refit %d/%d at %s (%.1fs)", tau, i + 1, len(refits), T.date(), log[-1]["seconds"])
    stream = pd.concat(pieces).sort_index()
    stream["y"] = ds.targets[f"y_{tau}"].reindex(stream.index)
    stream["spot"] = ds.prices.filled.stack().reindex(stream.index)
    stream["observed"] = ds.prices.mask.stack().reindex(stream.index).fillna(False).astype(bool)
    stream["vol_30d"] = ds.panel.loc[stream.index, "vol_30d"]
    stream["tau"] = tau
    assert models is not None
    return stream, models, log


# =============================================================================== calibration
def apply_conformal(stream: pd.DataFrame, tau: int, settings: Settings) -> tuple[pd.DataFrame, dict[str, TauDACI]]:
    out = []
    states: dict[str, TauDACI] = {}
    for c in COMMODITIES:
        s = stream.xs(c, level="commodity", drop_level=False).sort_index()
        days = s.index.get_level_values("date")
        assert (np.diff(days.values).astype("timedelta64[D]").astype(int) == 1).all(), "stream must be daily"
        obs = s["observed"].to_numpy()
        q_lo = np.where(obs, s[f"q{LO_IDX}"], np.nan)
        q_hi = np.where(obs, s[f"q{HI_IDX}"], np.nan)
        lo, hi, a, daci = run_daci(q_lo, q_hi, s["y"].to_numpy(), tau, settings.alpha,
                                   settings.daci_gamma, settings.daci_window, return_state=True)
        s = s.assign(L_daci=lo, U_daci=hi, alpha_daci=a,
                     L_static=s[f"q{LO_IDX}"] - s["cp_low"], U_static=s[f"q{HI_IDX}"] + s["cp_high"])
        states[c] = daci
        out.append(s)
    return pd.concat(out).sort_index(), states


# =============================================================================== strategies
def contract_params(spot: float, settings: Settings, risk_budget_frac: float | None = None,
                    spoilage: float | None = None) -> ContractParams:
    rb = settings.risk_budget_frac if risk_budget_frac is None else risk_budget_frac
    return ContractParams(
        spot=spot, spoilage=settings.spoilage_rate if spoilage is None else spoilage,
        ops_cost=settings.ops_cost_frac * spot, risk_budget=rb * spot, kappa=settings.kappa,
        lambda_res=settings.lambda_res, beta=settings.cvar_beta,
    )


def calibrated_grid(row_q: np.ndarray, L: np.ndarray, U: np.ndarray) -> np.ndarray:
    return rescale_grid(row_q, L, U, LO_IDX, HI_IDX, MED_IDX)


def price_book(stream: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Quote every scored opportunity with all four strategies; P&L uses settled prices."""
    book = stream[(stream["segment"] == "test") & stream["observed"] & np.isfinite(stream["y"])].copy()
    spot = book["spot"].to_numpy()
    settle = spot * np.exp(book["y"].to_numpy())
    book["settle"] = settle
    cs, ops = settings.spoilage_rate, settings.ops_cost_frac * spot
    q = book[QCOLS].to_numpy()

    G = {
        "naive_spot_discount": settings.naive_discount * spot,
        "mse_fixed_margin": (1 - cs) * spot * np.exp(book["mse"].to_numpy()) * (1 - settings.mse_fixed_margin) - ops,
    }
    quoted = {k: np.ones(len(book), bool) for k in G}
    for name, (L, U) in {"static_quantile_cvar": ("L_static", "U_static"),
                         "daci_cvar": ("L_daci", "U_daci")}.items():
        grid = calibrated_grid(q, book[L].to_numpy(), book[U].to_numpy())
        g_unc, g_max0, floor, a_mean = (np.empty(len(book)) for _ in range(4))
        Gs, ok = np.empty(len(book)), np.empty(len(book), bool)
        for i in range(len(book)):
            p = contract_params(spot[i], settings)
            surf = solve_surface(ReturnDistribution.from_grid(grid[i]), p)
            Gs[i], _, decision = quote_from_surface(surf, p)
            ok[i] = decision == "quote"
            g_unc[i], g_max0[i], floor[i], a_mean[i] = surf.G_unc, surf.G_max0, surf.floor, surf.a_mean
        G[name], quoted[name] = Gs, ok
        book[f"{name}__G_unc"], book[f"{name}__G_max0"] = g_unc, g_max0
        book[f"{name}__floor"], book[f"{name}__a_mean"] = floor, a_mean
    for name in STRATEGIES:
        vol = np.where(quoted[name], acceptance_prob(G[name], spot, settings.kappa, settings.lambda_res), 0.0)
        unit = (1 - cs) * settle - G[name] - ops
        book[f"{name}__G"] = G[name]
        book[f"{name}__vol"] = vol
        book[f"{name}__unit_pnl"] = unit
        book[f"{name}__pnl"] = vol * unit
    return book


# =============================================================================== metrics
def weighted_es(loss: np.ndarray, weight: np.ndarray, level: float = 0.95) -> float:
    """Expected shortfall of ``loss`` at ``level`` under (acceptance) weights."""
    m = weight > 0
    if not m.any():
        return 0.0
    loss, weight = loss[m], weight[m]
    order = np.argsort(-loss)
    loss, weight = loss[order], weight[order]
    tail_mass = (1 - level) * weight.sum()
    cum = np.cumsum(weight)
    take = np.minimum(weight, np.maximum(tail_mass - (cum - weight), 0.0))
    return float((loss * take).sum() / take.sum())


def strategy_metrics(book: pd.DataFrame, name: str) -> dict:
    vol = book[f"{name}__vol"].to_numpy()
    unit = book[f"{name}__unit_pnl"].to_numpy()
    pnl = book[f"{name}__pnl"].to_numpy()
    spot = book["spot"].to_numpy()
    tau = book["tau"].to_numpy()
    settle_dates = book.index.get_level_values("date") + pd.to_timedelta(tau, unit="D")
    daily = pd.Series(pnl).groupby(settle_dates).sum().sort_index()
    full = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0.0)
    cum = full.cumsum()
    dd = cum - cum.cummax()
    notional = (vol * book[f"{name}__G"].to_numpy()).sum()
    return {
        "opportunities": len(book),
        "acceptance_rate": float(vol.mean()),
        "expected_volume": float(vol.sum()),
        "total_pnl": float(pnl.sum()),
        "pnl_per_opportunity": float(pnl.mean()),
        "return_on_notional_pct": float(100 * pnl.sum() / notional) if notional > 0 else 0.0,
        "loss_rate": float((vol * (unit < 0)).sum() / max(vol.sum(), 1e-12)),
        "es95_loss_pct_spot": float(100 * weighted_es(-unit / spot, vol)),
        "max_drawdown": float(-dd.min()),
        "daily_sharpe_annualized": float(full.mean() / full.std() * np.sqrt(365)) if full.std() > 0 else 0.0,
        "decline_rate": float((vol == 0).mean()),
    }


def forecast_metrics(stream: pd.DataFrame, settings: Settings) -> dict:
    t = stream[(stream["segment"] == "test") & stream["observed"] & np.isfinite(stream["y"])]
    y = t["y"].to_numpy()
    out: dict = {"n": len(t)}
    for name, cols in (("ensemble", QCOLS), ("lgbm", [f"lgbm_{c}" for c in QCOLS]),
                       ("tcn", [f"tcn_{c}" for c in QCOLS])):
        if all(c in t for c in cols):
            out[f"pinball_{name}"] = pinball_loss(y, t[cols].to_numpy(), QUANTILES)
    out["rmse_mse_model"] = float(np.sqrt(np.mean((y - t["mse"].to_numpy()) ** 2)))
    out["rmse_ensemble_median"] = float(np.sqrt(np.mean((y - t[f"q{MED_IDX}"].to_numpy()) ** 2)))
    shock = t["vol_30d"] >= t.groupby(level="commodity")["vol_30d"].transform(lambda s: s.quantile(0.8))
    for name, (lc, uc) in {"raw": (f"q{LO_IDX}", f"q{HI_IDX}"), "static_cp": ("L_static", "U_static"),
                           "daci": ("L_daci", "U_daci")}.items():
        L, U = t[lc].to_numpy(), t[uc].to_numpy()
        out[f"coverage_{name}"] = coverage(y, L, U)
        out[f"coverage_{name}_high_vol"] = coverage(y[shock.to_numpy()], L[shock.to_numpy()], U[shock.to_numpy()])
        out[f"mean_width_{name}"] = float(np.mean(U - L))
        out[f"winkler_{name}"] = float(np.mean(winkler_score(y, L, U, settings.alpha)))
    return out


def pareto_curve(book: pd.DataFrame, settings: Settings, budgets: np.ndarray) -> list[dict]:
    spot = book["spot"].to_numpy()
    settle = book["settle"].to_numpy()
    ops = settings.ops_cost_frac * spot
    pts = []
    for name in ("static_quantile_cvar", "daci_cvar"):
        g_unc = book[f"{name}__G_unc"].to_numpy()
        g_max0 = book[f"{name}__G_max0"].to_numpy()
        floor = book[f"{name}__floor"].to_numpy()
        a_mean = book[f"{name}__a_mean"].to_numpy()
        for b in budgets:
            g_max = g_max0 + b * spot
            G = np.minimum(np.maximum(g_unc, floor), g_max)
            ok = (g_max >= floor) & (a_mean - G - ops > 0)
            vol = np.where(ok, acceptance_prob(G, spot, settings.kappa, settings.lambda_res), 0.0)
            unit = (1 - settings.spoilage_rate) * settle - G - ops
            pts.append({
                "strategy": name, "risk_budget_frac": float(b),
                "acceptance_rate": float(vol.mean()),
                "es95_loss_pct_spot": float(100 * weighted_es(-unit / spot, vol)),
                "total_pnl": float((vol * unit).sum()),
            })
    return pts
