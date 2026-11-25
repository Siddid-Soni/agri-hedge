"""Serving-time quote engine: loads the model bundle and prices live / stressed contracts.

The bundle holds the models deployed in the final walk-forward window and the live tau-DACI
state per (commodity, tau). A request may override today's spot price and apply weather shocks
to the trailing weather window; features are recomputed causally for the as-of date.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from agri_hedge.config import COMMODITIES, QUANTILES, Settings, get_settings
from agri_hedge.data.features import calendar_features, price_features, weather_features
from agri_hedge.models.conformal import TauDACI, rescale_grid
from agri_hedge.models.tcn_quantile import TCNQuantileModel
from agri_hedge.pricing.cvar_pricer import ContractParams, ReturnDistribution, optimize_quote

logger = logging.getLogger(__name__)

LO_IDX, MED_IDX, HI_IDX = QUANTILES.index(0.10), QUANTILES.index(0.50), QUANTILES.index(0.90)
CURVE_U = np.concatenate([[0.005, 0.01, 0.02, 0.03], np.linspace(0.05, 0.95, 37), [0.97, 0.98, 0.99, 0.995]])


class ModelNotReady(RuntimeError):
    pass


@dataclass
class WeatherShock:
    rain_pct: float = 0.0  # +150 => trailing rainfall x 2.5
    rain_days: int = 14
    heat_c: float = 0.0  # additive temperature anomaly
    heat_days: int = 7

    def apply(self, weather: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
        w = weather.copy()
        if self.rain_pct:
            sel = (w.index > as_of - pd.Timedelta(days=self.rain_days)) & (w.index <= as_of)
            w.loc[sel, "precipitation_sum"] *= max(0.0, 1.0 + self.rain_pct / 100.0)
        if self.heat_c:
            sel = (w.index > as_of - pd.Timedelta(days=self.heat_days)) & (w.index <= as_of)
            w.loc[sel, "temperature_2m_mean"] += self.heat_c
            # hotter air -> higher vapour-pressure deficit and ET0 (first-order response)
            w.loc[sel, "vapour_pressure_deficit_max"] *= 1.0 + 0.07 * self.heat_c
            w.loc[sel, "et0_fao_evapotranspiration"] *= 1.0 + 0.03 * self.heat_c
        return w

    @property
    def is_null(self) -> bool:
        return not (self.rain_pct or self.heat_c)


def _bundle_path(settings: Settings) -> Path:
    return settings.artifacts_dir / "models" / "bundle.joblib"


class QuoteEngine:
    def __init__(self, bundle: dict, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.bundle = bundle
        self.meta = bundle.get("meta", {})
        self.filled: pd.DataFrame = bundle["prices_filled"]
        self.mask: pd.DataFrame = bundle["prices_mask"]
        self.weather: pd.DataFrame = bundle["weather"]
        self.as_of: pd.Timestamp = self.filled.index[-1]
        self.horizons = {int(k): v for k, v in bundle["horizons"].items()}
        self._tcn = {tau: (TCNQuantileModel.from_state(h["tcn"]) if h.get("tcn") else None)
                     for tau, h in self.horizons.items()}
        self._daci = {tau: {c: TauDACI.from_dict(d) for c, d in h["daci"].items()}
                      for tau, h in self.horizons.items()}
        self._wf_base = weather_features(self.weather.reindex(self.filled.index).ffill())
        self._cf = calendar_features(self.filled.index)

    @classmethod
    def load(cls, path: Path | None = None, settings: Settings | None = None) -> QuoteEngine:
        settings = settings or get_settings()
        path = path or _bundle_path(settings)
        if not path.exists():
            raise ModelNotReady(f"model bundle not found at {path}; run scripts/run_pipeline.py")
        return cls(joblib.load(path), settings)

    # ------------------------------------------------------------------ features
    def _panel(self, commodity: str, spot: float, shock: WeatherShock | None) -> pd.DataFrame:
        filled = self.filled[commodity].copy()
        mask = self.mask[commodity].copy()
        filled.loc[self.as_of] = spot
        mask.loc[self.as_of] = True
        pf = price_features(filled, mask)
        if shock is None or shock.is_null:
            wf = self._wf_base
        else:
            w = shock.apply(self.weather, self.as_of)
            wf = weather_features(w.reindex(self.filled.index).ffill())
        f = pd.concat([pf, wf, self._cf], axis=1)
        f["commodity_code"] = float(COMMODITIES.index(commodity))
        f["commodity"] = commodity
        f.index.name = "date"
        return f.reset_index().set_index(["date", "commodity"])

    def forecast(self, commodity: str, tau: int, spot: float, shock: WeatherShock | None = None) -> np.ndarray:
        h = self.horizons[tau]
        panel = self._panel(commodity, spot, shock)
        keys = pd.MultiIndex.from_tuples([(self.as_of, commodity)], names=["date", "commodity"])
        q = h["lgbm"].predict(panel.loc[keys, h["features"]])
        tcn = self._tcn[tau]
        if tcn is not None:
            q = 0.5 * (q + tcn.predict(panel, keys))
        return q[0]

    # ------------------------------------------------------------------ quoting
    def quote(self, commodity: str, tau: int, spot: float | None = None, spoilage: float | None = None,
              ops_cost: float | None = None, risk_budget: float | None = None,
              shock: WeatherShock | None = None, calibration: str = "daci") -> dict:
        t0 = time.perf_counter()
        if commodity not in COMMODITIES:
            raise ValueError(f"unknown commodity {commodity!r}")
        if tau not in self.horizons:
            raise ValueError(f"unsupported horizon {tau}; available {sorted(self.horizons)}")
        s = self.settings
        spot = float(spot if spot is not None else self.filled.loc[self.as_of, commodity])
        q = self.forecast(commodity, tau, spot, shock)
        if calibration == "daci":
            daci = self._daci[tau][commodity]
            start = pd.Timestamp(self.horizons[tau]["daci_start_date"])
            d_lo, d_hi, alpha_t = daci.deltas((self.as_of - start).days)
        else:
            d_lo, d_hi = self.horizons[tau]["static_cp"][commodity]
            alpha_t = s.alpha
        L, U = q[LO_IDX] - d_lo, q[HI_IDX] + d_hi
        grid = rescale_grid(q, np.array([L]), np.array([U]), LO_IDX, HI_IDX, MED_IDX)[0]
        dist = ReturnDistribution.from_grid(grid)
        params = ContractParams(
            spot=spot, spoilage=s.spoilage_rate if spoilage is None else spoilage,
            ops_cost=s.ops_cost_frac * spot if ops_cost is None else ops_cost,
            risk_budget=s.risk_budget_frac * spot if risk_budget is None else risk_budget,
            kappa=s.kappa, lambda_res=s.lambda_res, beta=s.cvar_beta,
        )
        res = optimize_quote(dist, params)
        curve_prices = spot * np.exp(dist.ppf(CURVE_U))
        return {
            "commodity": commodity, "tau": tau, "as_of": str(self.as_of.date()), "spot_price": spot,
            "spoilage_rate": params.spoilage, "ops_cost": params.ops_cost, "risk_budget": params.risk_budget,
            "guaranteed_price": res.G, "decision": res.decision, "feasible": res.feasible,
            "acceptance_prob": res.p_accept, "expected_profit": res.expected_profit,
            "expected_value": res.objective, "var_95": res.var, "cvar_95": res.cvar,
            "expected_settlement_price": res.expected_price,
            "safety_buffer": (1 - params.spoilage) * res.expected_price - params.ops_cost - res.G,
            "interval": {"lower": spot * float(np.exp(L)), "upper": spot * float(np.exp(U)),
                         "coverage_target": 1 - s.alpha, "alpha_t": float(alpha_t),
                         "calibration": calibration},
            "quantiles": {f"{k:.2f}": spot * float(np.exp(v)) for k, v in zip(QUANTILES, grid, strict=True)},
            "raw_quantiles": {f"{k:.2f}": spot * float(np.exp(v)) for k, v in zip(QUANTILES, q, strict=True)},
            "distribution": {"u": CURVE_U.tolist(), "price": curve_prices.tolist()},
            "latency_ms": {"optimizer": res.solve_ms, "total": 1e3 * (time.perf_counter() - t0)},
        }

    def stress_test(self, commodity: str, tau: int, shock: WeatherShock, **kw) -> dict:
        base = self.quote(commodity, tau, **kw)
        shocked = self.quote(commodity, tau, shock=shock, **kw)
        width = lambda r: r["interval"]["upper"] - r["interval"]["lower"]  # noqa: E731
        return {
            "baseline": base, "shocked": shocked,
            "shock": shock.__dict__,
            "delta": {
                "guaranteed_price": shocked["guaranteed_price"] - base["guaranteed_price"],
                "acceptance_prob": shocked["acceptance_prob"] - base["acceptance_prob"],
                "expected_settlement_price": shocked["expected_settlement_price"] - base["expected_settlement_price"],
                "cvar_95": shocked["cvar_95"] - base["cvar_95"],
                "interval_width": width(shocked) - width(base),
                "interval_width_pct": 100 * (width(shocked) / max(width(base), 1e-9) - 1),
                "safety_buffer": shocked["safety_buffer"] - base["safety_buffer"],
            },
        }


def make_bundle(horizon_models: dict, daci_states: dict, daci_start: dict, prices_filled: pd.DataFrame,
                prices_mask: pd.DataFrame, weather: pd.DataFrame, meta: dict) -> dict:
    """Assemble the serving bundle (also used by tests to build a miniature one)."""
    horizons = {}
    for tau, m in horizon_models.items():
        horizons[tau] = {
            "lgbm": m.lgbm, "mse": m.mse, "tcn": m.tcn.state() if m.tcn is not None else None,
            "features": m.features, "refit_date": str(m.refit_date.date()), "static_cp": m.static_cp,
            "daci": {c: st.to_dict() for c, st in daci_states[tau].items()},
            "daci_start_date": daci_start[tau],
        }
    return {"horizons": horizons, "meta": meta, "prices_filled": prices_filled,
            "prices_mask": prices_mask, "weather": weather}
