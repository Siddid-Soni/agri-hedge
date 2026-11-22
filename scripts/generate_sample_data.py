#!/usr/bin/env python
"""Fallback generator: regime-switching perishable price paths driven by (real) weather.

Used only when ``data/raw/prices.csv`` is absent. Prices are simulated in log space as

    log P_t = mu_c + trend_t + season_c(doy) + x_t + J_t
    x_t     = phi * x_{t-1} + sigma_c(regime) * eps_t              (mean-reverting noise)
    J_t     = rho * J_{t-1} + drift_c(regime_t)                    (regime jump component)

with a 3-state Markov regime {normal, spike, glut}. The normal->spike hazard rises with the
*lagged* 14-day rainfall anomaly and heat anomaly (monsoon crop damage / heat stress), so
weather genuinely leads prices; gluts are more likely in the post-harvest Jan-Apr window and
produce the left-tail crashes that punish over-quoted guarantees. Missing market days
(Sunday closures, holidays, reporting gaps) are injected so ingestion masks are exercised.

The output mimics an Agmarknet export: date, commodity, market, min/max/modal price (Rs/quintal).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agri_hedge.config import COMMODITIES, get_settings  # noqa: E402
from agri_hedge.data.fetch_weather import load_weather  # noqa: E402

logger = logging.getLogger("generate_sample_data")

PARAMS = {
    #           base   sigma  spike_sens spike_drift glut_rate glut_drift  season peaks (doy, amp, width)
    "Tomato": dict(base=1200.0, sigma=0.032, sens=1.00, spike=0.040, glut=0.010, glut_drift=-0.022,
                   peaks=[(180, 0.25, 30), (320, 0.15, 25)]),
    "Onion": dict(base=1500.0, sigma=0.024, sens=0.70, spike=0.030, glut=0.006, glut_drift=-0.016,
                  peaks=[(290, 0.30, 40)]),
    "Potato": dict(base=1100.0, sigma=0.014, sens=0.35, spike=0.018, glut=0.005, glut_drift=-0.010,
                   peaks=[(300, 0.15, 45)]),
}


def _climatology_z(series: pd.Series, window: int) -> np.ndarray:
    """Rolling-sum anomaly vs. its day-of-year climatology (world-simulation side only)."""
    rolled = series.rolling(window, min_periods=1).mean()
    doy = series.index.dayofyear
    clim_mean = rolled.groupby(doy).transform("mean")
    clim_std = rolled.groupby(doy).transform("std").replace(0, np.nan).fillna(rolled.std())
    return ((rolled - clim_mean) / clim_std).to_numpy()


def simulate_prices(weather: pd.DataFrame, seed: int = 2024) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = weather.index
    n = len(idx)
    doy = idx.dayofyear.to_numpy()
    years = (idx - idx[0]).days.to_numpy() / 365.25

    rain_z = _climatology_z(weather["precipitation_sum"], 14)
    heat_z = _climatology_z(weather["temperature_2m_mean"], 7)
    lag = 7  # crop damage reaches the mandi with a ~1 week delay
    rain_drv = np.concatenate([np.zeros(lag), rain_z[:-lag]])
    heat_drv = np.concatenate([np.zeros(lag), heat_z[:-lag]])
    glut_season = 1.0 + 2.0 * np.exp(-0.5 * ((doy - 60) / 35.0) ** 2)

    rows = []
    for c in COMMODITIES:
        p = PARAMS[c]
        season = np.zeros(n)
        for peak, amp, width in p["peaks"]:
            d = np.minimum(np.abs(doy - peak), 365 - np.abs(doy - peak))
            season += amp * np.exp(-0.5 * (d / width) ** 2)
        season -= season.mean()
        x = np.zeros(n)
        jump = np.zeros(n)
        regime = 0  # 0 normal, 1 spike, 2 glut
        regimes = np.zeros(n, dtype=int)
        for t in range(1, n):
            if regime == 0:
                logit = -6.2 + 1.5 * max(rain_drv[t], 0.0) + 0.9 * max(heat_drv[t], 0.0)
                p_spike = p["sens"] / (1.0 + np.exp(-logit))
                p_glut = p["glut"] * glut_season[t] / 3.0
                u = rng.random()
                if u < p_spike:
                    regime = 1
                elif u < p_spike + p_glut:
                    regime = 2
            elif (regime == 1 and rng.random() < 1 / 22) or (regime == 2 and rng.random() < 1 / 35):
                regime = 0
            regimes[t] = regime
            drift = {0: 0.0, 1: p["spike"] * (1 + 0.3 * rng.standard_normal()), 2: p["glut_drift"]}[regime]
            jump[t] = 0.955 * jump[t - 1] + drift
            vol = p["sigma"] * (2.0 if regime == 1 else 1.4 if regime == 2 else 1.0)
            x[t] = 0.97 * x[t - 1] + vol * rng.standard_t(5) / np.sqrt(5 / 3)
        log_p = np.log(p["base"]) + 0.05 * years + season + x + jump
        modal = np.round(np.exp(log_p))
        spread = np.exp(np.abs(rng.normal(0.10, 0.03, n)))
        frame = pd.DataFrame(
            {
                "date": idx,
                "commodity": c,
                "market": "Kolar/Bangalore",
                "min_price": np.round(modal / spread),
                "max_price": np.round(modal * spread),
                "modal_price": modal,
                "_regime": regimes,
            }
        )
        # Missing market days: ~45% of Sundays, ~3% random reporting gaps, a few holiday blocks.
        missing = (idx.dayofweek == 6) & (rng.random(n) < 0.45)
        missing |= rng.random(n) < 0.03
        for start in rng.choice(n - 5, size=12, replace=False):
            missing[start : start + rng.integers(2, 5)] = True
        missing[0] = False
        rows.append(frame.loc[~missing])
    out = pd.concat(rows, ignore_index=True)
    return out


def generate(output: Path | None = None, seed: int = 2024) -> Path:
    settings = get_settings()
    output = output or settings.raw_prices_path
    weather = load_weather()
    prices = simulate_prices(weather, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    regimes = prices.pop("_regime")
    prices.to_csv(output, index=False)
    logger.info(
        "Wrote %d synthetic price rows to %s (weather=%s, spike-days=%.1f%%, glut-days=%.1f%%)",
        len(prices), output, weather.attrs.get("weather_source"),
        100 * (regimes == 1).mean(), 100 * (regimes == 2).mean(),
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    generate(args.output, args.seed)


if __name__ == "__main__":
    main()
