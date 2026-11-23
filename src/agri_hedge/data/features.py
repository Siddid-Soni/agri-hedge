"""Strictly causal feature engineering.

Every feature at day ``t`` is a function of prices and weather on days ``<= t`` only:

* price log-return lags ``log P_t - log P_{t-l}`` for l in (1, 2, 3, 7, 14, 28)
* rolling volatility of daily log-returns (7/14/30 days) and level vs. a 90-day trailing mean
* observation-quality features (fraction of observed days, days since last real print)
* Fourier day-of-year harmonics (deterministic calendar, known in advance)
* 7/14/30-day cumulative rainfall and mean-temperature anomalies, z-scored against **expanding
  past-only** statistics of the same rolling quantity, plus soil-moisture / VPD / ET0 anomalies

Only trailing ``rolling``/``expanding``/``shift(+k)`` operations are used -- never ``shift(-k)``,
centered windows, or backward fills. ``tests/test_no_leakage.py`` enforces bit-identical features
at ``t`` under arbitrary mutation of any row after ``t``.

Targets ``y_{t,tau} = log(P_{t+tau}/P_t)`` are produced separately by :func:`make_targets`; they
are labels and only ever consumed after settlement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agri_hedge.config import COMMODITIES, HORIZONS, PRICE_LAGS

FOURIER_ORDER = 3
VOL_WINDOWS = (7, 14, 30)
WEATHER_WINDOWS = (7, 14, 30)
ZSCORE_MIN_PERIODS = 365


def _expanding_z(x: pd.Series, min_periods: int = ZSCORE_MIN_PERIODS) -> pd.Series:
    """z-score of x_t against the expanding mean/std of x_{<=t} (past-only normalisation)."""
    mean = x.expanding(min_periods=min_periods).mean()
    std = x.expanding(min_periods=min_periods).std()
    return (x - mean) / std.where(std > 1e-12)


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    w = weather.astype("float64")
    feats: dict[str, pd.Series] = {}
    rain = w["precipitation_sum"]
    temp = w["temperature_2m_mean"]
    for win in WEATHER_WINDOWS:
        rain_sum = rain.rolling(win, min_periods=win).sum()
        temp_mean = temp.rolling(win, min_periods=win).mean()
        feats[f"rain_sum_{win}d"] = rain_sum
        feats[f"rain_anom_z_{win}d"] = _expanding_z(rain_sum)
        feats[f"temp_anom_z_{win}d"] = _expanding_z(temp_mean)
    for col, short in (
        ("soil_moisture_0_to_7cm_mean", "soil"),
        ("vapour_pressure_deficit_max", "vpd"),
        ("et0_fao_evapotranspiration", "et0"),
    ):
        feats[f"{short}_anom_z_14d"] = _expanding_z(w[col].rolling(14, min_periods=14).mean())
    feats["temp_today"] = temp
    feats["rain_today"] = rain
    return pd.DataFrame(feats, index=weather.index)


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    doy = index.dayofyear.to_numpy(dtype="float64")
    out = {}
    for k in range(1, FOURIER_ORDER + 1):
        ang = 2.0 * np.pi * k * doy / 365.25
        out[f"doy_sin_{k}"] = np.sin(ang)
        out[f"doy_cos_{k}"] = np.cos(ang)
    out["dow"] = index.dayofweek.to_numpy(dtype="float64")
    return pd.DataFrame(out, index=index)


def price_features(filled: pd.Series, mask: pd.Series) -> pd.DataFrame:
    logp = np.log(filled.astype("float64"))
    ret1 = logp.diff()
    feats: dict[str, pd.Series] = {"log_price": logp}
    for lag in PRICE_LAGS:
        feats[f"ret_lag_{lag}d"] = logp - logp.shift(lag)
    for win in VOL_WINDOWS:
        feats[f"vol_{win}d"] = ret1.rolling(win, min_periods=max(3, win // 2)).std()
    feats["vol_ratio_7_30"] = feats["vol_7d"] / feats["vol_30d"].where(feats["vol_30d"] > 1e-12)
    feats["level_vs_ma90"] = logp - logp.rolling(90, min_periods=30).mean()
    feats["level_vs_ma365"] = logp - logp.rolling(365, min_periods=120).mean()
    obs = mask.astype("float64")
    feats["obs_frac_7d"] = obs.rolling(7, min_periods=1).mean()
    # days since last real (non-filled) print
    grp = obs.cumsum()
    feats["days_since_obs"] = obs.groupby(grp).cumcount().astype("float64")
    feats["observed_today"] = obs
    return pd.DataFrame(feats, index=filled.index)


def build_features(
    filled: pd.DataFrame,
    mask: pd.DataFrame,
    weather: pd.DataFrame,
    commodities: tuple[str, ...] = COMMODITIES,
) -> pd.DataFrame:
    """Long panel indexed by (date, commodity) with strictly causal features.

    ``weather`` is aligned to the price calendar with forward-fill only.
    """
    index = filled.index
    w = weather.reindex(index).ffill()
    wf = weather_features(w)
    cf = calendar_features(index)
    frames = []
    for code, c in enumerate(commodities):
        pf = price_features(filled[c], mask[c])
        f = pd.concat([pf, wf, cf], axis=1)
        f["commodity_code"] = float(code)
        f["commodity"] = c
        frames.append(f)
    panel = pd.concat(frames)
    panel.index.name = "date"
    panel = panel.reset_index().set_index(["date", "commodity"]).sort_index()
    return panel


def feature_columns(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if c not in {"commodity"}]


def make_targets(
    filled: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
    commodities: tuple[str, ...] = COMMODITIES,
) -> pd.DataFrame:
    """Labels y_{t,tau} = log(P_{t+tau}/P_t) on the (date, commodity) index. NaN if unsettled."""
    logp = np.log(filled[list(commodities)].astype("float64"))
    out = {}
    for tau in horizons:
        y = logp.shift(-tau) - logp  # label only -- never used as a feature
        out[f"y_{tau}"] = y.stack(future_stack=True)
    targets = pd.DataFrame(out)
    targets.index.names = ["date", "commodity"]
    return targets.sort_index()
