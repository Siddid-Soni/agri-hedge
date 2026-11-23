"""Anti-leakage gate: nothing observed after day t may influence anything computed for day t."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agri_hedge.data.features import build_features, feature_columns


def _features(raw: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    return build_features(raw.ffill(), raw.notna(), weather)


def _values_upto(panel: pd.DataFrame, t: pd.Timestamp) -> np.ndarray:
    sub = panel.loc[panel.index.get_level_values("date") <= t, feature_columns(panel)]
    return sub.to_numpy(dtype="float64")


def _assert_bit_identical(a: np.ndarray, b: np.ndarray) -> None:
    assert a.shape == b.shape
    # bit-identical: compare raw IEEE-754 bytes (NaN payloads included)
    assert a.tobytes() == b.tobytes()


CUT_POINTS = [5, 40, 400, 700, 1000]


@pytest.mark.parametrize("cut", CUT_POINTS)
def test_mutating_next_price_row_keeps_features_bit_identical(small_prices, small_weather, cut):
    raw = small_prices.raw
    t = raw.index[cut]
    base = _values_upto(_features(raw, small_weather), t)

    mutated = raw.copy()
    mutated.iloc[cut + 1] = mutated.iloc[cut + 1] * 7.3 + 11.0
    _assert_bit_identical(base, _values_upto(_features(mutated, small_weather), t))

    # removing the next print (missing-price mask flips) must not matter either
    dropped = raw.copy()
    dropped.iloc[cut + 1] = np.nan
    _assert_bit_identical(base, _values_upto(_features(dropped, small_weather), t))


@pytest.mark.parametrize("cut", CUT_POINTS)
def test_mutating_next_weather_row_keeps_features_bit_identical(small_prices, small_weather, cut):
    raw = small_prices.raw
    t = raw.index[cut]
    base = _values_upto(_features(raw, small_weather), t)
    w = small_weather.copy()
    w.iloc[cut + 1] = w.iloc[cut + 1] * 3.0 + 50.0
    _assert_bit_identical(base, _values_upto(_features(raw, w), t))


def test_mutating_entire_future_keeps_features_bit_identical(small_prices, small_weather, rng):
    raw = small_prices.raw
    cut = 600
    t = raw.index[cut]
    base = _values_upto(_features(raw, small_weather), t)
    mut_p = raw.copy()
    mut_p.iloc[cut + 1 :] = rng.uniform(1, 1e5, size=mut_p.iloc[cut + 1 :].shape)
    mut_w = small_weather.copy()
    mut_w.iloc[cut + 1 :] = rng.normal(0, 100, size=mut_w.iloc[cut + 1 :].shape)
    _assert_bit_identical(base, _values_upto(_features(mut_p, mut_w), t))


def test_no_backward_fill_of_leading_gap(small_prices, small_weather):
    raw = small_prices.raw.copy()
    raw.iloc[:10, 0] = np.nan  # leading gap in first commodity
    filled = raw.ffill()
    assert filled.iloc[:10, 0].isna().all()


# --------------------------------------------------------------------------- tau-DACI
@pytest.mark.parametrize("tau", [3, 7, 14])
@pytest.mark.parametrize("t", [30, 211, 777])
def test_daci_at_t_invariant_to_outcomes_after_t_minus_tau(tau, t, rng):
    from agri_hedge.models.conformal import run_daci

    n = 1000
    y = rng.normal(0, 1, n) * np.linspace(1, 3, n)
    ql, qh = np.full(n, -1.28), np.full(n, 1.28)
    lo, hi, a = run_daci(ql, qh, y, tau=tau)
    y_mut = y.copy()
    y_mut[t - tau + 1 :] = rng.normal(0, 50, n - (t - tau + 1))  # every unsettled outcome
    lo2, hi2, a2 = run_daci(ql, qh, y_mut, tau=tau)
    for x1, x2 in ((lo, lo2), (hi, hi2), (a, a2)):
        assert x1[: t + 1].tobytes() == x2[: t + 1].tobytes()


def test_daci_refuses_unsettled_feedback():
    from agri_hedge.models.conformal import TauDACI

    daci = TauDACI(tau=7)
    daci.quote(10, -1.0, 1.0)
    with pytest.raises(ValueError, match="look-ahead"):
        daci.settle(10, 0.3, today=16)
    daci.settle(10, 0.3, today=17)  # matured -> accepted


def test_tcn_scaler_uses_only_training_history(small_prices, small_weather):
    from agri_hedge.data.features import build_features, feature_columns, make_targets
    from agri_hedge.models.tcn_quantile import TCNQuantileModel

    panel = build_features(small_prices.filled, small_prices.mask, small_weather)
    y = make_targets(small_prices.filled)["y_7"]
    cut = panel.index.get_level_values("date").unique()[500]
    ytr = y[(y.index.get_level_values("date") <= cut)].dropna()
    cols = feature_columns(panel)

    def fit(p):
        return TCNQuantileModel(epochs=1, channels=8, window=16, device="cpu").fit(p, ytr, cols)

    m1 = fit(panel)
    mutated = panel.copy()
    after = mutated.index.get_level_values("date") > cut
    mutated.loc[after, cols] = mutated.loc[after, cols] * 9.0 + 3.0
    m2 = fit(mutated)
    assert m1.scaler.mean.tobytes() == m2.scaler.mean.tobytes()
    assert m1.scaler.std.tobytes() == m2.scaler.std.tobytes()
    keys = ytr.index[-50:]
    assert m1.predict(panel, keys).tobytes() == m2.predict(mutated, keys).tobytes()


# --------------------------------------------------------------------------- walk-forward
def test_walk_forward_refit_never_sees_unsettled_labels(small_prices, small_weather):
    from agri_hedge.config import get_settings
    from agri_hedge.data.features import make_targets
    from agri_hedge.pricing.simulator import Dataset, fit_horizon_models, predict_quantiles

    settings = get_settings().model_copy(update={"calibration_days": 120, "lgbm_n_estimators": 60})
    tau = 7
    T = small_prices.raw.index[800]

    def run(raw):
        from agri_hedge.data.features import build_features
        from agri_hedge.data.ingest_prices import PriceData

        pdata = PriceData(raw=raw, filled=raw.ffill(), mask=raw.notna())
        ds = Dataset(pdata, small_weather, build_features(pdata.filled, pdata.mask, small_weather),
                     make_targets(pdata.filled))
        models, _ = fit_horizon_models(ds, tau, T, settings, use_tcn=False)
        keys = ds.panel.index[ds.panel.index.get_level_values("date") == T]
        return predict_quantiles(models, ds.panel, keys), models.static_cp

    base_pred, base_cp = run(small_prices.raw)
    mutated = small_prices.raw.copy()
    mutated.loc[mutated.index > T] *= 3.0  # crash/spike everything after the refit date
    mut_pred, mut_cp = run(mutated)
    for k in ("lgbm", "mse", "ens"):
        assert base_pred[k].tobytes() == mut_pred[k].tobytes()
    assert base_cp == mut_cp
