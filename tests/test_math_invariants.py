"""Mathematical invariants of the forecasting, calibration and pricing layers."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import norm

from agri_hedge.config import QUANTILES
from agri_hedge.models.conformal import (
    SplitConformal,
    coverage,
    rescale_grid,
    run_daci,
    winkler_score,
)
from agri_hedge.models.tcn_quantile import (
    TCNQuantileNet,
    TemporalBlock,
    monotone_quantiles,
    pinball_loss,
)

MED = QUANTILES.index(0.5)


# ------------------------------------------------------------------ non-crossing TCN head
def test_monotone_head_exact_on_extreme_raw_outputs():
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(10_000, len(QUANTILES), generator=g) * torch.tensor([1e-3, 1.0, 50.0, 1e3, 5.0, 1e-6])
    q = monotone_quantiles(raw, MED)
    assert torch.all(q[:, 1:] - q[:, :-1] >= 0)
    assert torch.equal(q[:, MED], raw[:, MED])


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_tcn_quantiles_monotone_on_random_inputs(scale):
    torch.manual_seed(1)
    net = TCNQuantileNet(n_features=12, n_quantiles=len(QUANTILES), median_idx=MED, channels=16)
    for p in net.parameters():  # random, untrained, even adversarially large weights
        torch.nn.init.normal_(p, std=0.5)
    net.eval()
    x = torch.randn(512, 56, 12) * scale
    with torch.no_grad():
        q = net(x)
    assert torch.isfinite(q).all()
    assert torch.all(q[:, 1:] >= q[:, :-1])


def test_temporal_block_is_causal():
    torch.manual_seed(2)
    block = TemporalBlock(4, 8, kernel=3, dilation=4, dropout=0.0).eval()
    x = torch.randn(2, 4, 40)
    x2 = x.clone()
    x2[:, :, 25:] += 100.0  # mutate the future
    with torch.no_grad():
        a, b = block(x), block(x2)
    assert torch.equal(a[:, :, :25], b[:, :, :25])
    assert not torch.equal(a[:, :, 25:], b[:, :, 25:])


# ------------------------------------------------------------------ pinball loss
def test_pinball_gradient_sign():
    qs = torch.tensor(QUANTILES)
    y = torch.tensor([0.0, 0.0])
    # row 0: every prediction below y-> under-prediction; row 1: above y -> over-prediction
    pred = torch.stack([torch.full((len(QUANTILES),), -1.0), torch.full((len(QUANTILES),), 1.0)])
    pred.requires_grad_(True)
    pinball_loss(pred, y, qs).backward()
    grad = pred.grad
    n = pred.numel()
    # d/dq_hat = (1{y<q_hat} - q)/n
    assert torch.allclose(grad[0], -qs / n)
    assert torch.allclose(grad[1], (1 - qs) / n)
    assert torch.all(grad[0] < 0) and torch.all(grad[1] > 0)


def test_pinball_minimised_at_true_quantile():
    rng = np.random.default_rng(0)
    y = torch.tensor(rng.normal(size=200_000), dtype=torch.float32)
    for q in (0.05, 0.5, 0.9):
        grid = torch.linspace(-3, 3, 601)
        losses = [pinball_loss(torch.full((len(y), 1), g.item()), y, torch.tensor([q])).item() for g in grid]
        best = grid[int(np.argmin(losses))].item()
        assert abs(best - norm.ppf(q)) < 0.03


# ------------------------------------------------------------------ conformal
def _shift_stream(n=4000, shift_at=2000, seed=1):
    rng = np.random.default_rng(seed)
    sig = np.where(np.arange(n) < shift_at, 1.0, 3.0)
    y = rng.normal(0, sig)
    z = norm.ppf(0.9)
    return y, np.full(n, -z), np.full(n, z)


@pytest.mark.parametrize("tau", [3, 7, 14])
def test_daci_coverage_recovers_where_static_split_cp_collapses(tau):
    y, ql, qh = _shift_stream()
    split = SplitConformal(alpha=0.2).fit(ql[:500], qh[:500], y[:500])
    L, U = split.predict(ql, qh)
    lo, hi, _ = run_daci(ql, qh, y, tau=tau, alpha=0.2, gamma=0.03, window=60)
    post = slice(2500, None)
    static_cov = coverage(y[post], L[post], U[post])
    daci_cov = coverage(y[post], lo[post], hi[post])
    assert static_cov < 0.45, static_cov  # frozen calibration collapses after the shift
    assert abs(daci_cov - 0.8) < 0.04, daci_cov
    assert abs(coverage(y[500:], lo[500:], hi[500:]) - 0.8) < 0.02  # long-run validity


def test_daci_widens_after_shock():
    y, ql, qh = _shift_stream()
    lo, hi, _ = run_daci(ql, qh, y, tau=7, alpha=0.2, gamma=0.03, window=60)
    assert np.mean((hi - lo)[2600:]) > 2.5 * np.mean((hi - lo)[1500:2000])


def test_split_cp_finite_sample_coverage_iid():
    rng = np.random.default_rng(5)
    y = rng.standard_t(4, size=6000)
    ql, qh = np.full(6000, -0.5), np.full(6000, 0.5)  # badly mis-specified model
    L, U = SplitConformal(alpha=0.2).fit(ql[:1000], qh[:1000], y[:1000]).predict(ql[1000:], qh[1000:])
    assert abs(coverage(y[1000:], L, U) - 0.8) < 0.03


def test_winkler_score_properties():
    y = np.array([0.0, 2.0, -3.0])
    s = winkler_score(y, np.full(3, -1.0), np.full(3, 1.0), alpha=0.2)
    assert s[0] == pytest.approx(2.0)
    assert s[1] == pytest.approx(2.0 + 10.0 * 1.0)
    assert s[2] == pytest.approx(2.0 + 10.0 * 2.0)


def test_rescale_grid_hits_targets_and_stays_monotone(rng):
    q = np.sort(rng.normal(size=(500, len(QUANTILES))), axis=1)
    lo_i, hi_i = QUANTILES.index(0.10), QUANTILES.index(0.90)
    L = q[:, lo_i] - rng.uniform(0, 1, 500)
    U = q[:, hi_i] + rng.uniform(0, 1, 500)
    out = rescale_grid(q, L, U, lo_i, hi_i, MED)
    assert np.all(np.diff(out, axis=1) >= 0)
    ok = ((q[:, MED] - L) / (q[:, MED] - q[:, lo_i]) <= 10) & ((U - q[:, MED]) / (q[:, hi_i] - q[:, MED]) <= 10)
    np.testing.assert_allclose(out[ok, lo_i], L[ok])
    np.testing.assert_allclose(out[ok, hi_i], U[ok])
    np.testing.assert_array_equal(out[:, MED], q[:, MED])


# ------------------------------------------------------------------ CVaR pricer
from agri_hedge.pricing.cvar_pricer import (  # noqa: E402
    ContractParams,
    ReturnDistribution,
    optimize_quote,
    risk_metrics,
)


def _random_dist(rng, scale=None):
    scale = scale if scale is not None else rng.uniform(0.02, 0.3)
    base = norm.ppf(QUANTILES) * scale + rng.normal(0, 0.03)
    jitter = np.sort(rng.normal(0, scale * 0.2, len(QUANTILES)))
    return ReturnDistribution.from_grid(np.sort(base + jitter))


def test_closed_form_moments_match_quadrature(rng):
    u = (np.arange(1_000_000) + 0.5) / 1_000_000
    for _ in range(5):
        d = _random_dist(rng)
        Y = np.exp(d.ppf(u))
        assert d.mean_gross_return() == pytest.approx(Y.mean(), rel=1e-5)
        assert d.lower_tail_mean_gross_return(0.95) == pytest.approx(Y[u < 0.05].mean(), rel=1e-4)
        np.testing.assert_allclose(d.cdf(d.ppf([0.01, 0.05, 0.3, 0.5, 0.9, 0.99])),
                                   [0.01, 0.05, 0.3, 0.5, 0.9, 0.99], atol=1e-9)


def test_cvar_dominates_var(rng):
    for _ in range(300):
        d = _random_dist(rng)
        spot = rng.uniform(500, 5000)
        p = ContractParams(spot=spot, ops_cost=0.03 * spot, beta=rng.choice([0.9, 0.95, 0.99]))
        G = rng.uniform(0.5, 1.2) * spot
        var, cvar = risk_metrics(d, p, G)
        assert cvar >= var - 1e-9


def test_optimal_quote_monotone_in_risk_budget(rng):
    for _ in range(50):
        d = _random_dist(rng)
        spot = rng.uniform(500, 5000)
        prev = -np.inf
        for b in np.linspace(0.0, 1.0, 41):
            r = optimize_quote(d, ContractParams(spot=spot, ops_cost=0.03 * spot, risk_budget=b * spot))
            assert prev - 1e-9 <= r.G
            if r.feasible:
                assert r.cvar <= b * spot + 1e-6  # constraint honoured
            prev = r.G


def test_quote_is_constrained_optimum(rng):
    d = _random_dist(rng, scale=0.12)
    spot = 2000.0
    p = ContractParams(spot=spot, ops_cost=60.0, risk_budget=300.0)
    r = optimize_quote(d, p)
    grid = np.linspace(0.3 * spot, r.G_max, 20_000)
    from agri_hedge.pricing.cvar_pricer import acceptance_prob

    obj = acceptance_prob(grid, spot, p.kappa, p.lambda_res) * (r.expected_price * (1 - p.spoilage) - grid - p.ops_cost)
    assert r.objective >= obj.max() - 1e-3 * spot


def test_infeasible_budget_declines_with_safety_cap(rng):
    d = ReturnDistribution.from_grid(np.array([-0.9, -0.7, -0.4, -0.2, 0.0, 0.1]))  # crash-prone
    r = optimize_quote(d, ContractParams(spot=1000.0, ops_cost=30.0, risk_budget=0.0))
    assert not r.feasible and r.decision == "decline"
    assert r.G >= 0.0


def test_quote_latency_under_5ms(rng):
    import time

    dists = [_random_dist(rng) for _ in range(500)]
    t0 = time.perf_counter()
    for d in dists:
        optimize_quote(d, ContractParams(spot=1500.0, ops_cost=45.0, risk_budget=300.0))
    per_quote_ms = 1e3 * (time.perf_counter() - t0) / len(dists)
    assert per_quote_ms < 5.0, per_quote_ms


# ------------------------------------------------------------------ LightGBM quantiles
def test_lgbm_quantiles_sorted_and_calibrated(rng):
    import pandas as pd

    from agri_hedge.models.lgbm_quantile import LGBMQuantileModel

    n = 4000
    X = pd.DataFrame({"x": rng.uniform(-2, 2, n), "commodity_code": rng.integers(0, 3, n).astype(float)})
    y = 0.5 * X["x"].to_numpy() + rng.normal(0, 0.3 + 0.2 * np.abs(X["x"].to_numpy()))
    m = LGBMQuantileModel(n_estimators=150).fit(X.iloc[:3000], y[:3000])
    q = m.predict(X.iloc[3000:])
    assert np.all(np.diff(q, axis=1) >= 0)
    emp = (y[3000:, None] <= q).mean(axis=0)
    np.testing.assert_allclose(emp, QUANTILES, atol=0.06)
