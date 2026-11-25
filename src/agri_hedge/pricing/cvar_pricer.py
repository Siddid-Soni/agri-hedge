"""Continuous predictive distribution + CVaR-constrained guaranteed-buyout optimizer.

See docs/MATH_SPEC.md sections 5-6. All moments of Y = P_{t+tau}/P_t are closed-form under the
piecewise-linear / exponential-tail quantile function, so VaR and CVaR are exact (no sampling).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from agri_hedge.config import QUANTILES

B_HI_MAX = 0.5
B_MIN = 1e-4
G_FLOOR_FRAC = 0.30
G_CAP_FRAC = 1.50


@dataclass(frozen=True)
class ReturnDistribution:
    """Quantile function of the log-return y built from a monotone quantile grid."""

    levels: tuple[float, ...]
    q: tuple[float, ...]

    @classmethod
    def from_grid(cls, q: np.ndarray, levels: tuple[float, ...] = QUANTILES) -> ReturnDistribution:
        q = np.maximum.accumulate(np.asarray(q, dtype="float64"))  # defensive monotonicity
        return cls(tuple(float(x) for x in levels), tuple(float(x) for x in q))

    # tail scales -----------------------------------------------------------
    @property
    def b_lo(self) -> float:
        k, q = self.levels, self.q
        return max((q[1] - q[0]) / math.log(k[1] / k[0]), B_MIN)

    @property
    def b_hi(self) -> float:
        k, q = self.levels, self.q
        b = (q[-1] - q[-2]) / math.log((1 - k[-2]) / (1 - k[-1]))
        return min(max(b, B_MIN), B_HI_MAX)

    # quantile function / cdf -------------------------------------------------
    def ppf(self, u: np.ndarray | float) -> np.ndarray:
        u = np.asarray(u, dtype="float64")
        k, q = np.array(self.levels), np.array(self.q)
        out = np.interp(u, k, q)
        lo, hi = u < k[0], u > k[-1]
        out = np.where(lo, q[0] + self.b_lo * np.log(np.maximum(u, 1e-300) / k[0]), out)
        out = np.where(hi, q[-1] - self.b_hi * np.log(np.maximum(1 - u, 1e-300) / (1 - k[-1])), out)
        return out

    def cdf(self, y: np.ndarray | float) -> np.ndarray:
        y = np.asarray(y, dtype="float64")
        k, q = np.array(self.levels), np.array(self.q)
        # strictly increasing copy for interpolation (ties -> tiny epsilon steps)
        qs = q + np.arange(len(q)) * 1e-12
        out = np.interp(y, qs, k)
        out = np.where(y < q[0], k[0] * np.exp((y - q[0]) / self.b_lo), out)
        out = np.where(y > q[-1], 1 - (1 - k[-1]) * np.exp(-(y - q[-1]) / self.b_hi), out)
        return out

    # exact integrals -----------------------------------------------------------
    def int_exp(self, a: float) -> float:
        """Exact  int_0^a exp(Q(u)) du."""
        k, q = self.levels, self.q
        a = min(max(a, 0.0), 1.0)
        total = 0.0
        b = self.b_lo
        a1 = min(a, k[0])
        if a1 > 0:
            total += math.exp(q[0]) * k[0] / (1 + b) * (a1 / k[0]) ** (1 + b)
        for i in range(len(k) - 1):
            lo, hi = k[i], min(k[i + 1], a)
            if hi <= lo:
                break
            h = hi - lo
            s = (q[i + 1] - q[i]) / (k[i + 1] - k[i])
            x = s * h
            factor = h if abs(x) < 1e-12 else math.expm1(x) / s
            total += math.exp(q[i]) * factor
        if a > k[-1]:
            bh = self.b_hi
            c = 1 - k[-1]
            total += math.exp(q[-1]) * c**bh * (c ** (1 - bh) - (1 - a) ** (1 - bh)) / (1 - bh)
        return total

    def mean_gross_return(self) -> float:
        """E[Y] = E[exp(y)]."""
        return self.int_exp(1.0)

    def lower_tail_mean_gross_return(self, beta: float) -> float:
        """E[Y | Y <= Q_Y(1-beta)]  (the left tail that drives buyer losses)."""
        a = 1 - beta
        return self.int_exp(a) / a


@dataclass
class ContractParams:
    spot: float
    spoilage: float = 0.08
    ops_cost: float = 0.0  # absolute, per unit
    risk_budget: float = float("inf")  # absolute B_risk per unit
    kappa: float = 25.0
    lambda_res: float = 0.85
    beta: float = 0.95


@dataclass
class QuoteResult:
    G: float
    decision: str  # "quote" | "decline"
    feasible: bool
    p_accept: float
    expected_profit: float  # E[Pi(G)] per accepted unit
    objective: float  # p_accept * E[Pi]
    var: float  # VaR_beta(-Pi)
    cvar: float  # CVaR_beta(-Pi)
    G_unconstrained: float
    G_max: float
    expected_price: float
    solve_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def acceptance_prob(G: np.ndarray | float, spot: float | np.ndarray, kappa: float, lambda_res: float):
    z = kappa * (np.asarray(G) - lambda_res * np.asarray(spot)) / np.asarray(spot)
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # numerically stable logistic


@dataclass(frozen=True)
class QuoteSurface:
    """B-independent pieces of the problem, so G*(B) = clip(G_unc, floor, G_max0 + B)."""

    G_unc: float
    G_max0: float  # G_max(B) - B
    floor: float
    a_mean: float  # (1-c_spoil) P_t E[Y]
    a_tail: float  # (1-c_spoil) P_t E[Y | tail]
    a_var: float  # (1-c_spoil) P_t Q_Y(1-beta)


def solve_surface(dist: ReturnDistribution, p: ContractParams) -> QuoteSurface:
    a = (1.0 - p.spoilage) * p.spot
    a_mean = a * dist.mean_gross_return()
    a_tail = a * dist.lower_tail_mean_gross_return(p.beta)
    a_var = a * math.exp(float(dist.ppf(1.0 - p.beta)))
    floor, cap = G_FLOOR_FRAC * p.spot, G_CAP_FRAC * p.spot
    k_s = p.kappa / p.spot
    shift = p.lambda_res * p.spot

    def neg_obj(G: float) -> float:
        pa = 0.5 * (1.0 + math.tanh(0.5 * k_s * (G - shift)))
        return -pa * (a_mean - G - p.ops_cost)

    res = minimize_scalar(neg_obj, bounds=(floor, cap), method="bounded",
                          options={"xatol": 1e-6 * p.spot})
    G_unc = float(res.x)
    G_max0 = a_tail - p.ops_cost  # CVaR(-Pi(G)) = G + c_ops - a_tail <= B
    return QuoteSurface(G_unc, G_max0, floor, a_mean, a_tail, a_var)


def quote_from_surface(s: QuoteSurface, p: ContractParams) -> tuple[float, bool, str]:
    G_max = s.G_max0 + p.risk_budget
    if G_max < s.floor:
        return max(G_max, 0.0), False, "decline"
    G = min(max(s.G_unc, s.floor), G_max)
    decision = "quote" if s.a_mean - G - p.ops_cost > 0 else "decline"
    return G, True, decision


def optimize_quote(dist: ReturnDistribution, p: ContractParams) -> QuoteResult:
    t0 = time.perf_counter()
    s = solve_surface(dist, p)
    G, feasible, decision = quote_from_surface(s, p)
    pa = float(acceptance_prob(G, p.spot, p.kappa, p.lambda_res))
    exp_profit = s.a_mean - G - p.ops_cost
    return QuoteResult(
        G=G, decision=decision, feasible=feasible, p_accept=pa, expected_profit=exp_profit,
        objective=pa * exp_profit, var=G + p.ops_cost - s.a_var, cvar=G + p.ops_cost - s.a_tail,
        G_unconstrained=s.G_unc, G_max=s.G_max0 + p.risk_budget,
        expected_price=s.a_mean / (1.0 - p.spoilage), solve_ms=1e3 * (time.perf_counter() - t0),
    )


def risk_metrics(dist: ReturnDistribution, p: ContractParams, G: float) -> tuple[float, float]:
    """(VaR_beta, CVaR_beta) of the per-unit loss -Pi(G)."""
    a = (1.0 - p.spoilage) * p.spot
    var = G + p.ops_cost - a * math.exp(float(dist.ppf(1.0 - p.beta)))
    cvar = G + p.ops_cost - a * dist.lower_tail_mean_gross_return(p.beta)
    return var, cvar
