"""Conformal calibration: static split CQR, tau-Delayed ACI (tau-DACI) and scoring rules.

tau-DACI handles the fact that a tau-day contract quoted on day s is only settled on s+tau.
The stream is split into tau interleaved phases (theta = t mod tau); the contract that settles on
day t was quoted on t-tau, which has the same phase, so each phase runs a standard ACI recursion
with one-step feedback. See docs/MATH_SPEC.md section 4.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

ALPHA_MIN, ALPHA_MAX = 0.005, 0.50
SCALE_MIN, SCALE_MAX = 0.1, 10.0


# --------------------------------------------------------------------------- scoring rules
def pinball_loss(y: np.ndarray, q_pred: np.ndarray, quantiles: tuple[float, ...]) -> float:
    """Average pinball loss over samples and quantile levels (NaN labels ignored)."""
    y = np.asarray(y, dtype="float64")
    ok = np.isfinite(y)
    err = y[ok, None] - np.asarray(q_pred)[ok]
    q = np.asarray(quantiles)[None, :]
    return float(np.maximum(q * err, (q - 1.0) * err).mean())


def winkler_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> np.ndarray:
    y, lower, upper = (np.asarray(a, dtype="float64") for a in (y, lower, upper))
    return (upper - lower) + (2.0 / alpha) * np.maximum(lower - y, 0.0) + (2.0 / alpha) * np.maximum(y - upper, 0.0)


def coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y = np.asarray(y, dtype="float64")
    ok = np.isfinite(y)
    return float(((y[ok] >= lower[ok]) & (y[ok] <= upper[ok])).mean())


def _conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Finite-sample-corrected empirical quantile (``ceil((n+1) level)/n``, 'higher')."""
    n = len(scores)
    if n == 0:
        return 0.0
    adj = min(1.0, math.ceil((n + 1) * level) / n)
    return float(np.quantile(scores, adj, method="higher"))


# --------------------------------------------------------------------------- grid rescaling
def rescale_grid(q: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                 lo_idx: int, hi_idx: int, med_idx: int) -> np.ndarray:
    """Stretch each quantile row about its median so knots lo/hi land on the calibrated L/U.

    Positive per-side scale factors keep every row monotone.
    """
    q = np.atleast_2d(np.asarray(q, dtype="float64"))
    lower, upper = np.atleast_1d(lower), np.atleast_1d(upper)
    med = q[:, med_idx]
    d_lo = np.maximum(med - q[:, lo_idx], 1e-9)
    d_hi = np.maximum(q[:, hi_idx] - med, 1e-9)
    s_lo = np.clip((med - lower) / d_lo, SCALE_MIN, SCALE_MAX)
    s_hi = np.clip((upper - med) / d_hi, SCALE_MIN, SCALE_MAX)
    out = q.copy()
    out[:, :med_idx] = med[:, None] - s_lo[:, None] * (med[:, None] - q[:, :med_idx])
    out[:, med_idx + 1 :] = med[:, None] + s_hi[:, None] * (q[:, med_idx + 1 :] - med[:, None])
    return out


# --------------------------------------------------------------------------- static split CP
@dataclass
class SplitConformal:
    """Conformalized quantile regression with asymmetric signed scores, frozen after fit."""

    alpha: float = 0.20
    delta_low: float = 0.0
    delta_high: float = 0.0
    n_cal: int = 0

    def fit(self, q_lo: np.ndarray, q_hi: np.ndarray, y: np.ndarray) -> SplitConformal:
        y = np.asarray(y, dtype="float64")
        ok = np.isfinite(y)
        s_low = np.asarray(q_lo)[ok] - y[ok]
        s_high = y[ok] - np.asarray(q_hi)[ok]
        level = 1.0 - self.alpha / 2.0
        self.delta_low = _conformal_quantile(s_low, level)
        self.delta_high = _conformal_quantile(s_high, level)
        self.n_cal = int(ok.sum())
        return self

    def predict(self, q_lo: np.ndarray, q_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(q_lo) - self.delta_low, np.asarray(q_hi) + self.delta_high


# --------------------------------------------------------------------------- tau-DACI
@dataclass
class _Pending:
    q_lo: float
    q_hi: float
    lower: float
    upper: float


@dataclass
class TauDACI:
    """Online tau-delayed adaptive conformal inference for one (series, horizon).

    Usage per day t (strictly in this order)::

        daci.settle(t - tau, y[t - tau], today=t)   # if that outcome exists
        L, U, a = daci.quote(t, q_lo[t], q_hi[t])
    """

    tau: int
    alpha: float = 0.20
    gamma: float = 0.03
    window: int = 60
    alpha_min: float = ALPHA_MIN
    alpha_max: float = ALPHA_MAX
    alphas: list[float] = field(default_factory=list)
    win_low: list[deque] = field(default_factory=list)
    win_high: list[deque] = field(default_factory=list)
    pending: dict[int, _Pending] = field(default_factory=dict)
    today: int = -(10**9)

    def __post_init__(self) -> None:
        if not self.alphas:
            self.alphas = [self.alpha] * self.tau
        if not self.win_low:
            self.win_low = [deque(maxlen=self.window) for _ in range(self.tau)]
            self.win_high = [deque(maxlen=self.window) for _ in range(self.tau)]

    def warm_start(self, s_low: np.ndarray, s_high: np.ndarray) -> None:
        """Seed every phase window with (past, already-settled) calibration scores."""
        for th in range(self.tau):
            for a, b in zip(s_low[th :: self.tau][-self.window :], s_high[th :: self.tau][-self.window :], strict=True):
                if np.isfinite(a) and np.isfinite(b):
                    self.win_low[th].append(float(a))
                    self.win_high[th].append(float(b))

    def settle(self, t_quote: int, y: float, today: int) -> None:
        """Feed back the realised outcome of the contract quoted on ``t_quote``."""
        if t_quote + self.tau > today:
            raise ValueError(f"look-ahead: contract {t_quote} (tau={self.tau}) not settled on day {today}")
        self.today = max(self.today, today)
        p = self.pending.pop(t_quote, None)
        if p is None or not np.isfinite(y):
            return
        th = t_quote % self.tau
        self.win_low[th].append(p.q_lo - y)
        self.win_high[th].append(y - p.q_hi)
        err = float(not (p.lower <= y <= p.upper))
        self.alphas[th] = float(np.clip(self.alphas[th] + self.gamma * (self.alpha - err),
                                        self.alpha_min, self.alpha_max))

    def deltas(self, t: int) -> tuple[float, float, float]:
        th = t % self.tau
        a = self.alphas[th]
        level = 1.0 - a / 2.0
        d_lo = _conformal_quantile(np.fromiter(self.win_low[th], float), level)
        d_hi = _conformal_quantile(np.fromiter(self.win_high[th], float), level)
        return d_lo, d_hi, a

    def quote(self, t: int, q_lo: float, q_hi: float, record: bool = True) -> tuple[float, float, float]:
        self.today = max(self.today, t)
        d_lo, d_hi, a = self.deltas(t)
        lower, upper = q_lo - d_lo, q_hi + d_hi
        if lower > upper:  # degenerate crossing after negative shifts: collapse to midpoint
            lower = upper = 0.5 * (lower + upper)
        if record:
            self.pending[t] = _Pending(q_lo, q_hi, lower, upper)
        return lower, upper, a

    # ------------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {
            "tau": self.tau, "alpha": self.alpha, "gamma": self.gamma, "window": self.window,
            "alphas": list(self.alphas),
            "win_low": [list(d) for d in self.win_low],
            "win_high": [list(d) for d in self.win_high],
            "today": self.today,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TauDACI:
        obj = cls(tau=d["tau"], alpha=d["alpha"], gamma=d["gamma"], window=d["window"],
                  alphas=list(d["alphas"]))
        obj.win_low = [deque(w, maxlen=obj.window) for w in d["win_low"]]
        obj.win_high = [deque(w, maxlen=obj.window) for w in d["win_high"]]
        obj.today = d["today"]
        return obj


def run_daci(q_lo: np.ndarray, q_hi: np.ndarray, y: np.ndarray, tau: int, alpha: float = 0.20,
             gamma: float = 0.03, window: int = 60, warm: tuple[np.ndarray, np.ndarray] | None = None,
             return_state: bool = False):
    """Batch driver over a daily-indexed stream; position i is day i.

    y[i] is the label of the contract quoted on day i; it is fed back on day i+tau only.
    Returns (lower, upper, alpha_used[, final TauDACI]).
    """
    q_lo, q_hi, y = (np.asarray(a, dtype="float64") for a in (q_lo, q_hi, y))
    n = len(q_lo)
    daci = TauDACI(tau=tau, alpha=alpha, gamma=gamma, window=window)
    if warm is not None:
        daci.warm_start(*warm)
    lower, upper, a_used = np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        s = t - tau
        if s >= 0:
            daci.settle(s, y[s], today=t)
        if np.isfinite(q_lo[t]) and np.isfinite(q_hi[t]):
            lower[t], upper[t], a_used[t] = daci.quote(t, q_lo[t], q_hi[t])
        else:
            lower[t] = upper[t] = a_used[t] = np.nan
    if return_state:
        return lower, upper, a_used, daci
    return lower, upper, a_used
