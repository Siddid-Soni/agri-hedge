# agri-hedge — Mathematical Specification

This document is the contract between the maths and the code. Every symbol below maps to a
function in `src/agri_hedge/`.

## 0. Information set and timing

Day $t$ closes with the modal wholesale price $P_t$ and the day's weather. A quote issued at
the close of day $t$ may use $\mathcal{F}_t = \sigma(P_{\le t}, W_{\le t}, \text{settled outcomes})$
only. A contract of horizon $\tau$ quoted on day $s$ settles on day $s+\tau$, so on day $t$ the
set of *settled* outcomes is $\{y_{s,\tau} : s \le t - \tau\}$.

Missing market days are never back-filled. Prices are forward-filled (past → future), a mask
records true prints, and settlement uses the last available print on or before maturity.

## 1. Target

$$y_{t,\tau} = \log\frac{P_{t+\tau}}{P_t}, \qquad \hat P_{t+\tau} = P_t \exp(\hat y_{t,\tau}), \qquad \tau\in\{3,7,14\}.$$

*Code:* `data/features.py::make_targets`.

## 2. Causal features (`data/features.py`)

| group | definition at day $t$ |
|---|---|
| price lags | $\log P_t - \log P_{t-l}$, $l \in \{1,2,3,7,14,28\}$ |
| volatility | trailing std of daily log-returns over 7/14/30 d; ratio 7d/30d |
| mean reversion | $\log P_t - \overline{\log P}_{[t-89,t]}$ and the 365-d analogue |
| data quality | observed-fraction over 7 d, days since last real print |
| seasonality | $\sin, \cos(2\pi k\,\mathrm{doy}/365.25)$, $k=1,2,3$ |
| weather | $R^{(w)}_t=\sum_{i=0}^{w-1}\text{rain}_{t-i}$, $\bar T^{(w)}_t$ for $w\in\{7,14,30\}$; $z_t = (x_t-\mu_{\le t})/\sigma_{\le t}$ with **expanding past-only** moments (min 365 obs); 14-d soil-moisture, VPD, ET0 anomalies |

**Leakage invariant (tested bit-for-bit):** for every $t$ and any perturbation of prices or
weather on days $> t$, the feature vector at $t$ is unchanged at the IEEE-754 byte level.

## 3. Multi-quantile models

Quantile grid $K=\{0.05,0.10,0.25,0.50,0.75,0.90\}$. The grid is deliberately left-heavy: a
buyer of produce under a guaranteed price loses money when $P_{t+\tau}$ is *low*, so the
lower tail is what prices the risk.

Pinball loss:
$$\mathcal{L}_{\text{pinball}} = \frac{1}{|K|}\sum_{q\in K}\max\big(q(y-\hat y_q),\,(q-1)(y-\hat y_q)\big),
\qquad \frac{\partial \mathcal L}{\partial \hat y_q} = \frac{1}{|K|}\big(\mathbb 1\{y<\hat y_q\}-q\big).$$

* **LightGBM baseline** (`models/lgbm_quantile.py`): one booster per $q$ with
  `objective="quantile"`; crossing repaired by sorting; plus an `objective="regression"` (MSE)
  point model used by the `mse_fixed_margin` strategy. Pooled across commodities with a
  categorical commodity code.
* **Dilated causal TCN** (`models/tcn_quantile.py`): residual blocks of `Conv1d` with kernel 3,
  dilations $1,2,4,8,16$ (receptive field 63 ≥ input window 56), causal left-padding
  $(k-1)d$ so output $h_t$ depends on inputs $\le t$ only. Non-crossing head with median index
  $m$ (=0.50):
  $$\hat q_{0.50}=z_0,\quad \hat q_{k+1}=\hat q_{k}+\operatorname{softplus}(z^{+}_{k})\ (k\ge m),\quad
  \hat q_{k-1}=\hat q_{k}-\operatorname{softplus}(z^{-}_{k})\ (k\le m),$$
  hence $\hat q_{k_1}\le\hat q_{k_2}$ for $k_1<k_2$ algebraically, for every input.
* **Ensemble:** the deployed quantile vector is the mean of the (sorted) LightGBM and TCN
  quantile vectors — a convex combination of monotone vectors is monotone.

## 4. Conformal calibration (`models/conformal.py`)

The prediction interval uses the grid knots $\hat l=\hat q^{(\alpha/2)}$, $\hat u=\hat q^{(1-\alpha/2)}$
with $\alpha=0.20$ (i.e. $q_{0.10}, q_{0.90}$ — both on the grid; target coverage 80%).

**Signed (CQR) conformity scores** of a settled contract quoted at $s$:
$$S^{\text{low}}_s=\hat q^{(\alpha/2)}_{s,\tau}-y_{s,\tau},\qquad S^{\text{high}}_s=y_{s,\tau}-\hat q^{(1-\alpha/2)}_{s,\tau}.$$

**Static split CP** (baseline): on a held-out calibration window of size $n$,
$\delta^{\cdot}=\text{Quantile}_{\lceil (n+1)(1-\alpha/2)\rceil/n}(S^{\cdot})$, and
$[L,U]=[\hat l-\delta^{\text{low}},\ \hat u+\delta^{\text{high}}]$ frozen until the next refit.

**τ-Delayed Adaptive Conformal Inference (τ-DACI).** The contract stream is split into
$\tau$ interleaved phases $\theta=t \bmod \tau$. The contract quoted on day $t-\tau$ shares
phase $\theta$ with day $t$, so within each phase the feedback delay is exactly one step and
the classic ACI recursion applies. On day $t$:

1. **Settle** contract $s=t-\tau$ (the only newly-known outcome): push $S^{\text{low}}_s,S^{\text{high}}_s$
   into the phase-$\theta$ rolling windows (length $R=60$) and observe
   $e=\mathbb 1\{y_{s,\tau}\notin[L_s,U_s]\}$ for the *calibrated* interval actually issued at $s$.
2. **Update** $\alpha^{(\theta)}_{m+1}=\operatorname{clip}\big(\alpha^{(\theta)}_m+\gamma(\alpha-e_m),\,0.005,\,0.50\big)$.
3. **Quote**
   $\delta^{\text{low}}_t=Q_{1-\alpha^{(\theta)}/2}(\mathcal W^{\text{low}}_\theta)$,
   $\delta^{\text{high}}_t=Q_{1-\alpha^{(\theta)}/2}(\mathcal W^{\text{high}}_\theta)$,
   $L_t=\hat l_t-\delta^{\text{low}}_t$, $U_t=\hat u_t+\delta^{\text{high}}_t$.

Step 3 uses only outcomes with $s\le t-\tau$; this is enforced by construction (outcomes are
accepted only via `settle()` and only for contracts that have matured) and by a test that
mutates every outcome after $t-\tau$ and checks bit-identical $(L_t,U_t)$.

**Distribution rescaling.** The full quantile grid is stretched about the median so that the
calibrated knots land on $L_t,U_t$:
$$\tilde q_k=\hat q_{0.5}-s_{\text{low}}(\hat q_{0.5}-\hat q_k)\ (k<0.5),\qquad
\tilde q_k=\hat q_{0.5}+s_{\text{high}}(\hat q_k-\hat q_{0.5})\ (k>0.5),$$
$s_{\text{low}}=\frac{\hat q_{0.5}-L_t}{\hat q_{0.5}-\hat l_t}$, $s_{\text{high}}=\frac{U_t-\hat q_{0.5}}{\hat u_t-\hat q_{0.5}}$,
clipped to $[0.1, 10]$. Positive scaling preserves monotonicity; when shocks raise residuals,
$\alpha^{(\theta)}$ falls, $\delta$ rises and the whole return distribution widens
proportionally.

**Winkler interval score:** $IS_\alpha(L,U;y)=(U-L)+\tfrac{2}{\alpha}(L-y)\mathbb 1\{y<L\}+\tfrac{2}{\alpha}(y-U)\mathbb 1\{y>U\}$.

## 5. Continuous predictive distribution (`pricing/cvar_pricer.py`)

Given calibrated knots $(k_i, \tilde q_i)$ the quantile function $Q(u)$ of $y$ is

* linear between adjacent knots on $[k_1, k_6]=[0.05, 0.90]$;
* lower exponential tail $u<k_1$: $Q(u)=\tilde q_1+b_\ell\log(u/k_1)$, $b_\ell=\frac{\tilde q_2-\tilde q_1}{\log(k_2/k_1)}$;
* upper exponential tail $u>k_6$: $Q(u)=\tilde q_6-b_h\log\frac{1-u}{1-k_6}$, $b_h=\frac{\tilde q_6-\tilde q_5}{\log\frac{1-k_5}{1-k_6}}$, $b_h<1$.

The tail scales match the slope of the adjacent linear piece in log-probability, so the CDF is
continuous. Because $Y=e^{y}$, every needed moment has a closed form:
$\int_0^{a}e^{Q(u)}du$ is a sum of $\int e^{c_0+c_1u}du$ terms on linear pieces,
$e^{\tilde q_1}\frac{k_1}{1+b_\ell}(a/k_1)^{1+b_\ell}$ in the lower tail, and
$e^{\tilde q_6}\frac{1-k_6}{1-b_h}$ for the full upper tail.

## 6. CVaR-constrained buyout quote

Per-unit settlement P&L of guarantee $G$:
$\Pi(G)=(1-c_{\text{spoil}})P_{t+\tau}-G-c_{\text{ops}}$, so with $Y=P_{t+\tau}/P_t$ and $a=(1-c_{\text{spoil}})P_t$:

$$\mathbb E[\Pi(G)]=a\,\mathbb E[Y]-G-c_{\text{ops}},\qquad
\text{VaR}_\beta(-\Pi)=G+c_{\text{ops}}-a\,Q_Y(1-\beta),$$
$$\text{CVaR}_\beta(-\Pi)=G+c_{\text{ops}}-\frac{a}{1-\beta}\int_0^{1-\beta}e^{Q(u)}du \;\ge\; \text{VaR}_\beta(-\Pi).$$

CVaR is translation-equivariant, so the risk constraint is an exact upper bound
$G\le G_{\max}(B)=B_{\text{risk}}-c_{\text{ops}}+\frac{a}{1-\beta}\int_0^{1-\beta}e^{Q(u)}du$.

Acceptance: $p(G)=\sigma\big(\kappa\,(G-\lambda_{\text{res}}P_t)/P_t\big)$. The objective
$f(G)=p(G)\,\mathbb E[\Pi(G)]$ is log-concave on $\{G<a\mathbb E[Y]-c_{\text{ops}}\}$
(sum of the concave $\log\sigma$ and $\log$ of an affine function), hence unimodal, so

$$G^*=\operatorname{clip}\big(G_{\text{unc}},\,G_{\text{floor}},\,G_{\max}(B)\big),\qquad
G_{\text{unc}}=\arg\max_{G\in[G_{\text{floor}},G_{\text{cap}}]} f(G)$$

solved by `scipy.optimize.minimize_scalar(method="bounded")`. This makes $G^*$ exactly
non-decreasing in $B_{\text{risk}}$. If $G_{\max}(B)<G_{\text{floor}}$ no quote satisfies the
budget: the engine **declines** to trade and reports the safety-capped indicative bid
$\max(G_{\max},0)$.

## 7. Walk-forward backtest (`pricing/simulator.py`)

* Models are refit every 182 days on samples whose labels had **settled before the refit
  date** ($s+\tau<T_{\text{refit}}$); the most recent 180 settled days are held out as the
  split-CP calibration window. No model ever sees data from its own deployment period.
* τ-DACI runs online over the whole out-of-sample stream (calibration windows included,
  since those forecasts are also out-of-sample), separately per (commodity, τ).
* Accounting uses expected volume: each quote contributes $p(G_t)\cdot\Pi_t(G_t)$ to P&L
  (deterministic; no Bernoulli noise). Realized tail loss is the acceptance-weighted
  expected shortfall at 95% of per-unit loss $-\Pi_t/P_t$.

Strategies: `naive_spot_discount` ($G=0.90P_t$); `mse_fixed_margin`
($G=(1-c_{\text{spoil}})\hat P^{\text{MSE}}_{t+\tau}(1-m)-c_{\text{ops}}$); `static_quantile_cvar`
(ensemble quantiles + split CP + CVaR optimizer); `daci_cvar` (ensemble quantiles + τ-DACI +
CVaR optimizer).
