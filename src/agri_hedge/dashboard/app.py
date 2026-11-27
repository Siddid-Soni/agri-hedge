"""Risk Desk: interactive Streamlit + Plotly front-end for the agri-hedge API.

Run:  streamlit run src/agri_hedge/dashboard/app.py
Talks to ``API_URL`` (default http://localhost:8000); if that is unreachable it serves the same
FastAPI app in-process, so the dashboard also works standalone after running the pipeline.
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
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
BASE, SHOCK, INK2 = "#257de0", "#ec4647", "#666666"

st.set_page_config(page_title="agri-hedge Risk Desk", layout="wide")


# ----------------------------------------------------------------------------- API client
class Api:
    def __init__(self) -> None:
        self.mode = "http"
        try:
            requests.get(f"{API_URL}/health", timeout=2).raise_for_status()
        except requests.RequestException:
            from fastapi.testclient import TestClient

            from agri_hedge.api.main import create_app

            self.mode = "in-process"
            self._client = TestClient(create_app())

    def _call(self, method: str, path: str, **kw):
        if self.mode == "http":
            r = requests.request(method, f"{API_URL}{path}", timeout=30, **kw)
        else:
            r = self._client.request(method, path, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:300]}")
        return r.json()

    def get(self, path: str, **params):
        return self._call("GET", path, params=params)

    def post(self, path: str, payload: dict):
        return self._call("POST", path, json=payload)


@st.cache_resource
def api() -> Api:
    return Api()


@st.cache_data(ttl=600)
def backtest(commodity: str, tau: int) -> dict:
    return api().get("/backtest", commodity=commodity, tau=tau)


@st.cache_data(ttl=60)
def default_spot(commodity: str, tau: int) -> float:
    return api().post("/quote", {"commodity": commodity, "tau": tau, "persist": False})["spot_price"]


def _layout(fig: go.Figure, height: int = 380, **kw) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="x unified", **kw)
    return fig


# ----------------------------------------------------------------------------- header
try:
    health = api().get("/health")
except Exception as err:  # pragma: no cover - UI path
    st.error(f"API unavailable: {err}")
    st.stop()

st.title("agri-hedge · Risk Desk")
src = health.get("data_source") or "unknown"
st.caption(
    f"Model as-of **{health.get('as_of')}** · price data: **{src}** · API: {api().mode} · "
    f"status: {health['status']}"
)
if src == "synthetic_fallback":
    st.info("Prices are the synthetic regime-switching fallback driven by real ERA5 weather. "
            "Drop an Agmarknet CSV at data/raw/prices.csv and rerun scripts/run_pipeline.py for real data.")
if not health.get("model_loaded"):
    st.warning(health.get("detail") or "No model bundle; run scripts/run_pipeline.py")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Live quote & weather-shock stress test", "Walk-forward P&L & drawdown",
                            "τ-DACI diagnostics & Pareto frontier"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    commodity = c1.selectbox("Commodity", ["Tomato", "Onion", "Potato"])
    tau = c2.selectbox("Horizon τ (days)", [3, 7, 14], index=1)
    spot = c3.number_input("Spot modal price (Rs/quintal)", min_value=1.0,
                           value=float(round(default_spot(commodity, tau))), step=50.0)
    calibration = c4.radio("Calibration", ["daci", "static"], horizontal=True,
                           format_func=lambda x: "τ-DACI" if x == "daci" else "Static split CP")
    s1, s2, s3, s4 = st.columns(4)
    spoil = s1.slider("Spoilage rate", 0.0, 0.30, 0.08, 0.01)
    budget_frac = s2.slider("Risk budget B_risk (% of spot)", 0, 100, 25, 1)
    rain = s3.slider("14-day rainfall shock (%)", -80, 400, 150, 10)
    heat = s4.slider("7-day heatwave (°C)", -3.0, 8.0, 4.0, 0.5)

    payload = {"commodity": commodity, "tau": tau, "spot_price": spot, "spoilage_rate": spoil,
               "risk_budget": spot * budget_frac / 100, "calibration": calibration, "persist": False,
               "shock": {"rain_pct": rain, "heat_c": heat}}
    res = api().post("/stress-test", payload)
    b, s, d = res["baseline"], res["shocked"], res["delta"]

    m = st.columns(5)
    m[0].metric("Guaranteed price G* (baseline)", f"₹{b['guaranteed_price']:,.0f}",
                help=f"decision: {b['decision']}")
    m[1].metric("G* under shock", f"₹{s['guaranteed_price']:,.0f}", f"{d['guaranteed_price']:+,.0f}")
    m[2].metric("Acceptance p(G*)", f"{s['acceptance_prob']:.0%}", f"{100 * d['acceptance_prob']:+.1f} pp")
    m[3].metric("CVaR₉₅ of loss", f"₹{s['cvar_95']:,.0f}", f"{d['cvar_95']:+,.0f}", delta_color="inverse")
    m[4].metric("Interval width", f"₹{s['interval']['upper'] - s['interval']['lower']:,.0f}",
                f"{d['interval_width_pct']:+.1f}%", delta_color="inverse")

    fig = go.Figure()
    for q, name, color in ((b, "Baseline", BASE), (s, "Weather shock", SHOCK)):
        fig.add_trace(go.Scatter(x=q["distribution"]["price"], y=q["distribution"]["u"], name=f"{name} CDF",
                                 line=dict(color=color, width=2)))
        fig.add_vline(x=q["guaranteed_price"], line=dict(color=color, dash="dash", width=1.5))
        fig.add_vrect(x0=q["interval"]["lower"], x1=q["interval"]["upper"], fillcolor=color, opacity=0.06,
                      line_width=0)
    fig.add_vline(x=spot, line=dict(color=INK2, width=1), annotation_text="spot", annotation_position="top")
    fig.update_xaxes(title=f"Settlement price P(t+{tau}) (Rs/quintal)")
    fig.update_yaxes(title="Cumulative probability", tickformat=".0%")
    st.plotly_chart(_layout(fig, 420, title="Calibrated predictive distribution (dashed = G*, band = 80% interval)"),
                    width="stretch")

    tbl = pd.DataFrame({
        "baseline": [b["guaranteed_price"], b["expected_settlement_price"], b["expected_profit"], b["cvar_95"],
                     b["interval"]["lower"], b["interval"]["upper"], b["interval"]["alpha_t"], b["safety_buffer"]],
        "shocked": [s["guaranteed_price"], s["expected_settlement_price"], s["expected_profit"], s["cvar_95"],
                    s["interval"]["lower"], s["interval"]["upper"], s["interval"]["alpha_t"], s["safety_buffer"]],
    }, index=["G*", "E[P(t+τ)]", "E[profit]/unit", "CVaR₉₅", "PI lower", "PI upper", "α_t", "safety buffer"])
    tbl["Δ"] = tbl["shocked"] - tbl["baseline"]
    st.dataframe(tbl.style.format("{:,.3f}"), width="stretch")
    if st.button("Log baseline quote to audit table"):
        logged = api().post("/quote", {k: v for k, v in payload.items() if k != "shock"} | {"persist": True})
        st.success(f"Logged audit id {logged['audit_id']}")
    with st.expander("Recent audit log"):
        st.dataframe(pd.DataFrame(api().get("/quotes", limit=25)), width="stretch")

# ----------------------------------------------------------------------------- tab 2
with tab2:
    bt = backtest("Tomato", 7)
    meta = bt["meta"]
    st.caption(f"Walk-forward test {meta.get('test_start')} → {meta.get('test_end')} · "
               f"{meta.get('refits_per_horizon')} refits per horizon · quantile model: {meta.get('quantile_model')} · "
               f"data: {meta.get('data_source')}")
    chosen = st.multiselect("Strategies", list(LABELS), default=list(LABELS), format_func=LABELS.get)
    pnl = bt["timeseries"]["pnl"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06,
                        subplot_titles=("Cumulative expected P&L (Rs)", "Drawdown (Rs)"))
    for sname in chosen:
        fig.add_trace(go.Scatter(x=pnl["dates"], y=pnl[sname]["cum_pnl"], name=LABELS[sname],
                                 line=dict(color=COLORS[sname], width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=pnl["dates"], y=pnl[sname]["drawdown"], name=LABELS[sname], showlegend=False,
                                 line=dict(color=COLORS[sname], width=1.5)), row=2, col=1)
    st.plotly_chart(_layout(fig, 560), width="stretch")
    score = pd.DataFrame(bt["scorecard"]).T.loc[chosen]
    score.index = [LABELS[i] for i in score.index]
    cols = ["acceptance_rate", "total_pnl", "return_on_notional_pct", "loss_rate", "es95_loss_pct_spot",
            "max_drawdown"]
    st.subheader("Scorecard (all commodities × horizons)")
    st.dataframe(score[cols].style.format({"acceptance_rate": "{:.1%}", "total_pnl": "{:,.0f}",
                                           "return_on_notional_pct": "{:.2f}%", "loss_rate": "{:.1%}",
                                           "es95_loss_pct_spot": "{:.2f}%", "max_drawdown": "{:,.0f}"}),
                 width="stretch")
    with st.expander("By horizon"):
        for k, v in bt["scorecard_by_tau"].items():
            df = pd.DataFrame(v).T[cols]
            df.index = [LABELS[i] for i in df.index]
            st.markdown(f"**{k.replace('_', ' = ')} days**")
            st.dataframe(df.round(3), width="stretch")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    a1, a2 = st.columns(2)
    dc = a1.selectbox("Commodity ", ["Tomato", "Onion", "Potato"], key="dc")
    dt = a2.selectbox("Horizon τ ", [3, 7, 14], index=1, key="dt")
    cal = backtest(dc, dt)["timeseries"]["calibration"]
    cov = {k: [None if v < 0 else v for v in vals] for k, vals in cal["rolling_coverage_60"].items()}
    fig = go.Figure()
    fig.add_hline(y=cal["target"], line=dict(color=INK2, dash="dash"),
                  annotation_text=f"target {cal['target']:.0%}")
    fig.add_trace(go.Scatter(x=cal["dates"], y=cov["static"], name="Static split CP",
                             line=dict(color=COLORS["static_quantile_cvar"], width=2)))
    fig.add_trace(go.Scatter(x=cal["dates"], y=cov["daci"], name="τ-DACI", line=dict(color=COLORS["daci_cvar"], width=2)))
    fig.update_yaxes(title="Rolling 60-quote coverage", tickformat=".0%", range=[0.3, 1.02])
    st.plotly_chart(_layout(fig, 330, title="Realised coverage vs target"), width="stretch")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cal["dates"], y=cal["upper_daci"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=cal["dates"], y=cal["lower_daci"], fill="tonexty", name="τ-DACI 80% band",
                             line=dict(width=0), fillcolor="rgba(106,76,226,0.18)"))
    fig.add_trace(go.Scatter(x=cal["dates"], y=cal["upper_static"], name="Static CP band",
                             line=dict(color=COLORS["static_quantile_cvar"], width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=cal["dates"], y=cal["lower_static"], showlegend=False,
                             line=dict(color=COLORS["static_quantile_cvar"], width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=cal["dates"], y=cal["settle"], name=f"Realised P(t+{dt})",
                             line=dict(color="#191919", width=1)))
    fig.update_yaxes(title="Rs/quintal")
    st.plotly_chart(_layout(fig, 380, title="Settlement price vs calibrated interval (plotted at quote date)"),
                    width="stretch")

    fig = go.Figure(go.Scatter(x=cal["dates"], y=cal["alpha_daci"], line=dict(color=COLORS["daci_cvar"], width=1.5),
                               name="α_t"))
    fig.update_yaxes(title="τ-DACI α_t (per-phase)")
    st.plotly_chart(_layout(fig, 240, title="Adaptive miscoverage level (lower ⇒ wider interval)"),
                    width="stretch")

    par = pd.DataFrame(backtest(dc, dt)["pareto"])
    sc = backtest(dc, dt)["scorecard"]
    fig = go.Figure()
    for sname in ("static_quantile_cvar", "daci_cvar"):
        d = par[par.strategy == sname].sort_values("risk_budget_frac")
        fig.add_trace(go.Scatter(x=d["es95_loss_pct_spot"], y=100 * d["acceptance_rate"], mode="lines+markers",
                                 name=LABELS[sname], line=dict(color=COLORS[sname], width=2),
                                 customdata=d["risk_budget_frac"],
                                 hovertemplate="B_risk=%{customdata:.2f}·P<br>ES95=%{x:.2f}%<br>accept=%{y:.1f}%"))
    for sname in ("naive_spot_discount", "mse_fixed_margin"):
        fig.add_trace(go.Scatter(x=[sc[sname]["es95_loss_pct_spot"]], y=[100 * sc[sname]["acceptance_rate"]],
                                 mode="markers", marker=dict(size=12, symbol="diamond", color=COLORS[sname]),
                                 name=LABELS[sname]))
    fig.update_xaxes(title="Realised ES95 of per-unit loss (% of spot)")
    fig.update_yaxes(title="Farmer acceptance (%)")
    _layout(fig, 400, title="Acceptance vs tail-loss frontier (sweep of B_risk)")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
