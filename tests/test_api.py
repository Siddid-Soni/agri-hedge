"""End-to-end API tests on a miniature walk-forward (real code paths, tiny models)."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agri_hedge.api.main import create_app
from agri_hedge.config import HORIZONS, get_settings
from agri_hedge.data.features import build_features, make_targets
from agri_hedge.pricing.engine import QuoteEngine, make_bundle
from agri_hedge.pricing.simulator import (
    STRATEGIES,
    Dataset,
    apply_conformal,
    forecast_metrics,
    pareto_curve,
    price_book,
    strategy_metrics,
    walk_forward_forecasts,
)


@pytest.fixture(scope="module")
def mini(small_prices, small_weather, tmp_path_factory):
    art = tmp_path_factory.mktemp("artifacts")
    settings = get_settings().model_copy(update={
        "artifacts_dir": art, "initial_train_days": 600, "refit_every_days": 240,
        "calibration_days": 120, "lgbm_n_estimators": 40, "tcn_epochs": 2, "tcn_channels": 8,
        "tcn_window": 16, "tcn_patience": 1,
    })
    ds = Dataset(small_prices, small_weather,
                 build_features(small_prices.filled, small_prices.mask, small_weather),
                 make_targets(small_prices.filled), {"data_source": "synthetic_fallback"})
    books, models, states, starts, f_metrics = [], {}, {}, {}, {}
    for tau in HORIZONS:
        stream, m, _ = walk_forward_forecasts(ds, tau, settings, use_tcn=True)
        cal, st = apply_conformal(stream, tau, settings)
        books.append(price_book(cal, settings))
        models[tau], states[tau] = m, st
        starts[tau] = str(cal.index.get_level_values("date").min().date())
        f_metrics[f"tau_{tau}"] = forecast_metrics(cal, settings)
    book = pd.concat(books)
    summary = {
        "meta": {"data_source": "synthetic_fallback", "settings": {"alpha": settings.alpha}},
        "scorecard": {s: strategy_metrics(book, s) for s in STRATEGIES},
        "forecast_metrics": f_metrics,
        "pareto": pareto_curve(book, settings, np.array([0.05, 0.25, 1.0])),
    }
    (art / "backtest_summary.json").write_text(json.dumps(summary))
    keep = ["tau", "spot", "settle", "y", "L_static", "U_static", "L_daci", "U_daci", "alpha_daci"] + [
        f"{s}__{k}" for s in STRATEGIES for k in ("G", "vol", "pnl")]
    book[keep].reset_index().to_parquet(art / "backtest_timeseries.parquet", index=False)
    bundle = make_bundle(models, states, starts, small_prices.filled, small_prices.mask, small_weather,
                         summary["meta"])
    engine = QuoteEngine(bundle, settings)
    return settings, engine, art


@pytest.fixture()
def client(mini, tmp_path):
    settings, engine, _ = mini
    app = create_app(settings=settings, engine=engine, database_url=f"sqlite:///{tmp_path / 'audit.db'}")
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["database"]
    assert body["horizons"] == [3, 7, 14]
    assert body["data_source"] == "synthetic_fallback"


@pytest.mark.parametrize("commodity", ["Tomato", "Onion", "Potato"])
@pytest.mark.parametrize("tau", [3, 7, 14])
def test_quote_contract(client, commodity, tau):
    r = client.post("/quote", json={"commodity": commodity, "tau": tau, "spot_price": 2000.0})
    assert r.status_code == 200, r.text
    q = r.json()
    assert q["spot_price"] == 2000.0
    assert q["interval"]["lower"] < q["interval"]["upper"]
    qs = list(q["quantiles"].values())
    assert all(a <= b for a, b in itertools.pairwise(qs))
    assert np.all(np.diff(q["distribution"]["price"]) >= 0)
    assert q["guaranteed_price"] > 0
    assert 0 <= q["acceptance_prob"] <= 1
    assert q["cvar_95"] >= q["var_95"] - 1e-9
    if q["feasible"]:
        assert q["cvar_95"] <= q["risk_budget"] + 1e-6
    assert q["latency_ms"]["optimizer"] < 5.0
    assert isinstance(q["audit_id"], int)


def test_quote_monotone_in_risk_budget(client):
    gs = [client.post("/quote", json={"commodity": "Tomato", "tau": 7, "spot_price": 1500,
                                      "risk_budget": b, "persist": False}).json()["guaranteed_price"]
          for b in (0, 50, 150, 300, 600, 2000)]
    assert all(a <= b + 1e-9 for a, b in itertools.pairwise(gs))


def test_quote_static_calibration_and_defaults(client):
    r = client.post("/quote", json={"commodity": "Onion", "calibration": "static", "persist": False})
    assert r.status_code == 200
    assert r.json()["interval"]["calibration"] == "static"
    assert r.json()["audit_id"] is None


@pytest.mark.parametrize("payload", [
    {"commodity": "Banana", "tau": 7},
    {"commodity": "Tomato", "tau": 5},
    {"commodity": "Tomato", "tau": 7, "spot_price": -10},
    {"commodity": "Tomato", "tau": 7, "spoilage_rate": 1.5},
])
def test_quote_validation(client, payload):
    assert client.post("/quote", json=payload).status_code == 422


def test_stress_test(client):
    before = len(client.get("/quotes").json())
    r = client.post("/stress-test", json={"commodity": "Tomato", "tau": 14, "spot_price": 1800,
                                          "shock": {"rain_pct": 150, "heat_c": 4}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["baseline"]["spot_price"] == body["shocked"]["spot_price"] == 1800
    d = body["delta"]
    assert d["guaranteed_price"] == pytest.approx(
        body["shocked"]["guaranteed_price"] - body["baseline"]["guaranteed_price"])
    w = lambda q: q["interval"]["upper"] - q["interval"]["lower"]  # noqa: E731
    assert d["interval_width"] == pytest.approx(w(body["shocked"]) - w(body["baseline"]))
    assert len(client.get("/quotes").json()) == before  # stress previews are not persisted by default

    r2 = client.post("/stress-test", json={"commodity": "Tomato", "tau": 14, "persist": True,
                                           "shock": {"rain_pct": 0, "heat_c": 0}})
    assert r2.status_code == 200
    assert r2.json()["delta"]["guaranteed_price"] == pytest.approx(0.0, abs=1e-9)  # null shock
    assert client.get("/quotes").json()[0]["kind"] == "stress"


def test_backtest(client):
    r = client.get("/backtest", params={"commodity": "Tomato", "tau": 7})
    assert r.status_code == 200
    body = r.json()
    assert set(body["scorecard"]) == set(STRATEGIES)
    ts = body["timeseries"]
    n = len(ts["pnl"]["dates"])
    assert all(len(ts["pnl"][s]["cum_pnl"]) == n for s in STRATEGIES)
    cal = ts["calibration"]
    assert len(cal["dates"]) == len(cal["lower_daci"]) == len(cal["rolling_coverage_60"]["daci"]) > 0
    assert client.get("/backtest", params={"commodity": "Banana"}).status_code == 422
    assert "timeseries" not in client.get("/backtest", params={"include_timeseries": False}).json()


def test_quotes_audit_log(client):
    for spot in (1000, 1100, 1200):
        client.post("/quote", json={"commodity": "Potato", "tau": 3, "spot_price": spot})
    rows = client.get("/quotes", params={"limit": 2}).json()
    assert len(rows) == 2
    assert [r["spot_price"] for r in rows] == [1200, 1100]  # newest first
    assert all(r["commodity"] == "Potato" for r in client.get("/quotes", params={"commodity": "Potato"}).json())
    assert client.get("/quotes", params={"limit": 0}).status_code == 422


def test_service_degrades_without_artifacts(tmp_path):
    settings = get_settings().model_copy(update={"artifacts_dir": tmp_path})
    app = create_app(settings=settings, database_url=f"sqlite:///{tmp_path / 'a.db'}")
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "degraded" and not h["model_loaded"]
        assert c.post("/quote", json={"commodity": "Tomato"}).status_code == 503
        assert c.get("/backtest").status_code == 404
