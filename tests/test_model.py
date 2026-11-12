import numpy as np
import pandas as pd
import pytest

from sales_forecaster.data import generate
from sales_forecaster.model import (
    FEATURES,
    HORIZON,
    backtest,
    fit,
    future_frame,
    make_features,
    predict,
    reorder_plan,
    sample_on_hand,
    wape,
)


@pytest.fixture(scope="module")
def data():
    return generate()


@pytest.fixture(scope="module")
def models(data):
    return fit(data)


def test_lag_features_only_use_the_past(data):
    feats = make_features(data)
    one = feats[(feats["store"] == "Milan") & (feats["category"] == "Clothing")].set_index("date")
    day = pd.Timestamp("2025-06-15")
    assert one.loc[day, "lag_28"] == one.loc[day - pd.Timedelta(days=28), "units"]
    assert one.loc[day, "lag_364"] == one.loc[day - pd.Timedelta(days=364), "units"]


def test_future_rows_have_complete_features(data):
    fut = future_frame(data)
    feats = make_features(pd.concat([data, fut], ignore_index=True))
    future_feats = feats[feats["date"] > data["date"].max()]
    assert len(future_feats) == HORIZON * 20
    assert not future_feats[FEATURES].isna().any().any()


def test_forecast_shape_and_band(data, models):
    fc = predict(models, data, future_frame(data))
    assert len(fc) == HORIZON * 20
    assert (fc["p10"] <= fc["p50"]).all() and (fc["p50"] <= fc["p90"]).all()
    assert (fc["p10"] >= 0).all()


def test_promotion_raises_forecast(data, models):
    days = pd.date_range(data["date"].max() + pd.Timedelta(days=5), periods=5)
    base = predict(models, data, future_frame(data))
    promo = predict(models, data, future_frame(data, {("Rome", "Clothing"): list(days)}))
    sel = (base["store"] == "Rome") & (base["category"] == "Clothing") & base["date"].isin(days)
    assert promo.loc[sel, "p50"].sum() > base.loc[sel, "p50"].sum() * 1.1
    assert np.allclose(promo.loc[~sel, "p50"], base.loc[~sel, "p50"])


def test_model_beats_naive_baselines_in_backtest(data):
    metrics, res = backtest(data, folds=2)
    w = metrics["wape"]
    assert w["Gradient boosting (this model)"] < w["Same weekday, last 4 weeks"] * 0.9
    assert w["Gradient boosting (this model)"] < w["Same day last year"]
    assert metrics["weekly_wape"]["model"] < 0.2
    assert abs(metrics["bias"]) < 0.05
    assert 1.0 <= metrics["band_widen"] <= 3.0


def test_wape():
    assert wape(np.array([10, 10]), np.array([12, 8])) == pytest.approx(0.2)


def test_reorder_plan(data, models):
    fc = predict(models, data, future_frame(data))
    on_hand = sample_on_hand(data)
    on_hand.loc[0, "on_hand"] = 0
    on_hand.loc[1, "on_hand"] = 10**6
    plan = reorder_plan(fc, on_hand, lead_time=7, review_days=7).set_index(["store", "category"])
    empty = plan.loc[tuple(on_hand.loc[0, ["store", "category"]])]
    full = plan.loc[tuple(on_hand.loc[1, ["store", "category"]])]
    assert empty["order_units"] >= empty["expected_demand"] and empty["stockout_risk"] == "High"
    assert full["order_units"] == 0 and full["stockout_risk"] == "Low"
    assert (plan["safety_stock"] > 0).all()
