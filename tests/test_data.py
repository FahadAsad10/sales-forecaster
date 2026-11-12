import pandas as pd

from sales_forecaster.data import CATEGORIES, STORES, generate


def test_panel_is_complete_and_valid():
    df = generate()
    days = df["date"].nunique()
    assert days == 731
    assert len(df) == days * len(STORES) * len(CATEGORIES)
    assert (df["units"] >= 0).all()
    assert df["promo"].isin([0, 1]).all()


def test_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate(seed=1), generate(seed=1))


def test_realistic_patterns():
    df = generate()
    by_dow = df.groupby(df["date"].dt.day_of_week)["units"].mean()
    assert by_dow[5] > by_dow[1] * 1.3  # Saturdays beat Tuesdays
    lift = df.groupby("promo")["units"].mean()
    assert lift[1] > lift[0] * 1.15  # promotions lift sales
    dec = df[df["date"].dt.month == 12].groupby("category")["units"].mean()
    jun = df[df["date"].dt.month == 6].groupby("category")["units"].mean()
    assert dec["Electronics"] > jun["Electronics"]  # electronics peak at Christmas
    assert jun["Sports & Outdoors"] > dec["Sports & Outdoors"]  # sports peak in summer
