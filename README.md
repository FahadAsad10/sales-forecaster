# Sales Forecaster

**Retail demand forecasting that turns into a purchase order.** A gradient-boosting model forecasts the next 28 days of sales for every store and product category, a calibrated range shows how sure it is, and a reorder planner converts that into how many units to order today. Built with scikit-learn and an interactive Streamlit dashboard, packaged with Docker and tested in CI.

**[▶ Live demo](https://fahadasad10.github.io/sales-forecaster/)** (runs in your browser, first load ~40 s)

![Sales Forecaster overview](docs/overview.png)

## The business problem

Order too little and shelves go empty during the busiest week. Order too much and cash sits in the stockroom. Most small retailers reorder with a rule of thumb like "sell about what we sold in the last few weeks". This project shows how much better a proper forecast does, and turns it straight into an order list.

| Backtest (6 × 28-day windows) | Weekly error (WAPE) | Daily error (WAPE) |
| --- | --- | --- |
| **Gradient boosting (this model)** | **12.3%** | **27.4%** |
| Same weekday, last 4 weeks (rule of thumb) | 21.4% | 34.0% |
| Same day last year | | 39.8% |

**The forecast cuts weekly error by 43% against the rule of thumb**, with almost no bias (−0.7%), so it doesn't systematically over-order or under-order.

## What the dashboard does

- **Overview**: revenue and units forecast for the next 28 days with an 80% range, growth vs last year, and revenue by store
- **Forecast & promo what-if**: pick a store and category, choose days for a 15%-off promotion, and see the extra units and the revenue impact after the discount
- **Accuracy**: the backtest against two baselines, overall and per category
- **Reorder plan**: enter or upload current stock, set the supplier lead time, and download an order list with safety stock and stockout risk

| Promotion what-if | Reorder plan |
| --- | --- |
| ![Forecast tab](docs/forecast.png) | ![Reorder tab](docs/reorder.png) |

## How it works

1. **Data**: `sales_forecaster/data.py` generates two years of daily sales for 5 stores × 4 categories (14,620 rows, about €22M a year) with weekly cycles, category-specific seasons, growth, planned promotions, Black Friday and Christmas peaks, and realistic count noise. Generating the data keeps the repo self-contained.
2. **Features**: lags of 28 to 364 days, same-weekday averages, rolling means, a year-over-year trend ratio, calendar and holiday flags, and the promotion plan. Every lag is at least 28 days old, so the model forecasts all 28 days in one shot (a *direct* strategy) without feeding its own predictions back in. A test checks there is no leakage.
3. **Model**: one global `HistGradientBoostingRegressor` with Poisson loss across all 20 series, plus two quantile models for the 10th and 90th percentiles.
4. **Backtest**: rolling origin. The model is refit at 6 cutoffs and scored on the 28 days after each one, exactly as it would be used.
5. **Calibration**: the raw P10-P90 band covered 73% of actuals, so it is widened (×1.2, learned on the backtest) to reach the promised 80%.
6. **Reorder plan**: order = expected demand over lead time + review period + safety stock − stock on hand, with safety stock from the forecast range (about a 90% service level).

```
$ python -m sales_forecaster.train
14,620 rows, 2024-01-01 to 2025-12-31, revenue EUR 43.9M
Backtest: 6 folds x 28 days, WAPE (lower is better)
  Gradient boosting (this model)   27.4%
  Same weekday, last 4 weeks       34.0%
  Same day last year               39.8%
Weekly totals WAPE: model 12.3% vs naive 21.4%
P10-P90 coverage 73% raw, band widened x1.2 to reach 80%; bias -0.7%
```

## Run it

```bash
# With Docker (the model is trained during the build)
docker build -t sales-forecaster .
docker run -p 8501:8501 sales-forecaster

# Or locally
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m sales_forecaster.train   # optional: the app trains on first launch
streamlit run app.py
```

Open http://localhost:8501. To use your own data, give `predict` a frame with `date, store, category, promo, units`.

## Tests

```bash
pytest -q        # data patterns, no-leakage lags, promo effect, backtest beats baselines, reorder logic, dashboard
ruff check .
```

CI runs lint, tests and training on every push, then builds the Docker image and checks the app's health endpoint.

## Tech

Python 3.13 · pandas · scikit-learn (HistGradientBoosting, quantile loss) · Streamlit · Plotly · Docker · GitHub Actions

## License

MIT
