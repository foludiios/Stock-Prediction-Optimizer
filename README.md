# Stock Prediction & Optimization

An end-to-end forecasting system for twelve large-cap stocks. It ingests market data from Yahoo Finance, trains one [Prophet](https://facebook.github.io/prophet/) model per stock, generates a batch of daily price predictions, converts them to expected returns, computes a Markowitz-optimized portfolio allocation, and serves everything through a FastAPI service and dashboard. A scheduled GitHub Actions workflow retrains the models and produces a fresh batch automatically when the current one is about to expire.

**Live demo:** https://stock-prediction-optimizer.onrender.com/

**Tickers:** AAPL, AMD, AMZN, GOOG, JPM, META, MSFT, NFLX, NVDA, PLTR, TSLA, TSM

## What it does

1. **Ingests** five years of daily adjusted closing prices with [`yfinance`](https://github.com/ranaroussi/yfinance).
2. **Cleans** the data (drops rows with no date, removes duplicate dates keeping the latest).
3. **Experiments and evaluates** with a chronological 70 / 15 / 15 train / validation / test split and expanding-window walk-forward validation (retrain, forecast the next 5 days, repeat), measuring MAE and RMSE.
4. **Trains** one Prophet model per ticker on the full history and saves it as JSON in `models/`.
5. **Predicts a batch** for the next 5 valid NYSE trading days, using the NYSE calendar so weekends and holidays are skipped.
6. **Computes returns** of each predicted price against the latest close.
7. **Optimizes the portfolio** for each forecast day with Markowitz mean-variance optimization.
8. **Logs** every prediction, then fills in the actual closing price once it is available, so predicted and actual values can be compared.
9. **Serves** the current day's predictions, returns, allocation and the performance tracker through a REST API and a dashboard.
10. **Retrains automatically** through GitHub Actions when the current batch is about to run out.

## Modelling

### Forecasting
One Prophet model per stock, with weekly and yearly seasonality (`changepoint_prior_scale=0.05`, `seasonality_prior_scale=10`). Two settings are detected from the data instead of being fixed:

- **Trend type** (`flat`, `linear` or `logistic`): STL decomposition, a Mann-Kendall trend test, Sen's slope, and a BIC comparison between linear and logistic curve fits (`data/analyze_data.py`).
- **Seasonality mode** (`additive` or `multiplicative`): STL decomposition and a Spearman correlation between the price level and the size of the seasonal swings.

### Portfolio optimization
`src/optimize/optimizer.py` solves, for each forecast day, a long-only mean-variance problem with SciPy's SLSQP solver:

- Objective: maximize predicted return minus `risk_aversion` × portfolio variance (`risk_aversion = 5`).
- Covariance: sample covariance of the trailing 252 trading days of returns.
- Constraints: weights sum to 1, each weight between 0 and 40%.

## Architecture

```
yfinance ─► clean ─► DataHistory.csv ─► train Prophet (x12) ─► models/*.json
                                                   │
                                                   ▼
                                        batch prediction (5 NYSE days)
                                                   │
              ┌────────────────────────────────────┼───────────────────────┐
              ▼                                    ▼                       ▼
   CurrentPredictions.csv              CurrentPredReturns.csv       PredictionLogs.csv
                                                   │                  (predicted vs actual)
                                                   ▼                       │
                                         Markowitz optimizer               │
                                                   │                       │
                                                   ▼                       ▼
                                           MarkoSpread.csv ──────► FastAPI  /predictions ──► dashboard
```

## Automation

`.github/workflows/forecast_update.yaml` runs every day at 6:17 AM Lagos time (and can be triggered manually). It runs `python -m src.check_forecast_expiry`, which checks whether tomorrow is the last date in the current batch. If it is, the full pipeline runs:

1. Pull and clean fresh data.
2. Fill in actual prices for earlier predictions in the log.
3. Retrain all models.
4. Generate a new prediction batch.
5. Recompute returns and the optimal allocation.
6. Append the new predictions to the log.

The workflow then commits any changed files in `data/` back to the repository, so the deployed service serves the new batch.

## API

| Endpoint | Description |
| --- | --- |
| `GET /` | The dashboard (`frontend/index.html`) |
| `GET /predictions` | Predictions for the nearest future date |
| `GET /NTBG` | Health check |
| `GET /docs` | Interactive API docs (FastAPI default) |

`GET /predictions` returns:

```json
{
  "today": "2026-12-04",
  "prediction_date": "2026-12-07",
  "predictions": { "AAPL": 278.41, "...": 0 },
  "predicted_returns": { "AAPL": "0.52%", "...": "0%" },
  "Optimized Portfolio Spread": { "AAPL": "0.0%", "...": "0%" },
  "returns_prediction_date": "2026-12-07",
  "performance_tracker": {
    "Date": { "0": "2026-12-02" },
    "Pred": { "0": { "AAPL": 0 } },
    "Act":  { "0": { "AAPL": 0 } }
  }
}
```

(Values above are illustrative.) `performance_tracker` only contains days where both the prediction and the actual closing price are available.

## Project structure

```
.
├── .github/workflows/forecast_update.yaml   # daily retrain check
├── data/
│   ├── fetch_data.py        # yfinance ingestion, cleaning, chronological split
│   ├── analyze_data.py      # trend and seasonality detection
│   ├── logs.py              # prediction / actual logging
│   └── datasets/            # history, predictions, returns, allocations, logs (CSV)
├── model/
│   ├── train.py             # Prophet training, walk-forward evaluation, save/load
│   └── retrain.py           # retraining on appended data
├── models/                  # one saved Prophet model per ticker (JSON)
├── src/
│   ├── predict/
│   │   ├── api.py           # FastAPI app
│   │   ├── main.py          # full pipeline (run_pipeline)
│   │   └── prediction.py    # NYSE-calendar-aware batch prediction
│   ├── optimize/optimizer.py  # returns and Markowitz optimization
│   ├── performance.py       # completed predicted-vs-actual pairs
│   └── check_forecast_expiry.py
├── frontend/index.html      # dashboard
├── tests/unit_tests/        # pytest suite
├── settings.py              # tickers, paths, horizon and other configuration
└── requirements.txt
```

## Run it locally

Requires Python 3.12.

```bash
git clone https://github.com/foludiios/Stock-Prediction-Optimizer.git
cd Stock-Prediction-Optimizer
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the full pipeline (pull data, retrain, predict, optimize, log):

```bash
python -m src.predict.main
```

Start the API and dashboard:

```bash
uvicorn src.predict.api:app --reload
```

Then open http://127.0.0.1:8000/ for the dashboard or http://127.0.0.1:8000/docs for the API docs.

Run the tests:

```bash
pytest
```

## Configuration

Edit `settings.py` to change the watchlist (`TICKERS`), history length (`PERIOD`), forecast length in trading days (`ForecastHorizon`) and the paths of the stored datasets and models.

## Deployment

The FastAPI app is deployed on [Render](https://render.com/) as a web service, serving both the API and the dashboard. A typical start command is `uvicorn src.predict.api:app --host 0.0.0.0 --port $PORT`.

## Tech stack

Python · yfinance · Pandas · NumPy · Prophet · statsmodels · SciPy · FastAPI · GitHub Actions · pytest · Render · Chart.js

## Disclaimer

This project is for educational and portfolio purposes only. Its outputs are model predictions, not financial advice.
