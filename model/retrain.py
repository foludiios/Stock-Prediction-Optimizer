import pandas as pd
from prophet import Prophet
from data.analyze_data import detect_trend_type, detect_seasonality_type


def update_stock_models(
    historical_data,
    new_data):
    """
    Append new stock observations to historical data
    and retrain one Prophet model per ticker.

    Returns
    -------
    updated_historical_data : pd.DataFrame
        Combined historical and new stock data.

    updated_models : dict
        Latest trained Prophet model for each ticker.
    """

    # 1. Concatenate historical and new observations
    updated_historical_data = pd.concat(
        [historical_data, new_data],
        ignore_index=True
    )

    # 2. Clean and sort the data
    updated_historical_data["Date"] = pd.to_datetime(
        updated_historical_data["Date"]
    )

    updated_historical_data = (
        updated_historical_data
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    # 3. Train one model per ticker
    updated_models = {}

    for col in updated_historical_data.columns:

        if col == "Date":
            continue

        training_data = updated_historical_data[
            ["Date", col]
        ].dropna().rename(
            columns={
                "Date": "ds",
                col: "y"
            }
        )

        # Detect configurations from the complete history
        trend_type = detect_trend_type(training_data["y"])

        seasonality_type = detect_seasonality_type(
            training_data["y"],
            5
        )

        prophet_params = {
            "growth": trend_type,
            "daily_seasonality": False,
            "weekly_seasonality": True,
            "yearly_seasonality": True,
            "seasonality_mode": seasonality_type,
            "changepoint_prior_scale": 0.05,
            "seasonality_prior_scale": 10
        }

        # Handle logistic growth
        if trend_type == "logistic":
            training_data["cap"] = (
                training_data["y"].max() * 1.5
            )

        # Train fresh model
        model = Prophet(**prophet_params)

        model.fit(training_data)

        # Save latest model
        updated_models[col] = model

    return updated_historical_data, updated_models