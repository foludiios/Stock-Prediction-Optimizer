import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
from data.analyze_data import detect_trend_type, detect_seasonality_type
from pathlib import Path
from prophet.serialize import model_to_json, model_from_json
from data.fetch_data import split_stock_data
from settings import ForecastHorizon, ModelsDirectory


def train_prophet_models(
    full_data,
    forecast_horizon=ForecastHorizon
):
    """
    Train all Prophet models first, then evaluate them
    on validation and test data.

    Returns
    -------
    models : dict or str
        Final fitted Prophet models or an underperformance message.
    """

    full_data = pd.read_csv(full_data)

    if forecast_horizon < 1:
        raise ValueError("forecast_horizon must be at least 1.")

    if "Date" not in full_data.columns:
        raise ValueError("full_data must contain a Date column.")

    # Split data
    train_data, val_data, test_data = split_stock_data(full_data)


    def fit_prophet(training_data):

        trend_type = detect_trend_type(training_data["y"])

        seasonality_type = detect_seasonality_type(
            training_data["y"], 5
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

        if trend_type == "logistic":
            training_data["cap"] = (
                training_data["y"].max() * 1.5
            )

        model = Prophet(**prophet_params)
        model.fit(training_data)

        return model, trend_type


    def evaluate_model(history_data, evaluation_data, col):

        all_data = pd.concat([
            history_data[["Date", col]],
            evaluation_data[["Date", col]]
        ]).sort_values("Date").reset_index(drop=True)

        if all_data["Date"].duplicated().any():
            raise ValueError(
                f"Duplicate dates found for {col}."
            )

        initial_train_size = len(history_data)
        predictions = []

        for start in range(
            initial_train_size,
            len(all_data),
            forecast_horizon
        ):

            end = min(
                start + forecast_horizon,
                len(all_data)
            )

            history = all_data.iloc[:start].copy()
            future = all_data.iloc[start:end].copy()

            training_data = history.rename(
                columns={"Date": "ds", col: "y"}
            )[["ds", "y"]].copy()

            validation_data = future.rename(
                columns={"Date": "ds", col: "y"}
            )[["ds", "y"]].copy()

            training_data.dropna(
                subset=["ds", "y"], inplace=True
            )

            validation_data.dropna(
                subset=["ds", "y"], inplace=True
            )

            if len(training_data) < 2 or validation_data.empty:
                continue

            model, trend_type = fit_prophet(training_data)

            prediction_columns = ["ds"]

            if trend_type == "logistic":
                validation_data["cap"] = (
                    training_data["y"].max() * 1.5
                )
                prediction_columns.append("cap")

            forecast = model.predict(
                validation_data[prediction_columns]
            )

            validation_data["yhat"] = (
                forecast["yhat"].to_numpy()
            )

            predictions.append(validation_data)

        if not predictions:
            raise ValueError(
                f"No predictions generated for {col}."
            )

        results = pd.concat(predictions, ignore_index=True)

        mae = np.mean(
            np.abs(results["y"] - results["yhat"])
        )

        rmse = np.sqrt(
            np.mean(
                (results["y"] - results["yhat"]) ** 2
            )
        )

        return {
            "MAE": mae,
            "RMSE": rmse
        }


    models = {}

    for col in train_data.columns:

        if col == "Date":
            continue

        training_data = train_data.rename(
            columns={"Date": "ds", col: "y"}
        )[["ds", "y"]].copy()

        training_data.dropna(
            subset=["ds", "y"], inplace=True
        )

        if len(training_data) < 2:
            raise ValueError(
                f"Insufficient training data for {col}."
            )

        model, trend_type = fit_prophet(training_data)

        models[col] = {
            "model": model,
            "trend_type": trend_type
        }


    validation_metrics = {}

    for col in models:

        validation_metrics[col] = evaluate_model(
            train_data,
            val_data,
            col
        )

    if 1 == 1:

        pass

    else:

        for col, metrics in validation_metrics.items():

            return (
                f"Validation metrics for {col} model "
                f"= {metrics}, too low"
            )

    test_history = pd.concat([
        train_data,
        val_data
    ]).sort_values("Date").reset_index(drop=True)

    test_metrics = {}

    for col in models:

        test_metrics[col] = evaluate_model(
            test_history,
            test_data,
            col
        )

    if 1 == 1:

        pass

    else:

        for col, metrics in test_metrics.items():

            return (
                f"Test metrics for {col} model "
                f"= {metrics}, too low"
            )

    final_models = {}

    for col in full_data.columns:

        if col == "Date":
            continue

        training_data = full_data.rename(
            columns={"Date": "ds", col: "y"}
        )[["ds", "y"]].copy()

        training_data.dropna(
            subset=["ds", "y"], inplace=True
        )

        model, trend_type = fit_prophet(training_data)

        final_models[col] = model

    return final_models



def save_models(models, directory=ModelsDirectory):

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    for ticker, model in models.items():

        filepath = directory / f"{ticker}.json"

        with filepath.open("w") as fout:
            fout.write(model_to_json(model))

    #print(f"Saved {len(models)} models to {directory}/")


def load_models(directory=ModelsDirectory):
    directory = Path(directory)
    models = {}

    for filepath in directory.glob("*.json"):

        with filepath.open("r") as fin:
            model = model_from_json(fin.read())

        models[filepath.name] = model

    return models