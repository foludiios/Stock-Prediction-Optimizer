import pandas as pd
import pandas_market_calendars as mcal
from pathlib import Path
from settings import ForecastHorizon

def predict_next_days(models, historical_data, forecast_horizon=ForecastHorizon):

    if isinstance(historical_data, (str, Path)):
        historical_data = pd.read_csv(historical_data)
    if forecast_horizon < 1:
        raise ValueError("forecast_horizon must be at least 1.")
    last_date = pd.to_datetime(historical_data["Date"]).max()

    # Start checking from the next calendar day
    next_date = last_date + pd.Timedelta(days=1)

    # Get NYSE calendar
    nyse = mcal.get_calendar("NYSE")

    # Get next valid trading days
    valid_days = nyse.valid_days(
        start_date=next_date,
        end_date=next_date + pd.Timedelta(days=30)
    )[:forecast_horizon]

    if len(valid_days) < forecast_horizon:
        raise ValueError(
            "Could not retrieve enough valid trading days."
        )

    # Convert dates to pandas timestamps
    valid_days = pd.to_datetime(valid_days).tz_localize(None)

    predictions = {}

    # Generate predictions
    for filename, model in models.items():

        # Extract ticker from filename
        col = Path(filename).stem

        future = pd.DataFrame({
            "ds": valid_days
        })

        # Handle logistic growth
        if model.growth == "logistic":
            future["cap"] = model.history["cap"].iloc[-1]

        forecast = model.predict(future)

        for date, prediction in zip(
            valid_days,
            forecast["yhat"]
        ):

            date = date.strftime("%Y-%m-%d")

            if date not in predictions:
                predictions[date] = {}

            predictions[date][col] = prediction

    return predictions