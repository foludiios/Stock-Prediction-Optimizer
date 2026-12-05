import pandas as pd
from datetime import date, timedelta, datetime
from zoneinfo import ZoneInfo
from settings import CurrentPreds
from src.predict.main import run_pipeline

def forecast_expired(currentpreds=CurrentPreds):
    df = pd.read_csv(currentpreds)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date
    last_forecast_date = df["Date"].max()
    today = datetime.now(
        ZoneInfo("Africa/Lagos")).date()
    tomorrow = today + timedelta(days=1)

    return tomorrow == last_forecast_date


if __name__ == "__main__":

    if forecast_expired():
        print("Forecast horizon expiring. Retraining required.")
        run_pipeline()
    else:
        print("Haha")