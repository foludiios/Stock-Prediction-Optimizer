
from fastapi import FastAPI, HTTPException
from pathlib import Path
from datetime import date
import pandas as pd
from settings import CurrentPreds, ReturnsData, MarkoSpread
from src.performance import get_completed_predictions
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI(title="Stock Prediction API")

app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")

@app.get("/")
def dashboard():
    return FileResponse("frontend/index.html")

@app.get("/NTBG")
def home():
    return {"message": "Stock Prediction API is running"}

def get_nearest_future_prediction(file_path):
    """
    Loads a prediction CSV and returns the predictions
    for the nearest date strictly after today.
    """

    if not Path(file_path).exists():
        raise HTTPException(
            status_code=404,
            detail=f"File not found: {file_path}")
    df = pd.read_csv(file_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if "Date" not in df.columns:
        raise HTTPException(
            status_code=500,
            detail=f"Date column not found in {file_path}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date
    today = date.today()
    future_dates = df[df["Date"] > today]
    if future_dates.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No future predictions available in {file_path}")
    nearest_date = future_dates["Date"].min()
    prediction_row = future_dates[
        future_dates["Date"] == nearest_date].iloc[0]
    predictions = {
        column: float(prediction_row[column])
        for column in df.columns
        if column != "Date"
        and pd.notna(prediction_row[column])}

    return {
        "prediction_date": nearest_date.isoformat(),
        "predictions": predictions}


@app.get("/predictions")
def get_predictions():
    try:
        stock_predictions = get_nearest_future_prediction(
            CurrentPreds)
        predicted_returns = get_nearest_future_prediction(
            ReturnsData)
        marko_spread = get_nearest_future_prediction(
            MarkoSpread)
        performance_tracker = get_completed_predictions()

        return {
            "today": date.today().isoformat(),
            "prediction_date": stock_predictions["prediction_date"],
            "predictions": {
                stock: round(value, 2)
                for stock, value in stock_predictions["predictions"].items()},
            "predicted_returns": {
                stock: f"{round(value, 2)}%"
                for stock, value in predicted_returns["predictions"].items()},
            "Optimized Portfolio Spread": {
                stock: f"{round(value, 2)}%"
                for stock, value in marko_spread["predictions"].items()},
            "returns_prediction_date": predicted_returns["prediction_date"],
            "performance_tracker": performance_tracker
        }
    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e))
