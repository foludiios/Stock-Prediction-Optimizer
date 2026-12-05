import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from src.predict.prediction import predict_next_days
from settings import TestData

@pytest.fixture
def historical_data():
    return pd.DataFrame({
        "Date": pd.to_datetime([
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",
            "2025-01-07"
        ]),
        "AAPL": [100, 105, 110, 115]})

@pytest.fixture
def valid_trading_days():
    return pd.date_range(
        start="2025-01-08",
        periods=3,
        freq="B")

@patch("src.prediction.mcal.get_calendar")
def test_predictions_returned(
    mock_calendar, historical_data, valid_trading_days):

    mock_calendar.return_value.valid_days.return_value = (
        valid_trading_days)
    model = MagicMock()
    model.growth = "linear"
    model.predict.return_value = pd.DataFrame({
        "yhat": [120, 125, 130]})
    models = {"AAPL.json": model}
    result = predict_next_days(
        models, historical_data, forecast_horizon=3)
    assert len(result) == 3
    assert result["2025-01-08"]["AAPL"] == 120
    assert result["2025-01-09"]["AAPL"] == 125
    assert result["2025-01-10"]["AAPL"] == 130

    model.predict.assert_called_once()

@patch("src.prediction.mcal.get_calendar")
def test_predict_accepts_csv_path(
    mock_calendar, historical_data, valid_trading_days, tmp_path=TestData):
    
    mock_calendar.return_value.valid_days.return_value = (
        valid_trading_days)
    csv_file = tmp_path / "historical_data.csv"
    historical_data.to_csv(csv_file, index=False)
    model = MagicMock()
    model.growth = "linear"
    model.predict.return_value = pd.DataFrame({
        "yhat": [120, 125, 130]})
    result = predict_next_days(
        {"AAPL.json": model},
        csv_file,
        forecast_horizon=3)
    assert len(result) == 3
    assert "AAPL" in result["2025-01-08"]

@patch("src.prediction.mcal.get_calendar")
def test_predict_next_days_handles_multiple_models(
    mock_calendar, historical_data, valid_trading_days):

    mock_calendar.return_value.valid_days.return_value = (
        valid_trading_days)
    apple_model = MagicMock()
    apple_model.growth = "linear"
    apple_model.predict.return_value = pd.DataFrame({
        "yhat": [120, 125, 130]})

    microsoft_model = MagicMock()
    microsoft_model.growth = "linear"
    microsoft_model.predict.return_value = pd.DataFrame({
        "yhat": [400, 410, 420]})

    models = {
        "AAPL.json": apple_model,
        "MSFT.json": microsoft_model}
    result = predict_next_days(
        models, historical_data, forecast_horizon=3)

    assert result["2025-01-08"]["AAPL"] == 120
    assert result["2025-01-08"]["MSFT"] == 400
    assert result["2025-01-09"]["AAPL"] == 125
    assert result["2025-01-09"]["MSFT"] == 410
    assert result["2025-01-10"]["AAPL"] == 130
    assert result["2025-01-10"]["MSFT"] == 420

@patch("src.prediction.mcal.get_calendar")
def test_trading_days_less_than_forecast_horizon(
    mock_calendar, historical_data):

    mock_calendar.return_value.valid_days.return_value = (
        pd.date_range(start="2025-01-08", periods=1, freq="B"))
    models = {}
    with pytest.raises(
        ValueError,
        match="Could not retrieve enough valid trading days"):
        predict_next_days(
            models, historical_data, forecast_horizon=3)

def test_predict_invalid_horizon(historical_data):
    with pytest.raises(
        ValueError, match="forecast_horizon must be at least 1"):
        predict_next_days({}, historical_data, forecast_horizon=0)