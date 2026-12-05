import pytest
import pandas as pd
from datetime import date
from unittest.mock import patch
from fastapi.testclient import TestClient
from predict.api import app
from settings import TestData

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Stock Prediction API is running"}

@pytest.fixture
def fixed_today(monkeypatch):
    class FakeDate:
        @staticmethod
        def today():
            return date(2025, 1, 6)
    monkeypatch.setattr("src.api.date", FakeDate)

@pytest.fixture
def predictions_data():
    return pd.DataFrame({
        "Date": ["2025-01-10", "2025-01-07", "2025-01-08"],
        "AAPL": [150, 145, 148],
        "MSFT": [420, 410, 415]})

@pytest.fixture
def mock_predictions_csv(monkeypatch, tmp_path=TestData):
    csv_path = tmp_path / "CurrentPredictions.csv"
    csv_path.touch()
    monkeypatch.setattr(
        "src.api.CurrentPreds", csv_path)
    return csv_path

@patch("src.api.pd.read_csv") # replaces with 1st pos arg
def test_get_predictions_returns_predictions(
    mock_read_csv, mock_predictions_csv,
    predictions_data, fixed_today):

    mock_read_csv.return_value = predictions_data
    response = client.get("/predictions")

    assert response.status_code == 200
    result = response.json()
    assert result["today"] == "2025-01-06"
    assert result["prediction_date"] == "2025-01-07"
    assert result["predictions"] == {
        "AAPL": 145.0, 
        "MSFT": 410.0}

@patch("src.api.pd.read_csv")
def test_nearest_future_date_use(
    mock_read_csv, mock_predictions_csv, fixed_today):

    mock_read_csv.return_value = pd.DataFrame({
        "Date": ["2025-01-20", "2025-01-15", "2025-01-08"],
        "AAPL": [180, 170, 160]})
    response = client.get("/predictions")
    assert response.status_code == 200
    assert response.json()["prediction_date"] == "2025-01-08"
    assert response.json()["predictions"]["AAPL"] == 160.0

def test_get_predictions_csv_not_found(monkeypatch, tmp_path=TestData):
    missing_path = tmp_path / "missing.csv"
    monkeypatch.setattr("src.api.CurrentPreds", missing_path)
    response = client.get("/predictions")

    assert response.status_code == 404
    assert response.json()["detail"] == ("CurrentPredictions.csv not found")

@patch("src.api.pd.read_csv")
def test_get_predictions_no_future_dates(
    mock_read_csv, mock_predictions_csv, fixed_today):

    mock_read_csv.return_value = pd.DataFrame({
        "Date": ["2025-01-02", "2025-01-03", "2025-01-06"],
        "AAPL": [140, 145, 150]})
    response = client.get("/predictions")

    assert response.status_code == 404
    assert response.json()["detail"] == ("No future predictions available")

@patch("src.api.pd.read_csv")
def test_get_predictions_ignores_invalid_dates(
    mock_read_csv, mock_predictions_csv, fixed_today):

    mock_read_csv.return_value = pd.DataFrame({
        "Date": [
            "2025-999-666", "2025-01-07", "another-invalid-date"],
        "AAPL": [100, 150, 200]})
    response = client.get("/predictions")

    assert response.status_code == 200
    assert response.json()["prediction_date"] == "2025-01-07"
    assert response.json()["predictions"]["AAPL"] == 150.0