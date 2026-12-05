import pytest
import numpy as np
import pandas as pd
from data.logs import update_logs_preds, update_logs_acts
from settings import TestData
from data.fetch_data import pull_stock_data, clean_stock_data, split_stock_data
from data.analyze_data import detect_seasonality_type, detect_trend_type

def test_pull_data():
    stock_data = pull_stock_data()
    assert not stock_data.empty

def test_stock_pull_empty():
    with pytest.raises(ValueError):
        pull_stock_data()

def test_seasonality():
    seasonality = detect_seasonality_type()
    assert seasonality in ("multiplicative", "additive")

def test_trend():
    trend = detect_trend_type()
    assert trend in ("linear", "logistic")

def test_seasonality_insufficient_observations():
    series = np.random.normal(size=30)
    with pytest.raises(ValueError, match="Not enough observations"):
        detect_seasonality_type(series, period=12, window_size=12)

def test_detect_multiplicative_seasonality():
    np.random.seed(42)
    period, n, t, trend = 12, 1200, np.arange(n), 100 + 0.5 * t
    seasonal = (1 + 0.2 * np.sin(2 * np.pi * t / period))

    noise, series = np.random.normal(0, 0.5, n), trend * seasonal + noise
    result = detect_seasonality_type(series, period=period, window_size=period * 2)
    assert result == "multiplicative"

def test_detect_additive_seasonality():
    np.random.seed(42)
    period, n, t, trend = 12, 1200, np.arange(n), 100 + 0.5 * t
    seasonal = (10 * np.sin(2 * np.pi * t / period))

    noise, series = np.random.normal(0, 0.5, n), trend + seasonal + noise
    result = detect_seasonality_type(series, period=period, window_size=period * 2)
    assert result == "additive"

def test_clean_remove_dupli_dates():
    stock_prices = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-01", "2024-01-02", "2024-01-01", "2024-01-03"
        ]),
        "AAPL": [100, 102, 105, 108]
    })
    result = clean_stock_data(stock_prices)

    assert len(result) == 3
    assert result["Date"].is_unique

def test_split_data_sorts_chronologically():
    stock_data = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-05", "2024-01-01", "2024-01-04",
            "2024-01-02", "2024-01-03"]),
        "AAPL": [105, 101, 104, 102, 103]
    })

    train, validation, test = split_stock_data(stock_data)
    combined = pd.concat([train, validation, test])
    assert combined["Date"].is_monotonic_increasing

def test_split_data_for_temporal_leakage():
    stock_data = pd.DataFrame({
        "Date": pd.date_range("2020-01-01",periods=100),
        "AAPL": np.arange(100)})
    train, validation, test = split_stock_data(stock_data)

    assert train["Date"].max() < validation["Date"].min()
    assert validation["Date"].max() < test["Date"].min()

def test_split_data_for_overlapping_dates():
    stock_data = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=100),
        "AAPL": np.arange(100)})
    train, validation, test = split_stock_data(stock_data)
    train_dates = set(train["Date"])
    validation_dates = set(validation["Date"])
    test_dates = set(test["Date"])

    assert train_dates.isdisjoint(validation_dates)
    assert train_dates.isdisjoint(test_dates)
    assert validation_dates.isdisjoint(test_dates)

def test_log_creation(tmp_path=TestData):
    current_preds = pd.DataFrame({
        "Unnamed: 0": [0, 1, 2],
        "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "AAPL": [100, 105, 110],
        "MSFT": [200, 205, 210]})
    current_file = tmp_path/"current_preds.csv"
    logs_file = tmp_path/"pred_logs.csv"
    current_preds.to_csv(current_file, index=False)

    update_logs_preds(
        currentpreds=current_file,
        LogsFile=logs_file)
    
    assert logs_file.exists()
    result = pd.read_csv(logs_file)
    assert "Date" in result.columns
    assert "Pred_AAPL" in result.columns
    assert "Pred_MSFT" in result.column
    assert "Act_AAPL" in result.columns
    assert "Act_MSFT" in result.columns
    assert "Unnamed: 0" not in result.columns
    assert len(result) == 3

def test_update_logs_preds(tmp_path=TestData):
    current_preds = pd.DataFrame({
        "Date": ["2024-01-03"],
        "AAPL": [110]})
    existing_logs = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02"],
        "Pred_AAPL": [100, 105],
        "Act_AAPL": [99, 104]})
    current_file = tmp_path / "current_preds.csv"
    logs_file = tmp_path / "pred_logs.csv"
    current_preds.to_csv(current_file, index=False)
    existing_logs.to_csv(logs_file, index=False)
    update_logs_preds(current_file, logs_file)
    result = pd.read_csv(logs_file)
    
    assert len(result) == 3
    assert result["Pred_AAPL"].tolist() == [100, 105, 110]
    assert result["Act_AAPL"].iloc[:2].tolist() == [99, 104]
    assert pd.isna(result["Act_AAPL"].iloc[2])


def test_update_logs_acts(tmp_path=TestData):
    datahistory = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "AAPL": [101, 106, 111]})
    pred_logs = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "Pred_AAPL": [100, 105, 110],
        "Act_AAPL": [None, None, None]})
    history_file = tmp_path / "history.csv"
    logs_file = tmp_path / "logs.csv"
    datahistory.to_csv(history_file, index=False)
    pred_logs.to_csv(logs_file, index=False)

    update_logs_acts(
        datahistory=history_file, 
        LogsFile=logs_file)
    result = pd.read_csv(logs_file)
    assert result["Act_AAPL"].tolist() == [101, 106, 111]