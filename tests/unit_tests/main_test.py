import pytest
import pandas as pd
from unittest.mock import patch, MagicMock, call
from predict import main
from settings import TestData

@patch("main.pull_stock_data")
@patch("main.clean_stock_data")
def test_pull_fetches_and_cleans_stock_data(mock_clean, mock_fetch):
    raw_data = MagicMock()
    cleaned_data = MagicMock()

    mock_fetch.return_value = raw_data
    mock_clean.return_value = cleaned_data
    main.pull()

    mock_fetch.assert_called_once()
    mock_clean.assert_called_once_with(raw_data)
    cleaned_data.to_csv.assert_called_once_with(main.DataHistory)

@patch("main.save_models")
@patch("main.train_prophet_models")
def test_train_and_save_models(mock_train, mock_save, tmp_path=TestData):
    datahistory = tmp_path / "historical.csv"
    fake_models = {
        "AAPL": MagicMock(),
        "MSFT": MagicMock()}
    mock_train.return_value = fake_models
    main.train_and_save_models(datahistory)
    mock_train.assert_called_once_with(datahistory)
    mock_save.assert_called_once_with(fake_models)

@patch("main.predict_next_days")
@patch("main.load_models")
def test_predict_saves_predictions_to_csv(
    mock_load, mock_predict, tmp_path=TestData):

    datahistory = tmp_path / "historical.csv"
    currentpreds = tmp_path / "predictions.csv"
    fake_models = {
        "AAPL": MagicMock(),
        "MSFT": MagicMock()}
    fake_predictions = {
        "2025-01-07": {"AAPL": 150, "MSFT": 420},
        "2025-01-08": {"AAPL": 155, "MSFT": 425}}
    mock_load.return_value = fake_models
    mock_predict.return_value = fake_predictions
    main.predict(datahistory, currentpreds)

    mock_load.assert_called_once()
    mock_predict.assert_called_once_with(fake_models, datahistory)

    # Check that the predictions were actually saved
    assert currentpreds.exists()
    saved_data = pd.read_csv(currentpreds)
    assert "Date" in saved_data.columns
    assert "AAPL" in saved_data.columns
    assert "MSFT" in saved_data.columns
    assert saved_data.iloc[0]["AAPL"] == 150
    assert saved_data.iloc[0]["MSFT"] == 420

@patch("main.update_logs_preds")
@patch("main.predict")
@patch("main.train_and_save_models")
@patch("main.update_logs_acts")
@patch("main.pull")
def test_run_pipeline_executes_correct_order(
    mock_pull, mock_logs_acts, mock_train,
    mock_predict, mock_logs_preds, monkeypatch, tmp_path=TestData):

    pred_logs = tmp_path / "prediction_logs.csv"
    pred_logs.touch()
    monkeypatch.setattr("main.PredLogs", pred_logs)

    execution_order = []

    mock_pull.side_effect = lambda: execution_order.append("pull")
    mock_logs_acts.side_effect = lambda: execution_order.append("logs_acts")
    mock_train.side_effect = lambda: execution_order.append("train")
    mock_predict.side_effect = lambda: execution_order.append("predict")
    mock_logs_preds.side_effect = lambda: execution_order.append("logs_preds")

    main.run_pipeline()

    assert execution_order == [
        "pull", "logs_acts", "train", "predict", "logs_preds"]