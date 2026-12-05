import pytest
import pandas as pd
from settings import TestData
from unittest.mock import patch
from model.train import train_prophet_models, save_models


def test_forecast_horizon_less_than_one(tmp_path=TestData):
    csv_file = tmp_path / "stock.csv"
    pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=10),
        "AAPL": range(10)}).to_csv(csv_file, index=False)
    with pytest.raises(
        ValueError,
        match="forecast_horizon must be at least 1"
    ):
        train_prophet_models(csv_file, forecast_horizon=0)

@patch("model.train.model_to_json")
def test_save_models_creates_json_files(mock_serialize, tmp_path=TestData):
    mock_serialize.return_value = '{"model": "test"}'
    models = {
        "AAPL": object(),
        "MSFT": object()}
    save_models(models, tmp_path)

    assert (tmp_path / "AAPL.json").exists()
    assert (tmp_path / "MSFT.json").exists()
    assert (tmp_path / "AAPL.json").read_text() == '{"model": "test"}'
    assert (tmp_path / "MSFT.json").read_text() == '{"model": "test"}'
    assert mock_serialize.call_count == 2