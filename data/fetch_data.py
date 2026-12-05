import yfinance as yf
import pandas as pd
from settings import TICKERS, PERIOD
from typing import Tuple

def pull_stock_data() -> pd.DataFrame:
    """
    Retrieve historical closing stock prices for a predefined
    list of tickers over the last five years.

    Returns:
        pd.DataFrame: A DataFrame containing the historical
        closing prices for each ticker.

    Raises:
        Exception: If stock data cannot be retrieved.
    """

    try:
        raw_data = yf.download(
            tickers=TICKERS,
            period=PERIOD,
            auto_adjust=True)

        if raw_data.empty:
            raise ValueError("No stock data returned.")
        
        stock_prices = raw_data["Close"]
        stock_prices.columns = [i for i in stock_prices.columns]
        stock_prices = stock_prices.reset_index()

        if stock_prices.empty:
            raise ValueError("No stock data returned.")
        return stock_prices

    except Exception as error:
        raise RuntimeError(
            f"Failed to retrieve stock data: {error}"
        ) from error


def clean_stock_data(stock_prices: pd.DataFrame) -> pd.DataFrame:
    """
    Clean historical stock price data.
    
    Args:
        stock_prices: DataFrame containing historical stock prices.
        
    Returns:
        pd.DataFrame: Cleaned stock price data with missing
        rows and duplicate dates removed.
    """
    
    if not isinstance(stock_prices, pd.DataFrame):
        raise TypeError("stock_prices must be a pandas DataFrame.")
    
    stock_prices = stock_prices.dropna(subset=["Date"])
    stock_prices = stock_prices.drop_duplicates(subset=["Date"], keep="last")

    return stock_prices


def split_stock_data(stock_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split stock price data chronologically into training,
    validation, and testing datasets.

    Args:
        stock_data: DataFrame containing historical stock prices
            and a Date column.

    Returns:
        Tuple containing:
            - Training dataset (70%)
            - Validation dataset (15%)
            - Testing dataset (15%)

    Raises:
        TypeError: If input is not a pandas DataFrame.
        ValueError: If Date column is missing or data is empty.
    """

    if not isinstance(stock_data, pd.DataFrame):
        raise TypeError("stock_data must be a pandas DataFrame.")

    if "Date" not in stock_data.columns:
        raise ValueError("DataFrame must contain a Date column.")

    if stock_data.empty:
        raise ValueError("Cannot split an empty DataFrame.")

    # Sort chronologically
    stock_data = stock_data.sort_values(
        by="Date"
    ).reset_index(drop=True)

    # Calculate split indices
    train_end = int(len(stock_data) * 0.70)
    val_end = int(len(stock_data) * 0.85)

    # Split datasets
    train_data = stock_data.iloc[:train_end]
    val_data = stock_data.iloc[train_end:val_end]
    test_data = stock_data.iloc[val_end:]

    return train_data, val_data, test_data


def updated_stock_prices(day=5):
    latest_rows = yf.download(
        tickers=TICKERS,
        period="5d",
        auto_adjust=True
    )["Close"].reset_index()
    latest_rows.columns = list(latest_rows.columns)
    
    return latest_rows

#historical_data = pull_stock_data()
#historical_data = clean_stock_data(historical_data)
#historical_data.to_csv("data/datasets/DataHistory.csv")