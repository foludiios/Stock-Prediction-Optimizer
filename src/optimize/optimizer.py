from settings import DataHistory, CurrentPreds, ReturnsData, MarkoSpread
import pandas as pd
import numpy as np
from scipy.optimize import minimize


def calculate_covariance(data_path=DataHistory):
    prices = pd.read_csv(data_path)
    prices = prices.drop(
        columns=["Unnamed: 0"], errors="ignore")
    prices = prices.drop(
        columns=["Date"], errors="ignore")
    prices = prices.apply(
        pd.to_numeric, errors="coerce")
    returns = prices.pct_change().dropna()
    covariance = returns.cov()

    return covariance
#covariance = calculate_covariance()

def update_returns(
        datahistory=DataHistory, currentpreds=CurrentPreds, 
        returnsdata=ReturnsData):

    dh = pd.read_csv(datahistory)
    cp = pd.read_csv(currentpreds)

    base_dict = {}
    for i in dh.columns:
        if i not in ("Unnamed: 0", "Date"):
            base_dict[i] = dh.iloc[-1][i]
    cols = list(base_dict.keys())
    cp[cols] = ((cp[cols] - base_dict) / base_dict) * 100

    if "Unnamed: 0" in cp.columns:
        cp.drop(columns=["Unnamed: 0"]).to_csv(returnsdata, index=False)
    else:
        cp.to_csv(returnsdata, index=False)


def optimize_portfolio(
    returnsdata=ReturnsData,
    datahistory=DataHistory, output_csv=MarkoSpread,
    risk_aversion=5.0, max_weight=0.40, lookback=252):
    
    predictions = pd.read_csv(returnsdata)
    prices = pd.read_csv(datahistory)

    predictions = predictions.drop(columns=["Unnamed: 0"], errors="ignore")
    prices = prices.drop(columns=["Unnamed: 0"], errors="ignore")

    stocks = [
        col for col in predictions.columns
        if col != "Date" and col in prices.columns]
    if not stocks:
        raise ValueError("No matching stocks found.")
    if max_weight * len(stocks) < 1:
        raise ValueError(
            "Maximum allocation is too low to allocate "
            "100% of the portfolio.")
    historical_returns = (
        prices.set_index("Date")[stocks].pct_change().dropna())
    allocations = []

    for _, row in predictions.iterrows():
        date = row["Date"]
        mu = row[stocks].astype(float) / 100.0

        available_returns = historical_returns[
            historical_returns.index < date].tail(lookback)
        if len(available_returns) < 30:
            raise ValueError(
                f"Insufficient historical data for {date}")

        covariance = available_returns.cov().to_numpy().copy()
        covariance += np.eye(len(stocks)) * 1e-8
        expected = mu.values
        n = len(stocks)

        def objective(weights):
            portfolio_return = np.dot(weights, expected)
            portfolio_risk = (
                weights.T @ covariance @ weights)
            return (
                -portfolio_return
                + risk_aversion * portfolio_risk)
        constraints = [
            {"type": "eq",
             "fun": lambda weights: np.sum(weights) - 1}]
        bounds = [(0, max_weight)] * n
        initial_weights = np.ones(n) / n

        result = minimize(
            objective,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": 1000,
                "ftol": 1e-9
            }
        )

        if not result.success:
            raise RuntimeError(
                f"Optimization failed for {date}: "
                f"{result.message}")
        optimized_weights = result.x * 100
        allocations.append({
            "Date": date,
            **dict(zip(stocks, optimized_weights))})
    optimized_df = pd.DataFrame(allocations)

    optimized_df = optimized_df[["Date"] + stocks]

    if output_csv:
        optimized_df.to_csv(output_csv, index=False)
