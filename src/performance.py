
import pandas as pd
from settings import PredLogs


def get_completed_predictions(log=PredLogs):
    df = pd.read_csv(log)
    pred_stocks = {
        col.replace("Pred_", "", 1)
        for col in df.columns
        if col.startswith("Pred_")}
    act_stocks = {
        col.replace("Act_", "", 1)
        for col in df.columns
        if col.startswith("Act_")}
    stocks = sorted(pred_stocks & act_stocks)
    if not stocks:
        return pd.DataFrame(columns=["Date", "Pred", "Act"])
    pred_cols = [f"Pred_{stock}" for stock in stocks]
    act_cols = [f"Act_{stock}" for stock in stocks]
    completed = df.dropna(subset=pred_cols + act_cols).copy()
    comparisons = []
    for _, row in completed.iterrows():
        comparisons.append({
            "Date": pd.to_datetime(row["Date"]).strftime("%Y-%m-%d"),
            "Pred": {
                stock: round(float(row[f"Pred_{stock}"]), 2)
                for stock in stocks},
            "Act": {
                stock: round(float(row[f"Act_{stock}"]), 2)
                for stock in stocks}})
    return pd.DataFrame(comparisons, columns=["Date", "Pred", "Act"])
