import pandas as pd
from datetime import datetime
from pathlib import Path
from settings import CurrentPreds, PredLogs, DataHistory

def pred_logs(next_day_preds, filename="data/datasets/PredictionHistory.csv"):

    predictions, target_date = next_day_preds

    # Create a new log entry
    log_entry = {
        "Current Date": pd.Timestamp.now().normalize(),
        "Target Date": pd.to_datetime(target_date).normalize()
    }

    # Add predicted and actual columns for each ticker
    for ticker, price in predictions.items():
        log_entry[f"{ticker} Pred"] = price
        log_entry[f"{ticker} Actual"] = None

    # Convert to DataFrame
    new_log = pd.DataFrame([log_entry])

    # Create or append CSV
    if Path(filename).exists():

        existing_logs = pd.read_csv(filename)

        logs = pd.concat(
            [existing_logs, new_log],
            ignore_index=True
        )

    else:
        logs = new_log

    # Save
    logs.to_csv(filename, index=False)

    return logs


def update_logs_preds(currentpreds=CurrentPreds, LogsFile=PredLogs):

    currentpreds = pd.read_csv(currentpreds)
    LogsFile = Path(LogsFile)

    if not LogsFile.exists():
        # Create logs from CurrentPreds
        logs = currentpreds.copy()

        logs = logs.drop(columns=["Unnamed: 0"])
        for col in currentpreds.columns:
            if col != "Date":
                logs.rename(columns={col: f"Pred_{col}"}, inplace=True)
                logs[f"Act_{col}"] = None
        if "Pred_Unnamed: 0" in logs.columns:
            logs = logs.drop(columns=["Pred_Unnamed: 0"])
        if "Act_Unnamed: 0" in logs.columns:
            logs = logs.drop(columns=["Act_Unnamed: 0"])

    else:
        # Load existing logs
        logs = pd.read_csv(LogsFile)

        # Create new rows
        new_rows = pd.DataFrame()
        new_rows["Date"] = currentpreds["Date"]

        for col in currentpreds.columns:
            if col not in ["Date", "Unnamed: 0"]:
                new_rows[f"Pred_{col}"] = currentpreds[col].values
                new_rows[f"Act_{col}"] = None

        logs = pd.concat([logs, new_rows], ignore_index=True)

    # Save logs
    logs.to_csv(LogsFile, index=False)


def update_logs_acts(datahistory=DataHistory, LogsFile=PredLogs):

    datahistory = pd.read_csv(datahistory)
    LogsFile = Path(LogsFile)

    PredLogs = pd.read_csv(LogsFile)

    # Ensure dates have matching types
    PredLogs["Date"] = pd.to_datetime(PredLogs["Date"])
    datahistory["Date"] = pd.to_datetime(datahistory["Date"])

    # Match dates
    history = datahistory.set_index("Date")

    for col in datahistory.columns:
        if col in ["Date", "Unnamed: 0"]:
            continue

        pred_col = f"Pred_{col}"
        act_col = f"Act_{col}"

        if act_col not in PredLogs.columns:
            continue

        # Find rows where actual values are missing
        mask = PredLogs[act_col].isna()

        # Find dates that exist in datahistory
        matched = mask & PredLogs["Date"].isin(history.index)

        # Fill actual values
        PredLogs.loc[matched, act_col] = (
            PredLogs.loc[matched, "Date"]
            .map(history[col])
        )

    # Save updated logs
    PredLogs.to_csv(LogsFile, index=False)