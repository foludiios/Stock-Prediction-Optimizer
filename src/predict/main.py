from data.fetch_data import pull_stock_data, clean_stock_data, updated_stock_prices
from model.train import train_prophet_models, save_models, load_models
from settings import DataHistory, CurrentPreds, PredLogs
from src.predict.prediction import predict_next_days
import pandas as pd
from data.logs import update_logs_preds, update_logs_acts
from pathlib import Path
from src.optimize.optimizer import update_returns, optimize_portfolio


def pull():
    pull = pull_stock_data()
    pull = clean_stock_data(pull)
    pull.to_csv(DataHistory, index=False)

def train_and_save_models(datahistory=DataHistory):
    models = train_prophet_models(datahistory)
    save_models(models)

def predict(datahistory=DataHistory, currentpreds=CurrentPreds):
    models = load_models()
    prediction = predict_next_days(models, datahistory)
    pred_df = pd.DataFrame(prediction).T.reset_index().rename(columns={'index': 'Date'})

    pred_df.to_csv(currentpreds)

def run_pipeline():
    pull()
    if Path(PredLogs).exists():
        update_logs_acts()
    train_and_save_models()
    predict()
    update_returns(), 
    optimize_portfolio(),
    update_logs_preds()


if __name__ == "__main__":
    run_pipeline()