import argparse
import pandas as pd
from src.pipeline import clean_dataset, train_lstm

parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True, help="Path to the original Kaggle CSV")
parser.add_argument("--window", type=int, default=12)
parser.add_argument("--epochs", type=int, default=35)
args = parser.parse_args()

raw = pd.read_csv(args.csv)
clean, report = clean_dataset(raw)
clean.to_csv("data/cleaned_predictive_maintenance.csv", index=False)
print("Cleaning report:", report)
metrics, history, results = train_lstm(clean, window=args.window, epochs=args.epochs)
results.to_csv("data/lstm_test_predictions.csv", index=False)
print("Evaluation:", metrics)
print("Saved model files in ./models")
