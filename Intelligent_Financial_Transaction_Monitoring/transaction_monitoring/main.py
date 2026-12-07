"""Run the full monitoring pipeline.

Usage:
    python main.py                       # generate synthetic data and analyse it
    python main.py --input my_txns.csv   # analyse your own CSV
Required CSV columns: txn_id, customer_id, timestamp, amount, channel, country
(optional: is_fraud label, used only for evaluation)
"""
import argparse
from pathlib import Path

import pandas as pd

import config
from anomaly_model import score_anomalies
from data_generator import generate
from report import write_reports
from risk_engine import compute_risk, evaluate
from rules import apply_rules

REQUIRED = {"txn_id", "customer_id", "timestamp", "amount", "channel", "country"}


def load(path: str | None) -> pd.DataFrame:
    if path is None:
        df = generate()
        Path("data").mkdir(exist_ok=True)
        df.to_csv("data/transactions.csv", index=False)
        print(f"Generated synthetic data -> data/transactions.csv ({len(df)} rows)")
    else:
        df = pd.read_csv(path)
        missing = REQUIRED - set(df.columns)
        if missing:
            raise SystemExit(f"Input is missing columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def run(path: str | None = None, out_dir: str = "output") -> pd.DataFrame:
    df = load(path)
    df = apply_rules(df)
    df = score_anomalies(df)
    df = compute_risk(df)
    metrics = evaluate(df)
    write_reports(df, metrics, out_dir)

    print(f"Transactions: {len(df)} | Alerts: {int(df['alert'].sum())}")
    print("By severity:", df[df['alert']]['severity'].value_counts().to_dict())
    if metrics:
        print("Evaluation:", metrics)
    print(f"Reports written to ./{out_dir}/ (alerts.csv, summary.json, report.html)")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Intelligent Financial Transaction Monitoring")
    ap.add_argument("--input", help="CSV of transactions (default: generate synthetic data)")
    ap.add_argument("--out", default="output", help="output directory")
    args = ap.parse_args()
    run(args.input, args.out)
