# Intelligent Financial Transaction Monitoring

A simple, end-to-end base project that flags suspicious financial transactions by combining
**rule-based checks** with **machine-learning anomaly detection**.

## How it works

1. **Data** – `data_generator.py` creates synthetic transactions (or supply your own CSV) with
   injected suspicious patterns: very large amounts, structuring, rapid-fire bursts, and
   high-risk-country activity at night.
2. **Rules** (`rules.py`) – HIGH_AMOUNT, STRUCTURING, VELOCITY, HIGH_RISK_COUNTRY, ODD_HOURS.
3. **ML** (`anomaly_model.py`) – Isolation Forest on amount, customer-relative amount z-score,
   time of day, velocity, country and channel features. Output is a 0-100 anomaly score.
4. **Risk engine** (`risk_engine.py`) – `risk = rule points + 0.4 x ML score` (capped at 100);
   risk >= 50 raises an alert with severity LOW / MEDIUM / HIGH.
5. **Reports** (`report.py`) – `alerts.csv`, `scored_transactions.csv`, `summary.json`, `report.html`.

All thresholds and weights live in `config.py`.

## Setup & run

```bash
pip install -r requirements.txt
python main.py                      # synthetic data end-to-end
python main.py --input my.csv       # your own data
python -m unittest discover tests   # run tests
```

Input CSV columns: `txn_id, customer_id, timestamp, amount, channel, country`
(optional `is_fraud` 0/1 label — used only to print precision / recall).

Open `output/report.html` in a browser to view the results.

## Project structure

```
config.py          thresholds, weights
data_generator.py  synthetic data
rules.py           rule engine
anomaly_model.py   Isolation Forest
risk_engine.py     scoring + evaluation
report.py          CSV / JSON / HTML output
main.py            pipeline entry point
tests/             unit tests for rules
```

## Ideas for extending

- Add a supervised model (e.g. Random Forest / XGBoost) when labelled fraud data exists
- Add a Streamlit dashboard, or a REST API with FastAPI for real-time scoring
- Persist transactions in a database and stream them via Kafka
- Add device / IP / beneficiary features and graph-based detection
