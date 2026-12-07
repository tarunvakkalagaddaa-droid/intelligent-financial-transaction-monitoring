"""Generate a synthetic transaction dataset with injected suspicious activity."""
import numpy as np
import pandas as pd

import config

CHANNELS = ["ATM", "POS", "ONLINE", "UPI", "WIRE"]
NORMAL_COUNTRIES = ["IN"] * 94 + ["US", "GB", "AE", "SG", "DE", "FR"]


def _txn(rng, cid, ts, amount, channel, country, fraud, kind=""):
    return {
        "customer_id": cid,
        "timestamp": ts,
        "amount": round(float(amount), 2),
        "channel": channel,
        "country": country,
        "is_fraud": int(fraud),
        "fraud_type": kind,
    }


def generate(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-11-01")
    customers = [f"C{i:04d}" for i in range(1, config.N_CUSTOMERS + 1)]
    # each customer has a typical spend level
    cust_mu = {c: rng.uniform(np.log(300), np.log(4000)) for c in customers}

    rows = []
    # --- normal behaviour ---
    for _ in range(config.N_NORMAL_TXNS):
        c = rng.choice(customers)
        day = rng.integers(0, config.DAYS)
        hour = int(np.clip(rng.normal(14, 4), 6, 23))
        ts = start + pd.Timedelta(days=int(day), hours=hour,
                                  minutes=int(rng.integers(0, 60)),
                                  seconds=int(rng.integers(0, 60)))
        amount = rng.lognormal(cust_mu[c], 0.7)
        rows.append(_txn(rng, c, ts, amount, rng.choice(CHANNELS),
                         rng.choice(NORMAL_COUNTRIES), False))

    def rand_day_ts(hour=None):
        d = int(rng.integers(1, config.DAYS - 2))
        h = int(rng.integers(8, 20)) if hour is None else hour
        return start + pd.Timedelta(days=d, hours=h, minutes=int(rng.integers(0, 60)))

    # --- injected suspicious patterns ---
    for c in rng.choice(customers, 8, replace=False):          # very large amounts
        rows.append(_txn(rng, c, rand_day_ts(), rng.uniform(60_000, 200_000),
                         "WIRE", "IN", True, "large_amount"))

    for c in rng.choice(customers, 6, replace=False):          # structuring
        base = rand_day_ts()
        for k in range(int(rng.integers(3, 6))):
            rows.append(_txn(rng, c, base + pd.Timedelta(hours=int(rng.integers(1, 40))),
                             rng.uniform(9_000, 9_900), "ATM", "IN", True, "structuring"))

    for c in rng.choice(customers, 6, replace=False):          # rapid-fire velocity
        base = rand_day_ts()
        for k in range(int(rng.integers(6, 11))):
            rows.append(_txn(rng, c, base + pd.Timedelta(seconds=int(k * rng.integers(15, 55))),
                             rng.uniform(200, 1_500), "ONLINE", "IN", True, "velocity"))

    for c in rng.choice(customers, 6, replace=False):          # high-risk country at night
        rows.append(_txn(rng, c, rand_day_ts(hour=int(rng.integers(0, 5))),
                         rng.uniform(3_000, 25_000), "ONLINE",
                         rng.choice(sorted(config.HIGH_RISK_COUNTRIES)), True, "foreign_night"))

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i:06d}" for i in range(1, len(df) + 1)])
    return df


if __name__ == "__main__":
    out = generate()
    out.to_csv("data/transactions.csv", index=False)
    print(f"Wrote {len(out)} transactions ({out.is_fraud.sum()} injected suspicious).")
