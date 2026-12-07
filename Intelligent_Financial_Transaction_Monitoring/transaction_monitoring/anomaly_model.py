"""Unsupervised anomaly detection with Isolation Forest."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import config


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    log_amt = np.log1p(df["amount"])
    grp = log_amt.groupby(df["customer_id"])
    mean, std = grp.transform("mean"), grp.transform("std").fillna(1.0).replace(0, 1.0)
    hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60

    feats = pd.DataFrame({
        "log_amount": log_amt,
        "amount_zscore": (log_amt - mean) / std,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "velocity_count": df["velocity_count"],
        "is_foreign": (df["country"] != config.HOME_COUNTRY).astype(int),
        "is_high_risk_country": df["country"].isin(config.HIGH_RISK_COUNTRIES).astype(int),
    }, index=df.index)
    channels = pd.get_dummies(df["channel"], prefix="ch").astype(int)
    return pd.concat([feats, channels], axis=1)


def score_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Adds `ml_score` (0-100, higher = more anomalous)."""
    df = df.copy()
    X = StandardScaler().fit_transform(build_features(df))
    model = IsolationForest(
        n_estimators=200,
        contamination=config.CONTAMINATION,
        random_state=config.RANDOM_STATE,
    ).fit(X)
    raw = -model.score_samples(X)                       # higher = more anomalous
    df["ml_score"] = 100 * (raw - raw.min()) / (raw.max() - raw.min())
    df["ml_anomaly"] = model.predict(X) == -1
    return df
