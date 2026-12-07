"""Rule-based detection. Each rule adds a boolean column prefixed with 'rule_'."""
import numpy as np
import pandas as pd

import config


def rolling_count(df: pd.DataFrame, window_min: int, mask=None) -> pd.Series:
    """For every row, count the customer's transactions in the preceding
    `window_min` minutes (inclusive of the row itself). If `mask` is given,
    only rows where mask is True are counted/considered; others get 0.
    `df` must be sorted by timestamp."""
    out = pd.Series(0, index=df.index, dtype="int64")
    sub = df if mask is None else df[mask]
    for _, g in sub.groupby("customer_id", sort=False):
        # seconds since epoch, independent of the datetime64 resolution
        t = ((g["timestamp"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy()
        start_idx = np.searchsorted(t, t - window_min * 60, side="left")
        out.loc[g.index] = np.arange(len(t)) - start_idx + 1
    return out


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    lo, hi = config.STRUCTURING_RANGE

    df["rule_HIGH_AMOUNT"] = df["amount"] >= config.HIGH_AMOUNT_THRESHOLD

    in_range = df["amount"].between(lo, hi)
    struct_cnt = rolling_count(df, config.STRUCTURING_WINDOW_MIN, mask=in_range)
    df["rule_STRUCTURING"] = in_range & (struct_cnt >= config.STRUCTURING_MIN_COUNT)

    df["velocity_count"] = rolling_count(df, config.VELOCITY_WINDOW_MIN)
    df["rule_VELOCITY"] = df["velocity_count"] >= config.VELOCITY_MIN_COUNT

    df["rule_HIGH_RISK_COUNTRY"] = df["country"].isin(config.HIGH_RISK_COUNTRIES)

    h = df["timestamp"].dt.hour
    df["rule_ODD_HOURS"] = (h.between(*config.ODD_HOURS)
                            & (df["amount"] >= config.ODD_HOURS_MIN_AMOUNT))

    rule_cols = [c for c in df.columns if c.startswith("rule_")]
    df["rule_points"] = sum(
        df[f"rule_{name}"].astype(int) * w for name, w in config.RULE_WEIGHTS.items()
    )
    df["triggered_rules"] = df[rule_cols].apply(
        lambda r: ",".join(c[5:] for c in rule_cols if r[c]), axis=1
    )
    return df
