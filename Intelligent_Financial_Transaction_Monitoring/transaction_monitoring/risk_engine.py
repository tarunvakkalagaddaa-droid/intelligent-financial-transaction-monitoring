"""Combine rule points and the ML anomaly score into a risk score and alerts."""
import pandas as pd

import config


def _severity(score: float) -> str:
    for floor, label in config.SEVERITY_BANDS:
        if score >= floor:
            return label
    return "LOW"


def compute_risk(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["risk_score"] = (df["rule_points"] + config.ML_WEIGHT * df["ml_score"]).clip(upper=100).round(1)
    df["alert"] = df["risk_score"] >= config.ALERT_THRESHOLD
    df["severity"] = df["risk_score"].apply(_severity)
    return df


def evaluate(df: pd.DataFrame) -> dict:
    """Precision / recall against the `is_fraud` label (if the data has one)."""
    if "is_fraud" not in df.columns:
        return {}
    tp = int((df["alert"] & (df["is_fraud"] == 1)).sum())
    fp = int((df["alert"] & (df["is_fraud"] == 0)).sum())
    fn = int((~df["alert"] & (df["is_fraud"] == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
