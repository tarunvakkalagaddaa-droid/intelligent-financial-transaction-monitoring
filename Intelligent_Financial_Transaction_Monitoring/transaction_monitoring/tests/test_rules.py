import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rules import apply_rules  # noqa: E402


def make(rows):
    df = pd.DataFrame(rows, columns=["customer_id", "timestamp", "amount", "channel", "country"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["txn_id"] = range(len(df))
    return df.sort_values("timestamp").reset_index(drop=True)


class RuleTests(unittest.TestCase):
    def test_high_amount(self):
        df = apply_rules(make([("A", "2026-11-02 12:00", 75_000, "WIRE", "IN")]))
        self.assertTrue(df.loc[0, "rule_HIGH_AMOUNT"])

    def test_velocity(self):
        rows = [("A", f"2026-11-02 12:00:{s:02d}", 100, "ONLINE", "IN") for s in range(0, 50, 10)]
        df = apply_rules(make(rows))
        self.assertTrue(df["rule_VELOCITY"].iloc[-1])

    def test_structuring(self):
        rows = [("A", f"2026-11-0{d} 11:00", 9_500, "ATM", "IN") for d in (2, 3, 4)]
        df = apply_rules(make(rows))
        self.assertTrue(df["rule_STRUCTURING"].iloc[-1])

    def test_high_risk_country(self):
        df = apply_rules(make([("A", "2026-11-02 12:00", 500, "ONLINE", "KP")]))
        self.assertTrue(df.loc[0, "rule_HIGH_RISK_COUNTRY"])

    def test_normal_transaction_not_flagged(self):
        df = apply_rules(make([("A", "2026-11-02 14:00", 800, "POS", "IN")]))
        self.assertEqual(df.loc[0, "rule_points"], 0)


if __name__ == "__main__":
    unittest.main()
