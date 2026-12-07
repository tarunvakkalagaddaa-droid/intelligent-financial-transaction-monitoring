"""Central configuration: thresholds, rule weights and alert levels."""

# ---- Rule thresholds -------------------------------------------------------
HIGH_AMOUNT_THRESHOLD = 50_000          # single transaction above this is flagged
STRUCTURING_RANGE = (9_000, 9_999)      # just under a 10,000 reporting limit
STRUCTURING_MIN_COUNT = 3               # this many in the window => structuring
STRUCTURING_WINDOW_MIN = 7 * 24 * 60    # 7 days (in minutes)
VELOCITY_WINDOW_MIN = 10                # minutes
VELOCITY_MIN_COUNT = 5                  # this many txns in the window => velocity
ODD_HOURS = (0, 4)                      # 00:00 - 04:59 inclusive
ODD_HOURS_MIN_AMOUNT = 1_000
HOME_COUNTRY = "IN"
HIGH_RISK_COUNTRIES = {"KP", "IR", "SY", "MM", "AF"}

# ---- Risk scoring ----------------------------------------------------------
RULE_WEIGHTS = {
    "HIGH_AMOUNT": 35,
    "STRUCTURING": 40,
    "VELOCITY": 50,
    "HIGH_RISK_COUNTRY": 30,
    "ODD_HOURS": 15,
}
ML_WEIGHT = 0.4            # share of the 0-100 ML anomaly score added to risk
ALERT_THRESHOLD = 50       # risk score at/above which an alert is raised
SEVERITY_BANDS = [(80, "HIGH"), (65, "MEDIUM"), (0, "LOW")]

# ---- ML model --------------------------------------------------------------
CONTAMINATION = 0.03
RANDOM_STATE = 42

# ---- Synthetic data --------------------------------------------------------
N_CUSTOMERS = 200
N_NORMAL_TXNS = 6_000
DAYS = 30
