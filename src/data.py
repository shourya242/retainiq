"""Data contract and leakage-conscious feature engineering."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Customer Churn.csv"
TARGET = "churn"
# Deliberately exclude age, age group, current activity status and the opaque
# calculated customer-value score. Use interpretable service/usage signals.
FEATURES = ["call_failure", "complains", "subscription_length", "charge_amount",
            "seconds_of_use", "frequency_of_use", "frequency_of_sms",
            "distinct_called_numbers", "tariff_plan"]
ENGINEERED = ["seconds_per_call", "failure_per_call", "sms_per_call"]
RANGES = {"complains": (0, 1), "tariff_plan": (1, 2), "charge_amount": (0, 10)}
EXCLUDED = ["age", "age_group", "status", "customer_value"]

def canonicalize(df):
    result = df.copy()
    result.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in result.columns]
    if result.columns.duplicated().any():
        raise ValueError("Duplicate column names after normalization.")
    return result

def validate_features(df):
    df = canonicalize(df)
    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if any(pd.api.types.is_bool_dtype(df[c]) or df[c].map(lambda v: isinstance(v, (bool, np.bool_))).any() for c in FEATURES):
        raise ValueError("Boolean values are not valid integer features.")
    x = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if x.empty or not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Provide at least one row with finite numeric values in all required columns.")
    if (x < 0).any().any() or (x % 1 != 0).any().any():
        raise ValueError("All nine raw features must be non-negative integers.")
    if (x.subscription_length < 1).any():
        raise ValueError("Subscription length must be at least one month.")
    for c, (lo, hi) in RANGES.items():
        if not x[c].between(lo, hi).all():
            raise ValueError(f"{c} must be between {lo} and {hi}.")
    if (x > 1_000_000_000).any().any():
        raise ValueError("Raw feature values must not exceed 1 billion.")
    return x.astype("int64")

def engineer(df):
    x = validate_features(df)
    # Denominator 1 for zero calls: retain zero-call rows without infinity.
    denom = x.frequency_of_use.clip(lower=1)
    x = x.assign(seconds_per_call=x.seconds_of_use / denom,
                 failure_per_call=x.call_failure / denom,
                 sms_per_call=x.frequency_of_sms / denom)
    return x

def load_data(path=DATA):
    df = canonicalize(pd.read_csv(path))
    validate_features(df)
    if TARGET not in df or not df[TARGET].isin([0, 1]).all():
        raise ValueError("Churn target must be binary.")
    return df

def group_fingerprints(df):
    """Identical input profiles cannot occur on both sides of a split."""
    return pd.util.hash_pandas_object(validate_features(df), index=False).to_numpy()
