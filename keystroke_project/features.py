import pandas as pd
import numpy as np

def safe_cv(series: pd.Series) -> float:
    """Compute coefficient of variation safely (std / mean)."""
    mean_val = series.mean()
    if mean_val == 0 or pd.isna(mean_val):
        return 0.0
    return series.std() / mean_val


def compute_iqr(series: pd.Series) -> float:
    """Compute interquartile range (Q3 - Q1)."""
    q75, q25 = np.percentile(series.dropna(), [75, 25])
    return q75 - q25


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Given a keystroke DataFrame for a session, compute feature summary.

    Features include mean/var of hold/flight times, error frequency, and
    inter-key interval variability.
    The input DataFrame is expected to have columns: hold_time, flight_time,
    error, session_id, label.
    """
    grouped = df.groupby("session_id")

    features = grouped.agg(
        hold_mean=("hold_time", "mean"),
        hold_std=("hold_time", "std"),
        flight_mean=("flight_time", "mean"),
        flight_std=("flight_time", "std"),
        error_rate=("error", "mean"),
        n_keys=("hold_time", "count"),
        label=("label", "first"),
    )
    features.fillna(0, inplace=True)
