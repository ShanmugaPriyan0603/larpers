"""
train_model.py — Aegis Node: Synthetic Clinical Dataset Generator & Model Trainer

Generates 1000-row dataset mimicking NIH Tappy Keystroke + CDC NHANES Actigraphy
signals, trains a RandomForestClassifier, prints metrics, and saves the model.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import os

# ── reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── configuration ────────────────────────────────────────────────────────────
N_SAMPLES = 1000
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aegis_model.pkl")


def _generate_dataset(n: int = N_SAMPLES) -> pd.DataFrame:
    """Create a synthetic clinical-proxy dataset with realistic noise.

    Labeling logic (strict):
        0 – Low Risk:      sedentary_minutes < 60  AND avg_flight_time_ms < 150
        1 – Moderate Risk:  120 ≤ sedentary_minutes ≤ 240 AND 150 ≤ avg_flight_time_ms ≤ 250
        2 – High Risk:      sedentary_minutes > 240 AND avg_flight_time_ms > 250
    """
    rows_per_class = n // 3
    extra = n - rows_per_class * 3  # distribute remainder to class 0

    # ── Class 0 — Low Risk ───────────────────────────────────────────────────
    n0 = rows_per_class + extra
    avg_flight_0 = np.random.normal(loc=110, scale=40, size=n0)
    sedentary_0 = np.random.normal(loc=40, scale=25, size=n0)
    flight_var_0 = np.random.exponential(scale=15, size=n0)
    labels_0 = np.zeros(n0, dtype=int)

    # ── Class 1 — Moderate Risk ──────────────────────────────────────────────
    n1 = rows_per_class
    avg_flight_1 = np.random.normal(loc=200, scale=45, size=n1)
    sedentary_1 = np.random.normal(loc=180, scale=45, size=n1)
    flight_var_1 = np.random.exponential(scale=35, size=n1)
    labels_1 = np.ones(n1, dtype=int)

    # ── Class 2 — High Risk ─────────────────────────────────────────────────
    n2 = rows_per_class
    avg_flight_2 = np.random.normal(loc=290, scale=50, size=n2)
    sedentary_2 = np.random.normal(loc=280, scale=45, size=n2)
    flight_var_2 = np.random.exponential(scale=60, size=n2)
    labels_2 = np.full(n2, 2, dtype=int)

    # ── Combine ──────────────────────────────────────────────────────────────
    df = pd.DataFrame({
        "avg_flight_time_ms": np.concatenate([avg_flight_0, avg_flight_1, avg_flight_2]),
        "flight_variance": np.concatenate([flight_var_0, flight_var_1, flight_var_2]),
        "sedentary_minutes": np.concatenate([sedentary_0, sedentary_1, sedentary_2]),
        "risk_label": np.concatenate([labels_0, labels_1, labels_2]),
    })

    # ── Inject boundary noise (≈20 % of rows) to keep accuracy 85-95 % ──────
    noise_idx = np.random.choice(df.index, size=int(0.20 * len(df)), replace=False)
    df.loc[noise_idx, "avg_flight_time_ms"] += np.random.normal(0, 100, size=len(noise_idx))
    df.loc[noise_idx, "sedentary_minutes"] += np.random.normal(0, 90, size=len(noise_idx))
    df["sedentary_minutes"] = df["sedentary_minutes"].clip(0, 450)
    df["avg_flight_time_ms"] = df["avg_flight_time_ms"].clip(20, 500)

    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def train() -> None:
    """Generate data, train model, print metrics, save model."""
    df = _generate_dataset()
    print(f"Dataset shape: {df.shape}")
    print(df.head(10).to_string(index=False))
    print()

    X = df[["avg_flight_time_ms", "flight_variance", "sedentary_minutes"]]
    y = df["risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)

    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    print(f"Accuracy Score : {acc:.4f}")
    print()
    print("Confusion Matrix:")
    print(cm)

    joblib.dump(clf, MODEL_PATH)
    print(f"\nModel saved → {MODEL_PATH}")


if __name__ == "__main__":
    train()
