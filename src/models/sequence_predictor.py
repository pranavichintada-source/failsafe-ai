import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.models.sequence_builder import create_sequences
from src.data.load_data import load_turbofan_data
from src.data.preprocess import (
    add_rul,
    add_failure_within_horizon,
    add_temporal_features,
)


def flatten_sequences(X_seq: np.ndarray) -> np.ndarray:
    n_samples, window_size, n_features = X_seq.shape
    return X_seq.reshape(n_samples, window_size * n_features)


def train_sequence_model(
    X_seq: np.ndarray,
    y_seq: np.ndarray,
):
    X_flat = flatten_sequences(X_seq)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y_seq,
        test_size=0.2,
        random_state=42,
        stratify=y_seq,
    )

    base_model = LogisticRegression(max_iter=3000)
    model = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== SEQUENCE MODEL PERFORMANCE ===")
    print(classification_report(y_test, y_pred))

    return model, scaler


def predict_sequence_probability(model, scaler, X_seq: np.ndarray):
    X_flat = flatten_sequences(X_seq)
    X_scaled = scaler.transform(X_flat)

    probs = model.predict_proba(X_scaled)[:, 1].clip(0.001, 0.999)
    return probs


if __name__ == "__main__":
    df = load_turbofan_data("data/raw/train_FD001.txt")
    df = add_rul(df)
    df = add_failure_within_horizon(df, horizon=30)
    df = add_temporal_features(df, window=5)

    feature_cols = [
        col for col in df.columns
        if col.startswith("sensor_") or "roll" in col or "delta" in col
    ]

    X_seq, y_seq = create_sequences(
        df,
        feature_cols=feature_cols,
        target_col="failure_within_horizon",
        window_size=5,
    )

    model, scaler = train_sequence_model(X_seq, y_seq)

    probs = predict_sequence_probability(model, scaler, X_seq)

    print("\nFirst 5 sequence probabilities:")
    print(probs[:5])