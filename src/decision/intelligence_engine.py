import pandas as pd

from src.data.load_data import load_turbofan_data
from src.data.preprocess import (
    add_rul,
    add_failure_within_horizon,
    add_temporal_features,
)
from src.models.anomaly_detector import train_anomaly_model, detect_anomalies
from src.models.risk_scorer import compute_risk_score
from src.models.failure_predictor import train_failure_model, predict_failure_probability
from src.models.lstm_predictor import train_lstm_model, predict_lstm_probabilities
from src.models.sequence_builder import create_sequences
from src.decision.action_engine import get_action_recommendations
from src.decision.explainability import explain_prediction


def build_sequence_aligned_df(df: pd.DataFrame, window_size: int):
    aligned_rows = []

    df = df.sort_values(["unit_number", "time_in_cycles"]).copy()

    for unit in df["unit_number"].unique():
        unit_df = df[df["unit_number"] == unit].copy()
        aligned_rows.append(unit_df.iloc[window_size:].copy())

    return pd.concat(aligned_rows, axis=0).reset_index(drop=True)


def run_intelligence_pipeline():
    print("Loading data...")
    df = load_turbofan_data("data/raw/train_FD001.txt")

    print("Adding labels...")
    df = add_rul(df)
    df = add_failure_within_horizon(df, horizon=30)

    print("Adding temporal features...")
    df = add_temporal_features(df, window=5)

    print("Training anomaly model...")
    anomaly_model = train_anomaly_model(df)

    print("Detecting anomalies...")
    df = detect_anomalies(anomaly_model, df)

    print("Computing risk score...")
    ref_min = df["anomaly_score"].min()
    ref_max = df["anomaly_score"].max()
    df = compute_risk_score(df, ref_min=ref_min, ref_max=ref_max)

    print("Training explainability model (logistic)...")
    explain_model, explain_scaler, feature_names = train_failure_model(df)

    print("Generating explainability probabilities...")
    df = predict_failure_probability(explain_model, explain_scaler, df)

    feature_cols = [
        col for col in df.columns
        if col.startswith("sensor_") or "roll" in col or "delta" in col
    ]

    print("Building sequences for LSTM...")
    X_seq, y_seq = create_sequences(
        df,
        feature_cols=feature_cols,
        target_col="failure_within_horizon",
        window_size=5,
    )

    print("Training LSTM prediction model...")
    lstm_model, lstm_artifacts = train_lstm_model(
        X_seq,
        y_seq,
        epochs=10,
        batch_size=64,
        learning_rate=1e-3,
    )

    print("Predicting LSTM probabilities...")
    lstm_probs = predict_lstm_probabilities(
        lstm_model,
        X_seq,
        lstm_artifacts["mean"],
        lstm_artifacts["std"],
    )

    seq_df = build_sequence_aligned_df(df, window_size=5)
    seq_df["lstm_failure_probability"] = lstm_probs

    print("\n=== FINAL INTELLIGENCE OUTPUT ===\n")

    top = seq_df.sort_values(
        by=["lstm_failure_probability", "risk_score"],
        ascending=False
    ).iloc[0]

    print(f"Unit: {int(top['unit_number'])}")
    print(f"Cycle: {int(top['time_in_cycles'])}")
    print(f"Anomaly Score: {top['anomaly_score']:.4f}")
    print(f"Risk Score: {top['risk_score']:.2f}%")
    print(f"LSTM Failure Probability: {top['lstm_failure_probability']:.4f}")
    print(f"Explainability Model Probability: {top['failure_probability']:.4f}")
    print(f"Failure Within Horizon: {int(top['failure_within_horizon'])}")
    print(f"RUL: {int(top['RUL'])}")

    top_row_df = df[
        (df["unit_number"] == top["unit_number"]) &
        (df["time_in_cycles"] == top["time_in_cycles"])
    ].head(1).copy()

    explanation = explain_prediction(
        explain_model,
        explain_scaler,
        top_row_df,
        feature_names,
        top_n=5,
    )

    print("\n=== TOP RISK-INCREASING FACTORS ===")
    for item in explanation["top_risk_increasing_factors"]:
        print(f"{item['feature']}: {item['contribution']}")

    print("\n=== TOP RISK-DECREASING FACTORS ===")
    for item in explanation["top_risk_decreasing_factors"]:
        print(f"{item['feature']}: {item['contribution']}")

    print("\nGenerating recommendations...\n")
    recs = get_action_recommendations(float(top["risk_score"]))
    print(recs)

    return seq_df, recs, explanation


if __name__ == "__main__":
    run_intelligence_pipeline()