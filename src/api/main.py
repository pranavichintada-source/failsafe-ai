from fastapi import FastAPI
import traceback
import torch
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
from src.models.model_manager import save_model, load_model
from src.models.lstm_predictor import (
    LSTMClassifier,
    train_lstm_model,
    predict_lstm_probabilities,
)
from src.models.lstm_manager import save_lstm_artifacts, load_lstm_artifacts
from src.models.sequence_builder import create_sequences
from src.decision.action_engine import get_action_recommendations
from src.decision.explainability import explain_prediction

app = FastAPI(title="FailSafe AI API")

explain_model = None
explain_scaler = None
feature_names = None

lstm_model = None
lstm_artifacts = None
lstm_feature_cols = None
lstm_window_size = 5


def build_sequence_aligned_df(df: pd.DataFrame, window_size: int) -> pd.DataFrame:
    aligned_rows = []

    df = df.sort_values(["unit_number", "time_in_cycles"]).copy()

    for unit in df["unit_number"].unique():
        unit_df = df[df["unit_number"] == unit].copy()
        if len(unit_df) > window_size:
            aligned_rows.append(unit_df.iloc[window_size:].copy())

    if not aligned_rows:
        raise ValueError("No aligned sequence rows were created.")

    return pd.concat(aligned_rows, axis=0).reset_index(drop=True)


@app.on_event("startup")
def load_or_train_models():
    global explain_model, explain_scaler, feature_names
    global lstm_model, lstm_artifacts, lstm_feature_cols, lstm_window_size

    df = load_turbofan_data("data/raw/train_FD001.txt")
    df = add_rul(df)
    df = add_failure_within_horizon(df, horizon=30)
    df = add_temporal_features(df, window=5)

    try:
        explain_model, explain_scaler, feature_names = load_model()
        print("Loaded saved explainability model")
    except Exception:
        print("Training explainability model...")
        explain_model, explain_scaler, feature_names = train_failure_model(df)
        save_model(explain_model, explain_scaler, feature_names)
        print("Explainability model trained and saved")

    lstm_feature_cols = [
        col for col in df.columns
        if col.startswith("sensor_") or "roll" in col or "delta" in col
    ]

    try:
        lstm_artifacts, lstm_feature_cols, lstm_window_size = load_lstm_artifacts()

        input_size = len(lstm_feature_cols)
        lstm_model = LSTMClassifier(input_size=input_size, hidden_size=64, num_layers=1)
        lstm_model.load_state_dict(
            torch.load("models/lstm_model.pt", map_location=torch.device("cpu"))
        )
        lstm_model.eval()

        print("Loaded saved LSTM model")
    except Exception:
        print("Training LSTM model...")

        X_seq, y_seq = create_sequences(
            df,
            feature_cols=lstm_feature_cols,
            target_col="failure_within_horizon",
            window_size=5,
        )

        lstm_model, lstm_artifacts = train_lstm_model(
            X_seq,
            y_seq,
            epochs=10,
            batch_size=64,
            learning_rate=1e-3,
        )

        save_lstm_artifacts(
            lstm_model,
            lstm_artifacts,
            lstm_feature_cols,
            window_size=5,
        )

        print("LSTM model trained and saved")


@app.get("/")
def home():
    return {"message": "FailSafe AI API is running"}


@app.get("/analyze")
def analyze():
    try:
        df = load_turbofan_data("data/raw/train_FD001.txt")
        df = add_rul(df)
        df = add_failure_within_horizon(df, horizon=30)
        df = add_temporal_features(df, window=5)

        anomaly_model = train_anomaly_model(df)
        df = detect_anomalies(anomaly_model, df)

        ref_min = df["anomaly_score"].min()
        ref_max = df["anomaly_score"].max()
        df = compute_risk_score(df, ref_min=ref_min, ref_max=ref_max)

        df = predict_failure_probability(explain_model, explain_scaler, df, feature_names)

        X_seq, _ = create_sequences(
            df,
            feature_cols=lstm_feature_cols,
            target_col="failure_within_horizon",
            window_size=lstm_window_size,
        )

        lstm_probs = predict_lstm_probabilities(
            lstm_model,
            X_seq,
            lstm_artifacts["mean"],
            lstm_artifacts["std"],
        )

        seq_df = build_sequence_aligned_df(df, window_size=lstm_window_size)

        if len(seq_df) != len(lstm_probs):
            raise ValueError(
                f"Length mismatch: seq_df has {len(seq_df)} rows but lstm_probs has {len(lstm_probs)} values"
            )

        seq_df["lstm_failure_probability"] = lstm_probs

        top = seq_df.sort_values(
            by=["lstm_failure_probability", "risk_score"],
            ascending=False
        ).iloc[0]

        top_row_df = df[
            (df["unit_number"] == top["unit_number"]) &
            (df["time_in_cycles"] == top["time_in_cycles"])
        ].head(1).copy()

        if top_row_df.empty:
            raise ValueError("Could not locate matching top_row_df for explainability.")

        explanation = explain_prediction(
            explain_model,
            explain_scaler,
            top_row_df,
            feature_names,
            top_n=5,
        )

        recommendations = get_action_recommendations(float(top["risk_score"]))

        return {
            "top_risk_case": {
                "unit_number": int(top["unit_number"]),
                "time_in_cycles": int(top["time_in_cycles"]),
                "anomaly_score": float(round(top["anomaly_score"], 4)),
                "anomaly_flag": int(top["anomaly"]),
                "risk_score": float(round(top["risk_score"], 2)),
                "lstm_failure_probability": float(round(top["lstm_failure_probability"], 4)),
                "explainability_model_probability": float(round(top["failure_probability"], 4)),
                "failure_within_horizon": int(top["failure_within_horizon"]),
                "RUL": int(top["RUL"]),
            },
            "explanation": explanation,
            "recommendations": recommendations.to_dict(orient="records"),
        }

    except Exception as e:
        traceback.print_exc()
        return {
            "error": str(e),
            "error_type": type(e).__name__,
        }