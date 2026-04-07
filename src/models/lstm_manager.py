import os
import joblib
import torch

MODEL_DIR = "models"


def ensure_model_dir():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)


def save_lstm_artifacts(model, artifacts, feature_cols, window_size=5):
    ensure_model_dir()

    torch.save(model.state_dict(), f"{MODEL_DIR}/lstm_model.pt")
    joblib.dump(artifacts, f"{MODEL_DIR}/lstm_artifacts.pkl")
    joblib.dump(feature_cols, f"{MODEL_DIR}/lstm_features.pkl")
    joblib.dump(window_size, f"{MODEL_DIR}/lstm_window_size.pkl")


def load_lstm_artifacts():
    artifacts = joblib.load(f"{MODEL_DIR}/lstm_artifacts.pkl")
    feature_cols = joblib.load(f"{MODEL_DIR}/lstm_features.pkl")
    window_size = joblib.load(f"{MODEL_DIR}/lstm_window_size.pkl")

    return artifacts, feature_cols, window_size