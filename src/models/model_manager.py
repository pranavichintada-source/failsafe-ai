import joblib
import os


MODEL_DIR = "models"


def ensure_model_dir():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)


def save_model(model, scaler, feature_names):
    ensure_model_dir()

    joblib.dump(model, f"{MODEL_DIR}/failure_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(feature_names, f"{MODEL_DIR}/features.pkl")


def load_model():
    model = joblib.load(f"{MODEL_DIR}/failure_model.pkl")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    feature_names = joblib.load(f"{MODEL_DIR}/features.pkl")

    return model, scaler, feature_names