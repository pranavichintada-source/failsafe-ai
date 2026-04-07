import pandas as pd
from sklearn.ensemble import IsolationForest

def train_anomaly_model(df):
    # drop non-sensor columns
    features = df.drop(columns=["unit_number", "time_in_cycles"])

    model = IsolationForest(
        n_estimators=100,
        contamination=0.01,  # assume ~1% anomalies
        random_state=42
    )

    model.fit(features)

    return model


def detect_anomalies(model, df):
    features = df.drop(columns=["unit_number", "time_in_cycles"])

    df["anomaly_score"] = model.decision_function(features)
    df["anomaly"] = model.predict(features)  # -1 = anomaly, 1 = normal

    return df


if __name__ == "__main__":
    from src.data.load_data import load_turbofan_data

    df = load_turbofan_data("data/raw/train_FD001.txt")

    model = train_anomaly_model(df)
    df = detect_anomalies(model, df)

    print(df[["anomaly_score", "anomaly"]].head())