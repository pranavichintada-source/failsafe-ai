import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_features(df: pd.DataFrame):
    drop_cols = [
        "unit_number",
        "time_in_cycles",
        "RUL",
        "failure_within_horizon",
    ]

    X = df.drop(columns=drop_cols, errors="ignore")
    y = df["failure_within_horizon"]

    return X, y


def train_failure_model(df: pd.DataFrame):
    X, y = prepare_features(df)
    feature_names = list(X.columns)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    base_model = LogisticRegression(max_iter=2000)
    model = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== MODEL PERFORMANCE ===")
    print(classification_report(y_test, y_pred))

    return model, scaler, feature_names


def predict_failure_probability(model, scaler, df: pd.DataFrame, feature_names: list[str]):
    result = df.copy()

    # keep ONLY the features used during training, in the same order
    X = result.reindex(columns=feature_names, fill_value=0)

    X_scaled = scaler.transform(X)

    result["failure_probability"] = model.predict_proba(X_scaled)[:, 1].clip(0.001, 0.999)

    return result


if __name__ == "__main__":
    from src.data.load_data import load_turbofan_data
    from src.data.preprocess import (
        add_rul,
        add_failure_within_horizon,
        add_temporal_features,
    )

    df = load_turbofan_data("data/raw/train_FD001.txt")
    df = add_rul(df)
    df = add_failure_within_horizon(df, horizon=30)
    df = add_temporal_features(df, window=5)

    model, scaler, feature_names = train_failure_model(df)
    df = predict_failure_probability(model, scaler, df, feature_names)

    print(df[["failure_within_horizon", "failure_probability"]].head())
    print(f"\nNumber of features: {len(feature_names)}")