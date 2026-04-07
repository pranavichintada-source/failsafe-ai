import pandas as pd


def compute_risk_score(
    df: pd.DataFrame,
    score_col: str = "anomaly_score",
    ref_min: float | None = None,
    ref_max: float | None = None,
) -> pd.DataFrame:
    result = df.copy()

    min_score = result[score_col].min() if ref_min is None else ref_min
    max_score = result[score_col].max() if ref_max is None else ref_max

    if max_score == min_score:
        result["risk_score"] = 0.0
    else:
        normalized = (max_score - result[score_col]) / (max_score - min_score)
        result["risk_score"] = (normalized.clip(0, 1) * 100).round(2)

    return result


if __name__ == "__main__":
    from src.data.load_data import load_turbofan_data
    from src.models.anomaly_detector import train_anomaly_model, detect_anomalies

    df = load_turbofan_data("data/raw/train_FD001.txt")
    model = train_anomaly_model(df)
    df = detect_anomalies(model, df)

    ref_min = df["anomaly_score"].min()
    ref_max = df["anomaly_score"].max()

    df = compute_risk_score(df, ref_min=ref_min, ref_max=ref_max)

    print(df[["anomaly_score", "anomaly", "risk_score"]].head())