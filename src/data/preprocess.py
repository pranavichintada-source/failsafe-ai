import pandas as pd


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    max_cycles = result.groupby("unit_number")["time_in_cycles"].max().reset_index()
    max_cycles.columns = ["unit_number", "max_cycle"]

    result = result.merge(max_cycles, on="unit_number", how="left")
    result["RUL"] = result["max_cycle"] - result["time_in_cycles"]
    result = result.drop(columns=["max_cycle"])

    return result


def add_failure_within_horizon(
    df: pd.DataFrame,
    horizon: int = 30,
) -> pd.DataFrame:
    result = df.copy()
    result["failure_within_horizon"] = (result["RUL"] <= horizon).astype(int)
    return result


def add_temporal_features(
    df: pd.DataFrame,
    sensor_cols: list[str] | None = None,
    window: int = 5,
) -> pd.DataFrame:
    result = df.copy()

    if sensor_cols is None:
        sensor_cols = [col for col in result.columns if col.startswith("sensor_")]

    result = result.sort_values(["unit_number", "time_in_cycles"]).copy()

    for col in sensor_cols:
        grouped = result.groupby("unit_number")[col]

        result[f"{col}_roll_mean_{window}"] = (
            grouped.transform(lambda x: x.rolling(window=window, min_periods=1).mean())
        )

        result[f"{col}_roll_std_{window}"] = (
            grouped.transform(lambda x: x.rolling(window=window, min_periods=1).std())
            .fillna(0)
        )

        result[f"{col}_delta_1"] = grouped.transform(lambda x: x.diff()).fillna(0)

    return result


if __name__ == "__main__":
    from src.data.load_data import load_turbofan_data

    df = load_turbofan_data("data/raw/train_FD001.txt")
    df = add_rul(df)
    df = add_failure_within_horizon(df, horizon=30)
    df = add_temporal_features(df, window=5)

    cols_to_show = [
        "unit_number",
        "time_in_cycles",
        "sensor_1",
        "sensor_1_roll_mean_5",
        "sensor_1_roll_std_5",
        "sensor_1_delta_1",
        "RUL",
        "failure_within_horizon",
    ]

    print(df[cols_to_show].head(10))