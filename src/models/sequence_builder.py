import numpy as np
import pandas as pd


def create_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    window_size: int = 5,
):
    sequences = []
    targets = []

    df = df.sort_values(["unit_number", "time_in_cycles"])

    for unit in df["unit_number"].unique():
        unit_df = df[df["unit_number"] == unit]

        X = unit_df[feature_cols].values
        y = unit_df[target_col].values

        for i in range(len(unit_df) - window_size):
            seq = X[i : i + window_size]
            target = y[i + window_size]

            sequences.append(seq)
            targets.append(target)

    return np.array(sequences), np.array(targets)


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

    print("Sequence shape:", X_seq.shape)
    print("Target shape:", y_seq.shape)