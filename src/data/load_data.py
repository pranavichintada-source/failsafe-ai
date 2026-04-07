import pandas as pd

def load_turbofan_data(filepath):
    columns = (
        ["unit_number", "time_in_cycles"] +
        [f"op_setting_{i}" for i in range(1, 4)] +
        [f"sensor_{i}" for i in range(1, 22)]
    )

    df = pd.read_csv(filepath, sep=" ", header=None)
    df = df.dropna(axis=1)
    df.columns = columns

    return df