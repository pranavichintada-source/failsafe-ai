import time

from src.data.load_data import load_turbofan_data
from src.models.anomaly_detector import train_anomaly_model, detect_anomalies
from src.models.risk_scorer import compute_risk_score
from src.decision.action_engine import get_action_recommendations


def simulate_stream(unit_number: int = 1, delay: float = 0.1, max_rows: int = 50):
    print("Loading data...")
    df = load_turbofan_data("data/raw/train_FD001.txt")

    print("Training anomaly model on full dataset...")
    model = train_anomaly_model(df)

    full_scored = detect_anomalies(model, df.copy())
    ref_min = full_scored["anomaly_score"].min()
    ref_max = full_scored["anomaly_score"].max()

    unit_df = df[df["unit_number"] == unit_number].copy().reset_index(drop=True)

    if max_rows:
        unit_df = unit_df.head(max_rows)

    print(f"\nStreaming telemetry for unit {unit_number}...\n")

    for i in range(len(unit_df)):
        current_slice = unit_df.iloc[: i + 1].copy()

        scored_slice = detect_anomalies(model, current_slice)
        scored_slice = compute_risk_score(
            scored_slice,
            ref_min=ref_min,
            ref_max=ref_max,
        )

        latest = scored_slice.iloc[-1]

        print(
            f"Cycle={int(latest['time_in_cycles'])} | "
            f"AnomalyScore={latest['anomaly_score']:.4f} | "
            f"Flag={int(latest['anomaly'])} | "
            f"Risk={latest['risk_score']:.2f}%"
        )

        if latest["risk_score"] >= 80:
            print("  ALERT: High failure risk detected.")
            recs = get_action_recommendations(float(latest["risk_score"]))
            print("  Top Recommendation:", recs.iloc[0]["action"])
            print()

        time.sleep(delay)


if __name__ == "__main__":
    simulate_stream(unit_number=1, delay=0.05, max_rows=60)