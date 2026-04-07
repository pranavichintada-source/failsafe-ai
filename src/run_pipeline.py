from src.data.load_data import load_turbofan_data
from src.models.anomaly_detector import train_anomaly_model, detect_anomalies
from src.models.risk_scorer import compute_risk_score
from src.decision.action_engine import get_action_recommendations


def main():
    print("Loading data...")
    df = load_turbofan_data("data/raw/train_FD001.txt")

    print("Training anomaly model...")
    model = train_anomaly_model(df)

    print("Detecting anomalies...")
    df = detect_anomalies(model, df)

    print("Computing risk scores...")
    df = compute_risk_score(df)

    # pick highest-risk row
    top_case = df.sort_values(by="risk_score", ascending=False).iloc[0]

    print("\n=== TOP RISK CASE ===")
    print(f"Unit Number: {top_case['unit_number']}")
    print(f"Cycle: {top_case['time_in_cycles']}")
    print(f"Anomaly Score: {top_case['anomaly_score']:.4f}")
    print(f"Anomaly Flag: {int(top_case['anomaly'])}")
    print(f"Risk Score: {top_case['risk_score']:.2f}%")

    print("\nGenerating action recommendations...")
    recommendations = get_action_recommendations(top_case["risk_score"])

    print("\n=== RECOMMENDED ACTIONS ===")
    print(recommendations)


if __name__ == "__main__":
    main()