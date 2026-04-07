import pandas as pd


def get_action_recommendations(risk_score: float) -> pd.DataFrame:
    actions = [
        {
            "action": "Reduce payload load",
            "fuel_cost": 1,
            "mission_impact": 2,
            "base_risk_reduction": 3,
        },
        {
            "action": "Adjust orientation",
            "fuel_cost": 2,
            "mission_impact": 1,
            "base_risk_reduction": 2,
        },
        {
            "action": "Switch to backup system",
            "fuel_cost": 1,
            "mission_impact": 1,
            "base_risk_reduction": 4,
        },
        {
            "action": "Do nothing",
            "fuel_cost": 0,
            "mission_impact": 3,
            "base_risk_reduction": 0,
        },
    ]

    rows = []

    for item in actions:
        # scale risk reduction slightly based on current risk
        if risk_score >= 80:
            risk_reduction = item["base_risk_reduction"] * 1.3
        elif risk_score >= 50:
            risk_reduction = item["base_risk_reduction"] * 1.0
        else:
            risk_reduction = item["base_risk_reduction"] * 0.7

        efficiency_score = (
            0.5 * risk_reduction
            - 0.3 * item["fuel_cost"]
            - 0.2 * item["mission_impact"]
        )

        rows.append(
            {
                "action": item["action"],
                "fuel_cost": item["fuel_cost"],
                "mission_impact": item["mission_impact"],
                "risk_reduction": round(risk_reduction, 2),
                "efficiency_score": round(efficiency_score, 2),
            }
        )

    result = pd.DataFrame(rows).sort_values(
        by="efficiency_score", ascending=False
    ).reset_index(drop=True)

    return result


if __name__ == "__main__":
    sample_risk = 78.0
    recommendations = get_action_recommendations(sample_risk)
    print(f"Risk Score: {sample_risk}%\n")
    print(recommendations)