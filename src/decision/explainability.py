import pandas as pd


def get_average_coefficients(model):
    """
    For CalibratedClassifierCV wrapping LogisticRegression,
    average the coefficients from each calibrated fold model.
    """
    coef_list = []

    for calibrated in model.calibrated_classifiers_:
        base_estimator = calibrated.estimator
        coef_list.append(base_estimator.coef_[0])

    avg_coef = sum(coef_list) / len(coef_list)
    return avg_coef


def explain_prediction(
    model,
    scaler,
    row_df: pd.DataFrame,
    feature_names: list[str],
    top_n: int = 5,
):
    """
    Explain one row by approximating feature contribution as:
    standardized_feature_value * logistic_coefficient
    """
    row_features = row_df[feature_names].copy()

    scaled_row = scaler.transform(row_features)
    scaled_row_series = pd.Series(scaled_row[0], index=feature_names)

    avg_coef = get_average_coefficients(model)
    coef_series = pd.Series(avg_coef, index=feature_names)

    contributions = scaled_row_series * coef_series
    contributions = contributions.sort_values(ascending=False)

    top_positive = contributions.head(top_n)
    top_negative = contributions.tail(top_n)

    explanation = {
        "top_risk_increasing_factors": [
            {
                "feature": feature,
                "contribution": round(float(value), 4),
            }
            for feature, value in top_positive.items()
        ],
        "top_risk_decreasing_factors": [
            {
                "feature": feature,
                "contribution": round(float(value), 4),
            }
            for feature, value in top_negative.items()
        ],
    }

    return explanation