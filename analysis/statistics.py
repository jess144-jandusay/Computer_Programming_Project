
import numpy as np
import pandas as pd
from scipy.stats import skew, pearsonr


def descriptive_statistics(df, columns):
    results = {}

    for column in columns:
        values = pd.to_numeric(
            df[column], errors="coerce"
        ).dropna()

        if len(values) == 0:
            continue

        results[column] = {
            "count": int(values.count()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "standard_deviation": float(values.std(ddof=1)),
            "variance": float(values.var(ddof=1)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "range": float(values.max() - values.min()),
            "q1": float(values.quantile(0.25)),
            "q3": float(values.quantile(0.75)),
            "iqr": float(
                values.quantile(0.75) -
                values.quantile(0.25)
            ),
            "skewness": float(skew(values))
        }

    return results


def calculate_correlation(df, x_column, y_column):
    pair = df[[x_column, y_column]].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()

    if len(pair) < 3:
        return None

    correlation, p_value = pearsonr(
        pair[x_column], pair[y_column]
    )

    return {
        "correlation": float(correlation),
        "p_value": float(p_value),
        "observations": len(pair)
    }


def compare_wind_groups(df, wind_column, response_column):
    """Compare response measurements using median wind speed."""

    data = df[[wind_column, response_column]].copy()

    data[wind_column] = pd.to_numeric(
        data[wind_column], errors="coerce"
    )
    data[response_column] = pd.to_numeric(
        data[response_column], errors="coerce"
    )

    data = data.dropna()

    if data.empty:
        return {}

    midpoint = data[wind_column].median()

    data["wind_group"] = np.where(
        data[wind_column] <= midpoint,
        "Lower wind",
        "Higher wind"
    )

    return {
        group: {
            "count": int(len(group_data)),
            "mean": float(group_data[response_column].mean()),
            "median": float(group_data[response_column].median())
        }
        for group, group_data in data.groupby("wind_group")
    }