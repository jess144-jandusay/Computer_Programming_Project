
import pandas as pd


def clean_dataset(df):
    """Perform basic, documented data cleaning."""

    cleaned = df.copy()

    cleaned.columns = cleaned.columns.astype(str).str.strip()

    # Remove exact duplicate rows only.
    cleaned = cleaned.drop_duplicates()

    return cleaned


def check_required_columns(df, required_columns):
    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns are missing: {missing}"
        )

    return True