from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "B1_CL4_100.csv"


def load_dataset(file_path=DATA_FILE):
    """Load the wind turbine dataset."""

    if not Path(file_path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path, low_memory=False)


def inspect_dataset(df):
    """Return basic information about the dataset."""

    return {
        "rows": len(df),
        "columns": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "data_types": df.dtypes.astype(str).to_dict()
    }