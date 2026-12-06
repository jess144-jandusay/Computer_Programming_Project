from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
GRAPH_DIR = PROJECT_DIR / "static" / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def create_wind_speed_graph(df, wind_column="WS30"):
    data = pd.to_numeric(df[wind_column], errors="coerce").dropna()

    plt.figure(figsize=(12, 5))
    plt.plot(data.reset_index(drop=True))
    plt.title("Wind Speed Variability")
    plt.xlabel("Observation")
    plt.ylabel("Wind Speed (m/s)")
    plt.grid(True)
    plt.tight_layout()

    path = GRAPH_DIR / "wind_speed.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def create_tower_moment_boxplot(
    df, wind_column="WS30", moment_column="TMBNS"
):
    data = df[[wind_column, moment_column]].copy()

    data[wind_column] = pd.to_numeric(
        data[wind_column], errors="coerce"
    )
    data[moment_column] = pd.to_numeric(
        data[moment_column], errors="coerce"
    )
    data = data.dropna()

    midpoint = data[wind_column].median()

    data["Wind Condition"] = data[wind_column].apply(
        lambda x: "Lower wind" if x <= midpoint else "Higher wind"
    )

    plt.figure(figsize=(9, 5))
    sns.boxplot(
        data=data,
        x="Wind Condition",
        y=moment_column
    )
    plt.title("Tower Moment by Wind Condition")
    plt.xlabel("Wind Condition")
    plt.ylabel("Tower Moment (Nm)")
    plt.tight_layout()

    path = GRAPH_DIR / "tower_moment_boxplot.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def create_wind_moment_scatter(
    df, wind_column="WS30", moment_column="TMBNS"
):
    data = df[[wind_column, moment_column]].copy()

    data[wind_column] = pd.to_numeric(
        data[wind_column], errors="coerce"
    )
    data[moment_column] = pd.to_numeric(
        data[moment_column], errors="coerce"
    )
    data = data.dropna()

    plt.figure(figsize=(9, 5))
    sns.scatterplot(
        data=data,
        x=wind_column,
        y=moment_column,
        alpha=0.5,
        s=12
    )
    plt.title("Wind Speed and Tower Moment")
    plt.xlabel("Wind Speed (m/s)")
    plt.ylabel("Tower Moment (Nm)")
    plt.tight_layout()

    path = GRAPH_DIR / "wind_moment_scatter.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path