
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go

PROJECT_DIR = Path(__file__).resolve().parent.parent
ANIMATION_DIR = PROJECT_DIR / "static" / "animations"
ANIMATION_DIR.mkdir(parents=True, exist_ok=True)


def create_wind_animation(df, wind_column="WS30"):
    data = pd.to_numeric(
        df[wind_column], errors="coerce"
    ).dropna().reset_index(drop=True)

    if len(data) < 2:
        raise ValueError("Not enough wind observations.")

    step = max(1, len(data) // 200)
    data = data.iloc[::step].reset_index(drop=True)

    frames = []

    for end in range(2, len(data) + 1):
        start = max(0, end - 30)

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=list(range(start, end)),
                        y=data.iloc[start:end].tolist(),
                        mode="lines",
                        name="Wind speed"
                    )
                ],
                name=str(end)
            )
        )

    fig = go.Figure(
        data=frames[0].data,
        frames=frames
    )

    fig.update_layout(
        title="Animated Wind Speed Over Time",
        xaxis_title="Observation",
        yaxis_title="Wind Speed (m/s)",
        updatemenus=[{
            "type": "buttons",
            "buttons": [
                {
                    "label": "Play",
                    "method": "animate",
                    "args": [None, {
                        "frame": {"duration": 150},
                        "fromcurrent": True
                    }]
                },
                {
                    "label": "Pause",
                    "method": "animate",
                    "args": [[None], {
                        "mode": "immediate",
                        "frame": {"duration": 0}
                    }]
                }
            ]
        }]
    )

    path = ANIMATION_DIR / "wind_animation.html"
    fig.write_html(path)
    return path


def create_response_animation(
    df, wind_column="WS30", response_column="TMBNS"
):
    data = df[[wind_column, response_column]].copy()

    data[wind_column] = pd.to_numeric(
        data[wind_column], errors="coerce"
    )
    data[response_column] = pd.to_numeric(
        data[response_column], errors="coerce"
    )

    data = data.dropna()

    if len(data) < 2:
        raise ValueError("Not enough paired observations.")

    step = max(1, len(data) // 200)
    data = data.iloc[::step].reset_index(drop=True)

    frames = []

    for end in range(2, len(data) + 1):
        start = max(0, end - 30)

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=data[wind_column].iloc[start:end],
                        y=data[response_column].iloc[start:end],
                        mode="markers",
                        name="Tower moment"
                    )
                ],
                name=str(end)
            )
        )

    fig = go.Figure(
        data=frames[0].data,
        frames=frames
    )

    fig.update_layout(
        title="Animated Wind Speed and Tower Moment",
        xaxis_title="Wind Speed (m/s)",
        yaxis_title="Tower Moment (Nm)",
        updatemenus=[{
            "type": "buttons",
            "buttons": [
                {
                    "label": "Play",
                    "method": "animate",
                    "args": [None, {
                        "frame": {"duration": 150},
                        "fromcurrent": True
                    }]
                },
                {
                    "label": "Pause",
                    "method": "animate",
                    "args": [[None], {
                        "mode": "immediate",
                        "frame": {"duration": 0}
                    }]
                }
            ]
        }]
    )

    path = ANIMATION_DIR / "response_animation.html"
    fig.write_html(path)
    return path