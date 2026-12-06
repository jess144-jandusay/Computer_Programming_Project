
import os
import secrets
from pathlib import Path
from functools import lru_cache
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import plotly.graph_objects as go

from flask import (
    Flask, render_template, redirect, url_for,
    flash, request, send_file
)

from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user,
    login_required, logout_user, current_user
)

from flask_wtf import FlaskForm, CSRFProtect
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import (
    DataRequired, Email, Length, EqualTo
)
from werkzeug.security import (
    generate_password_hash, check_password_hash
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
GRAPH_DIR = STATIC_DIR / "graphs"
ANIMATION_DIR = STATIC_DIR / "animations"
INSTANCE_DIR = BASE_DIR / "instance"

DATA_FILE = DATA_DIR / "B1_CL4_100.csv"
METADATA_FILE = DATA_DIR / "Bjorko_Sensors_Specs_Metadata.csv"

for folder in [DATA_DIR, GRAPH_DIR, ANIMATION_DIR, INSTANCE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, instance_path=str(INSTANCE_DIR))

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    secrets.token_hex(32)
)

app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" + str(INSTANCE_DIR / "users.db")
)

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)
csrf = CSRFProtect(app)


# ==========================================================
# 2. LOGIN MANAGER
# ==========================================================

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please sign in to access the research pages."
login_manager.login_message_category = "warning"


# ==========================================================
# 3. DATABASE MODEL
# ==========================================================

class User(UserMixin, db.Model):

    id = db.Column(db.Integer, primary_key=True)

    username = db.Column(
        db.String(100),
        nullable=False
    )

    email = db.Column(
        db.String(150),
        unique=True,
        nullable=False
    )

    password_hash = db.Column(
        db.String(255),
        nullable=False
    )

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


@login_manager.user_loader
def load_user(user_id):
    try:
        return db.session.get(User, int(user_id))
    except (ValueError, TypeError):
        return None


# ==========================================================
# 4. FORMS
# ==========================================================

class RegisterForm(FlaskForm):

    username = StringField(
        "Username",
        validators=[
            DataRequired(),
            Length(min=3, max=100)
        ]
    )

    email = StringField(
        "Email",
        validators=[
            DataRequired(),
            Email()
        ]
    )

    password = PasswordField(
        "Password",
        validators=[
            DataRequired(),
            Length(min=8)
        ]
    )

    confirm_password = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(),
            EqualTo("password", message="Passwords must match.")
        ]
    )

    submit = SubmitField("Create Account")


class LoginForm(FlaskForm):

    email = StringField(
        "Email",
        validators=[
            DataRequired(),
            Email()
        ]
    )

    password = PasswordField(
        "Password",
        validators=[DataRequired()]
    )

    submit = SubmitField("Sign In")


# ==========================================================
# 5. DATASET SETTINGS
# ==========================================================

REQUIRED_COLUMNS = [
    "WS30",
    "TMBNS",
    "TMBEW",
    "NAX1",
    "NAZ1"
]

MAX_PREVIEW_ROWS = 100_000
CHUNK_SIZE = 20_000


# ==========================================================
# 6. DATASET LOADER
# ==========================================================

@lru_cache(maxsize=1)
def get_research_data():

    """
    Read the CSV in chunks to reduce memory usage.

    The current analysis uses a maximum of 100,000
    valid records as a preview. It is not a complete
    analysis of the full dataset.
    """

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATA_FILE}"
        )

    header = pd.read_csv(DATA_FILE, nrows=0)

    available_columns = [
        str(column).strip()
        for column in header.columns
    ]

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in available_columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required CSV columns: "
            + ", ".join(missing_columns)
        )

    collected = []
    rows_collected = 0

    reader = pd.read_csv(
        DATA_FILE,
        usecols=REQUIRED_COLUMNS,
        chunksize=CHUNK_SIZE,
        low_memory=True
    )

    for chunk in reader:

        for column in REQUIRED_COLUMNS:
            chunk[column] = pd.to_numeric(
                chunk[column],
                errors="coerce"
            )

        chunk = chunk.dropna(subset=REQUIRED_COLUMNS)

        if chunk.empty:
            continue

        remaining = MAX_PREVIEW_ROWS - rows_collected

        if remaining <= 0:
            break

        chunk = chunk.head(remaining)

        collected.append(chunk)
        rows_collected += len(chunk)

        if rows_collected >= MAX_PREVIEW_ROWS:
            break

    if not collected:
        raise ValueError(
            "No valid measurement records were found."
        )

    df = pd.concat(collected, ignore_index=True)

    original_rows = len(df)

    df = df.drop_duplicates().reset_index(drop=True)

    if df.empty:
        raise ValueError("The selected dataset preview is empty.")

    df.attrs["preview_rows_before_cleaning"] = original_rows
    df.attrs["preview_rows_after_cleaning"] = len(df)
    df.attrs["duplicate_rows_removed"] = original_rows - len(df)

    return df


# ==========================================================
# 7. DATASET INFORMATION
# ==========================================================

def inspect_dataset(df):

    return {
        "rows": len(df),
        "columns": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "duplicate_rows_removed": df.attrs.get(
            "duplicate_rows_removed", 0
        ),
        "preview_limit": MAX_PREVIEW_ROWS,
        "is_preview": True
    }


def get_metadata():

    if not METADATA_FILE.exists():
        app.logger.warning(
            "Sensor metadata file not found: %s",
            METADATA_FILE
        )
        return None

    last_error = None

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):

        try:
            metadata_df = pd.read_csv(
                METADATA_FILE,
                encoding=encoding,
                sep=None,
                engine="python"
            )

            metadata_df.columns = [
                str(column).strip()
                for column in metadata_df.columns
            ]

            metadata_df = metadata_df.dropna(how="all")

            if not metadata_df.empty:
                return metadata_df.fillna("").to_dict(
                    orient="records"
                )

        except Exception as error:
            last_error = error

    app.logger.error(
        "Could not read sensor metadata file: %s",
        last_error
    )

    return None


# ==========================================================
# 8. DESCRIPTIVE STATISTICS
# ==========================================================

def calculate_statistics(df):

    results = {}

    for column in REQUIRED_COLUMNS:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        results[column] = {
            "count": int(values.count()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std(ddof=1)),
            "variance": float(values.var(ddof=1)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "range": float(values.max() - values.min()),
            "q1": float(values.quantile(0.25)),
            "q3": float(values.quantile(0.75)),
            "iqr": float(
                values.quantile(0.75) - values.quantile(0.25)
            ),
            "skewness": float(values.skew())
        }

    return results


# ==========================================================
# 9. CORRELATION ANALYSIS
# ==========================================================

def calculate_correlations(df):

    pairs = [
        ("WS30", "TMBNS"),
        ("WS30", "TMBEW"),
        ("WS30", "NAX1"),
        ("WS30", "NAZ1")
    ]

    results = {}

    for x, y in pairs:

        valid = df[[x, y]].dropna()

        key = f"{x}_vs_{y}"

        if len(valid) < 2:
            results[key] = None
            continue

        if valid[x].nunique() < 2 or valid[y].nunique() < 2:
            results[key] = None
            continue

        correlation = valid[x].corr(
            valid[y],
            method="pearson"
        )

        results[key] = (
            float(correlation)
            if pd.notna(correlation)
            else None
        )

    return results


# ==========================================================
# 10. WIND SPEED COMPARISON
# ==========================================================

def compare_wind_groups(df):

    median_wind = df["WS30"].median()

    lower_group = df[df["WS30"] <= median_wind]
    higher_group = df[df["WS30"] > median_wind]

    variables = ["TMBNS", "TMBEW", "NAX1", "NAZ1"]

    results = {}

    for column in variables:

        results[column] = {
            "lower_wind_mean": (
                float(lower_group[column].mean())
                if not lower_group.empty else None
            ),
            "higher_wind_mean": (
                float(higher_group[column].mean())
                if not higher_group.empty else None
            ),
            "lower_wind_count": int(lower_group[column].count()),
            "higher_wind_count": int(higher_group[column].count())
        }

    return {
        "median_wind_speed": float(median_wind),
        "lower_group": results,
        "lower_group_count": len(lower_group),
        "higher_group_count": len(higher_group)
    }


# ==========================================================
# 11. CREATE STATIC GRAPHS
# ==========================================================

def create_static_graphs(df):

    plt.close("all")
    graph_files = []

    # GRAPH 1: Wind speed distribution.
    plt.figure(figsize=(9, 5))

    plt.hist(
        df["WS30"].dropna(),
        bins=40,
        edgecolor="black"
    )

    plt.title("Wind Speed Distribution")
    plt.xlabel("Wind Speed at 30 m (m/s)")
    plt.ylabel("Frequency")
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "wind_distribution.png",
        dpi=150
    )
    plt.close()

    graph_files.append("graphs/wind_distribution.png")

    # GRAPH 2: Wind speed versus tower base moment.
    plt.figure(figsize=(9, 5))

    plt.scatter(
        df["WS30"],
        df["TMBNS"],
        alpha=0.25,
        s=8
    )

    plt.title("Wind Speed vs Tower Base Moment")
    plt.xlabel("Wind Speed at 30 m (m/s)")
    plt.ylabel("Tower Base Moment NS (Nm)")
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "wind_vs_tower_moment.png",
        dpi=150
    )
    plt.close()

    graph_files.append("graphs/wind_vs_tower_moment.png")

    # GRAPH 3: Wind speed versus nacelle acceleration.
    plt.figure(figsize=(9, 5))

    plt.scatter(
        df["WS30"],
        df["NAX1"],
        alpha=0.25,
        s=8
    )

    plt.title("Wind Speed vs Nacelle Acceleration")
    plt.xlabel("Wind Speed at 30 m (m/s)")
    plt.ylabel("Nacelle Acceleration X (m/s²)")
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "wind_vs_acceleration.png",
        dpi=150
    )
    plt.close()

    graph_files.append("graphs/wind_vs_acceleration.png")

    return graph_files


# ==========================================================
# 12. CREATE FIRST DATA ANIMATION
# ==========================================================

def create_wind_animation(df):

    sample = df.head(500).reset_index(drop=True)

    frames = []
    step = 50

    for end in range(step, len(sample) + step, step):

        current = sample.iloc[:end]

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=current.index.tolist(),
                        y=current["WS30"].tolist(),
                        mode="lines",
                        name="Wind Speed"
                    )
                ],
                name=str(end)
            )
        )

    if not frames:
        return None

    fig = go.Figure(
        data=frames[0].data,
        frames=frames
    )

    fig.update_layout(
        title="Wind Speed Measurement Animation",
        xaxis_title="Sample Index",
        yaxis_title="Wind Speed (m/s)",
        updatemenus=[
            {
                "type": "buttons",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 400},
                                "fromcurrent": True
                            }
                        ]
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0}
                            }
                        ]
                    }
                ]
            }
        ]
    )

    fig.write_html(
        ANIMATION_DIR / "wind_animation.html",
        include_plotlyjs="cdn"
    )

    return "animations/wind_animation.html"


# ==========================================================
# 13. CREATE SECOND DATA ANIMATION
# ==========================================================

def create_response_animation(df):

    sample = df.head(500).reset_index(drop=True)

    frames = []
    step = 50

    for end in range(step, len(sample) + step, step):

        current = sample.iloc[:end]

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=current["WS30"].tolist(),
                        y=current["TMBNS"].tolist(),
                        mode="markers",
                        marker={"size": 7},
                        name="Tower Moment"
                    )
                ],
                name=str(end)
            )
        )

    if not frames:
        return None

    fig = go.Figure(
        data=frames[0].data,
        frames=frames
    )

    fig.update_layout(
        title="Wind Speed and Tower Response Animation",
        xaxis_title="Wind Speed (m/s)",
        yaxis_title="Tower Base Moment NS (Nm)",
        updatemenus=[
            {
                "type": "buttons",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 400},
                                "fromcurrent": True
                            }
                        ]
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0}
                            }
                        ]
                    }
                ]
            }
        ]
    )

    fig.write_html(
        ANIMATION_DIR / "response_animation.html",
        include_plotlyjs="cdn"
    )

    return "animations/response_animation.html"


# ==========================================================
# 14. COMPLETE ANALYSIS PIPELINE
# ==========================================================

@lru_cache(maxsize=1)
def run_analysis():

    df = get_research_data()

    info = inspect_dataset(df)
    stats = calculate_statistics(df)
    correlations = calculate_correlations(df)
    comparison = compare_wind_groups(df)
    graphs = create_static_graphs(df)

    animation1 = create_wind_animation(df)
    animation2 = create_response_animation(df)

    return {
        "data": df,
        "info": info,
        "stats": stats,
        "correlations": correlations,
        "comparison": comparison,
        "graphs": graphs,
        "animations": [
            animation1,
            animation2
        ]
    }


# ==========================================================
# 15. HOME PAGE
# ==========================================================

@app.route("/")
def home():

    return render_template(
        "home.html",
        current_year=datetime.now().year
    )


# ==========================================================
# 16. REGISTER PAGE
# ==========================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = RegisterForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        existing_user = User.query.filter_by(
            email=email
        ).first()

        if existing_user:
            flash(
                "An account with this email already exists.",
                "danger"
            )

            return render_template(
                "register.html",
                form=form,
                current_year=datetime.now().year
            )

        user = User(
            username=form.username.data.strip(),
            email=email
        )

        user.set_password(form.password.data)

        db.session.add(user)
        db.session.commit()

        flash(
            "Registration successful. Please sign in.",
            "success"
        )

        return redirect(url_for("login"))

    return render_template(
        "register.html",
        form=form,
        current_year=datetime.now().year
    )


# ==========================================================
# 17. LOGIN PAGE
# ==========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = LoginForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        user = User.query.filter_by(
            email=email
        ).first()

        if user and user.check_password(form.password.data):

            login_user(user)

            flash("Welcome back!", "success")

            next_page = request.args.get("next")

            if (
                next_page
                and next_page.startswith("/")
                and not next_page.startswith("//")
            ):
                return redirect(next_page)

            return redirect(url_for("dashboard"))

        flash(
            "Invalid email or password.",
            "danger"
        )

    return render_template(
        "login.html",
        form=form,
        current_year=datetime.now().year
    )


# ==========================================================
# 18. LOGOUT PAGE
# ==========================================================

@app.route("/logout", methods=["POST"])
@login_required
def logout():

    logout_user()

    flash(
        "You have successfully signed out.",
        "success"
    )

    return redirect(url_for("login"))


# ==========================================================
# 19. RESEARCH DASHBOARD
# ==========================================================

@app.route("/dashboard")
@login_required
def dashboard():

    try:

        results = run_analysis()

        return render_template(
            "dashboard.html",
            stats=results["stats"],
            correlations=results["correlations"],
            comparison=results["comparison"],
            graphs=results["graphs"],
            animations=results["animations"],
            info=results["info"],
            username=current_user.username,
            current_year=datetime.now().year,
            error=None
        )

    except Exception as error:

        app.logger.exception("Dashboard analysis failed")

        return render_template(
            "dashboard.html",
            stats={},
            correlations={},
            comparison={},
            graphs=[],
            animations=[],
            info={},
            username=current_user.username,
            current_year=datetime.now().year,
            error=str(error)
        )


# ==========================================================
# 20. DATASET INFORMATION PAGE
# ==========================================================

@app.route("/dataset")
@login_required
def dataset():

    try:

        results = run_analysis()
        df = results["data"]

        preview = df.head(20).to_dict(orient="records")

        return render_template(
            "dataset.html",
            info=results["info"],
            preview=preview,
            stats=results["stats"],
            metadata=get_metadata(),
            current_year=datetime.now().year,
            error=None
        )

    except Exception as error:

        app.logger.exception("Dataset page failed")

        return render_template(
            "dataset.html",
            info={},
            preview=[],
            stats={},
            metadata=None,
            current_year=datetime.now().year,
            error=str(error)
        )


# ==========================================================
# 21. ANALYSIS PAGE
# ==========================================================

@app.route("/analysis")
@login_required
def analysis_page():

    try:

        results = run_analysis()

        return render_template(
            "analysis.html",
            stats=results["stats"],
            correlations=results["correlations"],
            comparison=results["comparison"],
            graphs=results["graphs"],
            animations=results["animations"],
            info=results["info"],
            current_year=datetime.now().year,
            error=None
        )

    except Exception as error:

        app.logger.exception("Analysis page failed")

        return render_template(
            "analysis.html",
            stats={},
            correlations={},
            comparison={},
            graphs=[],
            animations=[],
            info={},
            current_year=datetime.now().year,
            error=str(error)
        )


# ==========================================================
# 22. METHODOLOGY PAGE
# ==========================================================

@app.route("/methodology")
@login_required
def methodology():

    return render_template(
        "methodology.html",
        current_year=datetime.now().year
    )


# ==========================================================
# 23. EXPORT DATASET PREVIEW
# ==========================================================

@app.route("/export")
@login_required
def export_data():

    try:

        df = get_research_data()

        output_path = INSTANCE_DIR / "research_preview.csv"

        df.to_csv(output_path, index=False)

        return send_file(
            output_path,
            as_attachment=True,
            download_name="wind_turbine_research_preview.csv"
        )

    except Exception as error:

        app.logger.exception("Export failed")

        flash(
            f"Could not export the dataset preview: {error}",
            "danger"
        )

        return redirect(url_for("dataset"))


# ==========================================================
# 24. PROTECTED GRAPH AND ANIMATION FILES
# ==========================================================

@app.route("/research-files/<path:filename>")
@login_required
def research_files(filename):

    allowed_directories = [
        GRAPH_DIR.resolve(),
        ANIMATION_DIR.resolve()
    ]

    requested_path = (STATIC_DIR / filename).resolve()

    for directory in allowed_directories:

        if (
            requested_path.is_relative_to(directory)
            and requested_path.is_file()
        ):
            return send_file(requested_path)

    return "File not found", 404


# ==========================================================
# 25. ERROR HANDLERS
# ==========================================================

@app.errorhandler(404)
def page_not_found(error):

    return render_template(
        "404.html",
        current_year=datetime.now().year
    ), 404


@app.errorhandler(500)
def internal_server_error(error):

    db.session.rollback()

    app.logger.exception("Internal server error")

    return (
        "An internal server error occurred. "
        "Please return to the previous page and try again.",
        500
    )


# ==========================================================
# 26. INITIALIZE DATABASE
# ==========================================================

with app.app_context():
    db.create_all()


# ==========================================================
# 27. RUN APPLICATION
# ==========================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )
