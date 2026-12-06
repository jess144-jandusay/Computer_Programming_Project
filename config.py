
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

class Config:
    SECRET_KEY = os.environ.get(
        "SECRET_KEY",
        "development-only-key-change-before-submission"
    )

    SQLALCHEMY_DATABASE_URI = (
        "sqlite:///" + str(BASE_DIR / "instance" / "research.db")
    )

    SQLALCHEMY_TRACK_MODIFICATIONS = False