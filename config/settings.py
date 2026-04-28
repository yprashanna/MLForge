"""
Central config — everything lives here so we're not hunting for
magic strings buried in 10 different files.
"""
import os
from pathlib import Path

# project root — wherever this file lives, go up one level
ROOT = Path(__file__).parent.parent

# ---------- MLflow ----------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "mlforge_runs")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "mlforge_best_model")

# ---------- Paths ----------
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"  # local fallback if mlflow isn't running
MODEL_DIR.mkdir(exist_ok=True)

# sqlite db for metadata — no postgres, no cost
SQLITE_DB_PATH = ROOT / "mlforge.db"
DATABASE_URL = f"sqlite:///{SQLITE_DB_PATH}"

# ---------- FastAPI ----------
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))

# ---------- Training ----------
TEST_SIZE = 0.2
RANDOM_STATE = 42

# target column name — user can override this from the UI
DEFAULT_TARGET_COLUMN = "default"

# feature engineering
MAX_CARDINALITY_FOR_OHE = 10  # if a cat column has more unique vals, we label-encode instead

# ---------- Drift detection ----------
# KS-test p-value threshold — below this we flag it as drift
KS_THRESHOLD = 0.05
# PSI threshold — >0.2 is considered significant drift in practice
PSI_THRESHOLD = 0.2
# how many rows we need in the reference window before drift checks make sense
MIN_REFERENCE_ROWS = 100

# ---------- Alerts ----------
ALERT_EMAIL = os.getenv("ALERT_EMAIL", "")  # leave blank to skip email alerts
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")  # optional slack integration
