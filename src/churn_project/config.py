from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Shared project paths
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

# MLflow
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
MLFLOW_EXPERIMENT_NAME = "Customer Churn"

# Shared workflow defaults
TARGET_COLUMN = "Churn"
TEST_SIZE = 0.2
DEFAULT_THRESHOLD = 0.5
RANDOM_STATE = 42

# Hyperparameter tuning defaults
CV_FOLDS = 5
OPTUNA_TRIALS = 30
