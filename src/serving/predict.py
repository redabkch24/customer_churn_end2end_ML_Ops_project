import glob
from pathlib import Path

import mlflow
import mlflow.xgboost
import pandas as pd
import yaml

from src.churn_project.data.preprocess_data import preprocess_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
TRACKING_URI = MLRUNS_DIR.as_uri()


def _load_latest_model_artifacts():
    """Find and load the newest logged model with its run's feature list."""
    candidates = []

    # MLflow 3 stores logged models separately from each run's artifacts.
    for model_file in MLRUNS_DIR.glob("*/models/*/artifacts/MLmodel"):
        with model_file.open(encoding="utf-8") as file:
            model_metadata = yaml.safe_load(file)

        run_id = model_metadata.get("run_id")
        model_id = model_metadata.get("model_id")
        if not run_id or not model_id:
            continue

        feature_file = (
            MLRUNS_DIR
            / model_file.parts[-5]  # experiment ID directory
            / run_id
            / "artifacts"
            / "feature_columns.txt"
        )
        if not feature_file.exists():
            continue

        created_at = model_metadata.get("utc_time_created", "")
        candidates.append((created_at, model_id, feature_file))

    if not candidates:
        raise RuntimeError(
            "No logged MLflow model was found in mlruns with a matching "
            "feature_columns.txt. Check that the training run logged both."
        )

    _, model_id, feature_file = max(candidates, key=lambda item: item[0])

    # MLflow 3 model ID URI, matching the layout found in your mlruns folder.
    model = mlflow.xgboost.load_model(str(model_file.parent))

    with feature_file.open(encoding="utf-8") as file:
        feature_columns = [line.strip() for line in file if line.strip()]

    return model, feature_columns


def _preprocess_raw_customer(customer: dict) -> pd.DataFrame:
    if not isinstance(customer, dict) or not customer:
        raise ValueError("customer must be a non-empty dictionary")

    row = pd.DataFrame([customer])
    row.columns = row.columns.str.strip()

    # Your existing preprocess_data() drops customerID unconditionally.
    if "customerID" not in row.columns:
        row["customerID"] = "inference_customer"

    return preprocess_data(row, target_col="Churn")


def _encode_customer(
    customer_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    row = customer_df.drop(columns=["Churn"], errors="ignore")
    encoded = pd.DataFrame(index=row.index)

    # These mappings match the current training encoder for Telco fields.
    binary_maps = {
        "gender": {"Female": 0, "Male": 1},
        "Partner": {"No": 0, "Yes": 1},
        "Dependents": {"No": 0, "Yes": 1},
        "PhoneService": {"No": 0, "Yes": 1},
        "PaperlessBilling": {"No": 0, "Yes": 1},
    }

    for column, mapping in binary_maps.items():
        if column in row:
            value = str(row.iloc[0][column]).strip()
            if value not in mapping:
                raise ValueError(f"Unexpected value for {column}: {value!r}")
            encoded[column] = [mapping[value]]

    # Keep processed numeric columns.
    for column in row.select_dtypes(include="number").columns:
        encoded[column] = row[column].to_numpy()

    # Generate dummy values using the exact feature names saved at training.
    categorical_columns = [
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaymentMethod",
    ]

    for source_column in categorical_columns:
        if source_column not in row:
            continue

        value = str(row.iloc[0][source_column]).strip()
        prefix = f"{source_column}_"

        for feature_name in feature_columns:
            if feature_name.startswith(prefix):
                category = feature_name[len(prefix):]
                encoded[feature_name] = [int(value == category)]

    # Ensure exact model feature names and ordering.
    return encoded.reindex(columns=feature_columns, fill_value=0)


def predict(customer: dict, threshold: float = 0.5) -> dict:
    """Predict churn for one raw customer record."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")

    model, feature_columns = _load_latest_model_artifacts()
    processed = _preprocess_raw_customer(customer)
    features = _encode_customer(processed, feature_columns)

    probability = float(model.predict_proba(features)[0, 1])
    prediction = int(probability >= threshold)

    return {
        "prediction": prediction,
        "label": "Likely to churn" if prediction else "Not likely to churn",
        "churn_probability": probability,
        "threshold": threshold,
    }


if __name__ == "__main__":
    example_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 85.0,
    }

    print(predict(example_customer, threshold=0.5))