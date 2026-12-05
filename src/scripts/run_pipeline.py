import mlflow
import json
import time
import argparse
from pathlib import Path

import src.churn_project.config as config
from src.churn_project.data.load_data import load_data
from src.churn_project.data.validate_data import validate_data
from src.churn_project.data.preprocess_data import preprocess_data
from src.churn_project.data.split import split_data
from src.churn_project.features.feature_engineering import build_features
from src.churn_project.models.tune import tune_model
from src.churn_project.models.train import train_model
from src.churn_project.models.evaluate import evaluate


def main(args):
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run():
        mlflow.log_param("Model", "XGBoost Classifier")
        mlflow.log_param("Threshold", args.threshold)
        mlflow.log_param("test_size", args.test_size)

        print("Loading data...")
        df = load_data(args.input)
        mlflow.log_param("input_file", Path(args.input).name)
        mlflow.log_metric("raw_rows", len(df))
        mlflow.log_metric("raw_columns", len(df.columns))

        print("Validating data...")
        is_valid, failed = validate_data(df)
        mlflow.log_metric("data_quality_pass", int(is_valid))
        if not is_valid:
            raise ValueError(f"Data validation failed, issues: {failed}")
        print("Data validation passed.")

        target = args.target
        if target not in df.columns:
            raise ValueError(f"Target column {target!r} does not exist in dataset")

        print("Preprocessing data...")
        df_processed = preprocess_data(df, target)
        config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        processed_path = config.PROCESSED_DATA_DIR / "churn_data_processed.csv"
        df_processed.to_csv(processed_path, index=False)

        print("Building features...")
        df_features = build_features(df_processed, target)
        feature_cols = df_features.drop(columns=[target]).columns.tolist()
        mlflow.log_text("\n".join(feature_cols), "feature_columns.txt")
        mlflow.log_metric("feature_count", len(feature_cols))

        print("Splitting data into train and test sets...")
        X_train, X_test, y_train, y_test = split_data(
            df_features,
            target_col=target,
            test_size=args.test_size,
        )

        print("Tuning hyperparameters...")
        best_params, best_cv_recall, n_trials = tune_model(
            X_train,
            y_train,
            n_trials=args.n_trials,
        )
        mlflow.log_params(best_params)
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_metric("best_cv_recall", best_cv_recall)

        print("Training the final model...")
        start_time = time.time()
        model = train_model(X_train, y_train, best_params)
        mlflow.xgboost.log_model(model, artifact_path="model")
        mlflow.log_metric("train_time", time.time() - start_time)

        print("Evaluating the model...")
        metrics = evaluate(model, X_test, y_test, args.threshold)
        confusion_matrix = metrics.pop("CM")
        mlflow.log_metrics(metrics)
        mlflow.log_text(
            json.dumps(confusion_matrix.tolist()),
            "confusion_matrix.json",
        )

        print(f"Test metrics: {metrics}")
        print("Confusion matrix:")
        print(confusion_matrix)
        print("Pipeline complete. Results are logged in MLflow.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the customer churn ML pipeline"
    )
    parser.add_argument("--input", default=str(config.RAW_DATA_PATH))
    parser.add_argument("--target", default=config.TARGET_COLUMN)
    parser.add_argument("--test_size", type=float, default=config.TEST_SIZE)
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    parser.add_argument("--n_trials", type=int, default=config.OPTUNA_TRIALS)
    main(parser.parse_args())
