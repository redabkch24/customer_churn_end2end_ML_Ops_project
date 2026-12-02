import mlflow
import json
import os
from pathlib import Path
import time
import argparse

from src.churn_project.data.load_data import load_data
from src.churn_project.data.validate_data import validate_data
from src.churn_project.data.preprocess_data import preprocess_data
from src.churn_project.data.split import split_data
from src.churn_project.features.feature_engineering import build_features
from src.churn_project.models.tune import tune_model
from src.churn_project.models.train import train_model
from src.churn_project.models.evaluate import evaluate

def main(args):

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    MLFLOW_DB = PROJECT_ROOT / "mlflow.db"

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment("Customer Churn")

    with mlflow.start_run():

        mlflow.log_param("Model","XGBoost Classifier")
        mlflow.log_param("Threshold",args.threshold)
        mlflow.log_param("test_size",args.test_size)

        # Loading data and save some infos about it
        print("📥 Loading data ...")
        df = load_data(args.input)
        mlflow.log_param("input_file", Path(args.input).name)
        mlflow.log_metric("raw_rows",len(df))
        mlflow.log_metric("raw_columns",len(df.columns))

        # Validating data
        print("🔎 Validating data ...")
        is_valid, failed = validate_data(df)
        mlflow.log_metric("data_quality_pass", int(is_valid))
        if not is_valid:
            raise ValueError(f"Data validation failed, Issues: {failed}")
        else:
            print("Data validation passed")

        # Checking the existance of target column
        target = args.target
        if target not in df.columns:
            raise ValueError(f"target column {target} does not exist in dataset")

        # Preprocessing data
        print("🧹 Preprocessing data ... ")
        df_processed = preprocess_data(df,target)
        processed_path = os.path.join(PROJECT_ROOT, "data", "processed", "churn_data_processed.csv")
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        df_processed.to_csv(processed_path, index=False)

        # Building features
        print("🛠️ Building features ...")
        df_features = build_features(df_processed, target)
        feature_cols = df_features.drop(columns=[target]).columns.tolist()
        mlflow.log_text("\n".join(feature_cols), "feature_columns.txt")
        mlflow.log_metric("feature_count",len(feature_cols))        

        # Splitting data 
        print("✂️ Splitting data into train and test sets ...")
        X_train, X_test, y_train, y_test = split_data(df_features, target, test_size=args.test_size)


        # Fine tunning
        print("🎯 Tuning hyperparameters ...")
        best_params, best_cv_recall, n_trials = tune_model(X_train, y_train)
        mlflow.log_params(best_params)
        mlflow.log_param("n_trials",n_trials)
        mlflow.log_metric("best_cv_recall",best_cv_recall)

        # Training model
        print("🤖 Training the final model ...")
        t0 = time.time()
        model = train_model(X_train, y_train, best_params)
        train_time = time.time() - t0
        mlflow.xgboost.log_model(model,artifact_path="model")
        mlflow.log_metric("train_time", train_time)

        # Evaluating model
        print("📊 Evaluating the model ...")
        metrics = evaluate(model, X_test, y_test, args.threshold)
        cm = metrics.pop("CM")
        mlflow.log_metrics(metrics)
        mlflow.log_text(json.dumps(cm.tolist()), "confusion_matrix.json")

        # print metrics and confusion matrix
        print(f"✅ Test metrics: {metrics}")
        print("📦 Confusion matrix:")
        print(cm)
        print("✅ Pipeline complete. Results are logged in MLflow.")

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Run the customer churn ML pipeline")
    parser.add_argument("--input",default="data\\raw\\data.csv")
    parser.add_argument("--target",default="Churn")
    parser.add_argument("--test_size",type=float,default=0.2)
    parser.add_argument("--threshold",type=float,default=0.5)
    args = parser.parse_args()

    main(args)
