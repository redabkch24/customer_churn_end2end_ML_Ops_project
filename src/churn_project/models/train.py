import pandas as pd
import mlflow
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, accuracy_score


def train_model(df:pd.DataFrame, target_col:str="Churn"):

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=42, test_size=0.2
    )

    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )

    with mlflow.start_run():

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        rec = recall_score(y_test, preds)

        mlflow.log_param("n_estimators",model.n_estimators)
        mlflow.log_metrics({"recall score":rec, "accuracy_score":acc})
        mlflow.xgboost.log_model("model",model)

        train_ds = mlflow.data.from_pandas(df, source="training_data")
        mlflow.log_input(train_ds, contexte="training")

        print(f"Model trained, Accuracy {acc} and Recall {rec}")