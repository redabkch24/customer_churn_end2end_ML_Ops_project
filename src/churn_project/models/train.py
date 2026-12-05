from xgboost import XGBClassifier
import pandas as pd

import src.churn_project.config as config


def train_model(X_train: pd.DataFrame, y_train: pd.Series, params=None):
    model_params = {
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 6,
        "random_state": config.RANDOM_STATE,
        "n_jobs": -1,
        "eval_metric": "logloss",
    }

    if params:
        model_params.update(params)

    model = XGBClassifier(**model_params)
    model.fit(X_train, y_train)
    return model
