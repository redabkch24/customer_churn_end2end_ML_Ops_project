from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, accuracy_score
import pandas as pd

def train_model(X_train:pd.DataFrame, y_train:pd.Series, params=None):

    model_params = {
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 6,
        "random_state": 42,
        "n_jobs": -1,
        "eval_metric": "logloss"
    }

    if params: 
        model_params.update(params)

    model = XGBClassifier(**model_params)
    model.fit(X_train, y_train)
    return model