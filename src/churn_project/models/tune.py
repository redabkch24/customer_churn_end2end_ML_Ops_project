import optuna
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

import src.churn_project.config as config


def tune_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = config.OPTUNA_TRIALS,
):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
            "random_state": config.RANDOM_STATE,
            "n_jobs": -1,
            "scale_pos_weight": (y == 0).sum() / (y == 1).sum(),
            "eval_metric": "logloss",
        }

        model = XGBClassifier(**params)
        cv = StratifiedKFold(
            n_splits=config.CV_FOLDS,
            shuffle=True,
            random_state=config.RANDOM_STATE,
        )
        scores = cross_val_score(model, X, y, cv=cv, scoring="recall")
        return scores.mean()

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    print(f"Best params: {study.best_params}")
    return study.best_params, study.best_value, n_trials
