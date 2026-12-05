from sklearn.model_selection import train_test_split
import pandas as pd

import src.churn_project.config as config


def split_data(
    df: pd.DataFrame,
    target_col: str = config.TARGET_COLUMN,
    test_size: float = config.TEST_SIZE,
):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
