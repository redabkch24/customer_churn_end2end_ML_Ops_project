from sklearn.model_selection import train_test_split
import pandas as pd


def split_data(df:pd.DataFrame, target_col:str="Churn", test_size:float=0.2):

    X = df.drop(columns=[target_col])
    y = df[target_col]

    return train_test_split(
        X, 
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )