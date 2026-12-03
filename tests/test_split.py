import pandas as pd

from src.churn_project.data.split import split_data

def test_split_data_shapes_and_columns():

    df = pd.DataFrame({
        "feature": range(100),
        "Churn": [0,1]*50
    })

    X_train, X_test, y_train, y_test = split_data(df)

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20
    assert list(X_train.columns) == ["feature"]
    assert list(X_test.columns) == ["feature"]

def test_split_data_preserves_target_proportions():

    df = pd.DataFrame({
            "feature": range(100),
            "Churn": [0]*80 + [1]*20
    })

    X_train, X_test, y_train, y_test = split_data(df)

    assert y_train.value_counts(normalize=True).to_dict() == {0:0.8,1:0.2}
    assert y_test.value_counts(normalize=True).to_dict() == {0:0.8,1:0.2}

def test_split_data_uses_requested_target_column_and_test_size():
    df = pd.DataFrame({
        "feature": range(50),
        "Exited": [0, 1] * 25,
    })

    X_train, X_test, y_train, y_test = split_data(
        df,
        target_col="Exited",
        test_size=0.4,
    )

    assert len(X_test) == 20
    assert len(X_train) == 30
    assert y_train.name == "Exited"
    assert y_test.name == "Exited"
    assert "Exited" not in X_train.columns
    assert "Exited" not in X_test.columns
