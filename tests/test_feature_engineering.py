import pandas as pd

from src.churn_project.features.feature_engineering import build_features


def test_build_features_encodes_binary_and_multi_category_columns():
    df = pd.DataFrame({
        "Partner": ["Yes", "No", "Yes", "No"],
        "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month"],
        "tenure": [1, 12, 24, 6],
        "Churn": [1, 0, 0, 1],
    })

    result = build_features(df)

    # Binary category becomes numeric.
    assert set(result["Partner"].unique()) == {0, 1}

    # Contract's categories become dummy columns. drop_first=True means
    # one category is used as the reference and has no separate column.
    contract_columns = [
        column for column in result.columns
        if column.startswith("Contract_")
    ]
    assert len(contract_columns) == 2

    # Numeric and target columns remain.
    assert result["tenure"].tolist() == [1, 12, 24, 6]
    assert result["Churn"].tolist() == [1, 0, 0, 1]

    # The function returns a new DataFrame without changing the input.
    assert "Contract" in df.columns
    assert not any(column.startswith("Contract_") for column in df.columns)