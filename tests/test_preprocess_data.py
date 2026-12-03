import pandas as pd

from src.churn_project.data.preprocess_data import preprocess_data


def test_preprocess_data_cleans_customer_dataframe():
    df = pd.DataFrame({
        " customerID ": ["C001", "C002"],
        " Churn ": [" No ", " Yes "],
        " TotalCharges ": [" ", "85.5"],
        " SeniorCitizen ": [0, 1],
        " MonthlyCharges ": [29.85, 85.5],
    })

    result = preprocess_data(df)

    # Column names are cleaned and customerID is removed.
    assert "customerID" not in result.columns
    assert all(column == column.strip() for column in result.columns)

    # Churn text becomes numeric labels: No -> 0, Yes -> 1.
    assert result["Churn"].tolist() == [0, 1]

    # TotalCharges is numeric; the blank value becomes 0.
    assert pd.api.types.is_numeric_dtype(result["TotalCharges"])
    assert result["TotalCharges"].tolist() == [0.0, 85.5]

    # Other columns remain available.
    assert result["MonthlyCharges"].tolist() == [29.85, 85.5]
    assert result["SeniorCitizen"].tolist() == [0, 1]