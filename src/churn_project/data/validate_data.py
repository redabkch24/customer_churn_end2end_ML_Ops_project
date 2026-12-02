from typing import Tuple, List
import great_expectations as gx
import pandas as pd


def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    # The raw CSV may load TotalCharges as text.
    # Normalize it for validation without changing the caller's DataFrame.
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype("string").str.strip(),
            errors="coerce",
        )

    context = gx.get_context(mode="ephemeral")
    datasource = context.data_sources.add_pandas(name="churn_datasource")
    asset = datasource.add_dataframe_asset(name="churn_data")
    batch_definition = asset.add_batch_definition_whole_dataframe("churn_batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    expectations = [
        ("customerID exists", gx.expectations.ExpectColumnToExist(column="customerID")),
        ("customerID non-null", gx.expectations.ExpectColumnValuesToNotBeNull(column="customerID")),

        ("gender exists", gx.expectations.ExpectColumnToExist(column="gender")),
        ("Partner exists", gx.expectations.ExpectColumnToExist(column="Partner")),
        ("Dependents exists", gx.expectations.ExpectColumnToExist(column="Dependents")),

        ("PhoneService exists", gx.expectations.ExpectColumnToExist(column="PhoneService")),
        ("InternetService exists", gx.expectations.ExpectColumnToExist(column="InternetService")),
        ("Contract exists", gx.expectations.ExpectColumnToExist(column="Contract")),

        ("tenure exists", gx.expectations.ExpectColumnToExist(column="tenure")),
        ("MonthlyCharges exists", gx.expectations.ExpectColumnToExist(column="MonthlyCharges")),
        ("TotalCharges exists", gx.expectations.ExpectColumnToExist(column="TotalCharges")),

        ("gender allowed values", gx.expectations.ExpectColumnValuesToBeInSet(
            column="gender", value_set=["Male", "Female"]
        )),
        ("Partner allowed values", gx.expectations.ExpectColumnValuesToBeInSet(
            column="Partner", value_set=["Yes", "No"]
        )),
        ("Dependents allowed values", gx.expectations.ExpectColumnValuesToBeInSet(
            column="Dependents", value_set=["Yes", "No"]
        )),
        ("PhoneService allowed values", gx.expectations.ExpectColumnValuesToBeInSet(
            column="PhoneService", value_set=["Yes", "No"]
        )),
        ("Contract allowed values", gx.expectations.ExpectColumnValuesToBeInSet(
            column="Contract",
            value_set=["Month-to-month", "One year", "Two year"],
        )),
        ("InternetService allowed values", gx.expectations.ExpectColumnValuesToBeInSet(
            column="InternetService", value_set=["DSL", "Fiber optic", "No"]
        )),

        ("tenure non-negative", gx.expectations.ExpectColumnValuesToBeBetween(
            column="tenure", min_value=0
        )),
        ("MonthlyCharges non-negative", gx.expectations.ExpectColumnValuesToBeBetween(
            column="MonthlyCharges", min_value=0
        )),
        ("TotalCharges non-negative", gx.expectations.ExpectColumnValuesToBeBetween(
            column="TotalCharges", min_value=0
        )),
        ("tenure maximum", gx.expectations.ExpectColumnValuesToBeBetween(
            column="tenure", min_value=0, max_value=120
        )),
        ("MonthlyCharges maximum", gx.expectations.ExpectColumnValuesToBeBetween(
            column="MonthlyCharges", min_value=0, max_value=200
        )),
        ("tenure non-null", gx.expectations.ExpectColumnValuesToNotBeNull(column="tenure")),
        ("MonthlyCharges non-null", gx.expectations.ExpectColumnValuesToNotBeNull(
            column="MonthlyCharges"
        ))
    ]

    print("🔎 Running Great Expectations checks...")
    failed_expectations = []

    for name, expectation in expectations:
        result = batch.validate(expectation)
        if not result.success:
            failed_expectations.append(name)

    is_valid = len(failed_expectations) == 0

    if is_valid:
        print(f"✅ Data validation passed: {len(expectations)}/{len(expectations)} checks")
    else:
        print(f"❌ Data validation failed: {failed_expectations}")

    return is_valid, failed_expectations