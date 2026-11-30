import pandas as pd
from features.mapping_logic import map_binary_series

def build_features(df:pd.DataFrame, target_col="Churn") -> pd.DataFrame:

    df = df.copy()

    print(f"Starting features engineering on {df.shape[1]} columns ... ")

    # Finding Object columns and numerical columns
    obj_cols = [c for c in df.select_dtype(include=["object"]).columns if c!=target_col]
    numeric_cols = df.select_dtypes(include=["int64","float64"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()

    print(f"{len(obj_cols)} object columns | {len(numeric_cols)} numerical columns | {len(bool_cols)} boolean columns")

    # Splitting object columns according to the cardinality
    binary_cols = [c for c in obj_cols if df[c].dropna().unique() == 2]
    multi_cols = [c for c in obj_cols if df[c].dropna().unique() > 2]

    print(f"Found {len(binary_cols)} binary-category columns AND {len(multi_cols)} multi-category columns ... ")

    if binary_cols:
        print(f"binary-category columns:\n {binary_cols}")
    if multi_cols:
            print(f"multi-category columns:\n {multi_cols}")

    print("Starting mapping ...")

    for c in binary_cols:
        original_dtype = df[c].dtype
        df[c] = map_binary_series(df[c].astype(str))
        print(f"{c}:{original_dtype} -> binary 0/1")

    if bool_cols:
        df[bool_cols] = df[bool_cols].astype(int)
        print(f"Converted {len(bool_cols)} bool columns to int")

    if multi_cols:
        print(f"Applying one-hot encoding to {len(multi_cols)} multi-category columns")
        original_shape = df.shape[1]
        df = pd.get_dummies(df, multi_cols, drop_first=True)
        new_features = df.shape[1] - original_shape + len(multi_cols)
        print(f"Created {new_features} new features from {len(multi_cols)} multi-category columns")

    for c in binary_cols:
        if pd.api.types.is_integer_dtype(df[0]):
            df[c] = df[c].fillna(0).astype(int)

    print(f"Features engineering completed with {len(df.shape[1])} columns")
    return df
         


