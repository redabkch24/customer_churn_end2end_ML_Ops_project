import pandas as pd

def map_binary_series(serie:pd.Series) -> pd.Series:

    vals = serie.dropna().unique().astype(str).tolist()
    unique_vals = set(vals)

    if unique_vals == {"Yes", "No"}:
        return serie.map({"Yes":1, "No":0}).astype("Int64")

    if unique_vals == {"Male", "Female"}:
        return serie.map({"Male":1, "Female":0}).astype("Int64")

    # for other 2-categorical features, we use stable alphabetical ordering 
    if len(unique_vals) == 2:
        sorted_vals = sorted(unique_vals)
        mapping = {sorted_vals[0]:0, sorted_vals[1]:1}
        return serie.map(mapping).astype("Int64")

    return serie