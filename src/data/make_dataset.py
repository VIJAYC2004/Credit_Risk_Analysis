from typing import List
import pandas as pd
from .load_data import load_raw_data, save_processed_data


def basic_cleaning(df: pd.DataFrame,
                   drop_columns: List[str] | None = None) -> pd.DataFrame:
    df = df.copy()
    if drop_columns:
        df = df.drop(columns=drop_columns, errors="ignore")
    df = df.dropna(axis=0, how="all")
    return df


def main():
    # must match the file in data/raw
    df = load_raw_data("credit_risk_dataset.csv")
    df_clean = basic_cleaning(df, drop_columns=[])
    save_processed_data(df_clean, "credit_risk_clean.csv")


if __name__ == "__main__":
    main()
