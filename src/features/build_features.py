import pandas as pd


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-specific features for credit risk modeling
    using the credit_risk_dataset.csv schema.

    Expected columns:
    - person_age
    - person_income
    - person_home_ownership
    - person_emp_length
    - loan_intent
    - loan_grade
    - loan_amnt
    - loan_int_rate
    - loan_status
    - loan_percent_income
    - cb_person_default_on_file
    - cb_person_cred_hist_length
    """
    df = df.copy()

    # 1. Loan to income is already provided as loan_percent_income,
    #    but create a percentage version for readability.
    if "loan_percent_income" in df.columns:
        df["loan_percent_income_pct"] = df["loan_percent_income"] * 100.0  # fraction -> %
        # This directly leverages the ratio already present in the dataset. [file:30][web:1]

    # 2. Interest burden proxy: amount * rate
    if {"loan_amnt", "loan_int_rate"}.issubset(df.columns):
        df["interest_burden"] = df["loan_amnt"] * df["loan_int_rate"] / 100.0
        # Combines loan size and rate to reflect total interest load. [file:30][web:7][web:10]

    # 3. Flag: missing interest rate (some rows have blank loan_int_rate)
    if "loan_int_rate" in df.columns:
        df["loan_int_rate_missing"] = df["loan_int_rate"].isna().astype(int)
        # Missing pricing info can correlate with risk or data quality issues. [file:30][web:7]

    # 4. Binary flag for prior default on file (Y/N -> 1/0)
    if "cb_person_default_on_file" in df.columns:
        df["cb_default_flag"] = (df["cb_person_default_on_file"] == "Y").astype(int)
        # Captures historical default behavior, a key driver in credit risk. [file:30][web:7][web:11]

    # 5. Bucket credit history length into coarse bands
    if "cb_person_cred_hist_length" in df.columns:
        df["cred_hist_short"] = (df["cb_person_cred_hist_length"] < 3).astype(int)
        df["cred_hist_medium"] = (
            (df["cb_person_cred_hist_length"] >= 3)
            & (df["cb_person_cred_hist_length"] < 7)
        ).astype(int)
        df["cred_hist_long"] = (df["cb_person_cred_hist_length"] >= 7).astype(int)
        # Long credit history is often associated with lower risk. [file:30][web:7]

    # 6. Employment length buckets (in months)
    if "person_emp_length" in df.columns:
        df["emp_length_missing"] = df["person_emp_length"].isna().astype(int)
        df["emp_length_lt_1yr"] = (
            df["person_emp_length"].fillna(0) < 12
        ).astype(int)
        df["emp_length_1_5yr"] = (
            (df["person_emp_length"].fillna(0) >= 12)
            & (df["person_emp_length"].fillna(0) < 60)
        ).astype(int)
        df["emp_length_gt_5yr"] = (
            df["person_emp_length"].fillna(0) >= 60
        ).astype(int)
        # Employment stability is a standard feature in credit scoring. [file:30][web:10][web:13]

    # 7. Age bands (young / mid / senior)
    if "person_age" in df.columns:
        df["age_lt_25"] = (df["person_age"] < 25).astype(int)
        df["age_25_40"] = (
            (df["person_age"] >= 25) & (df["person_age"] < 40)
        ).astype(int)
        df["age_ge_40"] = (df["person_age"] >= 40).astype(int)
        # Age banding is common to stabilize model behavior. [file:30][web:10]

    return df
