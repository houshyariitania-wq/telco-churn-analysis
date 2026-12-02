"""
churn_features.py
-----------------
Cleaning steps for the IBM / Kaggle Telco Customer Churn dataset.
(Feature engineering is added to this file in a later step.)
"""

import numpy as np
import pandas as pd


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the data-quality problems found in the raw Kaggle/IBM file."""
    df = df.copy()

    # 1. TotalCharges is stored as text, and 11 rows contain a single space.
    #    Every one of those rows has tenure == 0: brand-new customers who have
    #    not been billed yet.  Their true total is therefore 0, not "unknown".
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0

    # 2. SeniorCitizen is coded 0/1 while every other yes/no column uses text.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # 3. Target as 0/1 so models and metrics can use it directly.
    if "Churn" in df.columns and not pd.api.types.is_numeric_dtype(df["Churn"]):
        df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df
