"""
churn_features.py
-----------------
Cleaning and feature-engineering steps shared by the notebook, the saved model
and the demo script.

Why a separate file?  The saved model (models/churn_model.joblib) is a full
scikit-learn Pipeline: raw customer row in -> churn probability out.  The
pipeline calls `add_engineered_features` below, and joblib can only re-load a
pipeline if it can import that function again.  Keeping it in a module (not
inside the notebook) means anyone can load the model with:

    import joblib, sys; sys.path.append("src")
    model = joblib.load("models/churn_model.joblib")
"""

import numpy as np
import pandas as pd

# The six optional add-on services a customer can buy on top of internet.
ADDON_SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Columns deliberately NOT given to the model (see notebook section 5):
#   customerID     - an identifier, carries no behaviour
#   gender         - protected attribute, no business reason to use it
#   SeniorCitizen  - protected attribute (age); audited for fairness instead
#   TotalCharges   - almost exactly tenure x MonthlyCharges, so it is redundant
#   price_change   - engineered and TESTED, but carried no signal once tenure
#                    is accounted for (notebook section 6), so it was rejected
EXCLUDED_COLUMNS = ["customerID", "gender", "SeniorCitizen", "TotalCharges", "price_change"]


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


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the extra features described (and justified) in notebook section 5."""
    df = df.copy()

    # num_addons: how many of the six add-on services the customer has.
    # Idea: every extra service is another reason to stay ("stickiness").
    df["num_addons"] = (df[ADDON_SERVICES] == "Yes").sum(axis=1)

    # auto_pay: does the customer pay automatically (bank transfer / card)?
    # Manual payers make an active decision every month to keep paying.
    df["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)

    # is_new_customer: first 6 months - churn is highest right after sign-up.
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

    # price_change: current monthly bill minus their historic average bill.
    # Positive = the customer is paying more now than they used to (a price
    # rise or a new service), which may trigger "bill shock".
    total = pd.to_numeric(df.get("TotalCharges", np.nan), errors="coerce")
    avg_bill = np.where(df["tenure"] > 0, total / df["tenure"].replace(0, np.nan), df["MonthlyCharges"])
    avg_bill = pd.Series(avg_bill, index=df.index).fillna(df["MonthlyCharges"])
    df["price_change"] = df["MonthlyCharges"] - avg_bill

    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features, then drop the columns the model must not see."""
    df = add_engineered_features(df)
    return df.drop(columns=[c for c in EXCLUDED_COLUMNS + ["Churn"] if c in df.columns])
