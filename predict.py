"""
predict.py - score customers with the saved churn model.

Usage
-----
    python predict.py                      # scores 5 random customers from the dataset
    python predict.py path/to/customers.csv  # scores every row of your own CSV
                                             # (same columns as the original dataset)

Output: churn probability, whether to contact the customer (using the
profit-based threshold saved in models/model_metadata.json), and a suggested action.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "src"))
from churn_features import clean_raw_data  # noqa: E402  (needed so the model can be loaded)

model = joblib.load(ROOT / "models" / "churn_model.joblib")
meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
THRESHOLD = meta["threshold"]


def suggest_action(row, prob):
    if prob < THRESHOLD:
        return "No action: low risk"
    ideas = []
    if row["Contract"] == "Month-to-month":
        ideas.append("offer a discounted 1-year contract")
    if row["TechSupport"] == "No" and row["InternetService"] != "No":
        ideas.append("offer free tech support for 3 months")
    if row["PaymentMethod"] == "Electronic check":
        ideas.append("offer a small credit for switching to auto-pay")
    if row["tenure"] <= 6:
        ideas.append("onboarding check-in call")
    return "Contact: " + ("; ".join(ideas) if ideas else "personal retention call")


def main():
    if len(sys.argv) > 1:
        customers = pd.read_csv(sys.argv[1])
    else:
        customers = pd.read_csv(ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv").sample(5, random_state=7)

    clean = clean_raw_data(customers)
    probs = model.predict_proba(clean)[:, 1]

    print(f"Model: {meta['model']} | contact threshold: {THRESHOLD:.2f}\n")
    for (_, row), p in zip(clean.iterrows(), probs):
        actual = ""
        if "Churn" in clean.columns:
            actual = f" (actually churned: {'yes' if row['Churn'] == 1 else 'no'})"
        print(f"{row['customerID']}: churn probability {p:5.1%} -> {suggest_action(row, p)}{actual}")


if __name__ == "__main__":
    main()
