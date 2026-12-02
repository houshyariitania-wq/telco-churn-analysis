# Predicting Customer Churn for a Telecom Provider

Assignment 2, Option A. Team: Tania, Jerome, Joy.

We predict which customers of a phone and internet company are about to leave (this is called "churn"), look at why, work out how many of them the company should actually call, and check that the model treats different groups fairly.

**Main results** (on 1,409 customers the model had never seen)

| | |
|---|---|
| Model we chose | Logistic regression. Three models tied (F1 ≈ 0.63), so we picked the easiest one to explain |
| How good is it? | It catches 79% of the customers who leave (recall), and 52% of the customers it warns about really are leaving (precision). F1 0.63, accuracy 0.75, ROC-AUC 0.84 |
| Is it worth the money? | Using the model to decide who to call makes about $52,000, vs $27,500 for calling everyone (based on our stated guesses about cost and success rate) |

## What's in this repository

| Path | What it is |
|---|---|
| `Telco_Churn_Analysis.ipynb` | **Main notebook**: the full workflow from loading to evaluation, business analysis, fairness and demo. All outputs are saved, so it can be read without running it |
| `src/churn_features.py` | Cleaning and feature-engineering functions, used by the notebook, the saved model and `predict.py` |
| `models/churn_model.joblib` | The final trained model: a full scikit-learn pipeline (raw customer row in, churn probability out) |
| `models/model_metadata.json` | Model name, chosen contact threshold (0.43), business assumptions and test metrics |
| `predict.py` | Small script that loads the saved model and scores customers (used for the demo) |
| `report/Telco_Churn_Report.pdf` | The written report (also `.docx` for editing) |
| `DEMO_SCRIPT.md` | Script for the 5-7 minute demo video |
| `figures/` | Every chart from the notebook, as PNG |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | The dataset (see "Dataset source" below) |
| `requirements.txt` | Python packages needed |

## How to run it

You need Python 3.10 or newer.

```bash
# 1. Get the code
git clone <this-repo-url>
cd telco-churn-assignment

# 2. Create an isolated environment and install the packages
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
pip install -r requirements.txt

# 3a. Open the notebook
jupyter notebook Telco_Churn_Analysis.ipynb
#     then: Kernel -> Restart & Run All   (about 2-3 minutes)

# 3b. Or just score some customers with the saved model
python predict.py                       # 5 random customers from the dataset
python predict.py my_customers.csv      # your own file, same columns as the dataset
```

Note: `predict.py`'s random sample can include customers the model was trained on, so it is a demonstration, not an evaluation. The honest test-set evaluation is in notebook section 8.

To load the model in your own code:

```python
import sys, joblib
sys.path.append("src")                     # so the pipeline can find churn_features
from churn_features import clean_raw_data
model = joblib.load("models/churn_model.joblib")
probabilities = model.predict_proba(clean_raw_data(raw_dataframe))[:, 1]
```

## Dataset source

| | |
|---|---|
| Name | Telco Customer Churn (IBM sample data set) |
| Where | Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn |
| File | `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows x 21 columns) |
| Accessed | [date the team downloaded it, e.g. 2 December 2026] |
| Licence / origin | Published on Kaggle by BlastChar; originally an IBM sample dataset describing a fictional California telecom company |

**Preprocessing applied before analysis** (all in `src/churn_features.py`, explained in notebook section 3 and 6):

1. `TotalCharges` was stored as text, so we turned it into a number. Its 11 blanks all belong to brand-new customers (`tenure = 0`) who hadn't been billed yet, so they were set to **0**.
2. `SeniorCitizen` changed from 0/1 to "No"/"Yes", and `Churn` from "Yes"/"No" to 1/0.
3. No repeated customers and no extreme values (checked with the 1.5 x IQR rule), so no rows were removed.
4. New features we made: `num_addons`, `auto_pay`, `is_new_customer` (kept) and `price_change` (tested, then dropped because it made no difference).
5. Columns kept out of the model: `customerID` (just a label), `TotalCharges` (repeats tenure x monthly bill), `gender` and `SeniorCitizen` (sensitive, used only for the fairness check), and `price_change`.
6. Inside the model: text columns turned into 0/1 columns (one-hot encoding), and number columns put on the same scale.

## Reproducibility

All randomness uses `random_state = 42`. Results were produced with Python 3.12, pandas 3.1, scikit-learn 1.9.1. Re-running the notebook top to bottom regenerates every number, chart and the model file.
