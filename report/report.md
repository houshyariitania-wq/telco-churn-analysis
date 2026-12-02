# TITLE: Predicting Customer Churn for a Telecom Provider

CENTER: **From an accurate model to a useful one**

CENTER: Assignment 2: Data Science Group Project

CENTER: **Problem statement:** Option A: Predicting Customer Churn for a Telecom Provider

| Group member | Student ID |
|---|---|
| Tania | [ID] |
| Jerome | [ID] |
| Joy | [ID] |

CENTER: Date of submission: [DD Month 2026]

<<PAGEBREAK>>

# Executive Summary

We used data on 7,043 customers of a telecom provider, 26.5% of whom left in the last month, to build a model that predicts which customers are about to churn. After cleaning the data and engineering three new features, we trained and tuned three classifiers: logistic regression, random forest and gradient boosting. On unseen test data, all three performed almost identically (F1 ≈ 0.63, ROC-AUC ≈ 0.84). We therefore chose logistic regression, the most explainable of the three. It catches 79% of customers who go on to churn, and about half of the customers it flags really are leaving.

The strongest predictors of churn are month-to-month contracts, short tenure, fibre-optic internet, the absence of tech support or online security, and paying by electronic check. However, we show that these are *predictors*, not proven *causes*. For example, month-to-month customers churn more even when compared with customers of the same tenure, but the data cannot rule out that uncertain customers simply choose flexible contracts.

To make the model useful, we attached an explicit cost model: a \$50 retention offer that works for 30% of true churners, with a saved customer worth one year of revenue. Under these assumptions, contacting the ~640 customers the model ranks as riskiest earns about **\$52,000** per 1,409 customers, almost double the \$27,500 from contacting everyone. The best number of customers to contact depends heavily on the offer's real cost and success rate, which the company does not yet know.

A fairness audit found no gender bias. However, seniors are flagged far more often (72% vs 41%) even though age was not a model input, because seniors are over-represented on fibre, electronic checks and monthly contracts.

**Key takeaway:** the model is ready for a **monitored pilot**, not full deployment. The company should first run a small randomised test of the retention offer to measure its real success rate, use benefit-type offers rather than sales pressure (especially for seniors), and retrain and re-audit the model regularly.

# 1. Introduction

Churn, customers cancelling or not renewing, is one of the most expensive problems in subscription businesses, because winning a new customer typically costs far more than keeping an existing one (Gallo, 2014). If a provider can identify customers who are about to leave, and understand why, it can intervene before they go.

The assignment brief, however, raises a harder question: *a model that is technically accurate is not necessarily useful.* A retention team has a budget, and every offer sent to a customer who was never going to leave is wasted money. Research on telecom churn makes the same point: models should be judged by the profit a retention campaign earns, not only by statistical accuracy (Verbeke et al., 2012). Our project therefore asks four questions:

1. How well can churn be predicted from the data a retention team would have?
2. Which factors drive churn, and which are merely correlated with it?
3. How many customers should the company contact, and with what kind of offer?
4. Does the model treat some customer groups unfairly, and is it ready to deploy?

**Dataset.** We used the IBM "Telco Customer Churn" sample dataset, published on Kaggle (BlastChar, 2018), as suggested in the brief. Each of the 7,043 rows describes one customer of a fictional California telecom company. It has 21 columns: demographics (gender, senior citizen, partner, dependents), account information (tenure in months, contract type, billing and payment method, monthly and total charges), the services used (phone, internet type and six add-ons such as tech support and streaming), and the target, `Churn` (whether the customer left within the last month).

# 2. Data Description and Preprocessing

The data has no duplicate customers, and pandas reports no missing values. This turned out to be misleading. `TotalCharges` was stored as text, because 11 rows contained a single blank space rather than a number. All 11 of those customers had a tenure of 0 months: they had just joined and had not yet been billed. We therefore set their total charges to 0, which is the true value, rather than deleting the rows or filling them with an average. Both alternatives would have discarded or distorted information about brand-new customers, the group most at risk.

Other preprocessing steps:

- `SeniorCitizen` was coded 0/1 while all other yes/no columns were text, so we recoded it for consistency. `Churn` was converted to 1/0.
- **Outliers:** no values fell outside 1.5 times the inter-quartile range for tenure (0–72 months), monthly charges (\$18–\$119) or total charges, and all values were plausible, so nothing was removed.
- **"No internet service" / "No phone service"** values in the add-on columns are not errors. They mean the customer cannot have that add-on, so we kept them as their own category.
- Categorical variables were **one-hot encoded**, and numeric variables were **standardised** (rescaled to mean 0 and standard deviation 1). All preprocessing was placed inside a scikit-learn pipeline (Pedregosa et al., 2011), so that during cross-validation it is fitted only on training data and no information leaks from the test set.

**Feature engineering.** We tested four new features, each based on a hypothesis about why customers stay or leave:

| Feature | Definition | Hypothesis | Result |
|---|---|---|---|
| `num_addons` | Count of the six add-on services | More services = more ties to the company | Kept. Churn falls from 46% (1 add-on) to 5% (6 add-ons) |
| `auto_pay` | Pays by automatic bank transfer or card | Manual payers re-decide every month | Kept. 16% vs 35% churn |
| `is_new_customer` | Tenure of 6 months or less | Risk is concentrated early | Kept. 53% vs 20% churn |
| `price_change` | Current bill minus average past bill | A price rise ("bill shock") triggers churn | **Rejected** (see below) |

`price_change` is an instructive failure. Across all customers, a bill rise appeared *protective* (23% vs 29% churn). This was an artefact: first-month customers cannot have a price change, and they churn heavily. Among customers with more than six months of tenure, churn was identical with and without a rise (19.6% vs 19.4%), so we dropped the feature.

We also removed four columns from the model's inputs. `customerID` is an identifier. `TotalCharges` correlates 0.83 with tenure and is essentially tenure multiplied by monthly charge, so it is redundant. `gender` and `SeniorCitizen` are protected attributes. We kept them out of the inputs, but used them afterwards to audit the model for fairness (Section 5.4). The final model has 44 input columns.

# 3. Exploratory Data Analysis

**Class imbalance.** 26.5% of customers churned. A trivial "model" that predicts that nobody churns is therefore 73.5% accurate, which is why accuracy alone is a poor measure for this problem.

**Who churns.** Churners are concentrated among new customers (median tenure 10 months vs 38 for those who stayed) and pay higher monthly bills (median \$80 vs \$64). Figure 1 shows churn rates by group. The largest differences are by contract type (43% month-to-month vs 3% two-year), internet type (42% fibre vs 19% DSL), payment method (45% electronic check vs 15–19% for the others), and the presence of tech support or online security (about 42% without vs about 15% with). Seniors churn at 42%, compared with 24% for non-seniors.

![Figure 1. Churn rate by customer group. The dashed line marks the overall churn rate of 26.5%. (Notebook Fig 3.)](../figures/fig03_churn_by_category.png)

**Correlation versus causation: does contract type cause churn?** Month-to-month customers are also much newer, and new customers churn more regardless of contract. To separate the two effects, we compared churn by contract *within* tenure bands (Figure 2). Month-to-month customers churn several times more than one-year customers at every tenure level, from 55% vs 10% in the first six months to 26% vs 13% after four years. So the contract effect is not simply a tenure effect.

![Figure 2. Churn rate by contract type within tenure bands. (Notebook Fig 5.)](../figures/fig05_contract_by_tenure.png)

This still does not prove causation. Three explanations fit the same pattern:

| Explanation | Mechanism | Business implication |
|---|---|---|
| Lock-in (causal) | The contract and exit fee stop customers leaving | Converting customers to longer contracts reduces churn |
| Self-selection | Customers who are unsure, or plan to move, *choose* month-to-month | Pushing longer contracts may just lose them at sign-up |
| Third factor | Price-sensitive customers both avoid commitment and switch for deals | The real lever is price, not contract |

Because the data is observational (no customer was randomly assigned a contract), only an experiment could tell these apart. The same caution applies to fibre-optic internet: it may reflect service or price problems, or simply more tech-savvy customers who shop around more.

# 4. Modelling Approach

**Models.** Beyond the majority-class baseline, we compared three classifiers with different strengths:

- **Logistic regression:** a linear model whose coefficients can be read directly as effects on the odds of churn. Transparent and fast.
- **Random forest** (Breiman, 2001): an ensemble of decision trees trained on random samples, which captures interactions (e.g. "new *and* on fibre") automatically.
- **Gradient boosting** (Friedman, 2001): trees built in sequence, each correcting the errors of the previous ones. Often the strongest method on tabular data.

**Training and tuning.** We held out a stratified 20% test set (1,409 customers) and used it only once, for final evaluation. On the remaining 5,634 customers, we tuned each model's hyperparameters with a grid search and 5-fold stratified cross-validation, selecting by F1-score because it balances precision and recall and is robust to class imbalance. Tuning also tried `class_weight = "balanced"`, which makes the model weigh the minority class more heavily. Because scikit-learn's gradient boosting has no class-weight option, we also trained a version with equivalent sample weights so the comparison was fair. The random seed was fixed (42) so every result is reproducible.

**Tools.** All analysis was done in Python in a Jupyter notebook (Kluyver et al., 2016), using pandas (McKinney, 2010), scikit-learn (Pedregosa et al., 2011), Matplotlib (Hunter, 2007) and seaborn (Waskom, 2021).

**Evaluation.** As required, we report accuracy, precision, recall and F1-score, plus ROC-AUC as a threshold-free measure of how well each model ranks customers by risk.

# 5. Results and Discussion

## 5.1 Model performance

| Model (test set, threshold 0.5) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always "stay") | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Logistic regression** | 0.749 | 0.517 | 0.791 | **0.626** | 0.843 |
| Random forest | 0.756 | 0.527 | 0.781 | 0.629 | 0.839 |
| Gradient boosting | **0.798** | **0.654** | 0.511 | 0.574 | 0.842 |
| Gradient boosting (balanced) | 0.749 | 0.518 | **0.799** | 0.629 | **0.844** |

Two lessons stand out. First, the plain gradient-boosting model has the **highest accuracy but misses half of all churners** (recall 0.51). For a retention team, that is the worst trade-off, and it shows how accuracy can mislead. Second, the three class-balanced models are statistically tied: their F1 scores differ by about 0.003, far less than the ±0.01–0.02 variation across cross-validation folds.

When performance is tied, we prefer the simplest model that can be explained. We chose **logistic regression** (regularisation strength C = 0.01, balanced class weights). It had the highest cross-validated F1 (0.634), and its coefficients can be checked by a manager and explained to a customer.

![Figure 3. Confusion matrices on the test set at threshold 0.5. (Notebook Fig 8.)](../figures/fig08_confusion_matrices.png)

## 5.2 What drives the predictions

The logistic-regression coefficients (Figure 4) and the random forest's permutation importance agree on the main drivers. In order of importance: contract type, tenure, internet service type, online security, tech support and payment method. A month-to-month contract multiplies the odds of churn by about 1.65, and each additional standard deviation of tenure (about two years) multiplies them by 0.61. These results are consistent with the EDA. Following Section 3, we interpret them as signals of **whom** to look at, not as proof of **what to change**.

![Figure 4. Logistic regression coefficients: features that raise (orange) or lower (blue) churn risk. (Notebook Fig 10.)](../figures/fig10_lr_coefficients.png)

## 5.3 From predictions to decisions

To answer the brief's question, "if the model flags 500 customers, can the company afford to intervene with all of them?", we priced each outcome. We assumed a retention offer (call plus incentive) costs **\$50** per contacted customer, succeeds with **30%** of true churners, and that a saved customer is worth **12 months of their bill**. All three assumptions are stated openly and stress-tested below. We chose the contact threshold that maximised profit using cross-validated predictions on the training data, then measured it on the test set.

| Strategy (test set, 1,409 customers) | Customers contacted | Churners reached | Profit |
|---|---|---|---|
| Contact nobody | 0 | 0 | \$0 |
| Contact everyone | 1,409 | 374 | \$27,524 |
| Model, default threshold 0.5 | 572 | 296 | \$52,112 |
| Model, profit-chosen threshold 0.43 | 643 | 313 | \$52,068 |

The model roughly **doubles** campaign profit while making fewer than half the calls. Contacting the top 500 customers ranked by expected value earns about \$51,300, so yes: the company can afford to contact them, and should. Beyond about 600–800 contacts, profit starts to *fall*, because the extra offers go mainly to customers who would have stayed anyway (Figure 5). The default threshold happened to be near-optimal here: profit stays within about \$2,000 of the maximum for any threshold between 0.30 and 0.55.

![Figure 5. Cumulative profit as the retention team works down the call list. (Notebook Fig 13.)](../figures/fig13_cumulative_profit.png)

**Are some customers worth more?** Ranking customers by *expected value* (churn probability × success rate × annual bill) rather than by probability alone earned \$1,300–2,100 more with 200–500 calls, but slightly less with only 100 calls. The two rankings are close. Both vastly outperform contacting customers at random (\$8,600 for 500 random calls).

**Sensitivity.** The best strategy depends strongly on the assumptions. With cheap (\$20), effective (50%) offers, the best threshold falls to 0.18 and the company should contact about 70% of customers. With expensive (\$100), weak (10%) offers, the threshold rises to 0.93 and the campaign barely breaks even. **The offer's real success rate is therefore the most important unknown in the whole project.**

**What kind of intervention?** The model's drivers suggest matching the offer to the reason a customer is at risk:

| Flagged customer | Suggested action |
|---|---|
| Month-to-month contract | Discount for moving to a one-year contract |
| No tech support / online security | Free three-month trial of the add-on |
| Pays by electronic check | Small credit for switching to automatic payment |
| In their first six months | Onboarding check-in call |
| Low predicted risk | No action |

## 5.4 Fairness

Gender and age were not given to the model, so we audited its behaviour toward these groups at the chosen threshold (Figure 6). **Gender:** no meaningful difference. Men and women are flagged equally (45–46%), with similar recall and false-positive rates. **Seniors:** a large difference. Seniors are flagged 72% of the time versus 41% for non-seniors, and 54% of seniors who would have stayed are flagged anyway (vs 29%). Part of this reflects reality, since seniors churn almost twice as often (44% vs 23%). Part comes through proxies: 73% of seniors use fibre (vs 38%), 52% pay by electronic check (vs 30%), and 71% are on monthly contracts (vs 52%). Removing a sensitive attribute did not remove its effect, a well-known limitation of "fairness through unawareness" (Barocas et al., 2023).

![Figure 6. Fairness audit: flag rates, recall and false-positive rates by senior status and gender. (Notebook Fig 14.)](../figures/fig14_fairness.png)

Whether this is a *problem* depends on what a flag triggers. If it triggers a discount or free support, seniors receive more benefits, and the main concern is that at-risk non-seniors are caught slightly less often (80% vs 94%). If it triggers repeated sales calls, more than half of loyal seniors would receive unwanted pressure, and older customers may be more vulnerable to it. If flags were ever used to withhold investment from customers "likely to leave anyway", the disparity would be clearly unfair.

**What we would tell a product manager asking whether the model is ready to deploy:** it is ready for a *limited, monitored pilot*, not a full rollout. It clearly beats the alternatives and shows no gender bias. However, its profit case rests on an assumed success rate that must be measured, and its treatment of seniors requires that offers be benefits rather than pressure, with flag rates by group monitored over time.

## 5.5 Limitations: what the data cannot tell us

- **Why customers leave.** There are no complaints, call-centre logs, satisfaction scores, network-quality measures or competitor prices.
- **Whether offers work.** No past retention offers are recorded, so the 30% success rate is an assumption.
- **Change over time.** The data is a single snapshot, so we cannot see behaviour changing in the months before churn.
- **Generalisability.** It is a sample dataset for one fictional California company, and real churn drivers vary by market and over time.
- **Value of a customer.** "12 months of revenue" ignores margins, and ignores that some customers are unprofitable to keep.

# 6. Conclusion and Recommendations

The main insight is that **predicting churn is the easier half of the problem; deciding what to do about it is the harder half.** Three quite different algorithms reached the same performance ceiling (F1 ≈ 0.63, ROC-AUC ≈ 0.84), which suggests the limit comes from the information in the data rather than the choice of algorithm. Real gains come from how the predictions are used: choosing how many customers to contact based on cost, ranking them sensibly, and matching the offer to the reason they are at risk.

We recommend that the company:

1. **Pilot the model on a randomised test.** Make the retention offer to a random half of the flagged customers and compare churn with the other half. This one experiment measures the true success rate and answers the causation question for contract upgrades.
2. **Contact roughly the top 45% of customers by predicted risk** (about 640 per 1,400) under current assumptions, and recalculate the cut-off once the real offer cost and success rate are known.
3. **Tailor offers:** contract-upgrade discounts for month-to-month customers, free tech-support trials, auto-pay credits for electronic-check payers, and onboarding calls in the first six months.
4. **Investigate fibre-optic churn:** a 42% churn rate on the premium product is a signal worth checking against service quality and pricing.
5. **Use benefit-type offers, monitor fairness, and retrain regularly.** Track flag rates by age group and gender, avoid high-pressure tactics toward seniors, and retrain and re-audit the model as customer behaviour changes.

# References

Barocas, S., Hardt, M., & Narayanan, A. (2023). *Fairness and machine learning: Limitations and opportunities*. MIT Press. https://fairmlbook.org/

BlastChar. (2018). *Telco customer churn* [Data set]. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Gallo, A. (2014, October 29). The value of keeping the right customers. *Harvard Business Review*. https://hbr.org/2014/10/the-value-of-keeping-the-right-customers

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Kluyver, T., Ragan-Kelley, B., Pérez, F., Granger, B., Bussonnier, M., Frederic, J., Kelley, K., Hamrick, J., Grout, J., Corlay, S., Ivanov, P., Avila, D., Abdalla, S., Willing, C., & Jupyter Development Team. (2016). Jupyter Notebooks: A publishing format for reproducible computational workflows. In F. Loizides & B. Schmidt (Eds.), *Positioning and power in academic publishing: Players, agents and agendas* (pp. 87–90). IOS Press. https://doi.org/10.3233/978-1-61499-649-1-87

McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research, 218*(1), 211–229. https://doi.org/10.1016/j.ejor.2011.09.031

Waskom, M. L. (2021). seaborn: Statistical data visualization. *Journal of Open Source Software, 6*(60), 3021. https://doi.org/10.21105/joss.03021
