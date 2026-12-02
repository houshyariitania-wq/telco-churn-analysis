# Demo video script (target: about 6 minutes)

Screen-record the notebook (`Telco_Churn_Analysis.ipynb`) while talking. Speaker parts are split three ways; swap them however you like. The **[SHOW]** lines say what should be on screen.

---

## Part 1: The problem and the data (Speaker 1, ~1 min 30)

**[SHOW] Notebook title cell**

> Hi, we're Tania, Jerome and Joy, and we chose Option A: predicting customer churn for a telecom provider. Churn means customers cancelling. It's expensive, because winning a new customer costs much more than keeping one. Our question was not just "can we predict who leaves", but "what should the company actually *do* with that prediction?"

**[SHOW] Section 2, the data preview**

> The dataset is IBM's Telco Customer Churn data from Kaggle: 7,043 customers, 21 columns covering contracts, tenure, billing and the services they use.

**[SHOW] Section 3, the blank TotalCharges cell**

> The first surprise was a hidden data problem. Pandas said there were no missing values, but 11 customers had a blank space in Total Charges. When we looked closer, all 11 had a tenure of zero: they'd just joined and hadn't been billed yet. So the honest fix was to set their total to zero, not to delete them or fill in an average.

**[SHOW] Fig 1, the churn balance chart**

> About 26.5% of customers churned. That matters: a model that just says "nobody leaves" is already 73.5% accurate and completely useless. So accuracy alone can't be our measure.

## Part 2: What we found (Speaker 2, ~1 min 30)

**[SHOW] Fig 3, churn by category**

> The biggest patterns: month-to-month customers churn at 43% versus 3% on two-year contracts. Fibre-optic customers churn at 42%, and electronic-check payers at 45%.

**[SHOW] Fig 5, contract by tenure**

> But we wanted to know whether contract type *causes* churn, or whether month-to-month customers are just newer. So we compared customers with the same tenure. Month-to-month still churns far more at every level. That's still not proof of cause, though. People who are unsure about the service might *choose* month-to-month to keep their options open. Only an experiment can separate those explanations, and we come back to that in our recommendations.

**[SHOW] Section 6, the price_change result**

> We also engineered features. Three worked: number of add-on services, auto-pay, and being a new customer. One failed: we expected price rises to trigger churn, but once you control for tenure there was no effect at all. So we dropped it.

## Part 3: Models and the business decision (Speaker 3, ~2 min)

**[SHOW] Section 8, test results table and Fig 7**

> We tuned three models with five-fold cross-validation: logistic regression, random forest and gradient boosting. Look at plain gradient boosting: it has the highest accuracy, 80%, but it misses half of all churners. The other three are tied at an F1 of about 0.63. When models tie, we chose the simplest one to explain, logistic regression. It catches 79% of churners, and about half of the customers it flags really are leaving.

**[SHOW] Section 10, strategy table and Fig 13**

> Then we asked the brief's question: if the model flags 500 people, can we afford to contact them all? We assumed a $50 offer that works for 30% of real churners, with a saved customer worth a year of revenue. Contacting everyone earns about $27,500. Using the model to contact the riskiest 640 or so earns about $52,000, nearly double, with less than half the calls. And this curve shows that after about 600 to 800 calls, profit starts falling, because you're paying people who were never going to leave.

**[SHOW] Section 10.4, sensitivity table**

> The catch is that those numbers depend on our assumptions. If offers only work 10% of the time, the campaign barely breaks even. That's why our first recommendation is a small randomised test to measure the real success rate.

## Part 4: Fairness, live demo, wrap-up (Speaker 1, ~1 min 30)

**[SHOW] Section 11, Fig 14 and the proxies table**

> We didn't give the model gender or age. Gender came out fair. But seniors are flagged 72% of the time versus 41% for everyone else, because seniors are more likely to be on fibre, monthly contracts and electronic checks. Removing the age column didn't remove the age effect. Whether that's a problem depends on the action: a discount is a benefit, but repeated sales calls to older customers wouldn't be OK.

**[SHOW] Section 12, run the demo cell live (or run `python predict.py` in a terminal)**

> Here's the saved model working on two test customers. A three-month fibre customer on month-to-month, paying by electronic check: 91% churn risk, and it suggests a contract discount, free tech support and an auto-pay credit. A five-year, two-year-contract customer: 16%, so no action.

**[SHOW] Section 13, summary table**

> So, is it ready to deploy? Our answer to a product manager: ready for a monitored pilot, not an autopilot. Thanks for watching.

---

**Checklist before recording:** run `Kernel → Restart & Run All` once so the cells are fresh; zoom the browser to about 125% so text is readable; keep it between 5 and 7 minutes.
