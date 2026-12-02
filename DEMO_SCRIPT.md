# Demo video script (about 6 minutes)

Screen-record the notebook (`Telco_Churn_Analysis.ipynb`) open in your browser. Read the left column and scroll to what the right column says **before** you start each line. Split the parts between the three of you however you like.

**Before you record:** in Jupyter, click `Kernel → Restart Kernel and Run All Cells…` and wait about 3 minutes until it finishes (the model training takes a while). Then zoom the browser to about 125%, and keep the video between 5 and 7 minutes.

---

## Part 1: The problem and the data (Speaker 1, about 1 min 30)

| # | Say this | Where the screen should be |
|---|---|---|
| 1 | Hi, we're Tania, Jerome and Joy, and we picked Option A: predicting which customers are about to leave a phone and internet company. When customers leave, it's called churn, and it's expensive, because getting a new customer costs way more than keeping one. So our question wasn't just "who's going to leave?" It was "what should the company actually *do* about it?" | **Very top of the notebook.** The title "Predicting Customer Churn for a Telecom Provider" and the table of 13 sections |
| 2 | We used IBM's Telco Customer Churn data from Kaggle. It has 7,043 customers and 21 columns: their contract, how long they've been a customer, what they pay, and which services they use. | **Section 2 "Load the data".** The table of the first 5 customers, with `Rows, columns: (7043, 21)` above it |
| 3 | The first surprise was a hidden problem in the data. Pandas told us nothing was missing, but 11 customers had a blank space where their total bill should be. When we looked closer, all 11 had just joined that month, so they hadn't been billed yet. Their real total was zero, so that's what we put in. We didn't delete them or guess an average. | **Section 3 "Data cleaning".** The blue "Issue found / Fix / Why" table, then the line just under it: `Tenure of the 11 blank-TotalCharges customers: [0]` |
| 4 | About 1 in 4 customers left. That matters a lot. A "model" that just says "nobody's leaving" would already be 73.5% right, and it would be totally useless. So we couldn't judge our models on accuracy alone. | **Section 4.1.** The chart "Fig 1. About 1 in 4 customers churned" (one blue bar, one orange bar) |

## Part 2: What we found (Speaker 2, about 1 min 30)

| # | Say this | Where the screen should be |
|---|---|---|
| 5 | The biggest patterns: 43% of month-to-month customers left, compared with just 3% on two-year contracts. Fibre internet customers left at 42%, and people paying by electronic check at 45%. | **Section 4.3.** The big grid of 8 orange bar charts, "Fig 3. Churn rate by customer group". Point at Contract, InternetService and PaymentMethod (top row) |
| 6 | But we wanted to know: does the contract actually *cause* people to leave, or are month-to-month customers just newer? So we compared people who had been customers for the same amount of time. Month-to-month still loses way more people at every stage. That still isn't proof, though. People who are already unsure might *choose* month-to-month to keep their options open. Only a real experiment could tell us, and that's one of our recommendations. | **Section 5.** The line chart "Fig 5. Even at the same tenure, month-to-month churns far more" (orange line at the top). Then scroll a little to the table with the three "stories" |
| 7 | We also created new features for the model. Three of them worked: how many extra services someone has, whether they pay automatically, and whether they're a new customer. One didn't. We thought a price rise would make people leave, but once we compared customers who'd been around the same amount of time, it made no difference at all. So we dropped it. | **Section 6.** The three small bar charts "Fig 6. Churn rate by engineered feature", then the text just below: **"Three features work, one does not."** |

## Part 3: Models and the business decision (Speaker 3, about 2 min)

| # | Say this | Where the screen should be |
|---|---|---|
| 8 | We trained three models: logistic regression, random forest and gradient boosting. Look at plain gradient boosting: it has the best accuracy, 80%, but it misses half of the customers who leave. The other three all tied, with an F1 score of about 0.63. Since it was a tie, we picked the easiest one to explain, logistic regression. It catches 79% of the people who leave, and about half the customers it warns us about really are leaving. | **Section 8.** The results table (Baseline, Logistic Regression, Random Forest, Gradient Boosting...), then scroll to the coloured bar chart "Fig 7. Test-set performance" |
| 9 | Then we asked the brief's question: if the model flags 500 people, can the company afford to call them all? We assumed each offer costs $50, works on 30% of the people who were going to leave, and that keeping a customer is worth a year of their bills. Calling everyone makes about $27,500. Using the model to call the riskiest 640 or so makes about $52,000, almost double, with less than half the calls. | **Section 10.2.** The table with "Contact nobody / Contact everyone / Model, default threshold 0.5 / Model, profit threshold 0.43" and the profit column |
| 10 | And on this chart you can see that after about 600 to 800 calls, profit starts going down, because you're now paying people who were never going to leave. | **Section 10.3.** The chart "Fig 13. Cumulative profit as the team works down the call list" (the hill shape) |
| 11 | The catch is that those numbers depend on our guesses. If the offer only works 10% of the time, the campaign barely breaks even. That's why our first recommendation is a small test to find out how well the offer really works. | **Section 10.4 "How sensitive is this to our assumptions?"** The table with offer cost and success rate. Point at the $100 / 10% row |

## Part 4: Fairness, live demo and wrap-up (Speaker 1, about 1 min 30)

| # | Say this | Where the screen should be |
|---|---|---|
| 12 | We never gave the model anyone's gender or age. For gender, it came out fair. But it flags 72% of seniors, compared with 41% of everyone else, because seniors are more likely to have fibre, monthly contracts and electronic checks. So removing the age column didn't remove the age effect. Whether that's a problem depends on what happens next. A discount is a good thing to get, but repeated sales calls to older customers wouldn't be OK. | **Section 11 "Fairness audit".** The chart "Fig 14. Fairness check" (blue and orange bars), then the small table just below it with "% on fibre optic / % paying by electronic check / % month-to-month" |
| 13 | Here's our saved model working on two test customers. Someone who joined three months ago, has fibre, a month-to-month contract and pays by electronic check: 91% chance of leaving. The model suggests a contract discount, free tech support and an auto-pay credit. Someone who's been with the company for five years on a two-year contract: 16%, so no action needed. | **Section 12.** The last code cell (it starts with `# Demo: re-load the model`). Click it and press **Shift + Enter** live, so the two lines `DEMO-0001: churn probability 91%` and `DEMO-0002: churn probability 16%` appear |
| 14 | So, is it ready to launch? What we'd tell a product manager: it's ready for a small trial that someone keeps an eye on, but not to run on its own for every customer. Thanks for watching! | **Section 13 "Summary".** The summary table, last row "Ready to launch?" |
