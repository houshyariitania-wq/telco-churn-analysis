# TITLE: Predicting Customer Churn for a Telecom Provider

CENTER: **From an accurate model to a useful one**

CENTER: Assignment 2: Data Science Group Project

CENTER: **Problem statement:** Option A: Predicting Customer Churn for a Telecom Provider

| Group member | Student ID |
|---|---|
| Tania | BMT28088 |
| Jerome | [ID] |
| Joy | Bmt28117 |

CENTER: Date of submission: [DD Month 2026]

<<PAGEBREAK>>

# Executive Summary

We looked at 7,043 customers of a phone and internet company. About 1 in 4 of them (26.5%) left in the last month. Our goal was to build a model that spots the customers who are about to leave, before they actually go.

We cleaned the data, created three new pieces of information from it, and trained three different models: logistic regression, random forest and gradient boosting. When we tested them on customers they had never seen before, all three scored almost the same (F1 of about 0.63). So we picked logistic regression, because it is the easiest one to explain. It catches 79% of the customers who really leave, and about half of the customers it warns us about are actually leaving.

The customers most likely to leave are on month-to-month contracts, are new, have fibre internet, have no tech support or online security, or pay by electronic check. But these are warning signs, not proven causes. Month-to-month customers leave more, but that could be because people who are already unsure pick the flexible plan in the first place.

A model on its own doesn't save anyone, so we also worked out what it's worth in money. If each offer (a call plus a discount) costs \$50, works on 30% of the people who were going to leave, and a saved customer is worth one year of their bill, then calling the ~640 riskiest customers out of 1,409 brings in about **\$52,000**. Calling everyone brings in only \$27,500, because most of that money goes on people who were never leaving.

The model treats men and women the same. But it flags seniors much more often (72% vs 41%), even though it never saw anyone's age, because seniors are more often on fibre, electronic checks and monthly contracts.

**Our main takeaway:** the model is ready for a small trial that someone keeps an eye on, not for everyone yet. The company should first test the offer on a random group of customers to see how well it really works, use helpful offers instead of pushy sales calls (especially for seniors), and keep checking and updating the model.

# 1. Introduction

"Churn" is when customers cancel their plan or stop paying. It's expensive for any subscription business, because finding a new customer usually costs much more than keeping one (Gallo, 2014). If a company can spot who is about to leave, and why, it can try to keep them.

But as the brief says, *a model that is technically accurate is not always useful.* A retention team has a limited budget, and every offer sent to someone who was never going to leave is wasted. Research on telecom churn agrees: a model should be judged by how much money a retention campaign makes, not only by its accuracy (Verbeke et al., 2012). So we asked four questions:

1. How well can we predict who will leave, using the data a retention team would have?
2. Which things actually drive churn, and which are only linked to it?
3. How many customers should the company contact, and with what kind of offer?
4. Is the model unfair to any group of customers, and is it ready to use?

**Dataset.** We used the IBM "Telco Customer Churn" dataset from Kaggle (BlastChar, 2018), as the brief suggested. Each of the 7,043 rows is one customer of a made-up telecom company in California. The 21 columns cover personal details (like gender and age group), account details (months as a customer, called `tenure`, contract type, payment method, bills), the services they use, and what we want to predict: `Churn` (did they leave last month?).

# 2. Data Description and Preprocessing

At first the data looked clean: no repeated customers, and pandas said nothing was missing. But the `TotalCharges` column was stored as text, because 11 rows had just a blank space in it. All 11 of those customers had a tenure of 0 months: they had just joined and hadn't been billed yet. So their real total was 0, and that's what we put in. Deleting them or filling in an average would have thrown away information about brand-new customers, the group most likely to leave.

Other cleaning steps:

- `SeniorCitizen` used 0/1 while other yes/no columns used words, so we changed it to "Yes"/"No". `Churn` became 1 (left) and 0 (stayed).
- **Extreme values (outliers):** tenure (0 to 72 months), monthly bills (\$18 to \$119) and total bills had no values unusually far from the rest, so we removed nothing.
- **"No internet service" / "No phone service"** are not mistakes. They mean the customer can't have that add-on, so we kept them as their own group.
- Models need numbers, so text columns became 0/1 columns (**one-hot encoding**), and number columns were put on the same scale (**standardised**). We did this inside a scikit-learn pipeline (Pedregosa et al., 2011), so nothing from the test customers "leaks" into training.

**Feature engineering.** A feature is a piece of information the model learns from. We tested four new ones, each based on a guess about why people stay or leave:

| Feature | What it is | Our guess | What happened |
|---|---|---|---|
| `num_addons` | How many of the six add-on services the customer has | More services means more reasons to stay | Kept. Churn drops from 46% (1 add-on) to 5% (6 add-ons) |
| `auto_pay` | Pays automatically by bank transfer or card | People who pay by hand decide again every month | Kept. 16% vs 35% churn |
| `is_new_customer` | Customer for 6 months or less | Most people who leave do it early | Kept. 53% vs 20% churn |
| `price_change` | Current bill minus their average past bill | A price rise ("bill shock") makes people leave | **Dropped** (see below) |

`price_change` taught us something. At first, customers whose bill went up seemed *less* likely to leave (23% vs 29%). That was a side effect: customers in their first month can't have a price change, and they leave a lot. Among customers with more than six months, a bill rise made no difference (19.6% vs 19.4%), so we dropped it.

We also kept four columns out of the model. `customerID` is just a label. `TotalCharges` is basically tenure times the monthly bill (correlation of 0.83 with tenure), so it adds nothing new. `gender` and `SeniorCitizen` are sensitive personal details, so we left them out and used them later to check fairness (Section 5.4). In the end, the model learns from 44 columns.

# 3. Exploratory Data Analysis

**Only 1 in 4 leaves.** 26.5% of customers churned. So a "model" that predicts nobody will leave would already be 73.5% right, which is why accuracy alone is a bad way to judge models here.

**Who leaves.** Half of the customers who left had been with the company for 10 months or less (for those who stayed, it was 38 months), and they paid more each month (a typical bill of \$80 vs \$64). Figure 1 shows how often each group leaves. The biggest gaps are by contract (43% for month-to-month vs 3% for two-year), internet type (42% for fibre vs 19% for DSL), payment method (45% for electronic check vs 15 to 19% for the others), and tech support or online security (about 42% without vs about 15% with). Seniors leave at 42%, compared with 24% for everyone else.

![Figure 1. Churn rate by customer group. The dashed line is the overall churn rate of 26.5%. (Notebook Fig 3.)](../figures/fig03_churn_by_category.png)

**Does the contract actually cause people to leave?** Month-to-month customers are also much newer, and new customers leave more anyway. To separate the two, we compared contracts among customers who had been with the company for the same time (Figure 2). At every stage, month-to-month customers leave far more than one-year customers: 55% vs 10% in the first six months, and still 26% vs 13% after four years. So it's not just about being new.

![Figure 2. Churn rate by contract type, for customers who have been with the company for the same amount of time. (Notebook Fig 5.)](../figures/fig05_contract_by_tenure.png)

But that still doesn't prove the contract is the cause. Three different stories fit the same numbers:

| Story | What's happening | What it would mean for the business |
|---|---|---|
| The contract keeps people in (a real cause) | The contract and the exit fee stop customers from leaving | Moving people to longer contracts would reduce churn |
| People choose their contract | Customers who are unsure, or plan to move, pick month-to-month on purpose | Pushing longer contracts might just make them sign up somewhere else |
| Something else drives both | Price-hunting customers avoid commitment and also switch for deals | The real issue is price, not the contract |

Nobody was randomly given a contract, so only an experiment could tell these stories apart. The same goes for fibre: it might be a service or price problem, or fibre customers might just shop around more.

# 4. Modelling Approach

**Models.** We compared three models against a simple baseline:

- **Baseline:** always guess "the customer stays". This is the score to beat.
- **Logistic regression:** gives each feature a weight, adds them up, and turns the total into a chance of leaving. Easy to read and explain.
- **Random forest** (Breiman, 2001): hundreds of decision trees, each trained on a random sample of customers, that vote on the answer. Good at spotting combinations, like "new *and* on fibre".
- **Gradient boosting** (Friedman, 2001): trees built one after another, where each new tree fixes the mistakes of the ones before. Often the strongest model for this kind of table data.

**Training.** Before training anything, we put 20% of the customers (1,409 people) aside and didn't touch them. We used them only once, at the very end, as a final exam for the models. That way the score shows how a model would do on brand-new customers, not on customers it has already memorised.

Each model also has settings we choose ourselves, like how deep the trees can grow. To pick them, we used **5-fold cross-validation** on the other 5,634 customers: split them into 5 parts, train on 4, test on the fifth, repeat 5 times and average the scores. We also tried a "balanced" setting that makes the model pay extra attention to the customers who leave, since they're the smaller group. Gradient boosting doesn't have it built in, so we made a balanced version another way to keep things fair. We fixed the random seed (42), so rerunning our notebook gives exactly the same results.

**Tools.** We did everything in Python in a Jupyter notebook (Kluyver et al., 2016), using pandas (McKinney, 2010), scikit-learn (Pedregosa et al., 2011), Matplotlib (Hunter, 2007) and seaborn (Waskom, 2021).

**How we judged the models.** We used the four scores the brief asked for. Here is what each one means for this problem:

| Score | What it means here |
|---|---|
| **Accuracy** | Out of all the customers, how many did the model get right? |
| **Precision** | Out of the customers the model warned us about, how many were really leaving? |
| **Recall** | Out of the customers who really left, how many did the model catch? |
| **F1-score** | One number that balances precision and recall |

We also report **ROC-AUC**, which shows how well a model ranks customers from most to least risky (0.5 is a coin flip, 1 is perfect).

Accuracy alone can trick you here: the "nobody will leave" baseline is 73.5% accurate and catches no one. That's why we compared models mainly on F1, and why we care so much about recall. For a retention team, missing a customer who leaves means losing them.

# 5. Results and Discussion

## 5.1 How the models did

| Model (test set, cut-off 0.5) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always "stay") | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Logistic regression** | 0.749 | 0.517 | 0.791 | **0.626** | 0.843 |
| Random forest | 0.756 | 0.527 | 0.781 | 0.629 | 0.839 |
| Gradient boosting | **0.798** | **0.654** | 0.511 | 0.574 | 0.842 |
| Gradient boosting (balanced) | 0.749 | 0.518 | **0.799** | 0.629 | **0.844** |

You can see the accuracy trap in these results. Plain gradient boosting had the highest accuracy (80%), but it only caught half of the customers who left (recall 51%). The other three models all scored about the same F1 (0.63). The gap between them was smaller than the normal ups and downs between test runs, so none of them was really better.

Since it was a tie, we went with the simplest one to explain: **logistic regression** (with small weights, C = 0.01, which stops it memorising, and the balanced option). A manager can check what it's doing, and the company could explain to a customer why they got an offer.

![Figure 3. Confusion matrices: how many test customers each model got right and wrong, at a cut-off of 0.5. (Notebook Fig 8.)](../figures/fig08_confusion_matrices.png)

## 5.2 What drives the predictions

The logistic regression weights (Figure 4) and a check on the random forest (shuffling one column at a time to see how much worse it gets, called permutation importance) agree on the main drivers. From most to least important: contract type, tenure, type of internet, online security, tech support and payment method. A month-to-month contract makes the odds of leaving about 1.65 times higher, and every extra two years or so as a customer multiplies them by 0.61. As in Section 3, this tells us **who** to look at, not **what to change**.

![Figure 4. Logistic regression weights: features that raise (orange) or lower (blue) the chance of leaving. (Notebook Fig 10.)](../figures/fig10_lr_coefficients.png)

## 5.3 From predictions to decisions

The brief asks: "if the model flags 500 customers, can the company afford to contact all of them?" To answer, we put a price on every outcome. We assumed each offer (a call plus a discount) costs **\$50** for everyone we contact, works on **30%** of the people who were really going to leave, and that keeping a customer is worth **12 months of their bill**. These are our own guesses, so we test them further down. We picked the cut-off (how risky a customer must be before we call) that made the most money on the training customers, then checked it on the test customers.

| What the company does (test set, 1,409 customers) | Customers contacted | Leavers reached | Profit |
|---|---|---|---|
| Contact nobody | 0 | 0 | \$0 |
| Contact everyone | 1,409 | 374 | \$27,524 |
| Use the model, default cut-off 0.5 | 572 | 296 | \$52,112 |
| Use the model, our money-based cut-off 0.43 | 643 | 313 | \$52,068 |

The model almost **doubles** the money from the campaign, with fewer than half the calls. Calling the top 500 customers (ranked by money at risk) brings in about \$51,300, so yes: the company can afford it, and should. After about 600 to 800 calls, profit starts to go *down*, because the extra calls go mostly to people who would have stayed anyway (Figure 5). The default cut-off of 0.5 was almost as good as ours: anything between 0.30 and 0.55 is within about \$2,000 of the best.

![Figure 5. Total profit as the retention team works down the call list, from the riskiest customer to the safest. (Notebook Fig 13.)](../figures/fig13_cumulative_profit.png)

**Are some customers worth more than others?** Ranking customers by money at risk (chance of leaving × chance the offer works × yearly bill) instead of only by chance of leaving earned \$1,300 to \$2,100 more with 200 to 500 calls, but a bit less with 100. So the two are close, and both are far better than calling at random (\$8,600 for 500 calls).

**What if our guesses are wrong?** The best plan changes a lot. With cheap (\$20), effective (50%) offers, the best cut-off drops to 0.18 and the company should call about 70% of customers. With expensive (\$100), weak (10%) offers, it rises to 0.93 and the campaign barely breaks even. **So the biggest unknown is how well the offer really works.**

**What should the offer be?** The main drivers suggest matching the offer to the reason the customer is at risk:

| If the flagged customer... | Suggested offer |
|---|---|
| Is on a month-to-month contract | A discount for moving to a one-year contract |
| Has no tech support or online security | A free three-month trial of it |
| Pays by electronic check | A small credit for switching to automatic payment |
| Joined in the last six months | A friendly check-in call |
| Has a low risk score | Nothing |

## 5.4 Fairness

We didn't give the model gender or age, but we checked how it treats those groups anyway (Figure 6). **Gender:** no real difference. Men and women are flagged at the same rate (45 to 46%), and their leavers are caught about equally well. **Seniors:** a big difference. The model flags 72% of seniors but only 41% of everyone else, and 54% of seniors who were going to stay get flagged anyway (vs 29%). Part of this is real: seniors leave almost twice as often (44% vs 23%). But part sneaks in through columns linked to age: 73% of seniors have fibre (vs 38%), 52% pay by electronic check (vs 30%), and 71% are on monthly contracts (vs 52%). So taking the age column out did not take the age effect out, a well-known problem with "fairness through unawareness" (Barocas et al., 2023).

![Figure 6. Fairness check: how often the model flags seniors vs non-seniors and men vs women, and how well it catches their leavers. (Notebook Fig 14.)](../figures/fig14_fairness.png)

Whether this is a *problem* depends on what a flag leads to. If it means a discount or free support, seniors just get more benefits, and the only concern is that non-seniors about to leave are caught a bit less often (80% vs 94%). If it means repeated sales calls, more than half of loyal seniors would get pressure they don't want, and older customers can be more vulnerable to that. If a flag were ever used to give *less* to customers "who will leave anyway", it would be clearly unfair.

**What we would tell a product manager who asks "is it ready to launch?":** ready for a small trial that someone watches closely, not for everyone. It beats calling everyone or no one, and treats men and women the same. But the money case depends on a success rate we still need to measure, and because of how it treats seniors, offers should be helpful rather than pushy, with flag rates per group checked over time.

## 5.5 What the data can't tell us

- **Why customers leave.** There are no complaints, call-centre notes, satisfaction scores, network quality or competitor prices.
- **Whether offers work.** There's no record of past offers, so the 30% success rate is our guess.
- **Change over time.** It's a single snapshot, so we can't see how a customer's behaviour changed before they left.
- **Other companies.** It's sample data for one made-up company in California, and churn works differently in other places and at other times.
- **What a customer is really worth.** "12 months of bills" ignores profit margins, and some customers actually cost more to keep than they bring in.

# 6. Conclusion and Recommendations

Our main lesson: **predicting who will leave is the easier half of the problem. Deciding what to do about it is the harder half.** Three very different models hit the same score (F1 about 0.63, ROC-AUC about 0.84), so the limit seems to come from the data, not the model. The real gains come from how the predictions are used: how many people to call based on cost, who to call first, and matching the offer to the reason they might leave.

We recommend that the company:

1. **Test before rolling out.** Give the offer to a random half of the flagged customers and compare who leaves in each half. This shows how well the offer really works, and whether longer contracts actually keep people.
2. **Call about the top 45% of customers by risk** (about 640 out of 1,400) for now, and adjust once the real cost and success rate are known.
3. **Match the offer to the reason:** contract discounts, free tech support trials, auto-pay credits, and check-in calls in the first six months.
4. **Look into fibre internet:** 42% of fibre customers leave, even though it's the premium product.
5. **Keep it fair and up to date.** Use helpful offers, not pressure, especially with seniors. Track flag rates by age and gender, and retrain the model as customers change.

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
