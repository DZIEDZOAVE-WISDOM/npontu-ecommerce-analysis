# Analyzing Customer Behavior for E-commerce Insights
### Npontu Technologies — Intelligent Systems Services Engineer Assignment
**Report accompanying `ecommerce_customer_analysis.ipynb`**

---

## 1. Objective

Analyze customer activity on an e-commerce platform and turn it into actionable insights that
help the business **increase sales, improve engagement, and personalize the experience**. The
work spans the full data-science lifecycle: data generation, exploratory analysis, cleaning,
feature engineering, big-data processing, predictive modeling, segmentation, and business
recommendations.

## 2. Data

Because no real data was provided, a **synthetic but realistic** dataset was generated
(`generate_ecommerce_data.py`). It models three related tables:

| Table | Rows | Description |
|-------|------|-------------|
| `customers.csv` | 5,000 | Demographics (age, gender, income, country) and signup date. |
| `products.csv` | 300 | Catalogue with category and base price. |
| `events.csv` | ~246,000 | Clickstream: every view, search, add-to-cart, and purchase with timestamp, device, and channel. |

The generator intentionally builds in behavioural structure (engagement decays over time;
income influences spend) so the analysis is meaningful, and injects realistic data-quality
problems (duplicate rows, missing `device`/`channel`, malformed timestamps, negative/absurd
purchase amounts, missing `age`) so the cleaning stage does real work.

## 3. Methodology

### 3.1 Cleaning
Duplicates were dropped (2,232 rows), malformed timestamps coerced and removed (20 rows),
impossible purchase amounts invalidated (55 values), missing categorical context filled with
`"unknown"`, and missing ages imputed with the median (33).

### 3.2 Feature engineering
Customer-level features in three families:
- **RFM** — recency, frequency, monetary value, average order value.
- **Behavioural / funnel** — views, searches, add-to-carts, sessions, view→cart and cart→buy
  conversion rates, events per session, category diversity, preferred device/channel.
- **Demographic / tenure** — age, gender, income level, country, tenure, activity per active day.

### 3.3 Leakage-free churn definition
Churn was framed with a **temporal observation → outcome split** to prevent target leakage:
features are computed only from activity up to a cutoff date (reference − 60 days), and the
label marks whether a customer had **any** activity in the final 60 days. This mirrors a real
deployment — scoring at a point in time using only past data. The resulting population is
**4,264 customers** with an overall **churn rate of 33.3%**.

### 3.4 Big-data tooling — Apache Spark
The clickstream is the table that scales without bound in production (millions–billions of
events/day), so **Apache Spark (PySpark)** was used for distributed cleaning and aggregation.
Spark was chosen for horizontal scalability, in-memory speed, a unified batch + streaming
DataFrame API, and fault tolerance — the same code runs unchanged from this sample up to
terabytes. Spark-computed per-customer purchase counts matched the pandas results to **98.6%**,
validating the distributed pipeline. The wider production architecture maps as:
**Kafka** (durable event bus) → **Spark** (processing/feature/scoring brain) →
**Elasticsearch** (low-latency serving and search) → **Grafana** (live operational dashboards).

## 4. Modeling results

Three classifiers were compared with 5-fold stratified cross-validation and a held-out 25% test set:

| Model | CV ROC-AUC | Test ROC-AUC |
|-------|-----------|--------------|
| Logistic Regression | **0.824 ± 0.013** | 0.796 |
| Random Forest | 0.813 ± 0.013 | 0.802 |
| Gradient Boosting | 0.817 ± 0.013 | 0.807 |

The best model by cross-validated AUC was **Logistic Regression** (test recall on churners 0.68,
precision 0.57). The dominant churn drivers were **recency** and **frequency/engagement**
features — disengagement is detectable *before* a customer formally lapses, which is what makes
proactive retention feasible.

## 5. Segmentation

K-Means on standardised RFM produced four interpretable segments:

| Segment | Customers | Avg recency (days) | Avg frequency | Avg spend | Churn rate |
|---------|-----------|--------------------|---------------|-----------|------------|
| **Champions** | 1,097 | 21 | 4.25 | 1,479 | 11% |
| **Loyal / Regular** | 1,669 | 42 | 1.39 | 411 | 29% |
| **Hibernating** | 1,200 | 52 | 0.00 | 0 | 44% |
| **At-Risk** | 298 | 311 | 0.37 | 118 | 92% |

Churn is heavily concentrated: the **At-Risk** segment churns at 92% versus 11% for **Champions**.
The business does not need to treat all customers the same.

## 6. Key insights

1. **Engagement is the dominant churn signal** — retained customers generate far more activity,
   and the model's top features are recency/frequency based.
2. **Churn is concentrated in identifiable segments**, enabling targeted (not blanket) retention.
3. **Revenue is category-concentrated** — *Electronics* alone drives ~37% of revenue.
4. **The funnel leaks at predictable points** (view→cart, cart→buy), giving concrete UX levers.

## 7. Recommendations

| Insight | Action | Owner |
|---------|--------|-------|
| Recency/low-frequency customers churn most | Automated re-engagement when recency crosses a threshold | Lifecycle marketing |
| Model flags risk before lapse | Nightly Spark scoring → risk scores served via Elasticsearch to CRM | Data / Engineering |
| Revenue concentrated in few categories | Prioritise recommendations & inventory for top categories | Merchandising |
| Distinct value segments | Protect Champions (loyalty), win back At-Risk (incentives), nurture Loyal | Marketing |
| Cart→purchase drop-off | A/B test checkout-friction reductions for low-conversion cohorts | Product |

## 8. Limitations & next steps

The dataset is synthetic, so absolute figures are illustrative — but the **pipeline is
production-shaped**. Next steps: probability calibration, hyper-parameter tuning, seasonality
and price-sensitivity features, and an **uplift model** to target *persuadable* churners rather
than all churners.

## 9. Submission contents

- `ecommerce_customer_analysis.ipynb` — full, executed pipeline (run top-to-bottom).
- `generate_ecommerce_data.py` — documented synthetic-data generator.
- `data/` — generated `customers.csv`, `products.csv`, `events.csv`.
- `REPORT.md` — this report.
