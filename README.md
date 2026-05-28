# E-commerce Customer Behavior Analysis
**Npontu Technologies — Intelligent Systems Services Engineer assignment**

End-to-end data-science solution: synthetic data generation → EDA → cleaning →
feature engineering → big-data processing (Apache Spark) → churn prediction →
customer segmentation → insights & recommendations.

## Contents

```
.
├── ecommerce_customer_analysis.ipynb   # Main deliverable (executed, with outputs)
├── generate_ecommerce_data.py          # Synthetic data generator
├── REPORT.md                           # Standalone written report
├── README.md                           # This file
└── data/
    ├── customers.csv                   # 5,000 customers
    ├── products.csv                    # 300 products
    └── events.csv                      # ~246,000 clickstream events
```

## Requirements

- Python 3.10+
- Java 11+ (only for the Apache Spark section)

```bash
pip install pandas numpy scikit-learn matplotlib seaborn faker pyspark jupyter
```

## How to run

**Option A — view the executed notebook.** Open `ecommerce_customer_analysis.ipynb`;
all cells already contain their outputs (charts, tables, model metrics).

**Option B — reproduce from scratch.**

```bash
# 1. (Optional) regenerate the dataset — the notebook also does this automatically
python generate_ecommerce_data.py --customers 5000 --products 300 --seed 42 --out data

# 2. Run the notebook top-to-bottom
jupyter notebook ecommerce_customer_analysis.ipynb   # then Kernel -> Restart & Run All
```

The notebook is deterministic (`seed=42`) and runnable end-to-end.

## Highlights

- **Leakage-free churn modeling** using an observation-window → outcome-window split.
- **Apache Spark** for distributed cleaning/aggregation, validated against pandas (98.6% match),
  with a clear production architecture (Kafka → Spark → Elasticsearch → Grafana).
- **Model comparison** (Logistic Regression / Random Forest / Gradient Boosting) with 5-fold
  cross-validation; best CV ROC-AUC ≈ 0.82.
- **K-Means RFM segmentation** isolating a 92%-churn At-Risk segment vs an 11%-churn Champions segment.
- Actionable, owner-assigned business recommendations.
