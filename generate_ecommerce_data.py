"""
generate_ecommerce_data.py
===========================
Synthetic data generator for the Npontu Technologies assignment:
"Analyzing Customer Behavior for E-commerce Insights".

This script produces three related CSV files that together simulate customer
activity on an e-commerce platform:

    1. customers.csv      - one row per customer (demographics + signup info)
    2. products.csv       - product catalogue
    3. events.csv         - the event/clickstream log (browsing + purchases)

The data is generated with deliberate, realistic structure so that the
downstream analysis is meaningful rather than random noise:

    * Demographics influence behaviour (e.g. higher-income segments spend more).
    * Customer engagement decays over time, which creates a genuine CHURN signal.
    * Recency / Frequency / Monetary (RFM) patterns emerge naturally.
    * A few "data quality" problems (missing values, duplicates, bad entries)
      are injected on purpose so the cleaning step has real work to do.

Run:
    python generate_ecommerce_data.py --customers 5000 --seed 42 --out data/
"""

import argparse
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from faker import Faker


# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #
PRODUCT_CATEGORIES = {
    "Electronics":      (50, 1200),
    "Fashion":          (10, 300),
    "Home & Kitchen":   (15, 500),
    "Beauty & Health":  (5, 150),
    "Sports & Outdoors":(20, 400),
    "Books":            (5, 60),
    "Groceries":        (2, 80),
    "Toys":             (8, 120),
}

DEVICES = ["mobile", "desktop", "tablet"]
CHANNELS = ["organic", "paid_search", "social", "email", "direct", "referral"]
GENDERS = ["Male", "Female", "Other"]
COUNTRIES = ["Ghana", "Nigeria", "Kenya", "South Africa", "Egypt", "USA", "UK"]
EVENT_TYPES = ["view", "search", "add_to_cart", "purchase"]


def build_products(fake, n_products=300):
    """Create a product catalogue with category-consistent prices."""
    rows = []
    for pid in range(1, n_products + 1):
        category = np.random.choice(list(PRODUCT_CATEGORIES.keys()))
        low, high = PRODUCT_CATEGORIES[category]
        # log-normal-ish price within the category band
        price = round(float(np.random.uniform(low, high)), 2)
        rows.append({
            "product_id": pid,
            "product_name": f"{category[:3].upper()}-{fake.word().title()}-{pid}",
            "category": category,
            "base_price": price,
        })
    return pd.DataFrame(rows)


def build_customers(fake, n_customers, ref_date):
    """Create the customer table with demographics and a latent 'engagement'
    score that will drive how active (and how likely to churn) they are."""
    rows = []
    for cid in range(1, n_customers + 1):
        age = int(np.clip(np.random.normal(34, 12), 16, 80))
        gender = np.random.choice(GENDERS, p=[0.47, 0.50, 0.03])
        country = np.random.choice(COUNTRIES, p=[0.30, 0.18, 0.12, 0.12, 0.08, 0.12, 0.08])

        # Income bracket correlated with age (older -> tend to earn more, capped)
        income_level = np.random.choice(
            ["Low", "Medium", "High"],
            p=[0.40, 0.42, 0.18] if age < 30 else [0.30, 0.45, 0.25],
        )

        # Latent engagement: drives event frequency and spend.
        # Correlated with income so the model can learn something real.
        income_boost = {"Low": -0.3, "Medium": 0.0, "High": 0.5}[income_level]
        engagement = float(np.clip(np.random.normal(0.5 + income_boost * 0.3, 0.25), 0.02, 1.0))

        # Signup date somewhere in the last ~2 years
        days_ago = int(np.random.uniform(30, 730))
        signup_date = ref_date - timedelta(days=days_ago)

        rows.append({
            "customer_id": cid,
            "first_name": fake.first_name(),
            "last_name": fake.last_name(),
            "email": fake.email(),
            "age": age,
            "gender": gender,
            "country": country,
            "income_level": income_level,
            "signup_date": signup_date.strftime("%Y-%m-%d"),
            "_engagement": round(engagement, 4),   # latent, dropped before saving
            "_days_since_signup": days_ago,
        })
    return pd.DataFrame(rows)


def build_events(customers, products, ref_date):
    """Generate the clickstream / transaction log.

    Each customer's activity is simulated session by session. The probability
    of a customer being active in any given week DECAYS over their lifetime,
    modulated by their latent engagement. Low-engagement customers go quiet
    -> they become the churners the model has to detect.
    """
    events = []
    product_ids = products["product_id"].values
    product_price = dict(zip(products["product_id"], products["base_price"]))
    event_id = 1

    for _, c in customers.iterrows():
        engagement = c["_engagement"]
        lifetime_days = c["_days_since_signup"]
        signup = datetime.strptime(c["signup_date"], "%Y-%m-%d")

        # Expected number of active sessions scales with engagement & lifetime
        n_sessions = np.random.poisson(engagement * (lifetime_days / 30) * 1.5)
        n_sessions = max(n_sessions, 0)

        for _ in range(n_sessions):
            # When did the session happen? Bias toward earlier life for low
            # engagement (they drift away), toward recent for high engagement.
            # u in [0,1]; skew controls recency.
            skew = 0.5 + (engagement - 0.5)        # high engagement -> recent
            u = np.random.beta(max(skew * 2, 0.5), max((1 - skew) * 2, 0.5))
            offset_days = (1 - u) * lifetime_days
            ts = ref_date - timedelta(days=float(offset_days),
                                      hours=float(np.random.uniform(0, 24)))
            if ts < signup:
                ts = signup + timedelta(hours=float(np.random.uniform(1, 24)))

            device = np.random.choice(DEVICES, p=[0.62, 0.30, 0.08])
            channel = np.random.choice(CHANNELS, p=[0.30, 0.18, 0.20, 0.12, 0.12, 0.08])
            session_id = f"S{c['customer_id']}_{int(offset_days)}_{np.random.randint(1000,9999)}"

            # A session is a funnel: several views, maybe a search,
            # maybe an add_to_cart, maybe a purchase.
            n_views = np.random.randint(1, 8)
            for _ in range(n_views):
                pid = int(np.random.choice(product_ids))
                events.append([event_id, c["customer_id"], session_id,
                               ts.strftime("%Y-%m-%d %H:%M:%S"), "view",
                               pid, device, channel, np.nan])
                event_id += 1
                ts += timedelta(seconds=float(np.random.uniform(20, 200)))

            if np.random.rand() < 0.5:
                events.append([event_id, c["customer_id"], session_id,
                               ts.strftime("%Y-%m-%d %H:%M:%S"), "search",
                               np.nan, device, channel, np.nan])
                event_id += 1

            # Conversion probability rises with engagement
            add_prob = 0.15 + engagement * 0.35
            if np.random.rand() < add_prob:
                pid = int(np.random.choice(product_ids))
                events.append([event_id, c["customer_id"], session_id,
                               ts.strftime("%Y-%m-%d %H:%M:%S"), "add_to_cart",
                               pid, device, channel, np.nan])
                event_id += 1

                purchase_prob = 0.35 + engagement * 0.40
                if np.random.rand() < purchase_prob:
                    qty = np.random.randint(1, 4)
                    unit = product_price[pid]
                    # small noise around base price (promotions, etc.)
                    amount = round(unit * qty * float(np.random.uniform(0.9, 1.1)), 2)
                    events.append([event_id, c["customer_id"], session_id,
                                   ts.strftime("%Y-%m-%d %H:%M:%S"), "purchase",
                                   pid, device, channel, amount])
                    event_id += 1

    cols = ["event_id", "customer_id", "session_id", "timestamp", "event_type",
            "product_id", "device", "channel", "purchase_amount"]
    return pd.DataFrame(events, columns=cols)


def inject_data_quality_issues(events, customers, seed=42):
    """Deliberately dirty the data so the cleaning step is non-trivial.

    Introduces:
      * duplicate event rows
      * missing values in 'device' and 'channel'
      * a handful of negative / absurd purchase amounts
      * some malformed timestamps
      * missing 'age' for some customers
    """
    rng = np.random.default_rng(seed)

    # 1) Duplicate ~1% of events
    dup_idx = rng.choice(events.index, size=int(len(events) * 0.01), replace=False)
    events = pd.concat([events, events.loc[dup_idx]], ignore_index=True)

    # 2) Missing device/channel on ~2% of rows
    for col in ["device", "channel"]:
        miss_idx = rng.choice(events.index, size=int(len(events) * 0.02), replace=False)
        events.loc[miss_idx, col] = np.nan

    # 3) Bad purchase amounts (negative or absurd) on ~0.5% of purchases
    purchases = events.index[events["event_type"] == "purchase"]
    if len(purchases):
        bad = rng.choice(purchases, size=max(int(len(purchases) * 0.005), 1), replace=False)
        events.loc[bad, "purchase_amount"] = rng.choice([-50.0, -9.99, 999999.0])

    # 4) Malformed timestamps on a few rows
    bad_ts = rng.choice(events.index, size=20, replace=False)
    events.loc[bad_ts, "timestamp"] = "not_a_date"

    # 5) Missing age for ~3% of customers
    miss_age = rng.choice(customers.index, size=int(len(customers) * 0.03), replace=False)
    customers.loc[miss_age, "age"] = np.nan

    return events, customers


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic e-commerce data.")
    parser.add_argument("--customers", type=int, default=5000)
    parser.add_argument("--products", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data")
    args = parser.parse_args()

    np.random.seed(args.seed)
    fake = Faker()
    Faker.seed(args.seed)

    ref_date = datetime(2025, 5, 1)   # "today" for the simulation

    os.makedirs(args.out, exist_ok=True)

    print("Generating products ...")
    products = build_products(fake, args.products)

    print("Generating customers ...")
    customers = build_customers(fake, args.customers, ref_date)

    print("Generating events (this is the largest table) ...")
    events = build_events(customers, products, ref_date)

    print("Injecting realistic data-quality issues ...")
    events, customers = inject_data_quality_issues(events, customers, seed=args.seed)

    # Drop the latent helper columns before saving (they would be cheating).
    customers_out = customers.drop(columns=["_engagement", "_days_since_signup"])

    products.to_csv(os.path.join(args.out, "products.csv"), index=False)
    customers_out.to_csv(os.path.join(args.out, "customers.csv"), index=False)
    events.to_csv(os.path.join(args.out, "events.csv"), index=False)

    print("\nDone.")
    print(f"  products.csv : {len(products):>8,} rows")
    print(f"  customers.csv: {len(customers_out):>8,} rows")
    print(f"  events.csv   : {len(events):>8,} rows")


if __name__ == "__main__":
    main()
