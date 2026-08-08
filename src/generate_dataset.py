"""
Generate a realistic retail sales dataset.
=============================================
Creates 2 years of daily sales transactions across multiple product
categories, regions, and stores — with realistic patterns:
  - Weekly seasonality (weekends busier)
  - Yearly seasonality (holiday spike in Nov/Dec)
  - Category-specific base demand
  - Promotion effects
  - Random noise

This mimics real retail POS/sales export data, so the analysis pipeline
that follows works just like it would on a real dataset from your
internship or a real business.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ----------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------
start_date = "2023-01-01"
end_date = "2024-12-31"
dates = pd.date_range(start_date, end_date, freq="D")

categories = {
    "Electronics": {"base_demand": 40, "avg_price": 120},
    "Clothing": {"base_demand": 70, "avg_price": 35},
    "Groceries": {"base_demand": 150, "avg_price": 12},
    "Home & Furniture": {"base_demand": 20, "avg_price": 200},
    "Beauty & Personal Care": {"base_demand": 55, "avg_price": 25},
}

regions = ["North", "South", "East", "West"]

rows = []

for date in dates:
    # Weekly seasonality: weekends are busier
    weekday = date.weekday()  # 0=Mon ... 6=Sun
    weekend_boost = 1.3 if weekday >= 5 else 1.0

    # Yearly seasonality: Nov-Dec holiday spike, summer dip in Jul
    month = date.month
    if month in (11, 12):
        season_boost = 1.6
    elif month == 7:
        season_boost = 0.85
    elif month == 1:
        season_boost = 0.9  # post-holiday slump
    else:
        season_boost = 1.0

    # Random promo days (~8% of days)
    is_promo = np.random.rand() < 0.08

    for category, props in categories.items():
        for region in regions:
            base = props["base_demand"] / len(regions)
            promo_boost = 1.5 if is_promo else 1.0
            noise = np.random.normal(1.0, 0.15)

            units_sold = max(
                0,
                int(base * weekend_boost * season_boost * promo_boost * noise)
            )

            price = props["avg_price"] * np.random.normal(1.0, 0.05)
            price = round(max(price, 1), 2)

            discount_pct = np.random.choice([0, 5, 10, 15, 20], p=[0.55, 0.15, 0.15, 0.1, 0.05])
            if is_promo:
                discount_pct = max(discount_pct, np.random.choice([10, 15, 20]))

            revenue = round(units_sold * price * (1 - discount_pct / 100), 2)
            cost = round(units_sold * price * np.random.uniform(0.55, 0.7), 2)
            profit = round(revenue - cost, 2)

            rows.append({
                "date": date,
                "category": category,
                "region": region,
                "units_sold": units_sold,
                "unit_price": price,
                "discount_pct": discount_pct,
                "promotion": int(is_promo),
                "revenue": revenue,
                "cost": cost,
                "profit": profit,
            })

df = pd.DataFrame(rows)

# Add a few calendar helper columns (useful for later analysis/modeling)
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.day_name()
df["is_weekend"] = df["date"].dt.weekday >= 5

df.to_csv("data/retail_sales_data.csv", index=False)
print("Dataset generated:", df.shape)
print(df.head())
