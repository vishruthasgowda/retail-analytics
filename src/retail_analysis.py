"""
Real-World Data Project — Retail Sales Analysis & Revenue Prediction
========================================================================
End-to-end applied data science on a retail sales dataset:

  1. Load & explore the data (statistical summaries)
  2. Visualize trends: revenue over time, category/region performance,
     promotion impact, discount effects
  3. Correlation analysis
  4. Build a predictive model (Random Forest Regressor) to forecast
     daily revenue from category, region, promotion, discount, and
     calendar features
  5. Evaluate the model (R², RMSE, MAE) and visualize actual vs. predicted

Run with: python src/retail_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sns.set_style("whitegrid")
os.makedirs("visuals", exist_ok=True)

# ----------------------------------------------------------------
# 1. LOAD & EXPLORE
# ----------------------------------------------------------------
df = pd.read_csv("data/retail_sales_data.csv", parse_dates=["date"])
print("Dataset shape:", df.shape)
print(df.head())

print("\n===== Statistical summary =====")
summary = df[["units_sold", "unit_price", "discount_pct", "revenue", "cost", "profit"]].describe()
print(summary)
summary.to_csv("visuals/statistical_summary.csv")

print("\n===== Missing values =====")
print(df.isnull().sum().sum(), "missing values total")

print("\n===== Revenue by category =====")
cat_summary = df.groupby("category")[["revenue", "profit", "units_sold"]].sum().sort_values("revenue", ascending=False)
print(cat_summary)
cat_summary.to_csv("visuals/revenue_by_category.csv")

# ----------------------------------------------------------------
# 2. VISUALIZATIONS
# ----------------------------------------------------------------

# 2a. Daily revenue trend over time
daily = df.groupby("date")["revenue"].sum().reset_index()
plt.figure(figsize=(12, 5))
plt.plot(daily["date"], daily["revenue"], linewidth=0.8, color="steelblue")
daily["revenue_7d_avg"] = daily["revenue"].rolling(7).mean()
plt.plot(daily["date"], daily["revenue_7d_avg"], color="crimson", linewidth=2, label="7-day average")
plt.title("Daily Revenue Trend (2023-2024)")
plt.xlabel("Date")
plt.ylabel("Revenue ($)")
plt.legend()
plt.tight_layout()
plt.savefig("visuals/daily_revenue_trend.png", dpi=150)
plt.close()

# 2b. Monthly revenue (seasonality)
monthly = df.groupby([df["date"].dt.to_period("M")])["revenue"].sum()
plt.figure(figsize=(12, 5))
monthly.plot(kind="bar", color="teal")
plt.title("Monthly Revenue (Seasonality)")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visuals/monthly_revenue.png", dpi=150)
plt.close()

# 2c. Revenue by category
plt.figure(figsize=(7, 5))
cat_summary["revenue"].sort_values().plot(kind="barh", color="darkorange")
plt.title("Total Revenue by Category")
plt.xlabel("Revenue ($)")
plt.tight_layout()
plt.savefig("visuals/revenue_by_category.png", dpi=150)
plt.close()

# 2d. Revenue by region
region_summary = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
plt.figure(figsize=(6, 4))
sns.barplot(x=region_summary.index, y=region_summary.values, hue=region_summary.index,
            palette="Set2", legend=False)
plt.title("Total Revenue by Region")
plt.ylabel("Revenue ($)")
plt.tight_layout()
plt.savefig("visuals/revenue_by_region.png", dpi=150)
plt.close()

# 2e. Promotion impact on average daily units sold
promo_impact = df.groupby("promotion")["units_sold"].mean()
plt.figure(figsize=(5, 4))
sns.barplot(x=["No Promotion", "Promotion"], y=promo_impact.values,
            hue=["No Promotion", "Promotion"], palette="Set1", legend=False)
plt.title("Average Units Sold: Promotion vs No Promotion")
plt.ylabel("Avg Units Sold")
plt.tight_layout()
plt.savefig("visuals/promotion_impact.png", dpi=150)
plt.close()

# 2f. Discount vs Profit margin
df["margin_pct"] = (df["profit"] / df["revenue"].replace(0, np.nan)) * 100
disc_margin = df.groupby("discount_pct")["margin_pct"].mean()
plt.figure(figsize=(6, 4))
sns.barplot(x=disc_margin.index, y=disc_margin.values, hue=disc_margin.index,
            palette="coolwarm", legend=False)
plt.title("Profit Margin % by Discount Level")
plt.xlabel("Discount %")
plt.ylabel("Avg Profit Margin %")
plt.tight_layout()
plt.savefig("visuals/discount_vs_margin.png", dpi=150)
plt.close()

# 2g. Weekday pattern
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday_rev = df.groupby("day_of_week")["revenue"].sum().reindex(weekday_order)
plt.figure(figsize=(7, 4))
sns.barplot(x=weekday_rev.index, y=weekday_rev.values, hue=weekday_rev.index,
            palette="viridis", legend=False)
plt.title("Total Revenue by Day of Week")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("visuals/revenue_by_weekday.png", dpi=150)
plt.close()

# 2h. Correlation heatmap
numeric_cols = ["units_sold", "unit_price", "discount_pct", "promotion", "revenue", "cost", "profit"]
corr = df[numeric_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("visuals/correlation_heatmap.png", dpi=150)
plt.close()
corr.to_csv("visuals/correlation_matrix.csv")

# ----------------------------------------------------------------
# 3. PREDICTIVE MODEL — Forecast daily revenue per (category, region) row
# ----------------------------------------------------------------
model_df = df.copy()
model_df["day_of_week_num"] = model_df["date"].dt.weekday
model_df["month_num"] = model_df["date"].dt.month

feature_cols = ["category", "region", "promotion", "discount_pct",
                 "day_of_week_num", "month_num", "is_weekend"]
target_col = "revenue"

X = model_df[feature_cols]
y = model_df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

categorical_features = ["category", "region"]
preprocessor = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
    remainder="passthrough"
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n===== Revenue Prediction Model (Random Forest) =====")
print(f"R^2 Score: {r2:.3f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")

with open("visuals/model_performance.txt", "w") as f:
    f.write("Revenue Prediction Model - Random Forest Regressor\n")
    f.write(f"R^2 Score: {r2:.3f}\n")
    f.write(f"RMSE: {rmse:.2f}\n")
    f.write(f"MAE: {mae:.2f}\n")

# 3a. Actual vs Predicted scatter
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.3, s=10, color="steelblue")
max_val = max(y_test.max(), y_pred.max())
plt.plot([0, max_val], [0, max_val], "r--", label="Perfect prediction")
plt.xlabel("Actual Revenue ($)")
plt.ylabel("Predicted Revenue ($)")
plt.title(f"Actual vs Predicted Revenue (R² = {r2:.3f})")
plt.legend()
plt.tight_layout()
plt.savefig("visuals/actual_vs_predicted.png", dpi=150)
plt.close()

# 3b. Feature importance
ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
cat_feature_names = list(ohe.get_feature_names_out(categorical_features))
other_features = [c for c in feature_cols if c not in categorical_features]
all_feature_names = cat_feature_names + other_features

importances = pipeline.named_steps["regressor"].feature_importances_
feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
feat_imp.sort_values().plot(kind="barh", color="mediumseagreen")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("visuals/feature_importance.png", dpi=150)
plt.close()

feat_imp.to_csv("visuals/feature_importance.csv")

print("\nAnalysis complete. All visuals saved in 'visuals/', dataset in 'data/'.")
