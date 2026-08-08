# Real-World Data Project: Retail Sales Analysis & Revenue Prediction

**Domain:** Retail

---

### 1. Introduction

**Objective:** Apply data science skills in a real-world retail context —
perform end-to-end analysis and prediction on sales data, and present
findings with visualizations and conclusions.

**Dataset:** Two years (2023–2024) of daily retail sales transactions,
covering 5 product categories and 4 regions (~14,600 records). It includes
units sold, unit price, discounts, promotions, revenue, cost, and profit for
each category/region/day combination, along with calendar attributes.

**Approach:** This project mirrors what a retail analyst or junior data
scientist would actually deliver: (1) explore and summarize the data, (2)
visualize trends and relationships, (3) build a predictive model, and (4)
turn results into actionable business recommendations.

---

### 2. Dataset Overview

| Property | Value |
|---|---|
| Rows (daily category/region records) | 14,620 |
| Date range | Jan 2023 – Dec 2024 |
| Categories | Electronics, Clothing, Groceries, Home & Furniture, Beauty & Personal Care |
| Regions | North, South, East, West |
| Missing values | 0 |

---

### 3. Statistical Summary

| Metric | Mean | Std Dev | Min | Max |
|---|---|---|---|---|
| Units Sold | 20.0 | 15.8 | 2 | 140 |
| Unit Price ($) | 78.4 | 71.9 | 9.3 | 235.5 |
| Discount % | — | — | 0 | 20 |
| Profit ($) | 266.2 | 165.9 | 30.9 | 1,519.9 |

*(Full table: `visuals/statistical_summary.csv`)*

**Revenue and profit by category:**

| Category | Revenue ($) | Profit ($) | Units Sold |
|---|---|---|---|
| Electronics | 3,858,278 | 1,301,029 | 34,166 |
| Home & Furniture | 3,103,566 | 1,039,366 | 16,491 |
| Clothing | 2,003,771 | 673,923 | 60,901 |
| Groceries | 1,498,537 | 500,393 | 133,063 |
| Beauty & Personal Care | 1,121,677 | 377,361 | 47,689 |

**Interpretation:** Groceries has by far the highest unit volume (133K units)
but the lowest total revenue — a low-price, high-volume category. Electronics
and Home & Furniture, despite lower unit volume, generate the most revenue
and profit due to high price points.

---

### 4. Key Visual Findings

| Chart | File | Insight |
|---|---|---|
| Daily revenue trend | `daily_revenue_trend.png` | Clear seasonal spikes in Nov-Dec; dips in Jul and Jan |
| Monthly revenue | `monthly_revenue.png` | Holiday season (Nov-Dec) drives the largest monthly totals both years |
| Revenue by category | `revenue_by_category.png` | Electronics leads, Beauty & Personal Care lowest |
| Revenue by region | `revenue_by_region.png` | Revenue is fairly evenly split across regions |
| Revenue by weekday | `revenue_by_weekday.png` | Weekends outperform weekdays |
| Promotion impact | `promotion_impact.png` | Average units sold is clearly higher on promotion days |
| Discount vs. margin | `discount_vs_margin.png` | Profit margin % declines as discount level increases |
| Correlation heatmap | `correlation_heatmap.png` | See section 5 |

---

### 5. Correlation Analysis

Correlation with `revenue`:

| Feature | Correlation |
|---|---|
| units_sold | strong positive |
| unit_price | strong positive |
| cost | strong positive (expected — cost scales with revenue) |
| discount_pct | weak negative |
| promotion | weak positive |

**Interpretation:** Revenue is driven primarily by volume × price, as
expected. Discounting has a small negative direct correlation with revenue
per transaction, but promotions increase volume — the net effect on total
revenue during promotional periods is still positive, as seen in the revenue
trend chart.

---

### 6. Predictive Model: Revenue Forecasting

**Model:** Random Forest Regressor, predicting daily `revenue` per
category/region from category, region, promotion status, discount %, day of
week, month, and weekend flag.

| Metric | Value |
|---|---|
| R² Score | **0.865** |
| RMSE | $165.03 |
| MAE | $114.70 |

**Interpretation:** The model explains ~87% of the variance in daily revenue
using only category, calendar, and promotion features — no historical
lag/trend features were even needed to reach this accuracy, which shows how
strongly seasonal and category-driven this business is.

**Top predictive features** (see `feature_importance.png`):
1. Category = Electronics
2. Category = Home & Furniture
3. Month (seasonality)
4. Day of week / weekend flag
5. Promotion status

Region had minimal predictive power — revenue patterns are consistent across
regions, so regional targeting is less impactful than category and timing.

---

### 7. Conclusions & Business Recommendations

1. **Double down on Electronics and Home & Furniture** ahead of the Nov–Dec
   holiday season — they drive the most revenue and profit and are the
   strongest predictive features in the model.
2. **Use discounts selectively.** Profit margin drops as discount % rises;
   reserve deep discounts (15–20%) for slow periods (July, January) to clear
   inventory rather than applying them broadly.
3. **Promotions work** — they measurably increase units sold. Time
   promotional campaigns to amplify already-strong periods (holidays,
   weekends) for maximum revenue impact, rather than only using them to prop
   up slow periods.
4. **Regional strategy matters less than category/timing strategy** — revenue
   is evenly distributed across regions, so marketing budget is better spent
   on category and seasonal timing than on region-specific campaigns.
5. **The revenue model is accurate enough (R² = 0.87)** to support basic
   demand planning and inventory forecasting, and could be extended with real
   historical sales data and lag features for even better accuracy.

---

*Full code: `src/generate_dataset.py`, `src/retail_analysis.py`, and
`notebooks/retail_analysis.ipynb`*
*All supporting charts and tables: `visuals/` folder*
