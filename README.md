# Real-World Data Project — Retail Sales Analysis & Revenue Prediction

**Domain:** Retail

Work on a domain-specific dataset for applied learning — a full end-to-end
data science project on retail sales data: statistical analysis,
visualizations, a revenue prediction model, and a structured report with
business conclusions.

This project was built for a data science internship task. If you're new to
data science, the explainer below walks through what each part means.

---

## Task requirements → where they're covered

| Task requirement | Where it's done |
|---|---|
| Choose a domain-specific dataset (Finance, Health, or Retail) | Retail — 2 years of daily sales data across 5 categories, 4 regions (`data/retail_sales_data.csv`) |
| Perform end-to-end data analysis or prediction | Full pipeline in `src/retail_analysis.py` / `notebooks/retail_analysis.ipynb`: EDA → correlation → Random Forest revenue prediction model |
| Present findings with visualizations and conclusions | 10 charts in `visuals/` + written findings in `report/Retail_Analysis_Report.md` |
| Apply data science skills in real-world contexts | Realistic retail dataset with seasonality, promotions, discounts — mirrors real POS/sales data |

---

## Project structure

```
retail-analytics-project/
├── README.md                              ← you are here
├── requirements.txt
├── data/
│   └── retail_sales_data.csv              ← the dataset (14,620 rows)
├── src/
│   ├── generate_dataset.py                ← creates the realistic sales dataset
│   └── retail_analysis.py                 ← full analysis + prediction pipeline
├── notebooks/
│   └── retail_analysis.ipynb              ← step-by-step notebook (with output baked in)
├── report/
│   └── Retail_Analysis_Report.md          ← structured written report (main deliverable)
└── visuals/
    ├── daily_revenue_trend.png
    ├── monthly_revenue.png
    ├── revenue_by_category.png
    ├── revenue_by_region.png
    ├── revenue_by_weekday.png
    ├── promotion_impact.png
    ├── discount_vs_margin.png
    ├── correlation_heatmap.png
    ├── actual_vs_predicted.png
    ├── feature_importance.png
    ├── statistical_summary.csv
    ├── revenue_by_category.csv
    ├── correlation_matrix.csv
    ├── feature_importance.csv
    └── model_performance.txt
```

---

## The dataset

Since real point-of-sale data is rarely public (companies keep it private),
this project uses a **realistically generated retail sales dataset** —
2 years of daily transactions across 5 categories and 4 regions, built with
genuine retail patterns baked in: weekend boosts, a November–December holiday
spike, a summer dip, random promotions, and variable discounts. This is the
same approach used in many data science courses and interview take-homes when
real business data isn't available, and the resulting dataset behaves just
like real sales data would for analysis purposes.

`src/generate_dataset.py` creates it — you can open that file to see exactly
how it was built, or regenerate it yourself.

---

## What is actually happening here? (plain-English explainer)

**1. Statistical summary & category breakdown**
Before modeling anything, we look at totals and averages — total
revenue/profit per category, average order size, etc. This alone often
surfaces the biggest business insight (e.g., "Groceries sells the most units
but Electronics makes the most money").

**2. Visualizations**
- **Trend line** — daily and monthly revenue over time, revealing seasonality
- **Bar charts** — comparing revenue across categories, regions, weekdays
- **Promotion/discount charts** — showing how promotions and discounts affect
  sales volume and profit margin

**3. Correlation analysis**
Measures how strongly numeric variables move together (e.g., does more
discount mean less margin?). Guides which factors are worth including in a
predictive model.

**4. Predictive model (Random Forest Regressor)**
Given a category, region, day, month, and promotion status, the model
predicts expected revenue. It's trained on 80% of the data and tested on the
remaining unseen 20%, then scored with:
- **R² (R-squared)** — % of variance in revenue the model explains (0 to 1;
  higher is better). Our model scores **0.865**.
- **RMSE / MAE** — average prediction error in dollars.

**5. Structured report**
`report/Retail_Analysis_Report.md` turns all of this into a written business
report with sections (Introduction, Dataset Overview, Statistical Summary,
Visual Findings, Correlation Analysis, Predictive Model, Conclusions &
Recommendations) — the kind of deliverable a retail analytics team would
actually produce.

---

## How to run it yourself

```bash
pip install -r requirements.txt

# Regenerate the dataset (optional, already included in data/)
python src/generate_dataset.py

# Run the full analysis + prediction pipeline
python src/retail_analysis.py

# OR open the notebook version
jupyter notebook notebooks/retail_analysis.ipynb
```

---

## Key findings (summary)

- **Electronics and Home & Furniture** drive the most revenue and profit,
  despite lower unit volume than Groceries or Clothing
- **Strong seasonality**: revenue spikes sharply in Nov–Dec, dips in Jul/Jan
- **Weekends outperform weekdays** across all categories
- **Promotions increase units sold**, but **higher discounts reduce profit
  margin** — so discounting should be targeted, not constant
- **Revenue prediction model achieves R² = 0.865** using only category,
  calendar, and promotion features — no historical trend data needed

Full detail and business recommendations: see `report/Retail_Analysis_Report.md`.

---

## Suggested next steps (if you want to extend this for extra credit)

- Swap in a real dataset (e.g., a Kaggle retail/e-commerce sales dataset) if
  your internship wants a "real" public dataset rather than a generated one
- Add time-series forecasting (e.g., Prophet or ARIMA) to predict *future*
  revenue rather than just explaining historical revenue
- Segment analysis by customer type, if customer-level data is available
- Try the same end-to-end workflow on a Finance or Health dataset instead,
  since the task allows any of the three domains
