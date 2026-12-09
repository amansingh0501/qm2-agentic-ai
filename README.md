# Profitability Decision Support (Streamlit)

An interactive web app that helps managers understand **why strong sales are not turning into profit**. It shows
where in the business to intervene and tests how much different actions could improve profit.

Upload an e-commerce orders CSV and the app gives you:

- **Overview**: sales, discounts, contribution profit, margin, return rate, delivery performance and customer
  rating, plus a reconciled bridge from gross sales to profit.
- **Profit drivers**: profit and margin by category, product, campaign, channel, city, discount band, delivery
  status and order hour, with heatmaps and product comparisons.
- **Returns, delivery & customers**: the cost of returns by reason, return rates by discount depth, and how
  delivery timing relates to ratings and returns.
- **Management Insights**: findings generated automatically from the data, plus a ranked "where to intervene"
  table.
- **What-if scenarios**: discount caps, return reduction, on-time delivery, delivery cost savings, recovery of
  returned stock and a programme cost. The app compares each scenario with actual results, shows the effect of each
  lever and charts sensitivity.
- **Goal seek**: set a target profit or margin and the app finds a feasible, balanced plan within the limits you
  set. It reports whether a target is **proven unattainable** or simply **not found by the search**.
- **Action priorities**: the effect of each lever on its own versus all together (showing overlap), plus
  suggestions ranked from the data.
- **Definitions & data quality**: formulas, reconciliation, assumptions and a cleaning report.

Nothing is hard-coded to a particular dataset. Every figure and insight is computed from the uploaded file.

## Data privacy

- **The dataset is not included in this repository.** Users upload their own CSV through the app.
- Uploaded files are processed **in server memory for the current browser session only**. They are never written to
  disk, shared between sessions, cached, logged or sent to another service. Removing or replacing the file clears
  its data, filters and results.
- This is a public classroom app. **Do not upload confidential or personal data.**

## Expected CSV format

Any file name works. Column names are matched ignoring case, spaces and underscores.

| Required | Optional (unlock extra analysis) |
|---|---|
| Order_Date, City, Category, Product, Sales_Channel, Campaign, Units, Gross_Sales_INR, Net_Sales_INR, Unit_Cost_INR, Delivery_Cost_INR, Return_Handling_Cost_INR, Returned (Yes/No) | Order_ID, Order_Hour, List_Price_INR, Discount_Pct, Delivery_Distance_km, Promised_Delivery_Hours, Actual_Delivery_Hours, Return_Reason, Customer_Rating, Contribution_Profit_INR |

## How profit is calculated

```
Discounts            = Gross sales − Net sales
Refunds              = Net sales of returned orders
Contribution profit  = Net sales − Refunds − Product cost (Units × Unit cost)
                       − Delivery cost − Return-handling cost
Profit margin        = Contribution profit ÷ Net sales
```

Product cost of returned items counts as written off, which matches the supplied data. If the file includes
`Contribution_Profit_INR`, the app checks its own calculation against that column and reports how well they match.

## Run locally

Requires **Python 3.11–3.13**. It was developed and tested on **Python 3.13**.

```bash
# macOS / Linux
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

```powershell
# Windows
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens at <http://localhost:8501>. Upload your CSV from the sidebar.

### Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The tests generate their own synthetic data in memory. One extra end-to-end check runs only if a local
`orders.csv` is present; that file is ignored by Git.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub. The dataset stays excluded by `.gitignore`.
2. Go to <https://share.streamlit.io>, sign in with GitHub and choose **Create app → Deploy a public app from
   GitHub**.
3. Choose this repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, select **Python 3.13**, the version this app was tested on.
5. Click **Deploy**. Dependencies are installed from `requirements.txt`. No secrets or API keys are needed.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `analytics.py` | Data validation, cleaning, metrics, insights, the scenario engine and goal seek (no UI code) |
| `tests/test_app.py` | Automated tests for the engine and the UI |
| `requirements.txt` | Pinned dependencies |
| `.streamlit/config.toml` | Upload size limit, usage statistics off, limited error details |
| `.python-version` | Python version used in development |

## Limitations

- Scenario results are **estimates under stated assumptions**, not forecasts or guarantees. How customers respond
  to smaller discounts is an input you set, not something measured from the data.
- Findings show **historical associations**, not proven causes. Test interventions with small controlled pilots
  first.
- Contribution profit excludes fixed overheads such as marketing, salaries and platform fees, because these are
  not in the data.
