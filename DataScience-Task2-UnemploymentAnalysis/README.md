# Unemployment Analysis in India (COVID-19 Impact)

**Oasis Infobyte Internship (OIBSIP) - Task: Unemployment Analysis with Python**

Exploratory data analysis of state-wise unemployment in India, focusing on regional patterns, monthly trends
and the impact of the COVID-19 lockdown.

## Tech Stack
Python, pandas, numpy, matplotlib, seaborn, Jupyter Notebook

## Dataset
*Unemployment in India* (Kaggle, CMIE data): monthly estimates for 28 Indian states, split into Rural and Urban areas, May 2019 to June 2020. The CSV is included in this folder as `Unemployment in India.csv`.

## Key results
- Average unemployment rate rose from **9.51% (pre-COVID)** to **17.77% (post-COVID)**, about +8.3 percentage points
- All-state average peaked in **May 2020 (about 24.9%)**
- Highest average rates: Tripura, Haryana, Jharkhand; lowest: Meghalaya
- Urban areas (13.2%) had higher unemployment than rural areas (10.3%)

## What the notebook covers
- Data loading, shape inspection, null / duplicate check, type conversion (dates to datetime)
- Region-wise (state and zone) average unemployment rates
- Month-wise trend (all-India average) and calendar-month averages
- Time-series line chart for major states
- Bar chart: top 10 states with highest average unemployment rate
- Correlation heatmap: unemployment rate, employed, labour participation rate
- Pre-COVID vs Post-COVID comparison (split at 25 March 2020, start of national lockdown)
- State-wise impact of COVID-19, observations after every chart and a conclusion

## Optional: Streamlit dashboard
`app.py` is an interactive dashboard (state filter, date range, trend chart, top 10 states, correlation heatmap,
pre vs post COVID comparison, downloadable data). It reads the CSV from this folder, or you can upload it in the app.
```bash
pip install -r requirements.txt
streamlit run app.py
```

## How to run the notebook
```bash
pip install pandas numpy matplotlib seaborn jupyter
jupyter notebook Unemployment_Analysis.ipynb
```
Then use Kernel -> Restart & Run All.

## Files
- `Unemployment_Analysis.ipynb` - commented notebook
- `Unemployment in India.csv` - dataset
- `app.py` - Streamlit dashboard (optional)
- `requirements.txt` - dependencies
- `README.md` - this file