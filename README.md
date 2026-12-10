# 📈 Sales Forecasting Using XGBoost

Forecast daily sales using XGBoost, Python and Streamlit. Builds lag, rolling-average and calendar features from synthetic data, compares XGBoost with baseline models on a time-based split, and projects up to 90 days ahead in an interactive dashboard.

## Features & Workflow
* **Synthetic Data (`src/generate_data.py`):** Three years of daily sales with trend, seasonality and promotions.
* **Modelling (`src/model.py`):** Compares XGBoost with a naive baseline, Linear Regression and Random Forest on the last 90 days (one-day-ahead).
* **Forecasting (`main.py` & `app.py`):** Exports a 30-day forecast and offers an interactive planner.

## Project Structure
```
Sales-Forecasting-XGBoost/
├── app.py
├── main.py
├── requirements.txt
├── LICENSE
├── src/
│   ├── generate_data.py
│   ├── data_loader.py
│   └── model.py
└── outputs/
```

## Run Locally
```bash
git clone https://github.com/Divya-techie-cmd/Sales-Forecasting-XGBoost.git
cd Sales-Forecasting-XGBoost
python -m venv .venv
.venv\Scripts\activate     # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/generate_data.py
python main.py
streamlit run app.py
```

## Tech Stack
Python · XGBoost · Scikit-learn · Pandas · NumPy · Streamlit · Plotly · Matplotlib

## Author
**Divytosh Upadhyay** — [GitHub](https://github.com/Divya-techie-cmd)
