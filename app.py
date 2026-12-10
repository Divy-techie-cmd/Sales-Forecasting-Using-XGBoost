"""Streamlit dashboard for sales forecasting."""
import plotly.express as px
import streamlit as st

from src.data_loader import load_data
from src.model import forecast, train_and_evaluate

st.set_page_config(page_title="Sales Forecasting", page_icon="📈", layout="wide")
st.title("📈 Sales Forecasting Using XGBoost")

try:
    df = load_data()
except FileNotFoundError:
    st.error("Run `python src/generate_data.py` first.")
    st.stop()

board, model, results = st.cache_resource(train_and_evaluate)(df)

future_tab, trend, bench = st.tabs(["Forecast", "Sales Trends", "Model Benchmark"])

with future_tab:
    days = st.slider("Days to Forecast", 7, 90, 30)
    every = st.slider("Run a promotion every N days (0 = none)", 0, 30, 0)
    future = forecast(model, df, days, every)
    st.metric("Total Forecast Sales (Units)", f"{future['forecast'].sum():,.0f}")
    st.plotly_chart(px.line(future, x="date", y="forecast", markers=True))
    st.download_button("Download CSV", future.to_csv(index=False), "forecast.csv", "text/csv")

with trend:
    st.plotly_chart(px.line(df, x="date", y="sales", title="Daily Sales"))
    st.plotly_chart(px.line(results, x="date", y=["sales", "predicted"], title="Test Period: Actual vs XGBoost"))

with bench:
    st.dataframe(board)
