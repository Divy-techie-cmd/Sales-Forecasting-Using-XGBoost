"""Train the models and export the leaderboard, 30-day forecast and chart."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_data
from src.model import forecast, train_and_evaluate

ROOT = Path(__file__).resolve().parent
OUT, MODELS = ROOT / "outputs", ROOT / "models"


def main():
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = load_data()
    board, model, results = train_and_evaluate(df)
    future = forecast(model, df)
    board.to_csv(OUT / "model_leaderboard.csv", index=False)
    future.to_csv(OUT / "sales_forecast_30d.csv", index=False)
    joblib.dump(model, MODELS / "xgboost_sales_model.joblib")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(results["date"], results["sales"], label="Actual")
    ax.plot(results["date"], results["predicted"], label="XGBoost (next day)")
    ax.plot(future["date"], future["forecast"], label="30-day forecast")
    ax.set(title="Sales Forecast", ylabel="Units")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "sales_forecast.png", dpi=150)

    print(board.to_string(index=False))


if __name__ == "__main__":
    main()
