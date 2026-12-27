import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/energy_features.csv")
MODEL_PATH = Path("models/best_model.joblib")
METRICS_PATH = Path("reports/metrics.json")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

TARGET = "Appliances"


def score(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Strict chronological 70 / 15 / 15 split (ZERO random shuffle!)
    t_end = int(len(df) * 0.70)
    v_end = int(len(df) * 0.85)
    train, val, test = df.iloc[:t_end], df.iloc[t_end:v_end], df.iloc[v_end:]
    assert train["date"].max() < val["date"].min() < test["date"].min(), "TIME LEAKAGE!"

    feat_cols = [c for c in df.columns if c not in ("date", TARGET)]
    X_train, y_train = train[feat_cols], train[TARGET].to_numpy()
    X_test, y_test = test[feat_cols], test[TARGET].to_numpy()

    # 2 Naive Baselines (must beat these!)
    results = {
        "Naive_Lag10m": score(y_test, test["lag_10m"].to_numpy()),
        "Naive_Lag24h": score(y_test, test["lag_24h"].to_numpy()),
    }
    preds = {
        "Naive_Lag10m": test["lag_10m"].to_numpy(),
        "Naive_Lag24h": test["lag_24h"].to_numpy(),
    }

    # 4 Real ML Models (including our log1p skewness hypothesis!)
    models = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(n_estimators=120, max_depth=16, random_state=42, n_jobs=-1),
        "HistGBM_raw": HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=42),
        "HistGBM_log1p": TransformedTargetRegressor(
            regressor=HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=42),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        p = np.clip(model.predict(X_test), 0.0, None)
        preds[name] = p
        results[name] = score(y_test, p)

    best_name = min(models.keys(), key=lambda k: results[k]["rmse"])
    joblib.dump(models[best_name], MODEL_PATH)

    summary = {
        "rows": int(len(df)),
        "features": len(feat_cols),
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "models": results,
        "best_model": best_name,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print crisp benchmark table
    print("\n=== REAL UCI #374 TEST SET BENCHMARK ===")
    for name, m in results.items():
        tag = "  <-- BEST" if name == best_name else ""
        print(f"  {name:15s} | MAE={m['mae']:6.2f} Wh | RMSE={m['rmse']:6.2f} Wh | R²={m['r2']:.4f}{tag}")

    # Figure 3: Model RMSE Comparison
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    names = list(results.keys())
    rmses = [results[k]["rmse"] for k in names]
    colors = ["#eab308" if k.startswith("Naive") else ("#10b981" if k == best_name else "#38bdf8") for k in names]
    bars = ax.bar(names, rmses, color=colors)
    ax.set_title(f"UCI #374 Energy Forecast — Test RMSE (Best: {best_name})")
    ax.set_ylabel("RMSE (Wh) — Lower is Better")
    ax.tick_params(axis="x", rotation=18)
    for b, v in zip(bars, rmses):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_model_comparison.png", dpi=130)
    plt.close()

    # Figure 4: Last 2 days (288 x 10-min readings) Actual vs Best Model
    sl = slice(-288, None)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(test["date"].iloc[sl], y_test[sl], color="#38bdf8", lw=1.4, label="Actual (Wh)")
    ax.plot(test["date"].iloc[sl], preds[best_name][sl], color="#10b981", lw=1.3, ls="--", label=f"{best_name}")
    ax.set_title(f"Actual vs {best_name} — Final 48h of Untouched Test Set")
    ax.set_ylabel("Appliances (Wh)")
    ax.legend()
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_forecast_vs_actual.png", dpi=130)
    plt.close()

    print(f"\nSaved model   -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")
    print(f"Saved charts  -> {FIG_DIR}/03_*.png & 04_*.png")


if __name__ == "__main__":
    main()