# Energy Consumption Forecasting Pipeline (UCI #374)

Leak-free time-series regression benchmark on **19,735 real 10-minute building energy & weather readings** ([UCI Appliances Energy Prediction, ID 374](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)), built with strict chronological splitting, noise-feature auditing, `log1p` target transformation, automated `pytest` guards, and GitHub Actions CI.

## Key Discoveries (Real Data Insights)
1. **Heavy Right-Skew:** `median = 60 Wh` vs `mean = 97.69 Wh` (`max = 1080 Wh`, `std = 102.52 Wh`) -> inspired our `log1p` target-transform experiment.
2. **Noise-Trap Removal:** Dropped `rv1` and `rv2` (known synthetic random noise variables embedded in UCI #374).
3. **Diurnal Swing:** Peak demand hits at **18:00 (`190.4 Wh`)** vs lowest at **03:00 (`48.2 Wh`)** — a **4× daily swing**.
4. **Distribution Shift Warning:** `RandomForestRegressor` degraded sharply (`R² = -0.8944`) on the untouched May test split after training on winter/spring (Jan–Apr), whereas **`HistGBM_log1p` generalized best (`R² = 0.5573`, `-9.4%` RMSE vs Naive Lag-10m)**.

## Benchmark Results (Strict Chronological 70 / 15 / 15 Test Split)
| Model | MAE (Wh) | RMSE (Wh) | R² |
|---|---:|---:|---:|
| `Naive_Lag10m` (baseline) | 26.72 | 66.79 | 0.4611 |
| `Naive_Lag24h` (baseline) | 52.62 | 109.59 | -0.4511 |
| `Ridge` | 27.14 | 61.24 | 0.5469 |
| `RandomForest` | 79.08 | 125.21 | -0.8944 |
| `HistGBM_raw` | 33.90 | 65.15 | 0.4871 |
| **`HistGBM_log1p` (Best)** | **26.24** | **60.53** | **0.5573** |

## Visual Diagnostics
![Target Distribution](reports/figures/01_target_distribution.png)
![Hourly Profile](reports/figures/02_hourly_profile.png)
![Model Comparison](reports/figures/03_model_comparison.png)
![Forecast vs Actual](reports/figures/04_forecast_vs_actual.png)

## Architecture
```text
data/raw/energydata_complete.csv   # Read-only official UCI #374 dataset (19,735 × 29)
src/inspect_data.py                # Shape, date continuity, NaN/duplicate & target audit
src/eda_plots.py                   # Skewness + hourly demand figures
src/features.py                    # Drop rv1/rv2, cyclical clock, lags & shifted rolling stats
src/train.py                       # Strict chronological split + 6-model benchmark + plots
tests/test_pipeline.py             # Automated leakage, noise-col & metric assertions
.github/workflows/ci.yml           # End-to-end GitHub Actions CI verification
```

## Run Locally
```bash
pip install -r requirements.txt
python src/inspect_data.py
python src/eda_plots.py
python src/features.py
python src/train.py
pytest -q
```

## Honest Limitations & Next Phase
- **Single-building dataset:** Next phase expands to multi-city hot-climate cooling & solar net-load forecasting (including peak-tariff cost exposure & dust-soiling derating).
- **Serving & Tracking:** Upcoming roadmap adds **MLflow** experiment tracking, **SHAP** error explanations, **FastAPI** serving, and **Docker** containerization.
