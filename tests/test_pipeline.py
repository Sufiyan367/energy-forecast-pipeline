import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_processed_features_clean_and_no_noise():
    fp = ROOT / "data" / "processed" / "energy_features.csv"
    assert fp.exists(), "Run src/features.py first!"
    df = pd.read_csv(fp)
    assert df.isna().sum().sum() == 0, "NaNs found in engineered features!"
    assert "rv1" not in df.columns and "rv2" not in df.columns, "Fake noise cols rv1/rv2 must be dropped!"
    for col in ("hour_sin", "hour_cos", "is_weekend", "temp_diff_in_out", "lag_10m", "lag_1h", "lag_24h", "roll_1h_mean"):
        assert col in df.columns, f"Missing feature: {col}"
    assert len(df) == 19591, f"Expected 19,591 clean rows (19,735 - 144), got {len(df)}"


def test_chronological_split_zero_leakage():
    df = pd.read_csv(ROOT / "data" / "processed" / "energy_features.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    t_end = int(len(df) * 0.70)
    v_end = int(len(df) * 0.85)
    train, val, test = df.iloc[:t_end], df.iloc[t_end:v_end], df.iloc[v_end:]
    assert train["date"].max() < val["date"].min() < test["date"].min()


def test_benchmark_artifact_beats_naive_baseline():
    mp = ROOT / "reports" / "metrics.json"
    assert mp.exists(), "Run src/train.py first!"
    m = json.loads(mp.read_text(encoding="utf-8"))
    best = m["best_model"]
    assert m["models"][best]["rmse"] < m["models"]["Naive_Lag10m"]["rmse"]
    assert m["models"][best]["rmse"] < m["models"]["Naive_Lag24h"]["rmse"]
    assert m["models"][best]["r2"] > 0.50
    assert (ROOT / "models" / "best_model.joblib").exists()
