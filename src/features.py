from pathlib import Path
import numpy as np
import pandas as pd

RAW_PATH =  Path("data/raw/energydata_complete.csv")
OUT_PATH = Path("data/processed/energy_features.csv")

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)

    out = out.drop(columns=[c for c in ("rv1", "rv2") if c in out.columns])
    hour = out["date"].dt.hour + out["date"].dt.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dayofweek"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    # 3. Domain physics proxy: indoor vs outdoor temp gap
    out["temp_diff_in_out"] = out["T1"] - out["T_out"]

    # 4. Past-only target lags (10-min intervals: 6 = 1h, 144 = 24h!)
    out["lag_10m"] = out["Appliances"].shift(1)
    out["lag_1h"] = out["Appliances"].shift(6)
    out["lag_24h"] = out["Appliances"].shift(144)

    # 5. Past-only rolling stats (CRITICAL: shift(1) BEFORE rolling!)
    past = out["Appliances"].shift(1)
    out["roll_1h_mean"] = past.rolling(6).mean()
    out["roll_1h_std"] = past.rolling(6).std()
    out["roll_6h_mean"] = past.rolling(36).mean()

    # 6. Drop initial rows made NaN strictly by lag_24h (144 rows)
    out = out.dropna().reset_index(drop=True)
    return out


if __name__ == "__main__":
    raw = pd.read_csv(RAW_PATH)
    feat = build_features(raw)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feat.to_csv(OUT_PATH, index=False)
    print(f"Raw shape: {raw.shape} -> Engineered shape: {feat.shape}")
    print(f"Remaining NaNs: {int(feat.isna().sum().sum())}")
    print(f"Dropped noise cols? rv1 in cols={('rv1' in feat.columns)}, rv2 in cols={('rv2' in feat.columns)}")
    print(f"Saved -> {OUT_PATH}")