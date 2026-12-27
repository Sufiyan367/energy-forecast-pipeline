from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW_PATH = Path("data/raw/energydata_complete.csv")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_PATH)
df["date"] = pd.to_datetime(df["date"])
df["hour"] = df["date"].dt.hour

# Plot 1: Raw skewed target vs log1p transformed target
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df["Appliances"], bins=50, color="#38bdf8", edgecolor="#0f172a")
axes[0].set_title("Raw Appliances (Wh) — Right Skewed!")
axes[0].set_xlabel("Wh")

axes[1].hist(np.log1p(df["Appliances"]), bins=50, color="#10b981", edgecolor="#0f172a")
axes[1].set_title("log1p(Appliances) — Much Cleaner!")
axes[1].set_xlabel("log1p(Wh)")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_target_distribution.png", dpi=130)
plt.close()

# Plot 2: Average energy demand by hour of day (0..23)
hourly = df.groupby("hour")["Appliances"].mean()
plt.figure(figsize=(9, 4))
plt.plot(hourly.index, hourly.values, marker="o", color="#10b981", lw=2)
plt.title("Average Energy Demand by Hour of Day (Real UCI #374)")
plt.xlabel("Hour (0–23)")
plt.ylabel("Mean Appliances (Wh)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_hourly_profile.png", dpi=130)
plt.close()

print("saved 2 figures ->" , FIG_DIR)
print("Peak hour:" , int(hourly.idxmax()), "->", round(float(hourly.max()), 1),"Wh")
print("Lowest hour:" , int(hourly.idxmin()), "->", round(float(hourly.min()), 1),"Wh")

