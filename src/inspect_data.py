from pathlib import Path 
import pandas as pd

RAW_PATH =  Path("data/raw/energydata_complete.csv")
df = pd.read_csv(RAW_PATH)

print("SHAPE:" , df.shape)
print("COLUMNS:", df.columns.tolist())

df["date"] = pd.to_datetime(df["date"])
print("DATE RANGE:", df["date"].min(), "->", df["date"].max())
print("SORTED?:", df["date"].is_monotonic_increasing)

print("MISSING TOTAL:", int(df.isna().sum().sum()))
print("DUPLICATES:", int(df.duplicated().sum()))


print("\nTARGET (Appliances Wh) SUMMARY:")
print(df["Appliances"].describe().round(2))