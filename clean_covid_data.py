"""
Clean the Kaggle COVID-19 dataset (imdevskp/corona-virus-report).

Usage:
    python clean_covid_data.py covid_19_clean_complete.csv

Output:
    cleaned_dataset_predictions.csv
"""
import sys
import pandas as pd

INPUT = sys.argv[1] if len(sys.argv) > 1 else "covid_19_clean_complete.csv"
OUTPUT = "cleaned_dataset_predictions.csv"

# ---------- 1. Load ----------
df = pd.read_csv(INPUT)
print(f"Loaded {INPUT}: {df.shape[0]:,} rows x {df.shape[1]} columns\n")

# ---------- 2. Tidy column names ----------
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(r"[/\s]+", "_", regex=True)
)

# ---------- 3. Check nulls (before) ----------
print("Null values per column (before cleaning):")
print(df.isnull().sum(), "\n")

# ---------- 4. Check duplicates ----------
print(f"Fully duplicated rows: {df.duplicated().sum():,}")
key_cols = [c for c in ["province_state", "country_region", "date"] if c in df.columns]
if key_cols:
    print(f"Duplicate keys {key_cols}: {df.duplicated(subset=key_cols).sum():,}\n")

# ---------- 5. Clean ----------
# Text columns: strip spaces, fill missing with "Unknown"
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype("string").str.strip()
if "province_state" in df.columns:
    df["province_state"] = df["province_state"].fillna("Unknown")  # many countries have no province
if "who_region" in df.columns:
    df["who_region"] = df["who_region"].fillna("Unknown")

# Date column
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

# Numeric columns: fill missing with 0, remove impossible negatives, make integers
num_cols = [c for c in ["confirmed", "deaths", "recovered", "active"] if c in df.columns]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df[col] = df[col].clip(lower=0).astype("int64")

# Remove duplicates
df = df.drop_duplicates()
if key_cols:
    df = df.drop_duplicates(subset=key_cols, keep="last")

# Drop rows missing a country name (cannot be used)
if "country_region" in df.columns:
    df = df.dropna(subset=["country_region"])

# ---------- 6. Prediction-ready features ----------
sort_cols = [c for c in ["country_region", "province_state", "date"] if c in df.columns]
df = df.sort_values(sort_cols).reset_index(drop=True)

group_cols = [c for c in ["country_region", "province_state"] if c in df.columns]
if "confirmed" in df.columns and group_cols:
    g = df.groupby(group_cols)
    df["new_cases"] = g["confirmed"].diff().fillna(0).clip(lower=0).astype("int64")
    df["new_cases_7day_avg"] = (
        g["new_cases"].transform(lambda s: s.rolling(7, min_periods=1).mean()).round(2)
    )
if "deaths" in df.columns and group_cols:
    df["new_deaths"] = df.groupby(group_cols)["deaths"].diff().fillna(0).clip(lower=0).astype("int64")
if "date" in df.columns:
    df["day_of_year"] = df["date"].dt.dayofyear
    df["month"] = df["date"].dt.month

# ---------- 7. Check nulls (after) + save ----------
print("Null values per column (after cleaning):")
print(df.isnull().sum(), "\n")

df.to_csv(OUTPUT, index=False)
print(f"Saved {OUTPUT}: {df.shape[0]:,} rows x {df.shape[1]} columns")
