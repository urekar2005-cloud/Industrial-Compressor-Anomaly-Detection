import pandas as pd

# ── 1. Load ──────────────────────────────────────────────
df = pd.read_csv("data/MetroPT3(AirCompressor).csv")
print("Original shape:", df.shape)

# ── 2. Drop the useless index column ─────────────────────
df.drop(columns=["Unnamed: 0"], inplace=True)
print("After dropping index column:", df.shape)

# ── 3. Convert timestamp to datetime ─────────────────────
df["timestamp"] = pd.to_datetime(df["timestamp"])
print("Timestamp dtype:", df["timestamp"].dtype)

# ── 4. Set timestamp as the index ────────────────────────
df.set_index("timestamp", inplace=True)

# ── 5. Check for missing values ───────────────────────────
print("\nMissing values per column:")
print(df.isnull().sum())

# ── 6. Check for duplicate rows ───────────────────────────
dupes = df.duplicated().sum()
print(f"\nDuplicate rows: {dupes}")
df.drop_duplicates(inplace=True)

# ── 7. Basic statistics ───────────────────────────────────
print("\nBasic statistics:")
print(df.describe().round(3))

# ── 8. Save the cleaned data ──────────────────────────────
import os
os.makedirs("cleaned_data", exist_ok=True)
df.to_csv("cleaned_data/compressor_cleaned.csv")
print("\nCleaned data saved to cleaned_data/compressor_cleaned.csv")
print("Final shape:", df.shape)