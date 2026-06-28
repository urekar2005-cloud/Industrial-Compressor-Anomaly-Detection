import pandas as pd
import numpy as np

# ── 1. Load cleaned data ──────────────────────────────────
df = pd.read_csv("cleaned_data/compressor_cleaned.csv",
                 index_col="timestamp", parse_dates=True)
print("Loaded shape:", df.shape)

# ── 2. Pressure features ──────────────────────────────────
# Difference between pneumatic panel and reservoir pressure
df["pressure_gap"] = df["TP3"] - df["Reservoirs"]

# Difference between compressor and pneumatic panel
df["compression_ratio"] = df["TP3"] - df["TP2"]

# Pressure drop across the air dryer
df["dryer_drop"] = df["H1"] - df["DV_pressure"]

# ── 3. Rolling statistics (1 hour = 360 rows at 10s intervals) ──
window = 360

df["TP2_rolling_mean"]    = df["TP2"].rolling(window=window).mean()
df["TP2_rolling_std"]     = df["TP2"].rolling(window=window).std()

df["TP3_rolling_mean"]    = df["TP3"].rolling(window=window).mean()
df["TP3_rolling_std"]     = df["TP3"].rolling(window=window).std()

df["temp_rolling_mean"]   = df["Oil_temperature"].rolling(window=window).mean()
df["temp_rolling_std"]    = df["Oil_temperature"].rolling(window=window).std()

df["motor_rolling_mean"]  = df["Motor_current"].rolling(window=window).mean()
df["motor_rolling_std"]   = df["Motor_current"].rolling(window=window).std()

print("Rolling features created.")

# ── 4. Temperature variation ──────────────────────────────
# How much temperature changed compared to 1 hour ago
df["temp_variation"] = df["Oil_temperature"].diff(periods=window)

# ── 5. Motor load state ───────────────────────────────────
# Flag when motor is drawing unusually high current
motor_mean = df["Motor_current"].mean()
motor_std  = df["Motor_current"].std()
df["motor_high_load"] = (
    df["Motor_current"] > motor_mean + 2 * motor_std
).astype(int)
print(f"High motor load events: {df['motor_high_load'].sum()}")

# ── 6. Drop rows with NaN from rolling windows ────────────
df.dropna(inplace=True)
print("Shape after dropping NaN rows:", df.shape)

# ── 7. Preview new features ───────────────────────────────
new_cols = ["pressure_gap", "compression_ratio", "dryer_drop",
            "TP2_rolling_mean", "TP2_rolling_std",
            "temp_rolling_mean", "temp_rolling_std",
            "temp_variation", "motor_high_load"]
print("\nSample of new features:")
print(df[new_cols].head(3).round(4))

# ── 8. Save enriched dataset ──────────────────────────────
df.to_csv("cleaned_data/compressor_features.csv")
print("\nSaved: cleaned_data/compressor_features.csv")
print("Final shape:", df.shape)