import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore")

# ── 1. Load feature data ──────────────────────────────────
df = pd.read_csv("cleaned_data/compressor_features.csv",
                 index_col="timestamp", parse_dates=True)
print("Loaded shape:", df.shape)

# ── 2. Select features for ML ─────────────────────────────
features = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
    "Oil_temperature", "Motor_current",
    "pressure_gap", "compression_ratio", "dryer_drop",
    "TP2_rolling_mean", "TP2_rolling_std",
    "TP3_rolling_mean", "TP3_rolling_std",
    "temp_rolling_mean", "temp_rolling_std",
    "temp_variation", "motor_high_load"
]

X = df[features].copy()

# ── 3. Scale the features ─────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Features scaled.")

# ── 4. Sample for faster training ─────────────────────────
# Use 50,000 rows for training (representative sample)
sample_size = 50000
np.random.seed(42)
sample_idx = np.random.choice(len(X_scaled), sample_size, replace=False)
X_sample = X_scaled[sample_idx]
print(f"Training sample size: {X_sample.shape}")

# ──────────────────────────────────────────────────────────
# MODEL 1: One-Class SVM
# ──────────────────────────────────────────────────────────
print("\n--- Training One-Class SVM ---")
ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
ocsvm.fit(X_sample)

# Predict on full dataset (-1 = anomaly, 1 = normal)
ocsvm_preds = ocsvm.predict(X_scaled)
df["ocsvm_anomaly"] = (ocsvm_preds == -1).astype(int)
print(f"One-Class SVM anomalies detected: {df['ocsvm_anomaly'].sum()}")
print(f"Anomaly rate: {df['ocsvm_anomaly'].mean()*100:.2f}%")

# ──────────────────────────────────────────────────────────
# MODEL 2: K-Means Clustering
# ──────────────────────────────────────────────────────────
print("\n--- Training K-Means ---")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_sample)

# Predict clusters on full dataset
df["kmeans_cluster"] = kmeans.predict(X_scaled)

# Calculate distance from nearest cluster centre
distances = np.min(
    np.linalg.norm(
        X_scaled[:, np.newaxis] - kmeans.cluster_centers_, axis=2
    ), axis=1
)
df["kmeans_distance"] = distances

# Flag top 5% furthest points as anomalies
threshold = np.percentile(distances, 95)
df["kmeans_anomaly"] = (distances > threshold).astype(int)
print(f"K-Means anomalies detected: {df['kmeans_anomaly'].sum()}")
print(f"Anomaly rate: {df['kmeans_anomaly'].mean()*100:.2f}%")

# Silhouette score on sample
sample_clusters = kmeans.predict(X_sample)
sil_score = silhouette_score(X_sample, sample_clusters, sample_size=5000)
print(f"K-Means Silhouette Score: {sil_score:.4f}")

# ──────────────────────────────────────────────────────────
# MODEL 3: DBSCAN
# ──────────────────────────────────────────────────────────
print("\n--- Training DBSCAN (on sample) ---")
dbscan = DBSCAN(eps=1.5, min_samples=10, n_jobs=-1)
dbscan_labels = dbscan.fit_predict(X_sample)

# -1 label means noise/anomaly in DBSCAN
n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
n_anomalies = (dbscan_labels == -1).sum()
print(f"DBSCAN clusters found: {n_clusters}")
print(f"DBSCAN anomalies in sample: {n_anomalies}")
print(f"DBSCAN anomaly rate: {n_anomalies/len(X_sample)*100:.2f}%")

# Map DBSCAN results back to original indices
df["dbscan_anomaly"] = 0
sample_index_positions = sample_idx
df.iloc[sample_index_positions,
        df.columns.get_loc("dbscan_anomaly")] = (
    dbscan_labels == -1).astype(int)

# ──────────────────────────────────────────────────────────
# Save results
# ──────────────────────────────────────────────────────────
df.to_csv("cleaned_data/anomaly_results.csv")
print("\nSaved: cleaned_data/anomaly_results.csv")

# ──────────────────────────────────────────────────────────
# Plot anomalies over time
# ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 10))
fig.suptitle("Anomalies Detected Over Time", fontsize=14)

# TP3 pressure with One-Class SVM anomalies
axes[0].plot(df.index, df["TP3"], color="steelblue",
             alpha=0.4, linewidth=0.3)
anomalies_ocsvm = df[df["ocsvm_anomaly"] == 1]
axes[0].scatter(anomalies_ocsvm.index, anomalies_ocsvm["TP3"],
                color="red", s=1, label="Anomaly")
axes[0].set_title("One-Class SVM Anomalies on TP3 Pressure")
axes[0].legend()

# TP3 with K-Means anomalies
axes[1].plot(df.index, df["TP3"], color="steelblue",
             alpha=0.4, linewidth=0.3)
anomalies_kmeans = df[df["kmeans_anomaly"] == 1]
axes[1].scatter(anomalies_kmeans.index, anomalies_kmeans["TP3"],
                color="orange", s=1, label="Anomaly")
axes[1].set_title("K-Means Anomalies on TP3 Pressure")
axes[1].legend()

# TP3 with DBSCAN anomalies
axes[2].plot(df.index, df["TP3"], color="steelblue",
             alpha=0.4, linewidth=0.3)
anomalies_dbscan = df[df["dbscan_anomaly"] == 1]
axes[2].scatter(anomalies_dbscan.index, anomalies_dbscan["TP3"],
                color="green", s=1, label="Anomaly")
axes[2].set_title("DBSCAN Anomalies on TP3 Pressure")
axes[2].legend()

plt.tight_layout()
plt.savefig("anomaly_results.png", dpi=150)
print("Saved: anomaly_results.png")
print("\nAll models trained successfully!")