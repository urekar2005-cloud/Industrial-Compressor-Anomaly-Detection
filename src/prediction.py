import pandas as pd
import numpy as np
import pickle

def load_models():
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/ocsvm.pkl", "rb") as f:
        ocsvm = pickle.load(f)
    with open("models/kmeans.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open("models/features.pkl", "rb") as f:
        features = pickle.load(f)
    return scaler, ocsvm, kmeans, features

def predict_anomalies(df):
    scaler, ocsvm, kmeans, features = load_models()

    X = df[features].copy()
    X_scaled = scaler.transform(X)

    ocsvm_preds = ocsvm.predict(X_scaled)
    df["ocsvm_anomaly"] = (ocsvm_preds == -1).astype(int)

    df["kmeans_cluster"] = kmeans.predict(X_scaled)
    distances = np.min(
        np.linalg.norm(
            X_scaled[:, np.newaxis] - kmeans.cluster_centers_, axis=2
        ), axis=1
    )
    threshold = np.percentile(distances, 95)
    df["kmeans_anomaly"] = (distances > threshold).astype(int)

    df["consensus"] = df["ocsvm_anomaly"] + df["kmeans_anomaly"]
    df["high_confidence"] = (df["consensus"] == 2).astype(int)

    return df

if __name__ == "__main__":
    df = pd.read_csv("cleaned_data/compressor_features.csv",
                     index_col="timestamp", parse_dates=True)
    sample = df.tail(1000).copy()
    result = predict_anomalies(sample)
    print("Anomalies in last 1000 records:")
    print(result[["ocsvm_anomaly",
                  "kmeans_anomaly", "high_confidence"]].sum())