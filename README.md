# Industrial Compressor Anomaly Detection

## Overview
An unsupervised machine learning system to detect anomalies in the 
MetroPT-3 Air Production Unit compressor of a metro train using 
sensor time-series data.

## Problem Statement
Industrial compressors can fail due to air leaks, pressure drops, 
overheating, and motor issues. This project detects abnormal operating 
conditions before failures occur using unsupervised ML.

## Dataset
- Source: MetroPT-3 Dataset (UCI Repository)
- Records: 1,459,473 cleaned sensor readings
- Period: February to August 2020
- Sensors: 15 signals including pressure, temperature, motor current

## Project Structure
industrial-anomaly-detection/
├── data/                        
├── cleaned_data/                
├── notebooks/                   
├── models/                      
├── src/                         
├── app/                         
├── reports/                     
├── README.md
├── requirements.txt
└── .gitignore

## Models Used
| Model | Anomalies Detected | Anomaly Rate |
|---|---|---|
| One-Class SVM | 73,883 | 5.06% |
| K-Means | 72,956 | 5.00% |
| DBSCAN | 1,589 | 0.11% |
| High Confidence (all 3) | 1,205 | 0.08% |

## How to Run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Run data preprocessing
python src/data_preprocessing.py

### 3. Run feature engineering
python src/feature_engineering.py

### 4. Train anomaly detection models
python src/anomaly_detection.py

### 5. Launch Streamlit dashboard
streamlit run app/streamlit_app.py

## Key Results
- Detected 1,205 high-confidence anomalies agreed upon by all 3 models
- Identified abnormal pressure drops, temperature spikes, and motor overload
- Interactive dashboard for real-time compressor health monitoring

## Tech Stack
- Python 3
- Pandas, NumPy
- Scikit-learn (One-Class SVM, DBSCAN, K-Means)
- Matplotlib, Seaborn, Plotly
- Streamlit

## Domain
- Industrial IoT Analytics
- Predictive Maintenance
- Railway Industry Analytics