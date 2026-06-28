import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="Compressor Anomaly Monitor",
    page_icon="⚙️",
    layout="wide"
)

# ── Load data ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_data/final_results.csv",
                     index_col="timestamp", parse_dates=True)
    return df

with st.spinner("Loading sensor data..."):
    df = load_data()

# ── Header ────────────────────────────────────────────────
st.title("⚙️ Industrial Compressor Anomaly Detection")
st.markdown("Real-time monitoring dashboard for the MetroPT-3 Air Production Unit")
st.divider()

# ── Sidebar filters ───────────────────────────────────────
st.sidebar.header("Filters")

model_choice = st.sidebar.selectbox(
    "Select Anomaly Model",
    ["One-Class SVM", "K-Means", "DBSCAN", "High Confidence (All 3)"]
)

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=[df.index.min().date(), df.index.max().date()],
    min_value=df.index.min().date(),
    max_value=df.index.max().date()
)

# Map model choice to column
model_col = {
    "One-Class SVM": "ocsvm_anomaly",
    "K-Means": "kmeans_anomaly",
    "DBSCAN": "dbscan_anomaly",
    "High Confidence (All 3)": "high_confidence"
}[model_choice]

# ── Filter by date ────────────────────────────────────────
if len(date_range) == 2:
    start, end = date_range
    mask = (df.index.date >= start) & (df.index.date <= end)
    filtered = df[mask]
else:
    filtered = df

# ── KPI metrics row ───────────────────────────────────────
st.subheader("System Health Overview")
col1, col2, col3, col4 = st.columns(4)

total = len(filtered)
anomalies = filtered[model_col].sum()
anomaly_rate = anomalies / total * 100
avg_temp = filtered["Oil_temperature"].mean()

col1.metric("Total Readings", f"{total:,}")
col2.metric("Anomalies Detected", f"{int(anomalies):,}")
col3.metric("Anomaly Rate", f"{anomaly_rate:.2f}%",
            delta="High" if anomaly_rate > 3 else "Normal",
            delta_color="inverse")
col4.metric("Avg Oil Temperature", f"{avg_temp:.1f} °C")

st.divider()

# ── Pressure over time ────────────────────────────────────
st.subheader("Pressure Sensor — TP3 with Anomalies")

daily = filtered.resample("1h").mean()
anomaly_points = filtered[filtered[model_col] == 1].resample("1h").mean()

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=daily.index, y=daily["TP3"],
    mode="lines", name="TP3 Pressure",
    line=dict(color="steelblue", width=1)
))
fig1.add_trace(go.Scatter(
    x=anomaly_points.index, y=anomaly_points["TP3"],
    mode="markers", name="Anomaly",
    marker=dict(color="red", size=4)
))
fig1.update_layout(
    height=350,
    xaxis_title="Time",
    yaxis_title="Pressure (Bar)",
    legend=dict(orientation="h")
)
st.plotly_chart(fig1, use_container_width=True)

# ── Temperature and motor ─────────────────────────────────
st.subheader("Temperature & Motor Current")
col1, col2 = st.columns(2)

with col1:
    fig2 = px.line(daily, y="Oil_temperature",
                   title="Oil Temperature Over Time",
                   color_discrete_sequence=["darkorange"])
    fig2.update_layout(height=300, yaxis_title="°C")
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    fig3 = px.line(daily, y="Motor_current",
                   title="Motor Current Over Time",
                   color_discrete_sequence=["purple"])
    fig3.update_layout(height=300, yaxis_title="Amps")
    st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ── Anomaly breakdown ─────────────────────────────────────
st.subheader("Anomaly Breakdown by Model")
col1, col2 = st.columns(2)

with col1:
    model_summary = pd.DataFrame({
        "Model": ["One-Class SVM", "K-Means", "DBSCAN"],
        "Anomalies": [
            filtered["ocsvm_anomaly"].sum(),
            filtered["kmeans_anomaly"].sum(),
            filtered["dbscan_anomaly"].sum()
        ]
    })
    fig4 = px.bar(model_summary, x="Model", y="Anomalies",
                  color="Model", title="Anomalies per Model",
                  color_discrete_sequence=[
                      "steelblue", "darkorange", "green"])
    fig4.update_layout(height=300, showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)

with col2:
    consensus_counts = filtered["consensus"].value_counts().sort_index()
    fig5 = px.pie(
        values=consensus_counts.values,
        names=[f"{i} model(s)" for i in consensus_counts.index],
        title="Consensus Level of Anomalies",
        color_discrete_sequence=["#90EE90", "#FFA500",
                                  "#FF6347", "#DC143C"]
    )
    fig5.update_layout(height=300)
    st.plotly_chart(fig5, use_container_width=True)

st.divider()

# ── Sensor distributions ──────────────────────────────────
st.subheader("Sensor Distribution — Normal vs Anomaly")

sensor = st.selectbox(
    "Select Sensor",
    ["TP2", "TP3", "H1", "Oil_temperature", "Motor_current", "Reservoirs"]
)

normal = filtered[filtered[model_col] == 0][sensor].sample(
    min(5000, len(filtered)), random_state=42)
anomaly = filtered[filtered[model_col] == 1][sensor].sample(
    min(5000, int(filtered[model_col].sum())), random_state=42)

fig6 = go.Figure()
fig6.add_trace(go.Histogram(
    x=normal, name="Normal",
    marker_color="steelblue", opacity=0.6, nbinsx=50))
fig6.add_trace(go.Histogram(
    x=anomaly, name="Anomaly",
    marker_color="red", opacity=0.6, nbinsx=50))
fig6.update_layout(
    barmode="overlay",
    height=350,
    title=f"{sensor} Distribution — Normal vs Anomaly",
    xaxis_title=sensor,
    yaxis_title="Count"
)
st.plotly_chart(fig6, use_container_width=True)

st.divider()

# ── Raw anomaly table ─────────────────────────────────────
st.subheader("Recent Anomaly Records")
anomaly_table = filtered[filtered[model_col] == 1][
    ["TP2", "TP3", "Oil_temperature",
     "Motor_current", "ocsvm_anomaly",
     "kmeans_anomaly", "dbscan_anomaly"]
].tail(20)
st.dataframe(anomaly_table.style.highlight_max(
    axis=0, color="salmon"), use_container_width=True)

st.caption("MetroPT-3 Dataset | Unsupervised Anomaly Detection | BEI-2024")