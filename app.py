
import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = joblib.load("water_quality_model.pkl")
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AquaSentinel",
    page_icon="💧",
    layout="wide"
)

# Dashboard title
st.title("💧 AquaSentinel")
st.subheader("Water Quality Monitoring Dashboard")

st.write(
    "Satellite-based Cyanobacteria Monitoring "
    "and Reservoir Priority System"
)

st.info(
    "Demonstration dashboard using synthetic sample data."
)

# Load CSV dataset
@st.cache_data
def load_data():
    return pd.read_csv(
        Path("sample_data") / "lakes.csv"
    )

# Upload CSV
uploaded_file = st.sidebar.file_uploader(
    "Upload Water Quality CSV",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = load_data()

    # Required columns
    required = [
        "latitude",
        "longitude",
        "density_cells_per_ml",
        "severity"
    ]

    if not all(col in df.columns for col in required):
        st.error("CSV is missing required columns.")
        st.stop()

    # Clean data
    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    df["density_cells_per_ml"] = pd.to_numeric(
        df["density_cells_per_ml"], errors="coerce"
    )

    df = df.dropna(subset=required)

    df = df[
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & (df["density_cells_per_ml"] >= 0)
    ]

    if df.empty:
        st.error("No valid records found.")
        st.stop()

    # Normalize severity
    aliases = {
        "low": "Low",
        "moderate": "Moderate",
        "medium": "Moderate",
        "high": "High"
    }

    df["severity"] = (
        df["severity"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(aliases)
    )

    # Derive severity if missing or invalid
    def classify(density):
        if density <= 20000:
            return "Low"
        elif density <= 100000:
            return "Moderate"
        return "High"

    invalid = df["severity"].isna()

    df.loc[invalid, "severity"] = (
        df.loc[invalid, "density_cells_per_ml"]
        .apply(classify)
    )

except Exception as error:
    st.error(f"Data loading error: {error}")
    st.stop()


# KPI CARDS
st.markdown("## 📊 Monitoring Overview")

total = len(df)

high = (df["severity"] == "High").sum()
moderate = (df["severity"] == "Moderate").sum()
low = (df["severity"] == "Low").sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Reservoirs", total)
c2.metric("High Priority", high)
c3.metric("Moderate Priority", moderate)
c4.metric("Low Priority", low)


# SEVERITY FILTER


st.markdown("## 🔍 Reservoir Filter")

selected = st.selectbox(
    "Select Severity",
    ["All", "High", "Moderate", "Low"]
)

if selected == "All":
    filtered = df.copy()
else:
    filtered = df[
        df["severity"] == selected
    ].copy()


# PRIORITY RANKING
priority = {
    "High": 1,
    "Moderate": 2,
    "Low": 3
}

filtered["priority"] = (
    filtered["severity"].map(priority)
)

filtered = filtered.sort_values(
    by=["priority", "density_cells_per_ml"],
    ascending=[True, False]
)

st.markdown("## 🚨 Testing Priority")

st.dataframe(
    filtered,
    use_container_width=True,
    hide_index=True
)


# MAP
st.markdown("## 🗺️ Reservoir Location Map")

if not filtered.empty:
    map_data = filtered[
        ["latitude", "longitude"]
    ]

    st.map(map_data)
else:
    st.warning("No reservoirs found.")


# DOWNLOAD REPORT
st.markdown("## 📥 Download Report")

csv = filtered.to_csv(index=False)

st.download_button(
    label="Download CSV Report",
    data=csv,
    file_name="aquasentinel_report.csv",
    mime="text/csv"
)


# FOOTER
st.divider()

st.caption(
    "AquaSentinel | Student Innovation Project"
)

st.caption(
    "Screening support only. Laboratory confirmation "
    "is required for actual water-quality assessment."
)
# APPLY SEVERITY FILTER

if selected == "All":
    filtered_df = df

elif selected == "High":
    filtered_df = df[df["severity"] == "High"]

elif selected == "Moderate":
    filtered_df = df[df["severity"] == "Moderate"]

elif selected == "Low":
    filtered_df = df[df["severity"] == "Low"]

st.subheader("Filtered Reservoir Data")

st.dataframe(filtered_df, use_container_width=True)

# HIGH PRIORITY ALERT

high_alerts = filtered_df[
    filtered_df["severity"] == "High"
]

st.subheader("🚨 High Priority Alerts")

if not high_alerts.empty:
    st.warning(
        f"{len(high_alerts)} reservoirs need attention!"
    )
    st.dataframe(high_alerts, use_container_width=True)
else:
    st.success("No High Priority Alerts!")
    # RESERVOIR PRIORITY CHART

st.markdown("## 📊 Reservoir Priority Analysis")

priority_data = df["severity"].value_counts()

st.bar_chart(priority_data)

st.markdown("### Priority Distribution")

st.write(priority_data)
# DOWNLOAD REPORT

st.markdown("## 📥 Download Reservoir Report")

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Report",
    data=csv,
    file_name="AquaSentinel_Report.csv",
    mime="text/csv"
)
# INTERACTIVE RESERVOIR MAP

st.markdown("## 🗺️ Filtered Reservoir Locations")

map_data = filtered_df[
    ["latitude", "longitude"]
].dropna()

st.map(map_data)

st.caption(
    "Showing reservoir locations based on selected priority."
)
# DATA QUALITY CHECK

st.markdown("## 🔍 Data Quality Report")

total_records = len(df)
missing_values = df.isnull().sum().sum()
duplicate_records = df.duplicated().sum()

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", total_records)

col2.metric("Missing Values", missing_values)

col3.metric("Duplicate Records", duplicate_records)

st.markdown("### Missing Values by Column")

st.dataframe(df.isnull().sum())
# WATER QUALITY PARAMETERS

st.markdown("## 💧 Water Quality Parameters")

st.write("Available Dataset Columns:")

st.write(df.columns.tolist())
# DATASET PREVIEW

st.markdown("## 📋 Dataset Preview")

st.dataframe(df.head(10), use_container_width=True)
# WATER QUALITY PARAMETER ANALYSIS

st.markdown("## 💧 Water Quality Analysis")

numeric_df = df.select_dtypes(include="number")

if not numeric_df.empty:

    st.subheader("Parameter Statistics")

    st.dataframe(
        numeric_df.describe(),
        use_container_width=True
    )

    st.subheader("Parameter Selection")

    parameter = st.selectbox(
        "Select Water Quality Parameter",
        numeric_df.columns.tolist()
    )

    st.line_chart(numeric_df[parameter])

else:
    st.warning("No numerical parameters found.")
    # WATER QUALITY RISK CLASSIFICATION

st.markdown("## 🚨 Water Quality Risk Classification")

if "severity" in df.columns:

    risk_summary = df["severity"].value_counts()

    st.subheader("Reservoir Risk Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "High Risk",
        int(risk_summary.get("High", 0))
    )

    col2.metric(
        "Moderate Risk",
        int(risk_summary.get("Moderate", 0))
    )

    col3.metric(
        "Low Risk",
        int(risk_summary.get("Low", 0))
    )

    st.bar_chart(risk_summary)

else:
    st.warning("Severity column not found in dataset.")
    # RESERVOIR RISK COMPARISON

st.markdown("## 📊 Reservoir Risk Comparison")

if "reservoir_name" in df.columns and "severity" in df.columns:

    comparison = df[
        ["reservoir_name", "severity"]
    ].copy()

    st.dataframe(
        comparison,
        use_container_width=True
    )

    selected_reservoir = st.selectbox(
        "Select Reservoir for Analysis",
        df["reservoir_name"].unique()
    )

    reservoir_data = df[
        df["reservoir_name"] == selected_reservoir
    ]

    st.write("Selected Reservoir Details")

    st.dataframe(
        reservoir_data,
        use_container_width=True
    )

else:
    st.warning("Required columns are not available.")
    # SMART WATER QUALITY INSIGHTS

st.markdown("## 💡 Smart Water Quality Insights")

total = len(df)

if "severity" in df.columns:

    high = (df["severity"] == "High").sum()
    moderate = (df["severity"] == "Moderate").sum()
    low = (df["severity"] == "Low").sum()

    st.write(f"Total Reservoirs: {total}")
    st.write(f"High Risk: {high}")
    st.write(f"Moderate Risk: {moderate}")
    st.write(f"Low Risk: {low}")

    if high > 0:
        st.error(
            f"{high} reservoirs require priority attention."
        )
    else:
        st.success("No high-priority records found.")

    st.info(
        "Regular water quality monitoring is recommended."
    )
    # WATER QUALITY SCORE

st.markdown("## 💧 Water Quality Score")

numeric_df = df.select_dtypes(include="number")

if not numeric_df.empty:

    selected_parameter = st.selectbox(
        "Select Parameter for Score Analysis",
        numeric_df.columns.tolist(),
        key="score_parameter"
    )

    average_value = numeric_df[
        selected_parameter
    ].mean()

    minimum_value = numeric_df[
        selected_parameter
    ].min()

    maximum_value = numeric_df[
        selected_parameter
    ].max()

    col1, col2, col3 = st.columns(3)

    col1.metric("Average", round(average_value, 2))
    col2.metric("Minimum", round(minimum_value, 2))
    col3.metric("Maximum", round(maximum_value, 2))

    st.caption(
        "Values are based on the uploaded dataset."
    )

else:
    st.warning("Numerical data not available.")
    # WATER QUALITY PREDICTION

st.header("💧 Water Quality Prediction")

st.write("Enter location and water density details:")

latitude = st.number_input(
    "Latitude",
    value=18.071,
    format="%.3f"
)

longitude = st.number_input(
    "Longitude",
    value=75.108,
    format="%.3f"
)

density = st.number_input(
    "Density (Cells per ml)",
    min_value=0,
    value=12500
)
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if st.button("Predict Water Quality"):

    input_data = [[latitude, longitude, density]]

    prediction = model.predict(input_data)

    from datetime import datetime

    result = prediction[0]

    st.session_state.prediction_history.append({
        "Date & Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Latitude": latitude,
        "Longitude": longitude,
        "Density": density,
        "Severity": result.upper()
    })

    st.subheader("Prediction Result")

    st.success(f"Predicted Severity: {result.upper()}")

    if result.lower() == "high":
        st.error("🚨 HIGH RISK ALERT! Further water quality testing is recommended.")

    elif result.lower() == "moderate":
        st.warning("⚠️ MODERATE RISK! Additional water quality checks are recommended.")

    else:
        st.info("🟩 LOW RISK CATEGORY. Continue regular water quality monitoring.")

    st.warning(
        "Demo prediction only. This model uses just 8 sample records "
        "and is not a verified water safety assessment."
    )
# PREDICTION HISTORY

st.header("📋 Prediction History")

if st.session_state.prediction_history:
    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(history_df, use_container_width=True)

else:
    st.info("No prediction history available yet.")
