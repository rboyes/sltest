import streamlit as st
import pandas as pd
import numpy as np
import requests
import zipfile
from io import BytesIO, TextIOWrapper

st.set_page_config(
    page_title="Household Power Consumption Dashboard",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Household Power Consumption Dashboard (pandas + online download)")
st.write(
    "Data: UCI Individual household electric power consumption dataset "
    "(downloaded live from the UCI repository, not stored on disk)."
)

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00235/household_power_consumption.zip"
)

@st.cache_data(show_spinner="Downloading dataset…")
def load_data_from_web(nrows=None):
    # Download ZIP file into memory
    r = requests.get(DATA_URL, verify=False)
    r.raise_for_status()

    # Unzip in memory
    z = zipfile.ZipFile(BytesIO(r.content))
    file_name = z.namelist()[0]  # should be household_power_consumption.txt

    # Read the text file inside the zip
    txt = z.open(file_name)
    df = pd.read_csv(
        TextIOWrapper(txt, encoding="latin-1"),
        sep=";",
        nrows=nrows,
        na_values="?",
        low_memory=False
    )

    # Combine Date + Time into datetime
    df["DateTime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )
    df = df.dropna(subset=["DateTime"])
    df = df.set_index("DateTime").sort_index()

    # Convert numeric columns
    numeric_cols = [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df



with st.spinner("Loading data..."):
    df = load_data_from_web()  # You can pass nrows=100000 for faster dev

st.success(f"Loaded {len(df):,} rows from online dataset.")

# -----------------------
# Sidebar controls
# -----------------------
st.sidebar.header("Filters")

min_date = df.index.min().date()
max_date = df.index.max().date()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    # Only one date was selected → use same date as both start + end
    start_date = end_date = date_range

freq_label_to_rule = {
    "Raw (1 min)": None,
    "Hourly": "H",
    "Daily": "D",
    "Weekly": "W",
    "Monthly": "M",
}
freq_label = st.sidebar.selectbox(
    "Aggregation frequency",
    list(freq_label_to_rule.keys()),
    index=2,  # Daily by default
)
resample_rule = freq_label_to_rule[freq_label]

metrics = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
selected_metrics = st.sidebar.multiselect(
    "Metrics to plot",
    options=metrics,
    default=["Global_active_power", "Global_reactive_power"],
)

# -----------------------
# Filter & aggregate data
# -----------------------
mask = (df.index.date >= start_date) & (df.index.date <= end_date)
filtered = df.loc[mask].copy()

if resample_rule is not None:
    agg = filtered.resample(resample_rule).mean(numeric_only=True)
else:
    agg = filtered

# -----------------------
# Summary stats
# -----------------------
st.subheader("Summary")

col1, col2, col3, col4 = st.columns(4)

def safe_mean(series):
    return np.nanmean(series) if len(series.dropna()) > 0 else np.nan

with col1:
    st.metric(
        "Avg Global Active Power (kW)",
        f"{safe_mean(filtered['Global_active_power']):.2f}"
        if "Global_active_power" in filtered
        else "N/A",
    )
with col2:
    st.metric(
        "Avg Voltage (V)",
        f"{safe_mean(filtered['Voltage']):.1f}"
        if "Voltage" in filtered
        else "N/A",
    )
with col3:
    st.metric(
        "Avg Global Intensity (A)",
        f"{safe_mean(filtered['Global_intensity']):.2f}"
        if "Global_intensity" in filtered
        else "N/A",
    )
with col4:
    st.metric(
        "Avg Sub-metering Total (Wh)",
        (
            f"{safe_mean(filtered[['Sub_metering_1','Sub_metering_2','Sub_metering_3']].sum(axis=1)):.1f}"
            if set(["Sub_metering_1","Sub_metering_2","Sub_metering_3"]).issubset(filtered.columns)
            else "N/A"
        ),
    )

# -----------------------
# Time series chart
# -----------------------
st.subheader("Time Series")

if not selected_metrics:
    st.info("Select at least one metric from the sidebar to see a time-series plot.")
else:
    ts_data = agg[selected_metrics].copy()
    st.line_chart(ts_data)

# -----------------------
# Daily pattern: average by hour of day
# -----------------------
st.subheader("Average Daily Pattern (by Hour)")

hourly = filtered.copy()
hourly["hour"] = hourly.index.hour

group_metric = st.selectbox(
    "Metric for hourly pattern",
    metrics,
    index=0,
)

hourly_pattern = (
    hourly.groupby("hour")[group_metric]
    .mean()
    .reset_index()
    .rename(columns={"hour": "Hour", group_metric: "Value"})
)

st.bar_chart(hourly_pattern.set_index("Hour"))

# -----------------------
# Raw data preview
# -----------------------
with st.expander("Show raw data"):
    st.write(filtered.head(100))
