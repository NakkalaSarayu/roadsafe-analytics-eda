import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# App Configuration
# -----------------------------
st.set_page_config(
    page_title="RoadSafe Analytics Dashboard",
    layout="wide"
)

sns.set_style("whitegrid")

# -----------------------------
# Load Data (Optimized)
# -----------------------------
@st.cache_data(show_spinner=False)
def load_data():
    cols = [
        "Severity", "State", "Weather_Condition", "Visibility(mi)",
        "Temperature(F)", "Humidity(%)", "Hour", "Weekday", "Month",
        "Start_Lat", "Start_Lng"
    ]
    return pd.read_parquet("US_Accidents_clean.parquet", columns=cols)

with st.spinner("Loading optimized dataset..."):
    df = load_data()

st.title("🚦 RoadSafe Analytics Dashboard")
st.write("US Road Accidents – Interactive Analysis")
st.caption(f"Dataset Size: {df.shape[0]:,} records")

# -----------------------------
# Sidebar Filters
# -----------------------------
st.sidebar.header("🔎 Filters")

selected_state = st.sidebar.selectbox(
    "Select State",
    options=["All"] + sorted(df["State"].dropna().unique())
)

selected_severity = st.sidebar.multiselect(
    "Select Severity Level",
    options=sorted(df["Severity"].unique()),
    default=sorted(df["Severity"].unique())
)

selected_weather = st.sidebar.multiselect(
    "Select Weather Condition",
    options=sorted(df["Weather_Condition"].dropna().unique()),
    default=sorted(df["Weather_Condition"].dropna().unique())
)

selected_month = st.sidebar.multiselect(
    "Select Month",
    options=sorted(df["Month"].unique()),
    default=sorted(df["Month"].unique())
)

# -----------------------------
# Apply Filters
# -----------------------------
filtered_df = df.copy()

if selected_state != "All":
    filtered_df = filtered_df[filtered_df["State"] == selected_state]

filtered_df = filtered_df[
    (filtered_df["Severity"].isin(selected_severity)) &
    (filtered_df["Weather_Condition"].isin(selected_weather)) &
    (filtered_df["Month"].isin(selected_month))
]

# -----------------------------
# Sampling to Reduce Latency
# -----------------------------
MAX_ROWS = 200_000
if len(filtered_df) > MAX_ROWS:
    filtered_df = filtered_df.sample(MAX_ROWS, random_state=42)

# -----------------------------
# Helper Cached Functions
# -----------------------------
@st.cache_data
def top_weather_severity(df):
    return (
        df.groupby("Weather_Condition")["Severity"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

@st.cache_data
def correlation_matrix(df):
    cols = ["Severity", "Visibility(mi)", "Temperature(F)", "Humidity(%)"]
    return df[cols].corr()

# -----------------------------
# Tabs
# -----------------------------
tabs = st.tabs([
    "📊 Overview",
    "📈 Univariate Analysis",
    "📉 Bivariate Analysis",
    "🌍 Geospatial Analysis",
    "❓ Help"
])

# =============================
# TAB 1: OVERVIEW
# =============================
with tabs[0]:
    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Accidents", f"{len(filtered_df):,}")
    col2.metric("States Covered", filtered_df["State"].nunique())
    col3.metric("Peak Hour", filtered_df["Hour"].value_counts().idxmax())

    st.subheader("Accident Severity Distribution")
    st.bar_chart(filtered_df["Severity"].value_counts().sort_index())

# =============================
# TAB 2: UNIVARIATE ANALYSIS
# =============================
with tabs[1]:
    st.subheader("Univariate Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Accidents by Hour")
        st.bar_chart(filtered_df["Hour"].value_counts().sort_index())

    with col2:
        st.write("Accidents by Weekday")
        st.bar_chart(filtered_df["Weekday"].value_counts())

    st.write("Accidents by Month")
    st.bar_chart(filtered_df["Month"].value_counts().sort_index())

# =============================
# TAB 3: BIVARIATE ANALYSIS
# =============================
with tabs[2]:
    st.subheader("Bivariate Analysis")

    fig, ax = plt.subplots()
    sns.boxplot(
        x="Severity",
        y="Visibility(mi)",
        data=filtered_df,
        ax=ax
    )
    ax.set_title("Severity vs Visibility")
    st.pyplot(fig)

    st.subheader("Average Severity by Weather Condition")
    weather_sev = top_weather_severity(filtered_df)
    st.bar_chart(weather_sev)

# =============================
# TAB 4: GEOSPATIAL ANALYSIS
# =============================
with tabs[3]:
    st.subheader("Accident Hotspots")

    MAP_POINTS = 5000
    map_df = (
        filtered_df[["Start_Lat", "Start_Lng"]]
        .dropna()
        .sample(min(MAP_POINTS, len(filtered_df)), random_state=42)
        .rename(columns={"Start_Lat": "lat", "Start_Lng": "lon"})
    )

    st.map(map_df)

    st.subheader("Top 5 Accident-Prone States")
    st.bar_chart(filtered_df["State"].value_counts().head(5))

# =============================
# TAB 5: HELP
# =============================
with tabs[4]:
    st.subheader("How to Use This Dashboard")

    st.markdown("""
    **Steps to explore the dashboard:**
    1. Use filters on the left to select State, Severity, Weather, or Month.
    2. Navigate through tabs for different analyses.
    3. Hover on charts for insights.
    4. Maps show accident hotspots using sampled data for performance.

    **Performance Optimization Applied:**
    - Column-level data loading  
    - Smart sampling for visuals  
    - Cached computations  
    - Efficient filtering  
    """)

st.success("✅ Milestone 4 Dashboard Ready & Optimized")