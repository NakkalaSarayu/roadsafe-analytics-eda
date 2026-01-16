import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Page & Style Configuration
# -----------------------------
st.set_page_config(
    page_title="RoadSafe Analytics Dashboard",
    layout="wide"
)
sns.set_style("whitegrid")

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_parquet("US_Accidents_clean.parquet")

df = load_data()

# -----------------------------
# Sidebar Filters
# -----------------------------
st.sidebar.header("🔎 Filters")

# State filter
selected_state = st.sidebar.selectbox(
    "Select State",
    options=["All"] + sorted(df["State"].dropna().unique())
)

# Severity filter
selected_severity = st.sidebar.multiselect(
    "Select Severity",
    options=sorted(df["Severity"].unique()),
    default=sorted(df["Severity"].unique())
)

# Weather filter
selected_weather = st.sidebar.multiselect(
    "Select Weather Condition",
    options=sorted(df["Weather_Condition"].dropna().unique()),
    default=sorted(df["Weather_Condition"].dropna().unique())
)

# Apply filters
filtered_df = df.copy()

if selected_state != "All":
    filtered_df = filtered_df[filtered_df["State"] == selected_state]

filtered_df = filtered_df[filtered_df["Severity"].isin(selected_severity)]
filtered_df = filtered_df[filtered_df["Weather_Condition"].isin(selected_weather)]

# -----------------------------
# App Title
# -----------------------------
st.title("🚦 RoadSafe Analytics Dashboard")
st.write("US Road Accidents – Exploratory, Geospatial & Statistical Analysis")
st.write("Filtered dataset size:", filtered_df.shape)

# -----------------------------
# Create Tabs
# -----------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "📈 Univariate Analysis",
    "🔁 Bivariate Analysis",
    "🧠 Multivariate Analysis",
    "🗺️ Geospatial Analysis",
    "❓ Help"
])

# =================================================
# TAB 1: OVERVIEW
# =================================================
with tab1:
    st.header("📊 Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Accidents", f"{len(filtered_df):,}")
    col2.metric("Most Accident-Prone State", filtered_df["State"].mode()[0])
    col3.metric("Peak Accident Hour", filtered_df["Hour"].mode()[0])

    st.subheader("Accident Severity Distribution")
    st.bar_chart(filtered_df["Severity"].value_counts().sort_index())

    st.subheader("Accidents by Hour")
    st.bar_chart(filtered_df["Hour"].value_counts().sort_index())

# =================================================
# TAB 2: UNIVARIATE ANALYSIS
# =================================================
with tab2:
    st.header("📈 Univariate Analysis")

    st.subheader("Accidents by Day of Week")
    st.bar_chart(filtered_df["Weekday"].value_counts())

    st.subheader("Accidents by Month")
    st.bar_chart(filtered_df["Month"].value_counts().sort_index())

    st.subheader("Temperature Distribution")
    fig, ax = plt.subplots()
    sns.histplot(filtered_df["Temperature(F)"].dropna(), bins=30, kde=True, ax=ax)
    ax.set_xlabel("Temperature (°F)")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)

# =================================================
# TAB 3: BIVARIATE ANALYSIS
# =================================================
with tab3:
    st.header("🔁 Bivariate Analysis")

    st.subheader("Severity vs Visibility")
    fig, ax = plt.subplots()
    sns.boxplot(
        x="Severity",
        y="Visibility(mi)",
        data=filtered_df,
        hue="Severity",
        legend=False,
        ax=ax
    )
    ax.set_xlabel("Severity")
    ax.set_ylabel("Visibility (miles)")
    st.pyplot(fig)

    st.subheader("Average Severity by Weather Condition")
    weather_severity = (
        filtered_df.groupby("Weather_Condition")["Severity"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    st.bar_chart(weather_severity)

# =================================================
# TAB 4: MULTIVARIATE ANALYSIS
# =================================================
with tab4:
    st.header("🧠 Multivariate Analysis")

    st.subheader("Correlation Heatmap")

    corr_columns = [
        "Severity",
        "Visibility(mi)",
        "Temperature(F)",
        "Humidity(%)"
    ]

    corr_df = filtered_df[corr_columns].corr()

    fig, ax = plt.subplots()
    sns.heatmap(
        corr_df,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )
    st.pyplot(fig)

# =================================================
# TAB 5: GEOSPATIAL ANALYSIS
# =================================================
with tab5:
    st.header("🗺️ Geospatial Analysis")

    st.subheader("Accident Hotspots (Sampled)")
    sample_df = filtered_df.sample(10000, random_state=42)

    map_df = sample_df.rename(columns={
        "Start_Lat": "lat",
        "Start_Lng": "lon"
    })

    st.map(map_df[["lat", "lon"]])

    st.subheader("Top 5 Accident-Prone States")
    st.bar_chart(filtered_df["State"].value_counts().head(5))

# =================================================
# TAB 6: HELP
# =================================================
with tab6:
    st.header("❓ How to Use This Dashboard")

    st.markdown("""
    ### 🔎 Filters
    - Use the **sidebar** to filter by State, Severity, and Weather.
    - All visualizations update dynamically based on selected filters.

    ### 📊 Tabs Overview
    - **Overview**: High-level KPIs and accident trends.
    - **Univariate**: Single-variable distributions.
    - **Bivariate**: Relationships between two variables.
    - **Multivariate**: Correlation heatmap across multiple factors.
    - **Geospatial**: Interactive accident hotspot maps.

    ### 🧠 Key Insights
    - Peak accidents occur during specific hours.
    - Lower visibility is associated with higher severity.
    - Weather conditions such as rain and fog increase accident severity.

    ### 🛠️ Tip
    - Start with the Overview tab, then explore deeper using filters.
    """)

    st.success("Milestone 3 Streamlit Dashboard Completed Successfully 🎉")
