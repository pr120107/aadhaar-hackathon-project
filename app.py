import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_loader import get_master_dataframe
from src.analysis_engine import calculate_migration_pressure, predict_biometric_demand

# Page Configuration
st.set_page_config(page_title="Aadhaar Drishti Analytics", layout="wide", page_icon="🇮🇳")

# Title
st.title("🇮🇳 Aadhaar Drishti: Societal Trends & Predictive Analytics")
st.markdown("### Unlocking patterns in Migration, Enrolment, and Infrastructure Demand")

# Load Data (Cached to run fast)
@st.cache_data
def load_data():
    return get_master_dataframe()

with st.spinner('Loading and Merging 12 Datasets...'):
    df = load_data()

if df.empty:
    st.error("Could not load data. Please check if CSV files are in the 'data' folder.")
    st.stop()

# Sidebar
st.sidebar.header("🔍 Filter Dashboard")
states = list(df['state'].unique())
selected_state = st.sidebar.selectbox("Select State", states)

# Filter Data
state_df = df[df['state'] == selected_state]

# --- KPI Section ---
total_enrol = state_df['age_0_5'].sum() + state_df['age_5_17'].sum() + state_df['age_18_greater'].sum()
total_demo = state_df['demo_age_5_17'].sum() + state_df['demo_age_17'].sum()
total_bio = state_df['bio_age_5_17'].sum() + state_df['bio_age_17'].sum()

col1, col2, col3 = st.columns(3)
col1.metric("Total Enrolments", f"{total_enrol:,}", "New Residents")
col2.metric("Demographic Updates", f"{total_demo:,}", "Migration/Corrections")
col3.metric("Biometric Updates", f"{total_bio:,}", "Mandatory Aging Updates")

st.markdown("---")

# --- Tabbed View for Clean Layout ---
tab1, tab2, tab3 = st.tabs(["📍 Migration Trends", "📈 Age & Service Analysis", "🤖 AI Demand Predictor"])

with tab1:
    st.subheader(f"Migration Patterns in {selected_state}")
    st.write("Districts with high 'Demographic Updates' relative to 'New Enrolments' suggest high inward migration.")
    
    # Get Hotspots
    hotspots = calculate_migration_pressure(state_df)
    
    # Chart
    fig_mig = px.bar(hotspots, x='total_demo_update', y=hotspots.index.get_level_values(1),
                     orientation='h',
                     title="Top Districts by Update Activity (Migration Proxy)",
                     labels={'y': 'District', 'total_demo_update': 'Volume of Demographic Updates'},
                     color='migration_index')
    st.plotly_chart(fig_mig, use_container_width=True)

with tab2:
    st.subheader("Demographic vs Biometric Trends over Time")
    
    # Aggregate by Date
    trend_df = state_df.groupby('date')[['age_0_5', 'demo_age_17', 'bio_age_5_17']].sum().reset_index()
    
    fig_trend = px.line(trend_df, x='date', y=['age_0_5', 'demo_age_17', 'bio_age_5_17'],
                        title="Timeline of Activities",
                        labels={'value': 'Count', 'date': 'Date', 'variable': 'Service Type'})
    st.plotly_chart(fig_trend, use_container_width=True)

with tab3:
    st.subheader("🔮 Operational Resource Planner")
    st.write("Predict the number of mandatory biometric updates for next month to allocate Kits/Staff.")
    
    districts = list(state_df['district'].unique())
    selected_dist = st.selectbox("Select District to Forecast", districts)
    
    if st.button("Run Prediction Model"):
        prediction = predict_biometric_demand(state_df, selected_dist)
        
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Predicted Biometric Demand (Next Month)", f"{prediction} Residents")
        with c2:
            if prediction > 500:
                st.error("⚠️ High Load Alert: Recommend deploying mobile enrolment vans.")
            else:
                st.success("✅ Standard Load: Current center capacity sufficient.")