import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Dashboard Overview", layout="wide")

st.title("Dashboard Overview")

@st.cache_data
def load_data():
    path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

df = load_data()

if df.empty:
    st.warning("Dataset not found. Please run the data download script first.")
else:
    total_customers = len(df)
    
    # Calculate churn rate safely
    if "Churn" in df.columns:
        churned = len(df[df["Churn"] == "Yes"])
        churn_rate = churned / total_customers * 100
        retention_rate = 100 - churn_rate
    else:
        churn_rate, retention_rate = 0, 0
        
    # Calculate Revenue at risk
    if "MonthlyCharges" in df.columns and "Churn" in df.columns:
        revenue_at_risk = df[df["Churn"] == "Yes"]["MonthlyCharges"].sum()
    else:
        revenue_at_risk = 0.0

    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", f"{total_customers:,}")
    with col2:
        st.metric("Churn Rate", f"{churn_rate:.1f}%")
    with col3:
        st.metric("Retention Rate", f"{retention_rate:.1f}%")
    with col4:
        st.metric("Monthly Revenue at Risk", f"${revenue_at_risk:,.2f}")
        
    st.markdown("---")
    st.subheader("Customer Base Snapshot")
    st.dataframe(df.head(10))
