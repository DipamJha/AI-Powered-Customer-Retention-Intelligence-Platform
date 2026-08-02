import streamlit as st
import pandas as pd
import os
import plotly.express as px

st.set_page_config(page_title="Business Insights", layout="wide")

st.title("Business Insights & Segmentation")

@st.cache_data
def load_data():
    path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

df = load_data()

if df.empty:
    st.warning("Data not found.")
else:
    # Basic data prep for visualization
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", "0"))
    
    st.subheader("Churn by Contract Type")
    contract_churn = df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
    fig_contract = px.bar(contract_churn, x="Contract", y="Count", color="Churn", barmode="group",
                         color_discrete_map={"Yes": "red", "No": "blue"})
    st.plotly_chart(fig_contract, use_container_width=True)
    
    st.subheader("Churn by Tenure")
    fig_tenure = px.histogram(df, x="tenure", color="Churn", nbins=20, barmode="overlay", 
                             opacity=0.7, color_discrete_map={"Yes": "red", "No": "blue"})
    st.plotly_chart(fig_tenure, use_container_width=True)
    
    st.subheader("Revenue Impact Analysis")
    revenue_churn = df.groupby("Churn")["MonthlyCharges"].sum().reset_index()
    fig_rev = px.pie(revenue_churn, values="MonthlyCharges", names="Churn", 
                     title="Total Monthly Revenue by Churn Status",
                     color="Churn", color_discrete_map={"Yes": "red", "No": "blue"})
    st.plotly_chart(fig_rev, use_container_width=True)
    
    st.subheader("Insights summary")
    st.markdown("""
    - **Contract**: Month-to-month contracts have the highest churn rate. Migrating customers to 1 or 2-year contracts is a key retention strategy.
    - **Tenure**: Churn is highest in the first 1-5 months. Early onboarding and engagement are critical.
    - **Revenue**: High monthly charges combined with month-to-month contracts are significant indicators of flight risk.
    """)
