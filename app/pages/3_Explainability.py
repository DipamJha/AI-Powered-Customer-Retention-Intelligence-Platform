import streamlit as st
import requests
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Explainability (SHAP)", layout="wide")

st.title("Explainability & Top Churn Drivers")

API_URL = "http://localhost:8001"

st.markdown("Enter a customer's details to understand exactly **why** they are predicted to churn (or stay).")

with st.form("explain_form"):
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=2)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, value=85.0)
        total = st.number_input("Total Charges ($)", min_value=0.0, value=170.0)
    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

    # Default hidden fields to make payload complete
    partner = "No"
    dependents = "No"
    phone = "Yes"
    multiple = "No"
    security = "No"
    backup = "No"
    protection = "No"
    support = "No"
    tv = "Yes"
    movies = "Yes"
    paperless = "Yes"
    
    submitted = st.form_submit_button("Generate SHAP Explanation")

if submitted:
    payload = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total
    }
    
    with st.spinner("Calculating SHAP values..."):
        try:
            response = requests.post(f"{API_URL}/explain", json=payload)
            if response.status_code == 200:
                result = response.json()
                
                st.subheader("Top Drivers Increasing Churn Risk")
                if result["top_churn_drivers"]:
                    df_churn = pd.DataFrame(result["top_churn_drivers"])
                    fig_churn = px.bar(df_churn, x="impact", y="feature", orientation='h', 
                                     title="Factors Increasing Risk", color_discrete_sequence=['red'])
                    st.plotly_chart(fig_churn, use_container_width=True)
                else:
                    st.info("No significant positive drivers found.")
                    
                st.subheader("Top Drivers Decreasing Churn Risk (Retention Factors)")
                if result["top_retention_drivers"]:
                    df_ret = pd.DataFrame(result["top_retention_drivers"])
                    # Make impact positive for plotting length, but color differently
                    df_ret["abs_impact"] = df_ret["impact"].abs()
                    fig_ret = px.bar(df_ret, x="abs_impact", y="feature", orientation='h',
                                     title="Factors Decreasing Risk", color_discrete_sequence=['green'])
                    st.plotly_chart(fig_ret, use_container_width=True)
                else:
                    st.info("No significant negative drivers found.")
                    
            else:
                st.error(f"Error from API: {response.text}")
        except Exception as e:
            st.error(f"Failed to connect to API: {e}")
