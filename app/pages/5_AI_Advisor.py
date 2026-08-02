import streamlit as st
import requests
import json

st.set_page_config(page_title="AI Retention Advisor", layout="wide")

st.title("Generative AI Retention Advisor")

API_URL = "http://localhost:8001"

st.markdown("Use Google's Gemini AI to generate personalized retention strategies based on churn risk and SHAP explanations.")

with st.form("ai_advisor_form"):
    st.markdown("### Customer Details")
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=2)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, value=95.0)
        total = st.number_input("Total Charges ($)", min_value=0.0, value=190.0)
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
    with col2:
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

    # defaults
    partner = "No"
    dependents = "No"
    phone = "Yes"
    multiple = "No"
    backup = "No"
    protection = "No"
    tv = "Yes"
    movies = "Yes"
    paperless = "Yes"
    
    submitted = st.form_submit_button("Generate AI Recommendation")

if submitted:
    payload = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": tech_support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total
    }
    
    with st.spinner("AI is analyzing customer profile and generating recommendation..."):
        try:
            response = requests.post(f"{API_URL}/recommend", json=payload)
            if response.status_code == 200:
                result = response.json()
                
                st.subheader("AI Recommendation")
                
                risk_color = "red" if result['risk_category'] == "High" else ("orange" if result['risk_category'] == "Medium" else "green")
                st.markdown(f"**Customer Risk Level:** <span style='color:{risk_color}'>{result['risk_category']}</span>", unsafe_allow_html=True)
                
                st.info(result['recommendation'])
                
            else:
                st.error(f"Error from API: {response.text}")
        except Exception as e:
            st.error(f"Failed to connect to API: {e}. Is the server running and GEMINI_API_KEY set?")
