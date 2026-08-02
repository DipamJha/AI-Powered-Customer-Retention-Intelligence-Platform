import streamlit as st
import requests
import json

st.set_page_config(page_title="Churn Prediction", layout="wide")

st.title("Customer Churn Prediction")

API_URL = "http://localhost:8001"

st.markdown("Enter the customer's details below to predict their likelihood of churning.")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        
    with col2:
        st.subheader("Services")
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        
    with col3:
        st.subheader("Account & Billing")
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
        total = st.number_input("Total Charges ($)", min_value=0.0, value=600.0)

    submitted = st.form_submit_button("Predict Churn Risk")

if submitted:
    payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }
    
    with st.spinner("Analyzing..."):
        try:
            response = requests.post(f"{API_URL}/predict", json=payload)
            if response.status_code == 200:
                result = response.json()
                
                st.subheader("Prediction Results")
                r_col1, r_col2, r_col3 = st.columns(3)
                
                with r_col1:
                    st.metric("Churn Probability", f"{result['churn_probability']:.1%}")
                
                with r_col2:
                    risk_color = "red" if result['risk_category'] == "High" else ("orange" if result['risk_category'] == "Medium" else "green")
                    st.markdown(f"### Risk Category: <span style='color:{risk_color}'>{result['risk_category']}</span>", unsafe_allow_html=True)
                
                with r_col3:
                    will_churn = "Yes" if result['predicted_class'] == 1 else "No"
                    st.metric("Predicted to Churn", will_churn)
                    
            else:
                st.error(f"Error from API: {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to API. Is the FastAPI server running?")
