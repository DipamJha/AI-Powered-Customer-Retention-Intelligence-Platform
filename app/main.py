import streamlit as st

st.set_page_config(
    page_title="Customer Retention Intelligence",
    page_icon="🏢",
    layout="wide",
)

st.title("AI-Powered Customer Retention Intelligence Platform")

st.markdown("""
Welcome to the enterprise Customer Retention Intelligence Platform.

This platform empowers your Customer Success and Retention teams to:
* **Predict** which customers are at risk of churning.
* **Explain** the specific factors driving a customer's decision.
* **Recommend** personalized, AI-driven retention strategies.
* **Analyze** global churn trends and revenue at risk.

### Navigation
Please use the sidebar to navigate to:
- **1. Dashboard Overview**: High-level metrics and KPIs.
- **2. Prediction**: Predict churn risk for an individual customer.
- **3. Explainability**: Deep dive into SHAP values for global and local insights.
- **4. Business Insights**: Analyze top churn drivers and customer segments.
- **5. AI Advisor**: Get Generative AI-powered retention recommendations.
""")
