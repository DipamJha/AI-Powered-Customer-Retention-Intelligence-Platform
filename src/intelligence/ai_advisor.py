import os
from google import genai
from google.genai import types

class AIAdvisor:
    def __init__(self):
        # The SDK automatically picks up GEMINI_API_KEY from environment
        self.client = genai.Client()
        self.model_id = "gemini-2.5-flash"
        
    def generate_recommendation(self, customer_profile: dict, churn_prob: float, shap_drivers: dict) -> str:
        risk_level = "High" if churn_prob > 0.7 else ("Medium" if churn_prob > 0.4 else "Low")
        
        prompt = f"""
        You are an AI Customer Retention Advisor for a telecommunications company.
        Review the following customer profile and churn risk assessment, then generate a personalized retention recommendation.
        Keep the recommendation business-focused, actionable, and concise (under 4 sentences).

        Customer Profile:
        {customer_profile}

        Risk Assessment:
        - Churn Probability: {churn_prob:.2%}
        - Risk Category: {risk_level}
        
        Top Churn Drivers (Features increasing risk):
        {shap_drivers.get('top_churn_drivers', [])}

        Top Retention Drivers (Features decreasing risk):
        {shap_drivers.get('top_retention_drivers', [])}

        Based on these specific drivers, provide a clear, natural-language recommendation for what offer or action the customer success team should take to retain this customer.
        """
        
        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.4,
                )
            )
            return response.text
        except Exception as e:
            return f"Error generating AI recommendation: {str(e)}. Fallback: Offer standard loyalty discount."
