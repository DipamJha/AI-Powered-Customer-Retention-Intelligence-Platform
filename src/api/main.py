import pandas as pd
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging

from src.api.schemas import CustomerProfile, PredictionResponse, ExplainResponse, RecommendResponse
from src.api.dependencies import get_model, get_explainer, get_ai_advisor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Customer Retention Intelligence API",
    description="API for churn prediction, explainability, and AI retention recommendations.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _get_risk_category(prob: float) -> str:
    if prob > 0.7: return "High"
    if prob > 0.4: return "Medium"
    return "Low"

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerProfile, model=Depends(get_model)):
    try:
        # Convert schema to DataFrame
        df = pd.DataFrame([customer.model_dump()])
        
        prob = model.predict_proba(df)[0][1]
        pred_class = model.predict(df)[0]
        
        return PredictionResponse(
            churn_probability=float(prob),
            predicted_class=int(pred_class),
            risk_category=_get_risk_category(prob)
        )
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail="Error making prediction")

@app.post("/explain", response_model=ExplainResponse)
def explain_prediction(customer: CustomerProfile, explainer=Depends(get_explainer)):
    try:
        df = pd.DataFrame([customer.model_dump()])
        explanation = explainer.explain_instance(df)
        return ExplainResponse(**explanation)
    except Exception as e:
        logger.error(f"Explain error: {str(e)}")
        raise HTTPException(status_code=500, detail="Error generating explanation")

@app.post("/recommend", response_model=RecommendResponse)
def recommend_retention_action(
    customer: CustomerProfile, 
    model=Depends(get_model), 
    explainer=Depends(get_explainer),
    advisor=Depends(get_ai_advisor)
):
    try:
        df = pd.DataFrame([customer.model_dump()])
        
        # Get probability
        prob = model.predict_proba(df)[0][1]
        risk_category = _get_risk_category(prob)
        
        # Get explanation
        explanation = explainer.explain_instance(df)
        
        # Get AI recommendation
        recommendation = advisor.generate_recommendation(
            customer_profile=customer.model_dump(),
            churn_prob=prob,
            shap_drivers=explanation
        )
        
        return RecommendResponse(
            risk_category=risk_category,
            recommendation=recommendation
        )
    except Exception as e:
        logger.error(f"Recommendation error: {str(e)}")
        raise HTTPException(status_code=500, detail="Error generating recommendation")
