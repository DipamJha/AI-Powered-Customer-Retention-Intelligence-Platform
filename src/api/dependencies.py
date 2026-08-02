import os
import joblib
from fastapi import HTTPException
from src.intelligence.explainer import ChurnExplainer
from src.intelligence.ai_advisor import AIAdvisor

_model = None
_explainer = None
_ai_advisor = None

def get_model():
    global _model
    if _model is None:
        model_path = os.path.join("models", "retention_pipeline.pkl")
        if not os.path.exists(model_path):
            raise HTTPException(status_code=503, detail="Model pipeline not found. Run training script first.")
        _model = joblib.load(model_path)
    return _model

def get_explainer():
    global _explainer
    if _explainer is None:
        model = get_model()
        _explainer = ChurnExplainer(model)
    return _explainer

def get_ai_advisor():
    global _ai_advisor
    if _ai_advisor is None:
        _ai_advisor = AIAdvisor()
    return _ai_advisor
