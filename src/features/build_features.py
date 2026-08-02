import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer to engineer new features:
    - tenure_bucket
    - monthly_to_total_ratio
    """
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X = X.copy()
        
        # Tenure buckets (0-12, 13-24, 25-48, 49-60, 61+)
        if "tenure" in X.columns:
            conditions = [
                (X["tenure"] <= 12),
                (X["tenure"] > 12) & (X["tenure"] <= 24),
                (X["tenure"] > 24) & (X["tenure"] <= 48),
                (X["tenure"] > 48) & (X["tenure"] <= 60),
                (X["tenure"] > 60)
            ]
            choices = ["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5+yr"]
            X["tenure_bucket"] = np.select(conditions, choices, default="Unknown")
            
        # Monthly to Total Ratio
        if "MonthlyCharges" in X.columns and "TotalCharges" in X.columns:
            # Add a small epsilon to avoid division by zero
            X["monthly_to_total_ratio"] = X["MonthlyCharges"] / (X["TotalCharges"] + 1e-5)
            
        # High value customer indicator (Top 25% of Monthly Charges usually > $89)
        if "MonthlyCharges" in X.columns:
            X["high_value_customer"] = (X["MonthlyCharges"] > 89.0).astype(int)
            
        return X

def build_preprocessor() -> ColumnTransformer:
    """
    Builds the ColumnTransformer for scaling and encoding.
    """
    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "monthly_to_total_ratio"]
    
    # We will exclude the target 'Churn' from features
    categorical_features = [
        "gender", "SeniorCitizen", "Partner", "Dependents", 
        "PhoneService", "MultipleLines", "InternetService", 
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", 
        "TechSupport", "StreamingTV", "StreamingMovies", 
        "Contract", "PaperlessBilling", "PaymentMethod",
        "tenure_bucket", "high_value_customer"
    ]
    
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor

def get_feature_pipeline() -> Pipeline:
    """
    Returns the complete feature engineering pipeline.
    """
    return Pipeline(steps=[
        ("feature_engineer", FeatureEngineer()),
        ("preprocessor", build_preprocessor())
    ])
