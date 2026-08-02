import shap
import pandas as pd
import numpy as np

class ChurnExplainer:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.classifier = pipeline.named_steps["classifier"]
        
        # Determine model type for SHAP
        # Use TreeExplainer for RF/XGBoost, LinearExplainer for LR
        model_type = type(self.classifier).__name__
        if "RandomForest" in model_type or "XGB" in model_type:
            self.explainer = shap.TreeExplainer(self.classifier)
        else:
            n_features = self.classifier.coef_.shape[1]
            dummy_background = np.zeros((1, n_features))
            self.explainer = shap.LinearExplainer(self.classifier, dummy_background)
            
    def get_transformed_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Helper to get transformed features from pipeline before classifier"""
        # Transform through all steps except the last one (classifier)
        X_trans = X.copy()
        for name, step in self.pipeline.steps[:-1]:
            if name != "smote": # Skip SMOTE for inference
                X_trans = step.transform(X_trans)
                
        # Try to get feature names
        try:
            preprocessor = self.pipeline.named_steps["features"].named_steps["preprocessor"]
            cat_names = preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out()
            num_names = preprocessor.transformers_[0][2] # numeric features list
            all_names = list(num_names) + list(cat_names)
            
            # If it's a sparse matrix, convert to dense
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
                
            return pd.DataFrame(X_trans, columns=all_names, index=X.index)
        except Exception as e:
            # Fallback if feature extraction fails
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
            return pd.DataFrame(X_trans, index=X.index)

    def explain_instance(self, X_instance: pd.DataFrame):
        """Returns SHAP values for a single instance"""
        X_trans = self.get_transformed_features(X_instance)
        shap_values = self.explainer(X_trans)
        
        # Format the top drivers
        # Extract values for class 1 (churn)
        if isinstance(shap_values.values, list): # RF returns list of arrays
             vals = shap_values.values[1][0]
        elif len(shap_values.values.shape) == 3: # Some versions/models
             vals = shap_values.values[0, :, 1]
        else:
             vals = shap_values.values[0]
             
        feature_names = X_trans.columns.tolist()
        
        # Combine feature names and shap values
        drivers = sorted(zip(feature_names, vals), key=lambda x: abs(x[1]), reverse=True)
        
        top_positive = [{"feature": f, "impact": float(v)} for f, v in drivers if v > 0][:3]
        top_negative = [{"feature": f, "impact": float(v)} for f, v in drivers if v < 0][:3]
        
        return {
            "top_churn_drivers": top_positive,
            "top_retention_drivers": top_negative
        }
