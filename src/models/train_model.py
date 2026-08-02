import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import mlflow
import mlflow.sklearn

from src.data.preprocessing import get_preprocessed_data
from src.features.build_features import get_feature_pipeline

def evaluate_model(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }

def train_and_evaluate(data_path: str, model_save_path: str):
    print("Loading and preprocessing data...")
    df = get_preprocessed_data(data_path)
    
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    feature_pipeline = get_feature_pipeline()
    
    # Define models to test
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest_Weighted": RandomForestClassifier(class_weight="balanced", random_state=42),
        "XGBoost_Baseline": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42),
        "XGBoost_Weighted": XGBClassifier(scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(), use_label_encoder=False, eval_metric="logloss", random_state=42)
    }
    
    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
    mlflow.set_experiment("Customer_Retention_Churn")
    
    best_f1 = 0
    best_model_name = ""
    best_pipeline = None
    
    print("Starting MLflow tracking...")
    for model_name, classifier in models.items():
        with mlflow.start_run(run_name=model_name):
            print(f"Training {model_name}...")
            
            # Using ImbPipeline allows adding SMOTE if desired, here just normal pipeline
            pipeline = ImbPipeline(steps=[
                *feature_pipeline.steps,
                ("classifier", classifier)
            ])
            
            pipeline.fit(X_train, y_train)
            
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            
            metrics = evaluate_model(y_test, y_pred, y_prob)
            
            mlflow.log_params({"model": model_name})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, "model", serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE)
            
            print(f"{model_name} Metrics: {metrics}")
            
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_model_name = model_name
                best_pipeline = pipeline

    # SMOTE pipeline
    with mlflow.start_run(run_name="RandomForest_SMOTE"):
        print("Training RandomForest_SMOTE...")
        smote_pipeline = ImbPipeline(steps=[
            *feature_pipeline.steps,
            ("smote", SMOTE(random_state=42)),
            ("classifier", RandomForestClassifier(random_state=42))
        ])
        
        smote_pipeline.fit(X_train, y_train)
        y_pred = smote_pipeline.predict(X_test)
        y_prob = smote_pipeline.predict_proba(X_test)[:, 1]
        
        metrics = evaluate_model(y_test, y_pred, y_prob)
        mlflow.log_params({"model": "RandomForest_SMOTE"})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(smote_pipeline, "model", serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE)
        print(f"RandomForest_SMOTE Metrics: {metrics}")
        
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model_name = "RandomForest_SMOTE"
            best_pipeline = smote_pipeline
            
    print(f"Best Model: {best_model_name} with F1: {best_f1}")
    
    # Save best model pipeline
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(best_pipeline, model_save_path)
    print(f"Best pipeline saved to {model_save_path}")

if __name__ == "__main__":
    data_path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    model_save_path = os.path.join("models", "retention_pipeline.pkl")
    train_and_evaluate(data_path, model_save_path)
