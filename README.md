# AI-Powered Customer Retention Intelligence Platform

![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.14.0-0194E2.svg?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36.0-FF4B4B.svg?logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-blue)
![Gemini](https://img.shields.io/badge/Google%20Gemini-Generative%20AI-orange)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Overview

**AI-Powered Customer Retention Intelligence Platform** is an end-to-end, production-ready machine learning solution designed to predict customer churn, explain prediction drivers, and generate actionable retention strategies using Explainable AI and Generative AI.

The platform combines Machine Learning, MLOps, Explainable AI (SHAP), FastAPI, Streamlit, Docker, and Google Gemini to deliver a complete enterprise-style customer retention workflow.

---

## Business Impact

From a business stakeholder perspective, this platform delivers massive value by moving beyond simple predictions to generating actionable interventions:
* **Revenue Protection**: By accurately identifying high-risk customers before they cancel, the business can proactively intervene, protecting recurring revenue.
* **Explainable Decision-Making**: Instead of relying on a "black box," operations teams can see exactly *why* a customer is at risk (e.g., high monthly charges combined with a month-to-month contract).
* **AI-Driven Intervention Strategies**: Utilizing GenAI to instantly draft personalized retention offers reduces the cognitive load on customer success agents, enabling them to act faster with tailored incentives.
* **Customer Retention Improvements**: Transforming raw data into a targeted retention pipeline directly lowers churn rates and increases Customer Lifetime Value (LTV).

---

## Screenshots

<div align="center">
  
  ![Dashboard Overview](https://via.placeholder.com/800x400.png?text=Dashboard+Overview)
  *Dashboard Overview: Real-time KPIs and customer segmentation*

  ![Prediction Page](https://via.placeholder.com/800x400.png?text=Prediction+Page)
  *Prediction Page: Real-time churn risk calculation*

  ![SHAP Explainability](https://via.placeholder.com/800x400.png?text=SHAP+Explainability)
  *SHAP Explainability: Waterfall plot of churn drivers*

  ![AI Advisor](https://via.placeholder.com/800x400.png?text=AI+Advisor)
  *AI Advisor: GenAI generating a targeted retention strategy*

</div>

---

## Capability Matrix

| Capability             | Supported | Description |
| ---------------------- | :-------: | ----------- |
| Churn Prediction       | ✅ | High-accuracy ML classification models |
| SHAP Explainability    | ✅ | Local & Global feature importance |
| MLflow Tracking        | ✅ | End-to-end experiment logging & artifacts |
| FastAPI APIs           | ✅ | Robust, scalable RESTful inference |
| Streamlit Dashboard    | ✅ | Interactive data & business insights UI |
| Docker Deployment      | ✅ | Containerized for cross-platform portability |
| Gemini Recommendations | ✅ | GenAI-powered retention strategies |
| Automated Testing      | ✅ | Pytest unit and integration suites |

---

## Architecture & Data Flow

```mermaid
graph TD
    A[Raw Customer Data] --> B[Data Cleaning & Validation]
    B --> C[Feature Engineering & Scaling]
    C --> D[Class Imbalance Handling <br/> SMOTE / Class Weights]
    
    subgraph Model Training & MLOps
        D --> E[Model Training]
        E --> F[MLflow Experiment Tracking]
        F --> G[Model Selection]
        G --> H[Saved Pipeline Artifact]
    end
    
    subgraph Production Serving
        H --> I[FastAPI Backend]
        I --> J[SHAP Explainability Layer]
        J --> K[Google Gemini AI Advisor]
    end
    
    subgraph User Interface
        I --> L[Streamlit Dashboard]
        J --> L
        K --> L
    end
```

---

## Model Performance & Training Workflow

The platform evaluates multiple machine learning algorithms while addressing class imbalance through Class Weights and SMOTE.

### Model Metrics Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression (Winning Model)** | **80.17%** | **64.79%** | **55.61%** | **59.85%** | **84.03%** |
| Random Forest (Class Weights) | 76.11% | - | - | 58.41% | - |
| Random Forest (SMOTE) | 77.82% | - | - | 57.72% | - |
| XGBoost (Baseline) | 77.18% | - | - | 55.23% | - |
| XGBoost (Class Weights) | 74.20% | - | - | 57.54% | - |

### Why the Winning Model Was Selected
While complex ensembles like XGBoost and Random Forest were tested, the **Logistic Regression** pipeline emerged as the winning model.
* **F1-Score (59.85%)**: In imbalanced datasets, F1-Score is crucial for balancing false positives and false negatives. Logistic regression achieved the highest harmonic mean of precision and recall.
* **ROC-AUC (84.03%)**: Demonstrated superior ability to probabilistically rank customers by risk.
* **Interpretability**: Linear models offer excellent baseline interpretability, complementing the SHAP explainer.
* **Production Suitability**: Faster inference times, lower memory footprint, and highly stable during scaling compared to deep tree ensembles.

---

## Processing Pipeline & Key Features

### 1. Data Preprocessing & Feature Engineering
Custom Scikit-Learn transformers generate business-oriented features:
* **Tenure Buckets**: Categorized into 0–12, 12–24, 24–48, and 48+ months.
* **Customer Value Segments**: Classification based on spending behavior.
* **Charge Ratios**: Monthly-to-Total charge ratio capturing billing patterns.
* **One-Hot Encoding**: Applied to Contract Type, Payment Method, Internet Service, etc.

### 2. Class Imbalance Strategy
To address the challenge of churn datasets containing significantly fewer churned customers:
* Baseline Training
* Class Weight Balancing
* SMOTE Oversampling

### 3. Explainable AI (XAI)
* Global feature importance
* Local customer-level explanations (SHAP waterfall and summary plots)
* Driver analysis for churn predictions

### 4. MLOps Integration (MLflow)
* MLflow experiment tracking and hyperparameter logging
* Model artifact management and versioning
* Pipeline serialization using Joblib

---

## API Documentation & Usage Examples

The selected model is exposed through **FastAPI** with strict request validation using Pydantic schemas. Swagger UI is available at `http://localhost:8001/docs`.

### 1. `GET /health`
Checks application health.
**Example Response:**
```json
{
  "status": "ok"
}
```

### 2. `POST /predict`
Predicts churn risk.
**Example Request:**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "No",
  "MultipleLines": "No phone service",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85,
  "TotalCharges": 29.85
}
```
**Example Response:**
```json
{
  "churn_probability": 0.7101,
  "predicted_class": 1,
  "risk_category": "High"
}
```

### 3. `POST /explain`
Identifies the most influential factors via SHAP.
**Example Response:**
```json
{
  "top_churn_drivers": [
    {"feature": "Contract_Month-to-month", "impact": 0.45},
    {"feature": "Tenure_0-12", "impact": 0.30}
  ],
  "top_retention_drivers": [
    {"feature": "InternetService_DSL", "impact": -0.15}
  ]
}
```

### 4. `POST /recommend`
Generates personalized GenAI recommendations.
**Example Response:**
```json
{
  "risk_category": "High",
  "recommendation": "Offer a 15% annual contract discount and schedule a proactive customer success call. Customer appears price-sensitive and may respond well to long-term plan incentives."
}
```

---

## Project Structure

```text
├── app/                  # Streamlit dashboard pages & UI components
├── data/                 # Raw and processed datasets (IBM Telco)
├── mlruns/               # MLflow experiment tracking logs & parameters
├── models/               # Joblib serialized models and preprocessing pipelines
├── src/                  # Core source code
│   ├── api/              # FastAPI application & Pydantic schemas
│   ├── data/             # Data ingestion and cleaning scripts
│   ├── features/         # Custom Scikit-learn feature transformers
│   ├── intelligence/     # SHAP Explainer and Gemini GenAI Advisor
│   └── models/           # Training scripts and model evaluation
├── tests/                # Pytest unit and integration tests for API
├── Dockerfile.api        # Docker container definition for FastAPI
├── Dockerfile.streamlit  # Docker container definition for Streamlit
├── docker-compose.yml    # Orchestration configuration for multi-container deployment
└── requirements.txt      # Python dependencies
```

---

## Setup Instructions

### Prerequisites
* Python 3.12+
* Docker & Docker Compose
* Google Gemini API Key

### Local Setup (Without Docker)

1. **Create Virtual Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   # Windows: .\.venv\Scripts\Activate.ps1
   ```
2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Download Dataset & Train Model**
   ```bash
   python download_dataset.py
   export PYTHONPATH="." # Windows: $env:PYTHONPATH="."
   python src/models/train_model.py
   ```
4. **Run FastAPI Backend**
   ```bash
   export GEMINI_API_KEY="your-api-key"
   uvicorn src.api.main:app --host 127.0.0.1 --port 8001 --env-file .env
   ```
5. **Run Streamlit Dashboard (In a new terminal)**
   ```bash
   streamlit run app/main.py
   ```

### Docker Setup

1. **Create `.env` file**
   ```env
   GEMINI_API_KEY=your-api-key
   ```
2. **Start Containers**
   ```bash
   docker-compose up --build -d
   ```
3. **Access Services**
   * Streamlit Dashboard: `http://localhost:8501`
   * FastAPI Docs: `http://localhost:8001/docs` (Local) or `http://localhost:8000/docs` (Docker)

---

## Resume Highlights & Skills Demonstrated

This platform was designed to simulate a real-world enterprise customer retention solution rather than a traditional academic churn prediction notebook. It highlights robust, production-ready engineering across the full machine learning lifecycle:

* **AI Engineering**: Designing intelligence layers leveraging both traditional ML classification and Generative AI (LLMs) to synthesize complex numeric predictions into natural language.
* **MLOps**: Building reproducible scikit-learn pipelines with integrated MLflow tracking for experiment reproducibility and artifact serialization.
* **Explainable AI (XAI)**: Deep expertise in model interpretability using SHAP to establish trust and transparency in black-box models.
* **API Development**: Creating high-performance RESTful services using FastAPI and asynchronous architecture with strict Pydantic validation.
* **Production ML Pipelines**: Managing data ingestion, custom feature engineering, imbalanced class handling (SMOTE), and model serving seamlessly.
* **Deployment & Containerization**: Writing robust Dockerfiles and Docker Compose orchestrations for multi-service cloud portability.
