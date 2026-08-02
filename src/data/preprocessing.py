import pandas as pd
import numpy as np

def load_data(file_path: str) -> pd.DataFrame:
    """Loads the dataset from the given path."""
    return pd.read_csv(file_path)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the Telco Churn dataset:
    - Replaces empty strings in TotalCharges with NaN and drops them.
    - Converts TotalCharges to numeric.
    - Drops customerID as it's not a predictive feature.
    - Encodes the target variable (Churn).
    """
    df = df.copy()
    
    # Handle TotalCharges
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", np.nan))
        df.dropna(subset=["TotalCharges"], inplace=True)
    
    # Drop CustomerID if exists
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)
        
    # Target encoding
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
        
    return df

def get_preprocessed_data(file_path: str) -> pd.DataFrame:
    """Convenience function to load and clean data."""
    df = load_data(file_path)
    return clean_data(df)
