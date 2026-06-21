import os
import shutil
import pandas as pd
import numpy as np

def clean_data():
    print("--- Task 1: Data Cleaning and Preprocessing ---")
    
    # 1. Define paths
    raw_src = r"C:\Users\Monish Kumar R\Downloads\Telco_Customer_Churn_Dataset .csv"
    raw_dest = "Telco_Customer_Churn_Dataset.csv"
    
    # Copy dataset to workspace if not already present
    if not os.path.exists(raw_dest):
        print(f"Copying dataset from {raw_src} to {raw_dest}...")
        shutil.copy(raw_src, raw_dest)
    else:
        print("Raw dataset already exists in the workspace.")
        
    # 2. Load dataset
    df = pd.read_csv(raw_dest)
    print(f"Original shape: {df.shape}")
    
    # 3. Handle missing values in TotalCharges
    # Replace empty spaces with NaN, convert to float, then fill NaN with 0.0 (since tenure is 0 for these)
    print("Cleaning 'TotalCharges'...")
    df['TotalCharges'] = df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Show rows with missing TotalCharges
    missing_mask = df['TotalCharges'].isna()
    num_missing = missing_mask.sum()
    print(f"Found {num_missing} missing values in TotalCharges (where tenure is typically 0).")
    if num_missing > 0:
        print(df[missing_mask][['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges']])
        
    # Impute missing values with 0.0 (as these are brand new customers with tenure = 0)
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
    
    # 4. Save Human-Readable Cleaned Dataset (for EDA)
    # This keeps values as categories but fixes missing values
    readable_dest = "cleaned_customer_churn_readable.csv"
    df.to_csv(readable_dest, index=False)
    print(f"Readable cleaned dataset saved to: {readable_dest}")
    
    # 5. One-Hot Encoding and Binary Encodings for Modeling
    # Map binary columns to 0 and 1
    binary_cols = {
        'gender': {'Female': 0, 'Male': 1},
        'Partner': {'No': 0, 'Yes': 1},
        'Dependents': {'No': 0, 'Yes': 1},
        'PhoneService': {'No': 0, 'Yes': 1},
        'PaperlessBilling': {'No': 0, 'Yes': 1},
        'Churn': {'No': 0, 'Yes': 1}
    }
    
    df_encoded = df.copy()
    for col, mapping in binary_cols.items():
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].map(mapping)
            
    # Multi-class categorical columns for one-hot encoding
    multiclass_cols = [
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaymentMethod'
    ]
    
    # Perform one-hot encoding
    df_encoded = pd.get_dummies(df_encoded, columns=multiclass_cols, drop_first=False)
    
    # Convert dummy columns (True/False) to 1/0
    dummy_cols = [c for c in df_encoded.columns if c not in ['customerID', 'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 'gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']]
    for col in dummy_cols:
        df_encoded[col] = df_encoded[col].astype(int)
        
    # Save encoded dataset for modeling
    encoded_dest = "cleaned_customer_churn.csv"
    df_encoded.to_csv(encoded_dest, index=False)
    print(f"Encoded modeling dataset saved to: {encoded_dest}")
    print(f"Encoded shape: {df_encoded.shape}")
    print("Task 1 completed successfully!\n")

if __name__ == "__main__":
    clean_data()
