import os
import random
import string
import subprocess
import pandas as pd

def generate_random_id():
    """Generates a unique customer ID like '1234-ABCD'"""
    nums = ''.join(random.choices(string.digits, k=4))
    chars = ''.join(random.choices(string.ascii_uppercase, k=5))
    return f"{nums}-{chars}"

def add_customer_interactive():
    print("============================================================")
    # Highlight with bold-like formatting
    print("ADD NEW CUSTOMER TO THE CHURN DATASET")
    print("============================================================\n")
    
    csv_path = "Telco_Customer_Churn_Dataset.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found in the workspace. Please run run_all.py once first.")
        return
        
    df = pd.read_csv(csv_path)
    
    # Prompt user for key inputs with sensible fallbacks
    print("Please enter the customer details (Press Enter to use defaults):")
    
    cust_id = input(f"Customer ID [Press Enter to auto-generate]: ").strip()
    if not cust_id:
        cust_id = generate_random_id()
        print(f"  -> Generated ID: {cust_id}")
        
    gender = input("Gender (Male/Female) [Female]: ").strip()
    if gender not in ['Male', 'Female']:
        gender = 'Female'
        
    try:
        tenure = int(input("Tenure in months (0-72) [12]: ").strip() or "12")
    except ValueError:
        tenure = 12
        
    try:
        monthly_charges = float(input("Monthly Charges in $ (e.g., 79.95) [65.0]: ").strip() or "65.0")
    except ValueError:
        monthly_charges = 65.0
        
    contract = input("Contract Type (Month-to-month / One year / Two year) [Month-to-month]: ").strip()
    if contract not in ['Month-to-month', 'One year', 'Two year']:
        contract = 'Month-to-month'
        
    payment = input("Payment Method (Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic)) [Electronic check]: ").strip()
    if payment not in ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']:
        payment = 'Electronic check'
        
    churn = input("Has customer churned? (Yes/No) [No]: ").strip()
    if churn not in ['Yes', 'No']:
        churn = 'No'
        
    # Calculate Total Charges dynamically
    total_charges = monthly_charges * tenure
    
    # Sensible defaults for remaining columns
    new_customer = {
        "customerID": cust_id,
        "gender": gender,
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic" if monthly_charges > 45 else "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": "Yes",
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": round(total_charges, 2),
        "Churn": churn
    }
    
    # Append the new record to the dataframe
    new_df = pd.DataFrame([new_customer])
    df = pd.concat([df, new_df], ignore_index=True)
    
    # Save back to CSV
    df.to_csv(csv_path, index=False)
    print(f"\nSuccessfully added Customer {cust_id} to the dataset.")
    print(f"Record details: Gender={gender}, Tenure={tenure}m, Monthly Charges=${monthly_charges}, Contract={contract}, Churn={churn}")
    
    # Trigger run_all.py automatically to retrain models and refresh the dashboard
    print("\nTriggering the orchestrator script to update models and dashboard...")
    res = subprocess.run(["python", "run_all.py"], capture_output=True, text=True)
    if res.returncode == 0:
        print("Success! Models retrained and dashboard metrics updated.")
        print("Refresh your browser at http://localhost:8000/index.html to see the new data!\n")
    else:
        print("Error retraining model:")
        print(res.stderr)

if __name__ == "__main__":
    add_customer_interactive()
