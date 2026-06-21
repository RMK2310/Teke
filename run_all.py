import os
import json
import subprocess
import pandas as pd
import numpy as np

def compile_dashboard_data():
    print("\n============================================================")
    print("COMPILING DASHBOARD DATA FOR THE PREMIUM FRONTEND")
    print("============================================================")
    
    # 1. Load data files
    readable_file = "segmented_customer_churn_readable.csv"
    encoded_file = "segmented_customer_churn.csv"
    weights_file = "model_weights.json"
    at_risk_file = "high_value_at_risk.csv"
    
    if not all(os.path.exists(f) for f in [readable_file, encoded_file, weights_file, at_risk_file]):
        print("Warning: Some generated files are missing. Attempting to load what is available.")
        
    df_read = pd.read_csv(readable_file)
    df_enc = pd.read_csv(encoded_file)
    
    with open(weights_file, 'r') as f:
        model_data = json.load(f)
        
    df_at_risk = pd.read_csv(at_risk_file)
    
    # 2. Overall statistics
    total_customers = len(df_read)
    churn_counts = df_read['Churn'].value_counts()
    churned_count = int(churn_counts.get('Yes', 0))
    retained_count = int(churn_counts.get('No', 0))
    overall_churn_rate = float((churned_count / total_customers) * 100)
    
    avg_tenure = float(df_read['tenure'].mean())
    avg_monthly_charges = float(df_read['MonthlyCharges'].mean())
    total_revenue = float(df_read['TotalCharges'].sum())
    
    overall_stats = {
        "total_customers": total_customers,
        "churned_count": churned_count,
        "retained_count": retained_count,
        "overall_churn_rate": overall_churn_rate,
        "avg_tenure": avg_tenure,
        "avg_monthly_charges": avg_monthly_charges,
        "total_revenue": total_revenue
    }
    
    # 3. Demographic Churn Rates
    demographics = ['gender', 'SeniorCitizen', 'Partner', 'Dependents']
    demo_churn = {}
    for col in demographics:
        # map 0/1 for SeniorCitizen to strings
        df_temp = df_read.copy()
        if col == 'SeniorCitizen':
            df_temp[col] = df_temp[col].map({0: 'No', 1: 'Yes'})
            
        grouped = df_temp.groupby(col)['Churn'].value_counts(normalize=True).unstack() * 100
        grouped = grouped.fillna(0.0)
        demo_churn[col] = {
            category: {
                "Churn_Rate": float(grouped.loc[category, 'Yes']) if 'Yes' in grouped.columns else 0.0,
                "Count": int((df_temp[col] == category).sum())
            }
            for category in df_temp[col].unique()
        }
        
    # 4. Contract Churn Rates
    contract_grouped = df_read.groupby('Contract')['Churn'].value_counts(normalize=True).unstack() * 100
    contract_churn = {
        contract: {
            "Churn_Rate": float(contract_grouped.loc[contract, 'Yes']) if 'Yes' in contract_grouped.columns else 0.0,
            "Count": int((df_read['Contract'] == contract).sum())
        }
        for contract in df_read['Contract'].unique()
    }
    
    # 5. Payment Method Churn Rates
    payment_grouped = df_read.groupby('PaymentMethod')['Churn'].value_counts(normalize=True).unstack() * 100
    payment_churn = {
        pay: {
            "Churn_Rate": float(payment_grouped.loc[pay, 'Yes']) if 'Yes' in payment_grouped.columns else 0.0,
            "Count": int((df_read['PaymentMethod'] == pay).sum())
        }
        for pay in df_read['PaymentMethod'].unique()
    }
    
    # 6. K-Means Segment Details
    # Profile the clusters and compile average stats
    # Expected lifetime in months for LTV
    expected_lifetimes = {}
    for c_id in df_read['Cluster'].unique():
        sub = df_read[df_read['Cluster'] == c_id]
        total_t = sub['tenure'].sum()
        churns = (sub['Churn'] == 'Yes').sum()
        expected_lifetimes[int(c_id)] = min(total_t / churns, 72.0) if churns > 0 else 72.0
        
    df_read['ExpectedLifetimeMonths'] = df_read['Cluster'].map(expected_lifetimes)
    df_read['LTV'] = df_read['MonthlyCharges'] * df_read['ExpectedLifetimeMonths']
    
    cluster_stats = df_read.groupby(['Cluster', 'ClusterName']).agg(
        Size=('customerID', 'count'),
        Avg_Tenure=('tenure', 'mean'),
        Avg_MonthlyCharges=('MonthlyCharges', 'mean'),
        Avg_TotalCharges=('TotalCharges', 'mean'),
        Churn_Rate=('Churn', lambda x: (x == 'Yes').mean() * 100),
        Expected_Lifetime=('ExpectedLifetimeMonths', 'first'),
        Avg_LTV=('LTV', 'mean')
    ).reset_index()
    
    kmeans_segments = []
    for idx, row in cluster_stats.iterrows():
        kmeans_segments.append({
            "cluster_id": int(row['Cluster']),
            "name": row['ClusterName'],
            "size": int(row['Size']),
            "avg_tenure": float(row['Avg_Tenure']),
            "avg_monthly_charges": float(row['Avg_MonthlyCharges']),
            "avg_total_charges": float(row['Avg_TotalCharges']),
            "churn_rate": float(row['Churn_Rate']),
            "expected_lifetime": float(row['Expected_Lifetime']),
            "avg_ltv": float(row['Avg_LTV'])
        })
        
    # Sort K-Means segments by churn rate descending
    kmeans_segments = sorted(kmeans_segments, key=lambda x: x['churn_rate'], reverse=True)
    
    # 7. High-Value At-Risk List (Top 25 customers)
    high_value_at_risk_list = []
    top_at_risk = df_at_risk.head(25)
    for idx, row in top_at_risk.iterrows():
        high_value_at_risk_list.append({
            "customerID": row['customerID'],
            "gender": row['gender'],
            "tenure": int(row['tenure']),
            "monthly_charges": float(row['MonthlyCharges']),
            "total_charges": float(row['TotalCharges']),
            "contract": row['Contract'],
            "payment_method": row['PaymentMethod'],
            "cluster_name": row['ClusterName'],
            "churn_probability": float(row['ChurnProbability']),
            "ltv": float(row['LTV'])
        })
        
    # 8. Actionable recommendations (formatted as list of dicts for the UI)
    retention_strategies_ui = [
        {
            "title": "Contract Conversion Incentives",
            "impact": "High Impact",
            "finding": "Month-to-month contracts have a 42.7% churn rate, compared to 11.3% for One-Year and 2.8% for Two-Year contracts.",
            "action": "Target Month-to-month customers in high-spending segments with a billing credit or 10-15% discount for migrating to 1 or 2-year contracts."
        },
        {
            "title": "Payment Method Auto-Pay Promotion",
            "impact": "High Impact",
            "finding": "Electronic Check payments correspond to 45.3% churn, whereas Auto-Pay options (Bank Transfer/Credit Card) have only ~15% churn.",
            "action": "Offer a $10 one-time incentive credit for signing up for auto-pay. Discourage electronic check payment modes during new onboarding."
        },
        {
            "title": "Value-Add Services Bundling",
            "impact": "Medium Impact",
            "finding": "Customers with Online Security and Tech Support churn at much lower rates.",
            "action": "Promote Fiber Optic bundles that automatically include Online Security and Tech Support, educating users on these stickiness features."
        },
        {
            "title": "High-Spend Mid-term Outreach",
            "impact": "Medium Impact",
            "finding": "High-spending, medium-tenure customers (Cluster: High-Spend Mid-term) churn at 48.2% and represent a huge revenue leakage.",
            "action": "Run dedicated outreach calls for customers in this segment at the 12-month tenure mark to run a courtesy plan optimization check."
        },
        {
            "title": "Proactive At-Risk Outreach",
            "impact": "High Impact",
            "finding": "Identified 297 high-value active customers (Monthly Charges >= $80) with a predicted churn probability >= 50%.",
            "action": "Pass the high_value_at_risk.csv directly to the customer retention team for pre-emptive outreach and retention campaigns."
        }
    ]
    
    # 9. Combine all data
    dashboard_data = {
        "overall_stats": overall_stats,
        "demographics_churn": demo_churn,
        "contract_churn": contract_churn,
        "payment_churn": payment_churn,
        "kmeans_segments": kmeans_segments,
        "model_weights": model_data,
        "high_value_at_risk_list": high_value_at_risk_list,
        "retention_strategies": retention_strategies_ui
    }
    
    dashboard_data_path = os.path.join("dashboard", "data.json")
    with open(dashboard_data_path, 'w') as f:
        json.dump(dashboard_data, f, indent=4)
        
    print(f"Compiled dashboard JSON successfully: {dashboard_data_path}")
    print("============================================================\n")

def main():
    print("============================================================")
    print("RUNNING ALL TASKS FOR CUSTOMER CHURN ANALYSIS & PREDICTION")
    print("============================================================\n")
    
    # Run the Python scripts sequentially
    scripts = [
        "task1_data_cleaning.py",
        "task2_eda.py",
        "task3_customer_segmentation.py",
        "task4_churn_prediction.py",
        "task5_retention_strategies.py",
        "task6_visualizations.py"
    ]
    
    for script in scripts:
        print(f"Executing {script}...")
        res = subprocess.run(["python", script], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"Error executing {script}:")
            print(res.stderr)
            return
        else:
            print(f"{script} completed successfully.")
            
    # Compile dashboard data
    compile_dashboard_data()
    print("All tasks executed and consolidated successfully!")

if __name__ == "__main__":
    main()
