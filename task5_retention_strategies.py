import os
import json
import pandas as pd
import numpy as np

def run_retention():
    print("--- Task 5: Customer Retention Strategies ---")
    
    # 1. Load data
    readable_file = "segmented_customer_churn_readable.csv"
    encoded_file = "segmented_customer_churn.csv"
    weights_file = "model_weights.json"
    
    if not os.path.exists(readable_file) or not os.path.exists(encoded_file) or not os.path.exists(weights_file):
        raise FileNotFoundError("Required files from previous tasks not found. Please run tasks 1, 3, and 4 first.")
        
    df_read = pd.read_csv(readable_file)
    df_enc = pd.read_csv(encoded_file)
    
    with open(weights_file, 'r') as f:
        model_data = json.load(f)
        
    # ==========================================
    # 1. Calculate Customer Lifetime Value (LTV)
    # ==========================================
    print("Calculating Customer Lifetime Value (LTV)...")
    
    # We group by Cluster and calculate Expected Lifetime in months:
    # Expected Lifetime = Total Tenure / Churn Counts (capped at max tenure in dataset: 72 months)
    cluster_stats = df_read.groupby('Cluster').agg(
        Total_Tenure=('tenure', 'sum'),
        Churn_Count=('Churn', lambda x: (x == 'Yes').sum()),
        Avg_MonthlyCharges=('MonthlyCharges', 'mean')
    ).reset_index()
    
    expected_lifetimes = {}
    for idx, row in cluster_stats.iterrows():
        c_id = int(row['Cluster'])
        total_t = row['Total_Tenure']
        churns = row['Churn_Count']
        
        if churns > 0:
            exp_life = total_t / churns
        else:
            exp_life = 72.0 # Cap if zero churns
            
        # Cap at 72 months (maximum tenure in the dataset)
        exp_life_capped = min(exp_life, 72.0)
        expected_lifetimes[c_id] = exp_life_capped
        
    # Map back to dataframes
    df_read['ExpectedLifetimeMonths'] = df_read['Cluster'].map(expected_lifetimes)
    df_read['LTV'] = df_read['MonthlyCharges'] * df_read['ExpectedLifetimeMonths']
    
    print("\nLTV Summary by Customer Cluster:")
    ltv_summary = df_read.groupby(['Cluster', 'ClusterName']).agg(
        Avg_MonthlyCharges=('MonthlyCharges', 'mean'),
        Expected_Lifetime_Months=('ExpectedLifetimeMonths', 'first'),
        Avg_LTV=('LTV', 'mean')
    ).reset_index()
    print(ltv_summary.to_string(index=False))
    
    # ==========================================
    # 2. Identify High-Value At-Risk Customers
    # ==========================================
    print("\nIdentifying High-Value At-Risk Customers...")
    
    # We predict the churn probability of all CURRENT active customers (Churn == No)
    active_mask = df_read['Churn'] == 'No'
    active_customers_read = df_read[active_mask].copy()
    active_customers_enc = df_enc[active_mask].copy()
    
    # Calculate churn probability using model weights from model_weights.json
    intercept = model_data['intercept']
    coefs = model_data['coefficients']
    scaler_params = model_data['scaler']
    
    # Predict manually using the logistic regression formula:
    # p = 1 / (1 + exp(-(intercept + sum(coef_i * x_i))))
    probabilities = []
    
    # We need to scale continuous variables just like scikit-learn did
    for idx, row in active_customers_enc.iterrows():
        z = intercept
        for feat, coef in coefs.items():
            val = row[feat]
            # Standardise if it's scaled
            if feat in scaler_params:
                mean = scaler_params[feat]['mean']
                scale = scaler_params[feat]['scale']
                val = (val - mean) / scale
            z += coef * val
        prob = 1.0 / (1.0 + np.exp(-z))
        probabilities.append(prob)
        
    active_customers_read['ChurnProbability'] = probabilities
    
    # Filter for high-value and high-risk customers:
    # High-Value: Monthly Charges >= $80
    # High-Risk: Churn Probability >= 50%
    high_value_at_risk = active_customers_read[
        (active_customers_read['MonthlyCharges'] >= 80.0) & 
        (active_customers_read['ChurnProbability'] >= 0.50)
    ].sort_values(by='ChurnProbability', ascending=False)
    
    # Save the list of at-risk customers
    high_risk_output = "high_value_at_risk.csv"
    high_value_at_risk[[
        'customerID', 'gender', 'tenure', 'MonthlyCharges', 'TotalCharges', 
        'Contract', 'PaymentMethod', 'ClusterName', 'ChurnProbability', 'LTV'
    ]].to_csv(high_risk_output, index=False)
    
    print(f"Identified {len(high_value_at_risk)} high-value customers (Monthly Charges >= $80) at high risk of churning (Probability >= 50%).")
    print(f"Top 5 at-risk customers saved to {high_risk_output}:")
    print(high_value_at_risk[['customerID', 'tenure', 'MonthlyCharges', 'Contract', 'ChurnProbability', 'LTV']].head(5).to_string(index=False))
    
    # ==========================================
    # 3. Formulate Actionable Strategies
    # ==========================================
    strategies = """============================================================
DATA-DRIVEN CUSTOMER RETENTION STRATEGIES
============================================================

Based on our exploratory data analysis, cluster profiling, and predictive models, we have identified the key drivers of churn and formulated targeted, data-driven retention strategies:

1. CONTRACT CONVERSION INCENTIVES (High Impact)
   * Finding: Month-to-month contracts have a staggering 42.7% churn rate compared to 11.3% for One-Year and 2.8% for Two-Year contracts.
   * Action: Launch an automated campaign targeted at Month-to-month customers, especially those in the "High-Spend Mid-term" segment, offering a 10-15% discount or billing credits if they migrate to a 1-year or 2-year contract.

2. PAYMENT METHOD MIGRATION (High Impact)
   * Finding: Customers paying via Electronic Check churn at 45.3%, while Automatic Bank Transfers and Credit Cards have only 15-16% churn.
   * Action: Incentivise customers to sign up for Auto-Pay (Bank Transfer or Credit Card) by offering a one-time $10 credit on their next bill. Phase out or discourage manual electronic check payments during onboarding.

3. TECH SUPPORT AND SECURITY VALUE-ADD BUNDLING (Medium Impact)
   * Finding: Features like Online Security, Tech Support, and Device Protection are heavily correlated with customer retention.
   * Action: Bundle Online Security and Tech Support with Fiber Optic Internet services at a marginal discount. Educate new Fiber Optic customers on how to activate these features during onboarding to increase product stickiness.

4. TARGETED OUTREACH FOR THE 'HIGH-SPEND MID-TERM' SEGMENT (Medium Impact)
   * Finding: This cluster (average tenure ~15 months, monthly charges ~$81) has an alarming 48.2% churn rate. They represent a high-value group that is rapidly churning.
   * Action: Implement a dedicated customer success outreach program for this cluster before they hit their 12-month mark. Provide them with loyalty rewards or custom plan reviews to ensure they are on the optimal plan.

5. PRE-EMPTIVE RETENTION RUNS FOR HIGH-VALUE AT-RISK CUSTOMERS
   * Finding: We have identified specific active customers with high monthly charges (>= $80) and predicted churn probabilities >= 50% (saved in high_value_at_risk.csv).
   * Action: Pass this target list directly to the customer retention team for proactive outreach, offering tailored benefits (e.g., plan upgrades at no extra cost, complimentary streaming subscriptions).
"""
    
    strategies_file = "retention_strategies.txt"
    with open(strategies_file, 'w') as f:
        f.write(strategies)
        
    print(f"\nActionable retention strategies saved to: {strategies_file}")
    print("Task 5 completed successfully!\n")

if __name__ == "__main__":
    run_retention()
