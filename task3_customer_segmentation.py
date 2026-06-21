import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def run_segmentation():
    print("--- Task 3: Customer Segmentation ---")
    
    # 1. Load readable dataset (for manual segmentation) and encoded dataset (for K-Means)
    readable_file = "cleaned_customer_churn_readable.csv"
    encoded_file = "cleaned_customer_churn.csv"
    
    if not os.path.exists(readable_file) or not os.path.exists(encoded_file):
        raise FileNotFoundError("Cleaned datasets not found. Please run task1_data_cleaning.py first.")
        
    df_read = pd.read_csv(readable_file)
    df_enc = pd.read_csv(encoded_file)
    
    plots_dir = os.path.join("dashboard", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # ==========================================
    # 1. Manual Business Rule Segmentation
    # ==========================================
    print("Running manual business segmentation...")
    
    # Define Tiers
    def get_tenure_tier(tenure):
        if tenure <= 12:
            return "New (0-12m)"
        elif tenure <= 48:
            return "Loyal (13-48m)"
        else:
            return "Super Loyal (>48m)"
            
    def get_charge_tier(charges):
        if charges <= 35:
            return "Budget (<$35)"
        elif charges <= 85:
            return "Standard ($35-$85)"
        else:
            return "Premium (>$85)"
            
    df_read['TenureTier'] = df_read['tenure'].apply(get_tenure_tier)
    df_read['ChargeTier'] = df_read['MonthlyCharges'].apply(get_charge_tier)
    
    # Combine Tenure & Charge Tiers
    df_read['Segment'] = df_read['TenureTier'] + " / " + df_read['ChargeTier']
    
    # Analyze Churn Rate per Segment
    segment_stats = df_read.groupby('Segment').agg(
        Total_Customers=('customerID', 'count'),
        Churned_Customers=('Churn', lambda x: (x == 'Yes').sum()),
        Churn_Rate=('Churn', lambda x: (x == 'Yes').mean() * 100)
    ).reset_index().sort_values(by='Churn_Rate', ascending=False)
    
    print("\nManual Business Segments by Churn Rate (Descending):")
    print(segment_stats.to_string(index=False))
    
    # Plot Manual Segmentation Churn Rates
    plt.figure(figsize=(12, 6), facecolor='white')
    sns.barplot(data=segment_stats, y='Segment', x='Churn_Rate', palette='viridis')
    plt.axvline(26.5, color='red', linestyle='--', label='Average Churn (26.5%)')
    plt.title('Churn Rate by Customer Business Segment', fontsize=16, weight='bold', pad=15)
    plt.xlabel('Churn Rate (%)', fontsize=12)
    plt.ylabel('Customer Segment (Tenure / Charges)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'segment_churn_rates.png'), dpi=150)
    plt.close()
    
    # ==========================================
    # 2. Unsupervised Machine Learning (K-Means)
    # ==========================================
    print("\nRunning K-Means clustering...")
    
    # Extract continuous numerical features for K-Means
    kmeans_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    X = df_enc[kmeans_features]
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit K-Means with k=4
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df_read['Cluster'] = kmeans.fit_predict(X_scaled)
    df_enc['Cluster'] = df_read['Cluster']
    
    # Profile the clusters
    cluster_profiles = df_read.groupby('Cluster').agg(
        Size=('customerID', 'count'),
        Avg_Tenure=('tenure', 'mean'),
        Avg_MonthlyCharges=('MonthlyCharges', 'mean'),
        Avg_TotalCharges=('TotalCharges', 'mean'),
        Churn_Rate=('Churn', lambda x: (x == 'Yes').mean() * 100)
    ).reset_index()
    
    # Map Cluster IDs to descriptive names based on their characteristics
    # Cluster 0, 1, 2, 3 names will be decided dynamically or hardcoded after profiling
    print("\nK-Means Cluster Profiling:")
    print(cluster_profiles.to_string(index=False))
    
    # Assign names to clusters for better presentation
    cluster_names = {}
    for idx, row in cluster_profiles.iterrows():
        c_id = int(row['Cluster'])
        t = row['Avg_Tenure']
        m = row['Avg_MonthlyCharges']
        
        if t < 15 and m <= 45:
            cluster_names[c_id] = "Low-Spend Newcomers"
        elif t < 20 and m > 45:
            cluster_names[c_id] = "High-Spend Mid-term"
        elif t >= 20 and m > 65:
            cluster_names[c_id] = "Premium Loyalists"
        else:
            cluster_names[c_id] = "Budget Veterans"
            
    df_read['ClusterName'] = df_read['Cluster'].map(cluster_names)
    
    print("\nCluster Naming Interpretation:")
    for k, v in cluster_names.items():
        print(f"Cluster {k} -> {v}")
        
    # Visualise K-Means clusters side by side (Cluster vs Churn)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8), facecolor='white')
    
    # Scatter plot: Tenure vs Monthly Charges colored by Cluster
    sns.scatterplot(data=df_read, x='tenure', y='MonthlyCharges', hue='ClusterName', 
                    palette='Set2', alpha=0.6, ax=ax1, s=40)
    ax1.set_title('Customer Clusters (K-Means)', fontsize=14, weight='bold')
    ax1.set_xlabel('Tenure (Months)', fontsize=12)
    ax1.set_ylabel('Monthly Charges ($)', fontsize=12)
    ax1.legend(title='Customer Cluster', frameon=True)
    
    # Scatter plot: Tenure vs Monthly Charges colored by Churn
    sns.scatterplot(data=df_read, x='tenure', y='MonthlyCharges', hue='Churn', 
                    palette=['#5D3FD3', '#00CED1'], alpha=0.5, ax=ax2, s=40)
    ax2.set_title('Actual Customer Churn Status', fontsize=14, weight='bold')
    ax2.set_xlabel('Tenure (Months)', fontsize=12)
    ax2.set_ylabel('Monthly Charges ($)', fontsize=12)
    ax2.legend(title='Churn', frameon=True)
    
    plt.suptitle('Customer Segmentation: K-Means Clusters vs Churn Status', fontsize=18, weight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'kmeans_clusters.png'), dpi=150)
    plt.close()
    
    # Save the updated dataframes containing segments/clusters for later use
    df_read.to_csv("segmented_customer_churn_readable.csv", index=False)
    df_enc.to_csv("segmented_customer_churn.csv", index=False)
    print("\nSegmented datasets saved successfully.")
    print("Task 3 completed successfully!\n")

if __name__ == "__main__":
    run_segmentation()
