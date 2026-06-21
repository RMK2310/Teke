import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def run_visualizations():
    print("--- Task 6: Visualizations ---")
    
    # 1. Load datasets
    readable_file = "segmented_customer_churn_readable.csv"
    encoded_file = "segmented_customer_churn.csv"
    
    if not os.path.exists(readable_file) or not os.path.exists(encoded_file):
        raise FileNotFoundError("Cleaned datasets from previous tasks not found. Please run tasks 1 and 3 first.")
        
    df_read = pd.read_csv(readable_file)
    df_enc = pd.read_csv(encoded_file)
    
    plots_dir = os.path.join("dashboard", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    sns.set_theme(style="whitegrid")
    
    # Colors matching dashboard: purple and cyan
    colors = ['#5D3FD3', '#00CED1']
    sns.set_palette(sns.color_palette(colors))
    
    # ==========================================
    # 1. Box Plots
    # ==========================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')
    
    # Box plot for Tenure vs Churn
    sns.boxplot(data=df_read, x='Churn', y='tenure', ax=axes[0], palette=['#5D3FD3', '#00CED1'])
    axes[0].set_title('Tenure Distribution by Churn', fontsize=14, weight='bold', pad=10)
    axes[0].set_xlabel('Churned?', fontsize=12)
    axes[0].set_ylabel('Tenure (Months)', fontsize=12)
    
    # Box plot for Monthly Charges vs Churn
    sns.boxplot(data=df_read, x='Churn', y='MonthlyCharges', ax=axes[1], palette=['#5D3FD3', '#00CED1'])
    axes[1].set_title('Monthly Charges Distribution by Churn', fontsize=14, weight='bold', pad=10)
    axes[1].set_xlabel('Churned?', fontsize=12)
    axes[1].set_ylabel('Monthly Charges ($)', fontsize=12)
    
    plt.suptitle('Box Plots of Numerical Features by Churn Status', fontsize=16, weight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'box_plots.png'), dpi=150)
    plt.close()
    
    # ==========================================
    # 2. Violin Plots
    # ==========================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')
    
    # Violin plot for Tenure vs Churn
    sns.violinplot(data=df_read, x='Churn', y='tenure', ax=axes[0], palette=['#5D3FD3', '#00CED1'], inner='quartile')
    axes[0].set_title('Tenure Probability Density by Churn', fontsize=14, weight='bold', pad=10)
    axes[0].set_xlabel('Churned?', fontsize=12)
    axes[0].set_ylabel('Tenure (Months)', fontsize=12)
    
    # Violin plot for Monthly Charges vs Churn
    sns.violinplot(data=df_read, x='Churn', y='MonthlyCharges', ax=axes[1], palette=['#5D3FD3', '#00CED1'], inner='quartile')
    axes[1].set_title('Monthly Charges Probability Density by Churn', fontsize=14, weight='bold', pad=10)
    axes[1].set_xlabel('Churned?', fontsize=12)
    axes[1].set_ylabel('Monthly Charges ($)', fontsize=12)
    
    plt.suptitle('Violin Plots of Numerical Features by Churn Status', fontsize=16, weight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'violin_plots.png'), dpi=150)
    plt.close()
    
    # ==========================================
    # 3. Correlation Heatmap (Core Features)
    # ==========================================
    # Select key numerical features and core binary columns for clean visualization
    heatmap_cols = [
        'Churn', 'tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen',
        'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
        'Contract_Month-to-month', 'Contract_One year', 'Contract_Two year',
        'InternetService_DSL', 'InternetService_Fiber optic', 'InternetService_No',
        'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check'
    ]
    
    # Extract only if present
    cols_to_use = [col for col in heatmap_cols if col in df_enc.columns]
    corr_matrix = df_enc[cols_to_use].corr()
    
    plt.figure(figsize=(12, 10), facecolor='white')
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1.0, vmax=1.0, 
                square=True, linewidths=0.5, annot_kws={'fontsize': 9})
    plt.title('Correlation Heatmap of Key Numerical & Encoded Features', fontsize=16, weight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'correlation_heatmap.png'), dpi=150)
    plt.close()
    
    # ==========================================
    # 4. Pair Plot (Sampled to avoid massive filesize/slowness)
    # ==========================================
    # Sample 1500 points for a clean scatter plot matrix
    pair_df = df_read[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].copy()
    pair_df_sample = pair_df.sample(n=min(1500, len(pair_df)), random_state=42)
    
    g = sns.pairplot(pair_df_sample, hue='Churn', palette=['#5D3FD3', '#00CED1'],
                     diag_kind='kde', plot_kws={'alpha': 0.6, 's': 30})
    g.fig.suptitle('Pair Plot of Numerical Features by Churn', fontsize=16, weight='bold', y=1.02)
    g.savefig(os.path.join(plots_dir, 'pair_plots.png'), dpi=150)
    plt.close()
    
    print("\nVisualisations generated successfully and saved in dashboard/plots/ directory:")
    print("  * box_plots.png")
    print("  * violin_plots.png")
    print("  * correlation_heatmap.png")
    print("  * pair_plots.png")
    print("Task 6 completed successfully!\n")

if __name__ == "__main__":
    run_visualizations()
