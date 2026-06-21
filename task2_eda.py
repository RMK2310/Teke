import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda():
    print("--- Task 2: Exploratory Data Analysis (EDA) ---")
    
    # 1. Load readable dataset
    readable_file = "cleaned_customer_churn_readable.csv"
    if not os.path.exists(readable_file):
        raise FileNotFoundError(f"Cleaned readable dataset not found: {readable_file}. Please run task1_data_cleaning.py first.")
        
    df = pd.read_csv(readable_file)
    
    # Create directory for saving plots
    plots_dir = os.path.join("dashboard", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Set design style
    sns.set_theme(style="whitegrid")
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    
    # Color palette matching the dashboard design (deep purples and cyans)
    colors = ['#8A2BE2', '#00FFFF'] # Purple and Cyan
    sns.set_palette(sns.color_palette(colors))
    
    # ==========================================
    # 1. Overall Churn Rate Visualisation
    # ==========================================
    churn_counts = df['Churn'].value_counts()
    churn_rate = (churn_counts['Yes'] / len(df)) * 100
    print(f"Overall Churn Rate: {churn_rate:.2f}% ({churn_counts['Yes']} churned out of {len(df)})")
    
    plt.figure(figsize=(6, 6), facecolor='white')
    plt.pie(churn_counts, labels=['Retained (No)', 'Churned (Yes)'], 
            autopct='%1.1f%%', startangle=90, 
            colors=['#4B0082', '#00CED1'], 
            textprops={'fontsize': 12, 'weight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2, 'antialiased': True})
    plt.title('Overall Customer Churn Rate', fontsize=16, weight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'churn_rate.png'), dpi=150)
    plt.close()
    
    # ==========================================
    # 2. Demographic Distribution vs Churn
    # ==========================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor='white')
    demographics = ['gender', 'SeniorCitizen', 'Partner', 'Dependents']
    demo_titles = ['Gender', 'Senior Citizen Status', 'Partner Status', 'Dependents Status']
    
    # Ensure SeniorCitizen is mapped to Yes/No strings for plot labels
    df_temp = df.copy()
    df_temp['SeniorCitizen'] = df_temp['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
    
    for i, (col, title) in enumerate(zip(demographics, demo_titles)):
        ax = axes[i//2, i%2]
        sns.countplot(data=df_temp, x=col, hue='Churn', ax=ax, palette=['#5D3FD3', '#00CED1'])
        ax.set_title(f'Churn by {title}', fontsize=14, weight='bold', pad=10)
        ax.set_xlabel(title, fontsize=12)
        ax.set_ylabel('Count of Customers', fontsize=12)
        ax.legend(title='Churn', frameon=True, facecolor='white', edgecolor='lightgray')
        
        # Add labels on top of bars
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.annotate(f'{int(height)}',
                            (p.get_x() + p.get_width() / 2., height),
                            ha='center', va='bottom', fontsize=10, color='black', xytext=(0, 3),
                            textcoords='offset points')
                            
    plt.suptitle('Demographic Distribution vs Customer Churn', fontsize=18, weight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'demographics_churn.png'), dpi=150)
    plt.close()
    
    # ==========================================
    # 3. Tenure Distribution vs Churn
    # ==========================================
    plt.figure(figsize=(12, 6), facecolor='white')
    sns.histplot(data=df, x='tenure', hue='Churn', kde=True, multiple='stack', 
                 palette=['#5D3FD3', '#00CED1'], bins=30, alpha=0.7)
    plt.title('Tenure Distribution by Customer Churn', fontsize=16, weight='bold', pad=15)
    plt.xlabel('Tenure (Months)', fontsize=12)
    plt.ylabel('Number of Customers', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'tenure_distribution.png'), dpi=150)
    plt.close()
    
    # ==========================================
    # 4. Contract & Payment Method vs Churn
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12), facecolor='white')
    
    # Churn rate by contract
    contract_churn = df.groupby('Contract')['Churn'].value_counts(normalize=True).unstack() * 100
    contract_churn.plot(kind='bar', stacked=True, color=['#5D3FD3', '#00CED1'], ax=ax1)
    ax1.set_title('Churn Percentage by Contract Type', fontsize=14, weight='bold', pad=10)
    ax1.set_xlabel('Contract Type', fontsize=12)
    ax1.set_ylabel('Percentage (%)', fontsize=12)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0)
    ax1.legend(title='Churn', frameon=True)
    
    # Add values on stacked bars
    for p in ax1.patches:
        width, height = p.get_width(), p.get_height()
        x, y = p.get_x(), p.get_y()
        if height > 5:
            ax1.annotate(f'{height:.1f}%', (x + width/2, y + height/2), 
                         ha='center', va='center', color='white', weight='bold', fontsize=10)
            
    # Churn rate by payment method
    payment_churn = df.groupby('PaymentMethod')['Churn'].value_counts(normalize=True).unstack() * 100
    payment_churn.plot(kind='bar', stacked=True, color=['#5D3FD3', '#00CED1'], ax=ax2)
    ax2.set_title('Churn Percentage by Payment Method', fontsize=14, weight='bold', pad=10)
    ax2.set_xlabel('Payment Method', fontsize=12)
    ax2.set_ylabel('Percentage (%)', fontsize=12)
    ax2.legend(title='Churn', frameon=True)
    
    # Add values on stacked bars
    for p in ax2.patches:
        width, height = p.get_width(), p.get_height()
        x, y = p.get_x(), p.get_y()
        if height > 5:
            ax2.annotate(f'{height:.1f}%', (x + width/2, y + height/2), 
                         ha='center', va='center', color='white', weight='bold', fontsize=10)
            
    plt.suptitle('Contract Type & Payment Method Influences on Churn', fontsize=16, weight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'contract_payment_churn.png'), dpi=150)
    plt.close()
    
    # Print descriptive text summaries
    print("\nEDA Findings:")
    print(f"- Contract type churn:")
    for contract in df['Contract'].unique():
        sub = df[df['Contract'] == contract]
        cr = (sub['Churn'] == 'Yes').mean() * 100
        print(f"  * {contract}: {cr:.1f}% churn rate")
        
    print(f"- Payment method churn:")
    for pay in df['PaymentMethod'].unique():
        sub = df[df['PaymentMethod'] == pay]
        cr = (sub['Churn'] == 'Yes').mean() * 100
        print(f"  * {pay}: {cr:.1f}% churn rate")
        
    print("Task 2 completed successfully!\n")

if __name__ == "__main__":
    run_eda()
