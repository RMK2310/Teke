import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)

def run_prediction():
    print("--- Task 4: Churn Prediction Model ---")
    
    # 1. Load encoded dataset
    encoded_file = "segmented_customer_churn.csv"
    if not os.path.exists(encoded_file):
        # Fallback to cleaned_customer_churn.csv if segmentation wasn't run or saved differently
        encoded_file = "cleaned_customer_churn.csv"
        
    if not os.path.exists(encoded_file):
        raise FileNotFoundError(f"Cleaned dataset not found: {encoded_file}. Please run task1_data_cleaning.py first.")
        
    df = pd.read_csv(encoded_file)
    
    plots_dir = os.path.join("dashboard", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # 2. Prepare Features and Target
    # Target is Churn
    y = df['Churn']
    
    # Features: exclude customerID, Churn, and Cluster (if present)
    exclude_cols = ['customerID', 'Churn', 'Cluster', 'ClusterName']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols]
    
    print(f"Number of features used for modeling: {len(feature_cols)}")
    
    # 3. Train-Test Split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 4. Standardise Continuous Numerical Features
    num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    
    # Fit scaler on train and transform both
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[num_features] = scaler.fit_transform(X_train[num_features])
    X_test_scaled[num_features] = scaler.transform(X_test[num_features])
    
    # Save scaler parameters for the browser dashboard
    scaler_params = {}
    for idx, feat in enumerate(num_features):
        scaler_params[feat] = {
            "mean": float(scaler.mean_[idx]),
            "scale": float(scaler.scale_[idx])
        }
    
    # 5. Train Logistic Regression Model
    # Increase max_iter to ensure convergence
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # 6. Model Evaluation
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    metrics = {
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1_Score": float(f1),
        "ROC_AUC": float(roc_auc)
    }
    
    print("\nModel Evaluation Metrics (Test Set):")
    for k, v in metrics.items():
        print(f"  * {k}: {v:.4f}")
        
    # 7. Generate Visualisations
    # A. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5), facecolor='white')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', cbar=False,
                xticklabels=['Retained', 'Churned'],
                yticklabels=['Retained', 'Churned'],
                annot_kws={'fontsize': 14, 'weight': 'bold'})
    plt.ylabel('Actual Category', fontsize=12, labelpad=10)
    plt.xlabel('Predicted Category', fontsize=12, labelpad=10)
    plt.title('Model Confusion Matrix', fontsize=15, weight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()
    
    # B. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    plt.figure(figsize=(7, 6), facecolor='white')
    plt.plot(fpr, tpr, color='#8A2BE2', lw=3, label=f'Logistic Regression (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=15, weight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'roc_curve.png'), dpi=150)
    plt.close()
    
    # C. Feature Importance (Coefficients)
    coefs = model.coef_[0]
    coef_df = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': coefs,
        'Abs_Coefficient': np.abs(coefs)
    }).sort_values(by='Abs_Coefficient', ascending=False)
    
    plt.figure(figsize=(12, 8), facecolor='white')
    # Plot top 15 features by magnitude
    top_coefs = coef_df.head(15).sort_values(by='Coefficient', ascending=True)
    sns.barplot(data=top_coefs, y='Feature', x='Coefficient', 
                palette=np.where(top_coefs['Coefficient'] >= 0, '#00CED1', '#5D3FD3'))
    plt.title('Top 15 Predictors of Customer Churn (Logistic Regression)', fontsize=15, weight='bold', pad=15)
    plt.xlabel('Coefficient Value (Positive increases churn, Negative decreases churn)', fontsize=11)
    plt.ylabel('Feature', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'feature_importance.png'), dpi=150)
    plt.close()
    
    # 8. Export Model Weights for Dashboard Prediction Engine
    # Map coefficients to a clean dictionary
    model_weights = {
        "intercept": float(model.intercept_[0]),
        "coefficients": {feat: float(coef) for feat, coef in zip(feature_cols, coefs)},
        "scaler": scaler_params,
        "metrics": metrics
    }
    
    weights_path = "model_weights.json"
    with open(weights_path, 'w') as f:
        json.dump(model_weights, f, indent=4)
        
    print(f"\nModel weights and coefficients saved to: {weights_path}")
    print("Task 4 completed successfully!\n")

if __name__ == "__main__":
    run_prediction()
