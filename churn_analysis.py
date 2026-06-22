"""
Customer Churn Prediction Pipeline
Dataset: Telco Customer Churn (Kaggle)
Download: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Save as: data/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, f1_score, precision_recall_curve)
import warnings
warnings.filterwarnings('ignore')

# ─── 1. LOAD & INSPECT ────────────────────────────────────────────────────────

def load_data(path: str = 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv') -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Shape: {df.shape}")
    print(f"\nChurn distribution:\n{df['Churn'].value_counts(normalize=True).round(3)}")
    return df

# ─── 2. EDA ───────────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Churn EDA', fontsize=16, fontweight='bold')

    # Churn distribution
    df['Churn'].value_counts().plot(kind='bar', ax=axes[0,0], color=['#2196F3','#f44336'])
    axes[0,0].set_title('Churn Distribution')
    axes[0,0].tick_params(rotation=0)

    # Tenure by churn
    df.groupby('Churn')['tenure'].plot(kind='hist', alpha=0.6, bins=30, ax=axes[0,1])
    axes[0,1].set_title('Tenure by Churn')
    axes[0,1].legend(['No', 'Yes'])

    # Monthly charges
    df.boxplot(column='MonthlyCharges', by='Churn', ax=axes[0,2])
    axes[0,2].set_title('Monthly Charges by Churn')

    # Contract type
    ct = df.groupby(['Contract','Churn']).size().unstack(fill_value=0)
    ct.plot(kind='bar', ax=axes[1,0])
    axes[1,0].set_title('Contract Type vs Churn')
    axes[1,0].tick_params(rotation=30)

    # Internet service
    isp = df.groupby(['InternetService','Churn']).size().unstack(fill_value=0)
    isp.plot(kind='bar', ax=axes[1,1])
    axes[1,1].set_title('Internet Service vs Churn')
    axes[1,1].tick_params(rotation=30)

    # Payment method
    pm = df.groupby(['PaymentMethod','Churn']).size().unstack(fill_value=0)
    pm.plot(kind='bar', ax=axes[1,2])
    axes[1,2].set_title('Payment Method vs Churn')
    axes[1,2].tick_params(rotation=20)

    plt.tight_layout()
    plt.savefig('plots/eda.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("EDA plots saved to plots/eda.png")

# ─── 3. FEATURE ENGINEERING ───────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Fix TotalCharges (has spaces)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Drop customerID
    df.drop('customerID', axis=1, inplace=True)

    # New features
    df['charges_per_month'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['is_new_customer'] = (df['tenure'] <= 3).astype(int)
    df['has_multiple_services'] = (
        (df['PhoneService'] == 'Yes').astype(int) +
        (df['InternetService'] != 'No').astype(int) +
        (df['OnlineSecurity'] == 'Yes').astype(int) +
        (df['StreamingTV'] == 'Yes').astype(int)
    )

    # Encode target
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)

    # Encode categoricals
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])

    return df

# ─── 4. MODELLING ─────────────────────────────────────────────────────────────

def train_models(df: pd.DataFrame):
    import os
    os.makedirs('plots', exist_ok=True)

    X = df.drop('Churn', axis=1)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                         random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }

    results = {}
    fig, ax = plt.subplots(figsize=(10, 7))

    for name, model in models.items():
        X_tr = X_train_s if name == 'Logistic Regression' else X_train
        X_te = X_test_s if name == 'Logistic Regression' else X_test

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)
        results[name] = {'auc': round(auc, 4), 'f1': round(f1, 4)}

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
        print(f"\n{name}:\n{classification_report(y_test, y_pred)}")

    ax.plot([0,1],[0,1],'k--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves - Churn Prediction')
    ax.legend()
    plt.savefig('plots/roc_curves.png', dpi=150)
    plt.show()

    # Feature importance from RF
    rf = models['Random Forest']
    feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    feat_imp.head(10).plot(kind='barh', figsize=(8,5))
    plt.title('Top 10 Feature Importances (Random Forest)')
    plt.tight_layout()
    plt.savefig('plots/feature_importance.png', dpi=150)
    plt.show()

    # Export predictions for Power BI
    rf_full = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_full.fit(X_train, y_train)
    df_export = X_test.copy()
    df_export['Actual_Churn'] = y_test.values
    df_export['Predicted_Churn'] = rf_full.predict(X_test)
    df_export['Churn_Probability'] = rf_full.predict_proba(X_test)[:, 1].round(3)
    df_export.to_csv('data/predictions_for_powerbi.csv', index=False)
    print("\nPredictions exported to data/predictions_for_powerbi.csv")
    print("\nModel Comparison:")
    print(pd.DataFrame(results).T)

    return results

# ─── 5. SHAP EXPLAINABILITY ───────────────────────────────────────────────────

def explain_with_shap(df: pd.DataFrame):
    try:
        import shap
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test[:100])

        shap.summary_plot(shap_values, X_test[:100], show=False)
        plt.savefig('plots/shap_summary.png', dpi=150, bbox_inches='tight')
        print("SHAP plot saved to plots/shap_summary.png")
    except ImportError:
        print("Install shap: pip install shap")

if __name__ == '__main__':
    import os
    os.makedirs('data', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    print("Step 1: Load data")
    df = load_data()

    print("\nStep 2: EDA")
    run_eda(df)

    print("\nStep 3: Feature engineering")
    df_clean = engineer_features(df)
    print(f"Features: {list(df_clean.columns)}")

    print("\nStep 4: Train models")
    results = train_models(df_clean)

    print("\nStep 5: SHAP explanations")
    explain_with_shap(df_clean)
