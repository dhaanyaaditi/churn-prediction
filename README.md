# 📉 Customer Churn Prediction

End-to-end ML pipeline predicting telecom customer churn with EDA, feature engineering, model comparison, SHAP explainability, and a Power BI dashboard.

## Dataset
Telco Customer Churn from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Save as `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Pipeline
1. **EDA** → Distribution of churn across contract type, tenure, payment method
2. **Feature Engineering** → New features: `charges_per_month`, `is_new_customer`, `has_multiple_services`
3. **Model Comparison** → Logistic Regression vs Random Forest vs Gradient Boosting
4. **Evaluation** → ROC-AUC, F1, Classification Report (not just accuracy — dataset is imbalanced ~26% churn)
5. **SHAP** → Feature importance explanation for the best model
6. **Power BI** → Dashboard on predictions CSV (see `powerbi/POWERBI_GUIDE.md`)

## Run
```bash
pip install -r requirements.txt
python churn_analysis.py
```

## Key Takeaway for Interviews
Accuracy alone is misleading on imbalanced datasets. With 26% churn rate, a model that predicts "no churn" always gets 74% accuracy but catches zero churners. We optimize for **F1 score** and **ROC-AUC** instead, and use `class_weight='balanced'` in tree models.
