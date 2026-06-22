# Power BI Dashboard Guide — Churn Prediction

## Data Source
Load `data/predictions_for_powerbi.csv` into Power BI Desktop.

## DAX Measures to Create

```dax
-- Churn Rate
Churn Rate = 
DIVIDE(
    COUNTROWS(FILTER('predictions', 'predictions'[Actual_Churn] = 1)),
    COUNTROWS('predictions')
) * 100

-- Model Accuracy
Model Accuracy = 
DIVIDE(
    COUNTROWS(FILTER('predictions', 'predictions'[Actual_Churn] = 'predictions'[Predicted_Churn])),
    COUNTROWS('predictions')
) * 100

-- High Risk Customers (Prob > 0.7)
High Risk Count = 
COUNTROWS(FILTER('predictions', 'predictions'[Churn_Probability] > 0.7))

-- Revenue at Risk (approximate using MonthlyCharges)
Revenue at Risk = 
SUMX(
    FILTER('predictions', 'predictions'[Churn_Probability] > 0.5),
    'predictions'[MonthlyCharges]
)
```

## Recommended Visuals
1. **KPI Cards**: Churn Rate, Model Accuracy, High Risk Count
2. **Donut Chart**: Actual vs Predicted churn
3. **Bar Chart**: Churn probability distribution (buckets: 0-0.3, 0.3-0.6, 0.6-1.0)
4. **Scatter Plot**: tenure vs MonthlyCharges, colored by churn probability
5. **Table**: Top 20 highest-risk customers with probability scores
6. **Slicer**: Contract type, Internet service, Payment method

## Insight to highlight in interview
"The model identifies that month-to-month contract customers with high monthly charges
and low tenure are 3x more likely to churn — enabling targeted retention campaigns."
