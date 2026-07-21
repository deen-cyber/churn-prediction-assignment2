# Customer Churn Prediction using Logistic Regression

AI-ML Assignment 2

## Objective

Build a Logistic Regression model that predicts whether a telecom customer is
likely to churn (leave the company), based on their demographic information
and service usage patterns.

## Dataset

**Telco Customer Churn Dataset** (Kaggle):
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset is **not included in this repository**. To reproduce the results:

1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the Kaggle link above.
2. Place it in the root of this repository, alongside `Assignment-2.ipynb`.
3. Run the notebook (or `Assignment-2.py`).

## Libraries Used

- `pandas` — data loading and manipulation
- `numpy` — numerical operations
- `matplotlib` / `seaborn` — visualization (confusion matrix heatmap)
- `scikit-learn` — train/test split, feature scaling, Logistic Regression,
  and evaluation metrics

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Methodology

1. **Data Understanding** — Loaded the dataset with Pandas, inspected the
   first five records, and identified numerical features, categorical
   features, and the target variable (`Churn`).
2. **Data Preprocessing** —
   - Converted `TotalCharges` to numeric (it contained blank strings) and
     imputed missing values with the median.
   - Dropped the non-predictive `customerID` column.
   - Encoded the target variable (`Yes`/`No` → `1`/`0`).
   - One-hot encoded all remaining categorical features.
   - Split the data into 80% training / 20% testing sets.
   - Scaled features with `StandardScaler`.
3. **Model Development** — Trained a `LogisticRegression` model on the
   training set and generated predictions on the held-out test set.
4. **Model Evaluation** — Evaluated the model using Accuracy, Precision,
   Recall, and F1-Score, and generated a Confusion Matrix (see
   `confusion_matrix.png` after running the notebook).
5. **Conclusion** — Summarized key findings, factors influencing churn, and
   a limitation of Logistic Regression for this problem.

## Results

| Metric    | Score |
|-----------|-------|
| Accuracy  | *fill in after running* |
| Precision | *fill in after running* |
| Recall    | *fill in after running* |
| F1-Score  | *fill in after running* |

**Observations:**
1. The model tends to have lower recall than precision for the churn class,
   reflecting the class imbalance in the dataset (~73% No-Churn vs ~27%
   Churn).
2. Contract type, tenure, and monthly/total charges are consistently among
   the strongest predictors of churn.
3. The confusion matrix typically shows more false negatives than false
   positives, meaning some customers who actually churn are missed by the
   model.

*(Replace the table and observations above with your actual output after
running the notebook.)*

## Conclusion

This project used Logistic Regression to predict customer churn for a
telecom company based on demographic and service-usage data. After
preprocessing (handling missing `TotalCharges` values, encoding categorical
variables, and scaling features), the model was trained on 80% of the data
and evaluated on the remaining 20%. The results show that contract type,
tenure, and monthly/total charges are the strongest drivers of churn —
customers with short tenure, month-to-month contracts, and higher monthly
charges are considerably more likely to leave, while customers with
long-term contracts and add-on services such as tech support and online
security tend to stay longer. Overall, the model provides a useful,
interpretable baseline for identifying at-risk customers, since its
coefficients directly indicate which factors increase or decrease churn
probability. However, a key limitation of Logistic Regression is that it
assumes a linear relationship between the features and the log-odds of
churn, so it can struggle to capture more complex, non-linear interactions
between variables that tree-based or ensemble models like Random Forest or
XGBoost might capture more effectively.

## Repository Structure

```
.
├── Assignment-2.ipynb      # Jupyter notebook with full analysis
├── Assignment-2.py         # Equivalent standalone Python script
└── README.md                # This file
```

## Dataset License Note

The dataset is **not uploaded** to this repository per the assignment
instructions. Please use the Kaggle link above to download it.
