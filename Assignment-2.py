"""
AI-ML Assignment 2 - Customer Churn Prediction using Logistic Regression

Dataset: Telco Customer Churn (Kaggle)
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Before running: download WA_Fn-UseC_-Telco-Customer-Churn.csv from the
Kaggle link above and place it in the same folder as this script.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

pd.set_option('display.max_columns', None)

# ---------------------------------------------------------------------------
# Task 1: Data Understanding
# ---------------------------------------------------------------------------
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

print("Shape of dataset:", df.shape)
print("\nFirst five records:")
print(df.head(5))

print("\nColumn info:")
df.info()

# TotalCharges is stored as object due to blank strings for new customers
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

target_variable = 'Churn'
numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = df.select_dtypes(include=['object']).columns.tolist()

if 'customerID' in categorical_features:
    categorical_features.remove('customerID')
if target_variable in categorical_features:
    categorical_features.remove(target_variable)

print("\nTarget variable:", target_variable)
print("Numerical features:", numerical_features)
print("Categorical features:", categorical_features)

# ---------------------------------------------------------------------------
# Task 2: Data Preprocessing
# ---------------------------------------------------------------------------
print("\nMissing values per column:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Impute missing TotalCharges with the median
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
print("\nMissing values after handling:", df.isnull().sum().sum())

# Drop identifier column
df_model = df.drop(columns=['customerID'])

# Encode target variable
df_model['Churn'] = df_model['Churn'].map({'Yes': 1, 'No': 0})

# One-hot encode remaining categorical features
categorical_cols_to_encode = df_model.select_dtypes(include=['object']).columns.tolist()
df_model = pd.get_dummies(df_model, columns=categorical_cols_to_encode, drop_first=True)

print("\nShape after encoding:", df_model.shape)

X = df_model.drop(columns=['Churn'])
y = df_model['Churn']

# 80% train / 20% test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training set size:", X_train.shape)
print("Testing set size:", X_test.shape)

# ---------------------------------------------------------------------------
# Task 3: Model Development
# ---------------------------------------------------------------------------
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

print("\nModel trained successfully.")

# ---------------------------------------------------------------------------
# Task 4: Model Evaluation
# ---------------------------------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# Top features influencing churn
coef_df = pd.DataFrame({
    'feature': X.columns,
    'coefficient': model.coef_[0]
}).sort_values('coefficient', key=abs, ascending=False)

print("\nTop 10 features by influence on churn:")
print(coef_df.head(10))

# ---------------------------------------------------------------------------
# Observations (update with your actual numbers after running)
# ---------------------------------------------------------------------------
# 1. The model achieves reasonably strong accuracy, but recall for the churn
#    class is typically lower than precision, since the dataset is imbalanced
#    (roughly 73% No-Churn vs 27% Churn).
# 2. Contract type, tenure, and monthly charges are consistently among the
#    strongest predictors of churn.
# 3. The confusion matrix shows more false negatives than false positives,
#    meaning the model misses some customers who actually churn.

# ---------------------------------------------------------------------------
# Task 5: Conclusion
# ---------------------------------------------------------------------------
CONCLUSION = """
This project used Logistic Regression to predict customer churn for a
telecom company based on demographic and service-usage data. After
preprocessing (handling missing TotalCharges values, encoding categorical
variables, and scaling features), the model was trained on 80% of the data
and evaluated on the remaining 20%. The results show that contract type,
tenure, and monthly/total charges are the strongest drivers of churn -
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
"""

print(CONCLUSION)
