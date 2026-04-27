# Fraud Detection ML Project

## 1. Project Overview
This project builds a machine learning model to detect fraudulent financial transactions.  
The target is to classify each transaction as:

- `1` = fraud
- `0` = not fraud

The main challenge is that fraud cases are much fewer than normal cases, so model evaluation must focus on the right metrics.

## 2. Dataset Description
- **Source:** `CiferAI/Cifer-Fraud-Detection-Dataset-AF` (Hugging Face)
- The full dataset is very large, so the notebook uses **only 500,000 rows**.
- Data is loaded with Hugging Face streaming and then converted to a pandas DataFrame.

Important columns used in the project:
- `isFraud`: target label (fraud or not)
- `isFlaggedFraud`: existing rule-based flag from the system (kept as a feature)
- `type`: transaction type (categorical)
- Balance/amount columns like `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`

## 3. ML Problem Framing
- **Goal:** predict whether a transaction is fraudulent.
- **Task type:** binary classification.
- **Why ML:** rule-based/manual systems miss complex patterns. ML can learn patterns from amount, transaction type, and balance changes.
- **Operational need:** fraud behavior changes, so retraining is needed over time.

## 4. Data Exploration Insights
Key findings from EDA:
- The target is **highly imbalanced** (fraud is rare).
- Transaction types are not equally frequent.
- Fraud is concentrated more in some transaction types.
- Transaction amounts are right-skewed; log-scale view helps.
- Correlation heatmap shows relationships among numerical features.

Main takeaway: **accuracy alone is not enough** for this kind of dataset.

## 5. Data Preprocessing
- Dropped `nameOrig` and `nameDest` because they are ID-like fields and may not generalize.
- Kept `isFlaggedFraud` as a feature (it may carry useful rule-based signal).
- One-hot encoded the `type` column.
- Split data into `X` and `y` (`y = isFraud`).
- Used `train_test_split(..., stratify=y)` to preserve class ratio.
- Scaled numerical features using `StandardScaler` inside a `Pipeline` + `ColumnTransformer`.

## 6. Feature Engineering
Engineered features:
- `balanceOrigDiff = oldbalanceOrg - newbalanceOrig`
- `balanceDestDiff = newbalanceDest - oldbalanceDest`
- `amountToOldBalanceOrg = amount / (oldbalanceOrg + 1)`
- `amountToOldBalanceDest = amount / (oldbalanceDest + 1)`

Why these help:
- They capture transaction impact on sender/receiver balances.
- They capture relative transaction size, not just raw amount.
- Fraud often appears as unusual balance movement patterns.

## 7. Models Used
The notebook trains:
- Logistic Regression (`class_weight='balanced'`)
- Random Forest (`class_weight='balanced'`)

Notes:
- XGBoost is listed in setup requirements, but it is **not trained** in this notebook version.
- Both models use the same preprocessing pipeline for fair comparison.

## 8. Evaluation Metrics
Each model is evaluated with:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Why recall matters most:
- In fraud detection, missing fraud (`false negative`) is very costly.
- So model selection prioritizes **higher recall**, with ROC-AUC as additional support.

## 9. Results & Insights
- The notebook builds a comparison table and ranks models by **Recall**, then **ROC-AUC**.
- The “best” model is selected from that ranking.
- Practical insight: there is always a tradeoff between catching more fraud and avoiding too many false alarms.
- `isFlaggedFraud` is included as a feature because it likely adds useful signal from existing rule systems (no separate ablation test was run here).

## 10. Feature Importance
Feature importance is computed for the best available **tree-based model** (Random Forest in this project flow).

General interpretation:
- Top features are usually related to:
  - amount size
  - balance changes
  - transaction type
  - engineered balance/ratio features
- In real-world terms, these features represent abnormal money-flow behavior, which is a strong fraud indicator.

## 11. Decision Threshold
The notebook tests thresholds: **0.3, 0.5, 0.7**.

- Lower threshold (e.g., 0.3): usually higher recall, lower precision.
- Higher threshold (e.g., 0.7): usually higher precision, lower recall.

This helps choose a threshold based on business risk:
- prioritize catching fraud -> lower threshold
- prioritize fewer false alarms -> higher threshold

## 12. Success & Failure Criteria
Success means:
- High recall for fraud class
- Reasonable precision
- Good ROC-AUC

Failure means:
- Many frauds are missed (low recall)
- Too many normal transactions are flagged (high false positives)

Important:
- Accuracy is not enough for imbalanced data.
- Model must be validated on **new unseen data** before real deployment.

## 13. How to Run
1. Install requirements:
   - `pip install pandas numpy scikit-learn matplotlib seaborn datasets xgboost`
2. Open the notebook and run cells from top to bottom.
3. The best model can be saved with `joblib` as:
   - `fraud_detection_model.pkl`
4. The notebook also shows how to:
   - load the saved model
   - run prediction on one sample transaction
