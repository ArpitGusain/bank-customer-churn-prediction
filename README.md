#  Bank Customer Churn Prediction

An end-to-end machine learning project that predicts whether a bank
customer is likely to churn.


##  Live Demo

👉 [Try the Bank Customer Churn Prediction App](https://bank-customer-churn-prediction-dmrtvslthiqja9xvsvdcna.streamlit.app/)


##  Project Overview

This project builds a complete customer churn prediction system,
from data preprocessing and model comparison to hyperparameter tuning,
decision-threshold optimization, evaluation, and deployment.


##  Models Compared

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Support Vector Machine

The models were compared using **10-fold stratified cross-validation**
with **F1-score** as the primary metric.


##  Machine Learning Pipeline 

```text
Raw Data
   ↓
Data Cleaning
   ↓
Train/Test Split
   ↓
Feature Preprocessing
   ├── StandardScaler
   └── OneHotEncoder
   ↓
Model Comparison
   ↓
Hyperparameter Tuning
   ↓
Decision Threshold Optimization
   ↓
Final Test Evaluation
   ↓
Model Serialization
   ↓
Streamlit Deployment
```


##  Decision Threshold

Instead of relying on the default classification threshold of 0.5,
the decision threshold was optimized using out-of-fold predictions
with a target recall of 80%.

This allows the model to prioritize identifying customers who are
likely to churn.


## Evaluation

The final model was evaluated on a previously unseen test set using:

-Accuracy
-Precision
-Recall
-F1-score
-Confusion Matrix
-ROC-AUC
-Precision-Recall Curve
-ROC Curve

## Technology Used

-Python
-Pandas
-NumPy
-Scikit-learn
-Matplotlib
-Joblib
-Streamlit


## Deployment

The application is deployed using Streamlit Community Cloud.
