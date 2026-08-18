import streamlit as st
import pandas as pd
import joblib

# Load trained model and threshold
model_data = joblib.load("model.pkl")

model = model_data["model"]
threshold = model_data["threshold"]


# Page configuration
st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    layout="centered"
)


# Title
st.title("Bank Customer Churn Prediction")

st.write(
    "Enter the customer's information below to predict "
    "their probability of churn."
)


# Customer inputs
st.header("Customer Information")


credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=850,
    value=700
)


geography = st.selectbox(
    "Geography",
    ["France", "Germany", "Spain"]
)


gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)


age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=35
)


tenure = st.number_input(
    "Tenure",
    min_value=0,
    max_value=10,
    value=1
)


balance = st.number_input(
    "Balance",
    min_value=0.0,
    value=50000.0
)


num_of_products = st.number_input(
    "Number of Products",
    min_value=1,
    max_value=4,
    value=2
)


has_cr_card = st.selectbox(
    "Has Credit Card?",
    [0, 1]
)


is_active_member = st.selectbox(
    "Is Active Member?",
    [0, 1]
)


estimated_salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=50000.0
)


# Prediction
if st.button("Predict Churn"):

    new_customer = pd.DataFrame({
        "CreditScore": [credit_score],
        "Geography": [geography],
        "Gender": [gender],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_of_products],
        "HasCrCard": [has_cr_card],
        "IsActiveMember": [is_active_member],
        "EstimatedSalary": [estimated_salary]
    })


    # Get churn probability
    probability = model.predict_proba(new_customer)[0, 1]


    # Apply saved threshold
    prediction = int(probability >= threshold)


    # Display probability
    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )


    # Display prediction
    if prediction == 1:

        st.error(
            "Customer is likely to churn."
        )

    else:

        st.success(
            "Customer is unlikely to churn."
        )


    # Display threshold
    st.write(
        f"Decision threshold used: **{threshold:.2%}**"
    )