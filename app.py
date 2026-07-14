import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Load Trained Model
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# ---------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Bank Churn Prediction",
    page_icon=None,
    layout="wide"
)

# ---------------------------------------------------------------------
# Application Header
# ---------------------------------------------------------------------
st.title("Customer Bank Churn Prediction")

st.markdown("""
This application predicts the likelihood of a customer discontinuing their relationship
with the bank using a trained **Logistic Regression** model.

Enter the customer's information below to generate a churn risk assessment and
support data-driven customer retention decisions.
""")

st.divider()

# ---------------------------------------------------------------------
# Customer Information
# ---------------------------------------------------------------------
st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=850,
        value=650,
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35,
    )

    tenure = st.slider(
        "Tenure (Years)",
        min_value=0,
        max_value=10,
        value=5,
    )

    balance = st.number_input(
        "Account Balance ($)",
        min_value=0.0,
        value=50000.0,
        step=1000.0,
    )

with col2:
    num_products = st.selectbox(
        "Number of Banking Products",
        [1, 2, 3, 4],
    )

    has_credit_card = st.selectbox(
        "Credit Card Holder",
        ["Yes", "No"],
    )

    is_active = st.selectbox(
        "Active Member",
        ["Yes", "No"],
    )

    estimated_salary = st.number_input(
        "Estimated Annual Salary ($)",
        min_value=0.0,
        value=75000.0,
        step=1000.0,
    )

# ---------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------
has_cc_numeric = 1 if has_credit_card == "Yes" else 0
active_numeric = 1 if is_active == "Yes" else 0

input_features = np.array([[
    credit_score,
    age,
    tenure,
    balance,
    num_products,
    has_cc_numeric,
    active_numeric,
    estimated_salary
]])

st.divider()

# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------
if st.button("Generate Prediction", type="primary"):

    probability = model.predict_proba(input_features)[0][1]
    prediction = model.predict(input_features)[0]

    st.subheader("Prediction Results")

    st.metric(
        label="Estimated Churn Probability",
        value=f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error(
            "Assessment: High Churn Risk\n\n"
            "The model indicates that this customer has a high likelihood of leaving the bank. "
            "Consider proactive customer retention strategies."
        )
    else:
        st.success(
            "Assessment: Low Churn Risk\n\n"
            "The model indicates that this customer is likely to remain with the bank "
            "under current conditions."
        )