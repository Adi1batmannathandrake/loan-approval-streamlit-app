import streamlit as st
import numpy as np
import joblib

model = joblib.load("best_loan_model.pkl")

st.title("Loan Approval Prediction")

# categorical inputs
gender = st.selectbox("Gender",[0,1])
married = st.selectbox("Married",[0,1])
dependents = st.selectbox("Dependents",[0,1,2,3])
education = st.selectbox("Education",[0,1])
self_emp = st.selectbox("Self Employed",[0,1])
property_area = st.selectbox("Property Area",[0,1,2])

# numerical inputs
income = st.number_input("Applicant Income")
co_income = st.number_input("Coapplicant Income")
loan_amount = st.number_input("Loan Amount")
loan_term = st.number_input("Loan Amount Term")
credit = st.selectbox("Credit History",[0,1])

# feature engineering (same as training)
total_income = income + co_income
loan_income_ratio = loan_amount / (total_income + 1)
emi = loan_amount / (loan_term + 1)
debt_income_ratio = loan_amount / (income + 1)

features = np.array([[
    gender,
    married,
    dependents,
    education,
    self_emp,
    income,
    co_income,
    loan_amount,
    loan_term,
    credit,
    property_area,
    total_income,
    loan_income_ratio,
    emi,
    debt_income_ratio
]])

if st.button("Predict"):

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")