import streamlit as st
import pickle
import pandas as pd

# ======================
# Load trained objects
# ======================
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)

st.set_page_config(page_title="Telecom Churn Prediction", layout="centered")

st.title("📞 Telecom Customer Churn Prediction")
st.write("Enter customer details to predict churn risk.")

# ======================
# User Inputs
# ======================
tenure = st.number_input("Tenure (Months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

phone_service = st.selectbox("Phone Service", ["Yes", "No"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
payment_method = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
)

# ======================
# Encoding (SAME AS TRAINING)
# ======================
phone_service = 1 if phone_service == "Yes" else 0

internet_service_map = {
    "DSL": 0,
    "Fiber optic": 1,
    "No": 2
}
internet_service = internet_service_map[internet_service]

contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}
contract = contract_map[contract]

payment_method_map = {
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer": 2,
    "Credit card": 3
}
payment_method = payment_method_map[payment_method]

# ======================
# Feature Engineering (same as training)
# ======================
total_services = phone_service + (1 if internet_service != 2 else 0)

# ======================
# Prediction
# ======================
if st.button("Predict Churn"):

    input_df = pd.DataFrame([[ 
        tenure,
        phone_service,
        internet_service,
        contract,
        payment_method,
        monthly_charges,
        total_charges,
        total_services
    ]], columns=feature_columns)

    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠️ Customer is likely to churn (Risk: {probability:.2%})")
    else:
        st.success(f"✅ Customer is likely to stay (Risk: {probability:.2%})")
