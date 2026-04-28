import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- PAGE CONFIG ---
st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️", layout="wide")
st.title("🛡️ Real-Time Transaction Fraud Detection")

# --- LOAD MODEL & FEATURES ---
@st.cache_resource # Caches the model so it doesn't reload on every click
def load_model_and_features():
    model = joblib.load('models/rf_fraud_model.pkl')
    features = joblib.load('models/model_features.pkl')
    return model, features

model, expected_features = load_model_and_features()

# --- SIDEBAR: MANUAL INPUT ---
st.sidebar.header("Manual Transaction Entry")
amount = st.sidebar.number_input("Transaction Amount", min_value=0.0, value=100.0)
old_balance = st.sidebar.number_input("Sender Old Balance", min_value=0.0, value=1000.0)
new_balance = st.sidebar.number_input("Sender New Balance", min_value=0.0, value=900.0)
is_merchant = st.sidebar.selectbox("Is Receiver a Merchant?", [0, 1])

if st.sidebar.button("Predict Manual Entry"):
    # Recreate the exact features the model expects
    input_data = pd.DataFrame(columns=expected_features)
    input_data.loc[0] = 0 # Fill with zeros by default
    
    # Assign known values
    input_data['transaction_amount'] = amount
    input_data['log_amount'] = np.log1p(amount)
    input_data['sender_old_balance'] = old_balance
    input_data['sender_new_balance'] = new_balance
    input_data['sender_balance_diff'] = old_balance - new_balance
    input_data['is_merchant'] = is_merchant
    
    # Predict
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]
    
    if prediction == 1 or prob > 0.20: # Using your tuned threshold!
        st.sidebar.error(f"🚨 FRAUD DETECTED (Risk: {prob:.1%})")
    else:
        st.sidebar.success(f"✅ Safe Transaction (Risk: {prob:.1%})")

# --- MAIN PAGE: BATCH UPLOAD ---
st.header("Batch Fraud Screening")
uploaded_file = st.file_uploader("Upload a CSV file of transactions", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Preview of uploaded data:")
    st.dataframe(df.head())
    
    st.info("Note: In a full deployment, this app would automatically apply Phase 4 Feature Engineering to the raw CSV before predicting. For now, ensure the uploaded CSV matches the engineered format.")