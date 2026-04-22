import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load Model & Scaler
@st.cache_resource
def load_models():
    model_data = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model_data['model'], scaler, model_data['features']

st.set_page_config(page_title="Credit Card Default Predictor v2", page_icon="💳", layout="wide")

st.markdown("""
<style>
    div.stButton > button {
        background-color: #2F80ED;
        color: white;
        font-weight: bold;
        width: 100%;
        border-radius: 8px;
        height: 50px;
    }
    div.stButton > button:hover {
        background-color: #1a5cbb;
        color: white;
    }
    .header-style {
        text-align: center;
        background: -webkit-linear-gradient(#2F80ED, #56CCF2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='header-style'>💳 AI Credit Card Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888;'>v2 Engine with Advanced Profile Features</p>", unsafe_allow_html=True)
st.write("---")

try:
    model, scaler, features_order = load_models()
except Exception as e:
    st.error(f"Error loading models: {str(e)}. Please train the model first.")
    st.stop()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("👤 Demographics Information")
    age = st.slider("Age", 20, 80, 30)
    sex = st.radio("Sex", options=[1, 2], format_func=lambda x: "Male" if x == 1 else "Female", horizontal=True)
    education = st.selectbox("Education", options=[1, 2, 3, 4], format_func=lambda x: {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}[x])
    marriage = st.radio("Marital Status", options=[1, 2, 3], format_func=lambda x: {1: "Married", 2: "Single", 3: "Others"}[x], horizontal=True)
    limit_bal = st.number_input("Limit Balance (Credit Limit)", min_value=10000, max_value=1000000, value=50000, step=10000)

with col2:
    st.subheader("📊 Payment History (Sep - Apr)")
    pay_status = {}
    cols = st.columns(3)
    for i, p in enumerate([0, 2, 3, 4, 5, 6]):
        with cols[i%3]:
            pay_status[f'PAY_{p}'] = st.number_input(f"PAY Mth {i+1}", min_value=-2, max_value=9, value=0, help="-1: Pay duly, >0: Months delayed")

st.write("---")
st.subheader("💰 Bill Amounts & Payment Amounts")
col3, col4 = st.columns(2)

bill_amts = {}
pay_amts = {}

with col3:
    st.write("**Bill Amount (Last 6 Months)**")
    for i in range(1, 7):
        bill_amts[f'BILL_AMT{i}'] = st.number_input(f"Bill Amount Mth {i}", min_value=-1000000, max_value=10000000, value=0, step=1000)

with col4:
    st.write("**Payment Amount (Last 6 Months)**")
    for i in range(1, 7):
        pay_amts[f'PAY_AMT{i}'] = st.number_input(f"Pay Amount Mth {i}", min_value=0, max_value=10000000, value=0, step=1000)

st.write("---")

if st.button("PREDICT DEFAULT RISK", use_container_width=True):
    # Assemble Base Input Dictionary
    input_data = {
        'LIMIT_BAL': limit_bal,
        'SEX': sex,
        'EDUCATION': education,
        'MARRIAGE': marriage,
        'AGE': age
    }
    input_data.update(pay_status)
    input_data.update(bill_amts)
    input_data.update(pay_amts)
    
    # Feature Engineering Injection!
    total_bill = sum(bill_amts.values())
    total_pay = sum(pay_amts.values())
    avg_delay = sum(pay_status.values()) / 6.0
    max_bill = max(bill_amts.values())
    b2l_ratio = max_bill / (limit_bal + 1)
    
    input_data['Total_Bill_Amt'] = total_bill
    input_data['Total_Pay_Amt'] = total_pay
    input_data['Avg_Payment_Delay'] = avg_delay
    input_data['Max_Bill_Amt'] = max_bill
    input_data['Bill_To_Limit_Ratio'] = b2l_ratio
    
    input_df = pd.DataFrame([input_data])
    
    # Strictly sync dataframe geometry
    try:
        input_df = input_df[features_order]
    except KeyError as e:
        st.error(f"Feature discrepancy detected! Original Features requested: {features_order}")
        st.stop()
        
    scaled_input = scaler.transform(input_df)
    
    prediction = model.predict(scaled_input)[0]
    
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(scaled_input)[0][1]
        msg = f" (Probability: {prob:.1%})"
    else:
        msg = ""
    
    if prediction == 1:
        st.error(f"⚠️ **High Risk of Default!**{msg}")
        st.markdown("> The system predicts this client is highly likely to default dynamically evaluating generated features.")
    else:
        st.success(f"✅ **Low Risk of Default.**{msg}")
        st.markdown("> The system safely clears this client with strong non-default markers.")
