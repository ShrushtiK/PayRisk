import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="PayRisk", page_icon="💳")

st.title("PayRisk")
st.write("Real-Time Payment Fraud Scoring Demo")
st.caption(f"API endpoint: {API_URL}")

transaction_dt = st.number_input("TransactionDT", value=86400)
transaction_amt = st.number_input("TransactionAmt", value=68.5)
product_cd = st.selectbox("ProductCD", ["W", "C", "R", "H", "S"])
card1 = st.number_input("card1", value=13926)
card3 = st.number_input("card3", value=150.0)
card4 = st.selectbox("card4", ["discover", "visa", "mastercard", "american express"])
card5 = st.number_input("card5", value=142.0)
card6 = st.selectbox("card6", ["credit", "debit"])
addr1 = st.number_input("addr1", value=315.0)
addr2 = st.number_input("addr2", value=87.0)
dist1 = st.number_input("dist1", value=19.0)
p_emaildomain = st.text_input("P_emaildomain", value="")
r_emaildomain = st.text_input("R_emaildomain", value="")

if st.button("Score Transaction"):
    payload = {
        "features": {
            "TransactionDT": transaction_dt,
            "TransactionAmt": transaction_amt,
            "ProductCD": product_cd,
            "card1": card1,
            "card3": card3,
            "card4": card4,
            "card5": card5,
            "card6": card6,
            "addr1": addr1,
            "addr2": addr2,
            "dist1": dist1,
            "P_emaildomain": p_emaildomain or None,
            "R_emaildomain": r_emaildomain or None,
        }
    }

    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()

        st.success("Prediction complete")
        st.metric("Fraud Score", result["fraud_score"])
        st.metric("Decision", result["decision"].upper())
    except Exception as e:
        st.error(f"Request failed: {e}")