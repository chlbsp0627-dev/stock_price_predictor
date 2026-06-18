import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("stock_model.pkl")

st.title("📈 Stock Price Predictor")

st.write("Enter stock details below:")

open_price = st.number_input("Open Price", value=150.0)
high_price = st.number_input("High Price", value=155.0)
low_price = st.number_input("Low Price", value=148.0)
volume = st.number_input("Volume", value=2000000)

if st.button("Predict Closing Price"):
    data = pd.DataFrame({
        "Open": [open_price],
        "High": [high_price],
        "Low": [low_price],
        "Volume": [volume]
    })

    prediction = model.predict(data)

    st.success(f"Predicted Closing Price: ₹{prediction[0]:.2f}")