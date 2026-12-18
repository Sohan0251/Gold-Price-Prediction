# ==========================================
# app.py
# PAYTM STYLE GOLD DASHBOARD
# WITH ML PRICE PREDICTION
# ==========================================

import streamlit as st
import pandas as pd
import requests
from requests.structures import CaseInsensitiveDict
import plotly.graph_objects as go
from datetime import datetime
import joblib
import numpy as np

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Gold Dashboard",
    page_icon="🪙",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>

html, body, [class*="css"] {
    background-color: #0E1117;
    color: white;
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #FFD700;
}

.metric-card {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 15px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# TITLE
# -----------------------------
st.markdown(
    "<p class='main-title'>🪙 Gold Price Dashboard</p>",
    unsafe_allow_html=True
)

st.write(
    "Paytm-style live gold chart with ML prediction"
)

# -----------------------------
# LOAD ML MODEL
# -----------------------------
model = joblib.load("gold_price_model.pkl")

# -----------------------------
# FETCH CURRENT LIVE PRICE
# -----------------------------
def fetch_current_gold_price():

    try:

        url = (
            "https://api.metals.dev/v1/latest"
            "?api_key=ENTER_YOUR_METALS_DEV_API_KEY_HERE"
            "&currency=INR"
            "&unit=g"
        )

        headers = CaseInsensitiveDict()
        headers["Accept"] = "application/json"

        response = requests.get(url, headers=headers)

        if response.status_code != 200:
            st.error("API Error")
            return None

        data = response.json()

        # INR per gram
        current_price = data["metals"]["gold"]

        return current_price

    except Exception as e:
        st.error(f"Error: {e}")
        return None

# -----------------------------
# LOAD CSV FILE
# -----------------------------
csv_file = "GoldPrice.csv"

historical_df = pd.read_csv(csv_file)

historical_df["Date"] = pd.to_datetime(
    historical_df["Date"]
)

# -----------------------------
# GET LIVE PRICE
# -----------------------------
current_price = fetch_current_gold_price()

# -----------------------------
# PREDICT TOMORROW PRICE
# -----------------------------
predicted_price = None

if current_price is not None:

    prediction = model.predict(
        np.array([[current_price]])
    )

    predicted_price = prediction[0]

# -----------------------------
# TOP METRICS
# -----------------------------
if current_price is not None and predicted_price is not None:

    col1, col2 = st.columns(2)

    # Current Price
    with col1:

        previous_price = historical_df["Price"].iloc[-1]

        change = current_price - previous_price

        st.metric(
            label="💰 Current Gold Price",
            value=f"₹ {current_price:.2f} / gram",
            delta=f"{change:.2f}"
        )

    # Predicted Price
    with col2:

        prediction_change = (
            predicted_price - current_price
        )

        st.metric(
            label="🔮 Tomorrow Prediction",
            value=f"₹ {predicted_price:.2f} / gram",
            delta=f"{prediction_change:.2f}"
        )

# -----------------------------
# TREND ANALYSIS
# -----------------------------
st.subheader("📊 Trend Analysis")

if predicted_price is not None:

    if predicted_price > current_price:

        st.success(
            "📈 Gold Price is expected to RISE tomorrow"
        )

    else:

        st.error(
            "📉 Gold Price is expected to FALL tomorrow"
        )

# -----------------------------
# APPEND LIVE PRICE TO GRAPH
# -----------------------------
if current_price is not None:

    live_row = pd.DataFrame({
        "Date": [datetime.now()],
        "Price": [current_price]
    })

    historical_df = pd.concat(
        [historical_df, live_row],
        ignore_index=True
    )

# -----------------------------
# PAYTM STYLE GRAPH
# -----------------------------
fig = go.Figure()

# Historical + Current Price
fig.add_trace(
    go.Scatter(
        x=historical_df["Date"],
        y=historical_df["Price"],
        mode="lines",
        name="Gold Price",
        line=dict(
            color="#FFD700",
            width=3
        ),
        fill='tozeroy'
    )
)

# Current Price Dot
if current_price is not None:

    fig.add_trace(
        go.Scatter(
            x=[historical_df["Date"].iloc[-1]],
            y=[current_price],
            mode="markers",
            name="Current Price",
            marker=dict(
                size=10,
                color="red"
            )
        )
    )

# Predicted Price Dot
if predicted_price is not None:

    fig.add_trace(
        go.Scatter(
            x=[datetime.now()],
            y=[predicted_price],
            mode="markers",
            name="Tomorrow Prediction",
            marker=dict(
                size=12,
                color="lime"
            )
        )
    )

# -----------------------------
# GRAPH LAYOUT
# -----------------------------
fig.update_layout(
    template="plotly_dark",
    height=500,
    hovermode="x unified",
    xaxis_title="Date",
    yaxis_title="Gold Price (₹ / gram)",
    showlegend=True,
    margin=dict(
        l=20,
        r=20,
        t=40,
        b=20
    )
)

# -----------------------------
# SHOW GRAPH
# -----------------------------
st.subheader("📉 Gold Price Chart")

st.plotly_chart(
    fig,
    use_container_width=True
)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")

st.caption(
    "Powered by Metals.Dev API + Machine Learning"
)