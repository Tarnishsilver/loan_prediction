import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Loan Prediction Dashboard", layout="wide")

API_URL = "http://localhost:8000"


def predict(data):
    try:
        response = requests.post(f"{API_URL}/predict", json=data, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return None
    except requests.exceptions.RequestException:
        return None


st.title("Loan Default Prediction Dashboard")
st.caption("Real-time loan approval scoring via FastAPI backend")

try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
    st.success(f"API Status: {health['status']} | Model: {health['model']}")
except Exception:
    st.error("API is not running. Start with: `python api.py`")
    st.stop()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Applicant Details")
    no_of_dependents = st.slider("Number of Dependents", 0, 10, 2)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    income_annum = st.number_input("Annual Income (₹)", min_value=1, value=500000, step=50000)
    loan_amount = st.number_input("Loan Amount (₹)", min_value=1, value=2000000, step=100000)
    loan_term = st.slider("Loan Term (months)", 12, 360, 240)
    cibil_score = st.slider("CIBIL Score", 300, 900, 750)

with col2:
    st.subheader("Asset Values")
    residential_assets_value = st.number_input("Residential Assets (₹)", min_value=0, value=1500000, step=100000)
    commercial_assets_value = st.number_input("Commercial Assets (₹)", min_value=0, value=500000, step=50000)
    luxury_assets_value = st.number_input("Luxury Assets (₹)", min_value=0, value=1000000, step=100000)
    bank_asset_value = st.number_input("Bank Assets (₹)", min_value=0, value=300000, step=50000)

if st.button("Predict Loan Status", type="primary", use_container_width=True):
    input_data = {
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
    }

    result = predict(input_data)

    if result is None:
        st.error("Failed to connect to the API. Ensure the server is running on port 8000.")
    else:
        st.divider()
        st.subheader("Prediction Result")

        col_status, col_confidence, col_cibil = st.columns(3)

        if result["status"] == "Approved":
            col_status.success(f"**Status: {result['status']}**")
            color = "#28a745"
        else:
            col_status.error(f"**Status: {result['status']}**")
            color = "#dc3545"

        col_confidence.metric("Confidence", f"{result['confidence']}%")
        col_cibil.info(f"**CIBIL Category: {result['cibil_category']}**")

        col_a, col_b = st.columns(2)

        with col_a:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["confidence"],
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Prediction Confidence (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 50], "color": "lightgray"},
                        {"range": [50, 80], "color": "lightyellow"},
                        {"range": [80, 100], "color": "lightgreen"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": 70,
                    },
                }
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_b:
            prob_df = pd.DataFrame({
                "Outcome": ["Approved", "Rejected"],
                "Probability (%)": [result["probability_approved"], result["probability_rejected"]]
            })
            fig_bar = px.bar(
                prob_df, x="Outcome", y="Probability (%)",
                color="Outcome",
                color_discrete_map={"Approved": "#28a745", "Rejected": "#dc3545"},
                text_auto=".1f"
            )
            fig_bar.update_layout(showlegend=False, yaxis_range=[0, 100])
            st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()
        st.subheader("Input Summary")
        summary_df = pd.DataFrame({
            "Feature": list(input_data.keys()),
            "Value": [f"₹{v:,.0f}" if "value" in k or "amount" in k or "income" in k else v for k, v in input_data.items()]
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
