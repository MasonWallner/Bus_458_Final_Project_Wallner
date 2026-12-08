import pickle
import pandas as pd
import streamlit as st

THRESHOLD = 0.25                                   # cutoff chosen in the notebook
PAYOUTS = {"A": 250, "B": 350, "C": 150}           # payout per approved loan

@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

def predict_prob(inputs, lender):
    """Rebuild the exact columns the model was trained on, then return P(approved)."""
    row = pd.DataFrame([{**inputs, "Lender": lender}])
    row = pd.get_dummies(row, dtype=int)
    row = row.reindex(columns=model.feature_names_in_, fill_value=0)
    return float(model.predict_proba(row)[0, 1])

st.title("Loan Approval Predictor")
st.write("Enter an applicant's details to estimate the chance of approval and see which lender maximizes expected payout.")

col1, col2 = st.columns(2)
with col1:
    reason = st.selectbox("Reason for loan", [
        "cover_an_unexpected_cost", "credit_card_refinancing", "debt_conslidation",
        "home_improvement", "major_purchase", "other"])
    loan = st.number_input("Requested loan amount ($)", 5000, 125000, 44000, step=1000)
    fico = st.slider("FICO score", 300, 850, 634)
    bankrupt = st.selectbox("Ever bankrupt or foreclosed?", [0, 1], format_func=lambda x: "Yes" if x else "No")
with col2:
    status = st.selectbox("Employment status", ["full_time", "part_time", "unemployed"])
    sector = st.selectbox("Employment sector", [
        "Unknown", "communication_services", "consumer_discretionary", "consumer_staples",
        "energy", "financials", "health_care", "industrials", "information_technology",
        "materials", "real_estate", "utilities"])
    income = st.number_input("Monthly gross income ($)", 0, 15000, 5150, step=100)
    housing = st.number_input("Monthly housing payment ($)", 300, 3300, 1660, step=50)

lender = st.selectbox("Lender", ["A", "B", "C"])

if st.button("Predict"):
    inputs = {
        "Reason": reason, "Requested_Loan_Amount": loan, "FICO_score": fico,
        "Employment_Status": status, "Employment_Sector": sector,
        "Monthly_Gross_Income": income, "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": bankrupt,
    }
    prob = predict_prob(inputs, lender)
    st.subheader(f"Approval probability at Lender {lender}: {prob:.1%}")
    if prob >= THRESHOLD:
        st.success(f"Likely approved (probability is at or above the {THRESHOLD:.0%} cutoff)")
    else:
        st.error(f"Likely denied (probability is below the {THRESHOLD:.0%} cutoff)")

    # Lender routing: expected payout = P(approved) x payout
    table = pd.DataFrame({
        "Lender": list(PAYOUTS),
        "Approval probability": [predict_prob(inputs, l) for l in PAYOUTS],
        "Payout if approved ($)": list(PAYOUTS.values()),
    })
    table["Expected payout ($)"] = table["Approval probability"] * table["Payout if approved ($)"]
    st.write("Expected payout by lender")
    st.dataframe(table.style.format({"Approval probability": "{:.1%}", "Expected payout ($)": "{:.2f}"}),
                 hide_index=True)
    best = table.loc[table["Expected payout ($)"].idxmax(), "Lender"]
    st.info(f"Recommended lender for this applicant: **{best}**")
