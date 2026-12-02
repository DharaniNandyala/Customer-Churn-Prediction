
import os
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction")
st.write("Predict whether a telecom customer is likely to leave.")

MODEL_PATH = "models/best_model.joblib"
DATA_PATH = "data/Telco-Customer-Churn.csv"
METRICS_PATH = "outputs/metrics.json"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run train_model.py first.")
    st.stop()

if not os.path.exists(DATA_PATH):
    st.error("Dataset not found.")
    st.stop()

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

X = df.drop(columns=["Churn", "customerID"], errors="ignore")

numeric = X.select_dtypes(include=["number"]).columns.tolist()
categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

st.subheader("Enter Customer Details")

customer = {}

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    for i, column in enumerate(numeric):
        values = pd.to_numeric(
            X[column], errors="coerce"
        ).dropna()

        minimum = float(values.min())
        maximum = float(values.max())
        default = float(values.median())

        if minimum == maximum:
            maximum = minimum + 1

        with col1 if i % 2 == 0 else col2:
            customer[column] = st.number_input(
                column,
                min_value=minimum,
                max_value=maximum,
                value=min(max(default, minimum), maximum)
            )

    for i, column in enumerate(categorical):
        options = sorted(
            X[column].dropna().astype(str).unique().tolist()
        )

        if options:
            with col1 if i % 2 == 0 else col2:
                customer[column] = st.selectbox(column, options)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    input_df = pd.DataFrame([customer], columns=X.columns)

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("This customer is likely to churn.")
    else:
        st.success("This customer is likely to stay.")

    st.metric("Churn Probability", f"{probability * 100:.2f}%")
    st.progress(probability)

    st.caption(
        "This is a model estimate, not a guarantee of future behaviour."
    )

if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

    st.divider()
    st.subheader("Model Performance")

    columns = st.columns(5)
    for col, key in zip(
        columns,
        ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    ):
        col.metric(key, f"{metrics[key] * 100:.2f}%")

    st.caption("Best model: " + metrics["Best Model"])
