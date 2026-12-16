
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "xgboost_ids_validation_cleaned.pkl"
FEATURE_PATH = APP_DIR / "feature_names.json"

THRESHOLD = 0.40

st.set_page_config(
    page_title="Network IDS",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_feature_names():
    with open(FEATURE_PATH, "r") as f:
        return json.load(f)

st.title("🛡️ Network Intrusion Detection System")
st.caption("Machine Learning-Based Network Traffic Classification")

st.info(
    "This research prototype classifies network flows as "
    "BENIGN or MALICIOUS. It does not identify the exact attack type."
)

if not MODEL_PATH.exists():
    st.error("The trained XGBoost model file was not found.")
    st.stop()

if not FEATURE_PATH.exists():
    st.error("The feature names file was not found.")
    st.stop()

try:
    model = load_model()
    feature_names = load_feature_names()

    if len(feature_names) != 77:
        st.error("Unexpected feature count. Expected 77 features.")
        st.stop()

except Exception as e:
    st.error(f"Could not load the model or feature list: {e}")
    st.stop()

st.success("Cleaned XGBoost model loaded successfully.")

st.subheader("Upload Network Traffic Data")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing CICIDS2017-compatible features",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.error("The uploaded CSV is empty.")
            st.stop()

        st.write("Uploaded dataset preview:")
        st.dataframe(data.head(10), use_container_width=True)

        input_data = data.drop(
            columns=["Attack_Type", "Target"],
            errors="ignore"
        )

        missing_columns = [
            col for col in feature_names
            if col not in input_data.columns
        ]

        if missing_columns:
            st.error(
                f"Missing {len(missing_columns)} required features: "
                + ", ".join(missing_columns[:15])
            )
            st.stop()

        input_data = input_data[feature_names].copy()

        for col in feature_names:
            input_data[col] = pd.to_numeric(
                input_data[col], errors="coerce"
            )

        input_data = input_data.replace(
            [np.inf, -np.inf], np.nan
        )

        invalid_rows = input_data.isna().any(axis=1)

        if invalid_rows.any():
            st.error(
                f"{int(invalid_rows.sum())} rows contain missing, "
                "non-numeric, or infinite feature values. "
                "Please clean the CSV and upload it again."
            )
            st.stop()

        st.write(f"**Rows ready for analysis:** {len(input_data):,}")
        st.write(f"**Features detected:** {len(feature_names)}")

        if st.button("Run Intrusion Detection", type="primary"):
            with st.spinner("Analyzing network traffic..."):

                probabilities = model.predict_proba(input_data)[:, 1]

                predictions = (
                    probabilities >= THRESHOLD
                ).astype(int)

                results = data.copy()

                results["Malicious_Probability"] = probabilities
                results["Prediction"] = np.where(
                    predictions == 1,
                    "MALICIOUS",
                    "BENIGN"
                )

                total = len(results)
                malicious = int((predictions == 1).sum())
                benign = total - malicious

                st.subheader("Detection Results")

                col1, col2, col3 = st.columns(3)
                col1.metric("Total Flows", f"{total:,}")
                col2.metric("Benign Flows", f"{benign:,}")
                col3.metric("Malicious Flows", f"{malicious:,}")

                st.write("### Traffic Classification")

                chart_data = pd.DataFrame({
                    "Traffic Class": ["BENIGN", "MALICIOUS"],
                    "Number of Flows": [benign, malicious]
                }).set_index("Traffic Class")

                st.bar_chart(chart_data)

                st.write("### Prediction Details")

                st.dataframe(
                    results.head(100),
                    use_container_width=True
                )

                csv_data = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_data,
                    file_name="network_ids_predictions.csv",
                    mime="text/csv"
                )

                st.caption(
                    f"Classification threshold: {THRESHOLD:.2f}. "
                    "Predictions are experimental and should not be "
                    "treated as production security decisions."
                )

    except Exception as e:
        st.error(f"Error processing the uploaded CSV: {e}")

else:
    st.info("Upload a compatible CSV file to begin.")
