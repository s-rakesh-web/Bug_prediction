"""Streamlit app for bug-proneness prediction per file."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Bug Prediction Dashboard", layout="wide")
st.title("Bug Prediction System")
st.caption("Load a trained model and inspect bug-prone file risk scores.")


model_path = st.sidebar.text_input("Model file", value="artifacts/bug_model.joblib")
dataset_path = st.sidebar.text_input("Metrics CSV", value="artifacts/file_metrics.csv")

if st.sidebar.button("Load model + data"):
    model_file = Path(model_path)
    data_file = Path(dataset_path)

    if not model_file.exists():
        st.error(f"Model file not found: {model_file}")
        st.stop()

    if not data_file.exists():
        st.error(f"Dataset file not found: {data_file}")
        st.stop()

    bundle = joblib.load(model_file)
    model = bundle["model"]
    features = bundle["features"]

    df = pd.read_csv(data_file)

    missing = [f for f in features if f not in df.columns]
    if missing:
        st.error(f"Dataset is missing model features: {missing}")
        st.stop()

    scores = model.predict_proba(df[features])[:, 1]
    preds = (scores >= 0.5).astype(int)

    result_df = df.copy()
    result_df["risk_score"] = scores
    result_df["predicted_bug_prone"] = preds

    st.subheader("File Metrics + Predictions")
    st.dataframe(
        result_df.sort_values("risk_score", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Top High-Risk Files")
    top_n = st.slider("Top N files", min_value=5, max_value=100, value=20, step=5)
    st.dataframe(
        result_df.sort_values("risk_score", ascending=False)
        .head(top_n)[["file_path", "risk_score", "predicted_bug_prone"]],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Set paths in the sidebar, then click 'Load model + data'.")
