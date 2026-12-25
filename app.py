from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud review", layout="wide")
st.title("Credit card fraud review")
out = Path("outputs")


@st.cache_resource
def load():
    return (joblib.load("models/best_lgbm_model.joblib"),
            joblib.load("models/robust_scaler.joblib"),
            pd.read_csv("data/demo_samples.csv"))


model, scaler, samples = load()
with st.sidebar:
    st.header("Transaction simulator")
    threshold = st.slider("Decision Threshold", .05, .95,
                          float((out / "threshold.txt").read_text()), .01)
    labels = samples.Class.map({0: "Legitimate", 1: "Fraud"})
    i = st.selectbox("Load Sample Transaction", range(len(samples)),
                     format_func=lambda n: f"{labels[n]} · #{n+1:02}")
    row = samples.drop(columns="Class").iloc[[i]].copy()
    for col in ["Amount", "V14", "V17", "V12", "V10"]:
        low, high = (0., 30000.) if col == "Amount" else (-60., 60.)
        row.loc[i, col] = st.slider(col, low, high, float(row.at[i, col]),
                                    .01, key=f"{i}-{col}")

cols = ["Time", "Amount"]
row[cols] = scaler.transform(row[cols])
score = model.predict_proba(row)[0, 1]
a, b, c = st.columns(3)
a.metric("Fraud probability", f"{score:.3%}")
b.metric("Decision threshold", f"{threshold:.0%}")
c.metric("Original label", labels[i])
if score >= threshold:
    st.error("Fraud alert · Send for review")
else:
    st.success("Below threshold · No alert")
st.caption("The model score is uncalibrated. The original label applies before edits. Charts show the saved experiment.")
for tab, pair in zip(st.tabs(["Performance", "Explanations", "Dataset"]),
                     [("03_pr_curves_comparison", "04_threshold_tuning"),
                      ("05_shap_summary", "confusion_matrix"),
                      ("01_class_imbalance", "02_amount_time_dist")]):
    with tab:
        for panel, name in zip(st.columns(2), pair):
            panel.image(str(out / (name + ".png")), width="stretch")
st.dataframe(pd.read_csv(out / "model_comparison.csv"), hide_index=True)
st.text((out / "06_business_cost_summary.txt").read_text())

