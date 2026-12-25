from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud review", layout="wide")
st.title("Credit card fraud review")
out = Path("outputs")



import math
import json

def predict(row, params):
    trees, centers, scales = params
    features = row.copy()
    for name, center, scale in zip(["Time", "Amount"], centers, scales):
        features[name] = (features[name] - center) / scale
    values = features.iloc[0].tolist()
    total = 0.0
    for node in trees:
        while isinstance(node, list):
            index, threshold, left, right = node
            node = left if values[index] <= threshold else right
        total += node
    return 1 / (1 + math.exp(-total))

@st.cache_resource
def load():
    return json.loads(Path("model.json").read_text()), pd.read_csv("data/demo_samples.csv")

params, samples = load()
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

score = predict(row, params)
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

