"""Build a static Streamlit distribution from the fitted binary LightGBM pipeline."""
from pathlib import Path
import json
import shutil
import joblib
import numpy as np
import pandas as pd

root = Path("docs")
root.mkdir(exist_ok=True)
model = joblib.load("models/best_lgbm_model.joblib")
scaler = joblib.load("models/robust_scaler.joblib")
booster = model.steps[-1][1].booster_
assert booster.dump_model()["objective"] == "binary sigmoid:1"

def pack(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    assert node["decision_type"] == "<=" and node["missing_type"] != "Zero"
    return [node["split_feature"], node["threshold"],
            pack(node["left_child"]), pack(node["right_child"])]

trees = [pack(t["tree_structure"]) for t in booster.dump_model()["tree_info"]]
params = [trees, scaler.center_.tolist(), scaler.scale_.tolist()]
(root/"model.json").write_text(json.dumps(params, separators=(",",":")))
runtime = """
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
"""
source = Path("app.py").read_text(encoding="utf-8-sig").replace("import joblib","")
source = source[:source.index("@st.cache_resource")] + runtime + source[source.index("with st.sidebar:"):]
source = source[:source.index('cols = ["Time"')] + "score = predict(row, params)\n" + source[source.index("a, b, c ="):]
(root/"app.py").write_text(source, encoding="utf8")
for file in ["data/demo_samples.csv","outputs/model_comparison.csv","outputs/threshold.txt",
             "outputs/06_business_cost_summary.txt", *map(str,Path("outputs").glob("*.png"))]:
    target = root / file
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(file, target)

exec(runtime.split("@st.cache_resource")[0])
x = pd.read_csv("data/demo_samples.csv").drop(columns="Class")
assert list(x.columns) == booster.feature_name()
edited = x.copy()
edited["V14"] = -8.5
edited["Amount"] = 703.1
x = pd.concat([x,edited],ignore_index=True)
pred = [predict(x.iloc[[i]],params) for i in range(len(x))]
cols = ["Time","Amount"]
x[cols] = scaler.transform(x[cols])
np.testing.assert_allclose(pred, model.predict_proba(x)[:,1], atol=1e-12,rtol=0)
print(len(pred), "predictions verified")
