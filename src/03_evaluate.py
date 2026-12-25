from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support, ConfusionMatrixDisplay)

out = Path("outputs")
val = pd.read_csv(out / "validation.csv")
scores = pd.read_csv(out / "scores.csv")
best = max(val.columns[1:], key=lambda k: average_precision_score(val.Class, val[k]))


def save(name):
    plt.savefig(out / name, dpi=300, bbox_inches="tight")
    plt.close()


plt.figure(figsize=(8, 5))
for k in scores.columns[1:]:
    p, r, _ = precision_recall_curve(scores.Class, scores[k])
    ap = average_precision_score(scores.Class, scores[k])
    plt.step(r, p, where="post", label=f"{k} · AP {ap:.4f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Test set precision and recall")
plt.legend(loc="lower left")
save("03_pr_curves_comparison.png")

grid = np.arange(5, 96) / 100
metrics = np.array([precision_recall_fscore_support(
    val.Class, val[best] >= t, average="binary", zero_division=0)[:3] for t in grid])
threshold = grid[metrics[:, 2].argmax()]
plt.figure(figsize=(8, 5))
plt.plot(grid, metrics, label=["Precision", "Recall", "F1"])
plt.axvline(threshold, color="black", linestyle=":", label=f"Best F1 at {threshold:.2f}")
plt.legend()
plt.xlabel("Decision threshold")
plt.title(best + " on validation data")
save("04_threshold_tuning.png")

cm = ConfusionMatrixDisplay.from_predictions(scores.Class, scores[best] >= threshold,
                                             values_format="d", cmap="Blues")
tn, fp, fn, tp = cm.confusion_matrix.ravel()
save("confusion_matrix.png")
cost = fn*120 + fp*2
(out / "06_business_cost_summary.txt").write_text(
    f"{best} at {threshold:.2f}\nTN {tn}, FP {fp}, FN {fn}, TP {tp}\n"
    f"Missed fraud ${fn*120:,}, false alerts ${fp*2:,}\n"
    f"Total cost ${cost:,}\nSavings vs no alerts ${120*tp-2*fp:,}\n")
(out / "threshold.txt").write_text(str(threshold))

import shap
model = joblib.load("models/best_lgbm_model.joblib")
tree = model.steps[-1][1] if hasattr(model, "steps") else model
x = pd.read_csv(out / "shap_input.csv")
values = shap.TreeExplainer(tree)(x)
shap.plots.beeswarm(values[:, :, 1] if values.values.ndim == 3 else values, show=False)
save("05_shap_summary.png")
