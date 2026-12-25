import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

df = pd.read_csv("data/creditcard.csv")
train, test = train_test_split(df, stratify=df.Class, test_size=.2, random_state=42)
pd.concat([test[test.Class == c].sample(n, random_state=42)
           for c, n in enumerate([50, 25])]).to_csv("data/demo_samples.csv", index=False)
cols = ["Time", "Amount"]


def prepare(a, b):
    x, z = a.drop(columns="Class"), b.drop(columns="Class")
    scaler = RobustScaler().fit(x[cols])
    x[cols], z[cols] = scaler.transform(x[cols]), scaler.transform(z[cols])
    return x, z, scaler


def boost(**kwargs):
    return LGBMClassifier(n_estimators=300, learning_rate=.05, random_state=42,
                          verbosity=-1, n_jobs=4, **kwargs)


def smote(rate, model):
    return make_pipeline(SMOTE(sampling_strategy=rate, random_state=42), model)


trees = {"LightGBM balanced": boost(is_unbalance=True),
         "LightGBM SMOTE": smote(.1, boost())}
fit, val = train_test_split(train, stratify=train.Class, test_size=.2, random_state=42)
x, v, _ = prepare(fit, val)
validation = {}
for name, model in trees.items():
    print("Validation", name, flush=True)
    validation[name] = model.fit(x, fit.Class).predict_proba(v)[:, 1]
best = max(validation, key=lambda k: average_precision_score(val.Class, validation[k]))
pd.DataFrame({"Class": val.Class, **validation}).to_csv("outputs/validation.csv", index=False)

x, z, scaler = prepare(train, test)
joblib.dump(scaler, "models/robust_scaler.joblib")
models = {**trees,
          "Logistic balanced": LogisticRegression(class_weight="balanced", max_iter=1000),
          "Logistic SMOTE": smote(.2, LogisticRegression(max_iter=1000)),
          "Isolation Forest": IsolationForest(n_estimators=200, contamination=.0017,
                                              random_state=42, n_jobs=4)}
rows = []
scores = test[["Class"]].copy()
for name, model in models.items():
    print("Training", name, flush=True)
    if isinstance(model, IsolationForest):
        model.fit(x)
        score = -model.decision_function(z)
        pred = score > 0
    else:
        model.fit(x, train.Class)
        score = model.predict_proba(z)[:, 1]
        pred = score >= .5
    if name == best:
        joblib.dump(model, "models/best_lgbm_model.joblib")
        z.sample(1500, random_state=42).to_csv("outputs/shap_input.csv", index=False)
    scores[name] = score
    y = test.Class
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    rows.append([name, average_precision_score(y, score), roc_auc_score(y, score), p, r, f])
scores.to_csv("outputs/scores.csv", index=False)
table = pd.DataFrame(rows, columns=["Model", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"])
table.to_csv("outputs/model_comparison.csv", index=False)
print(table.to_string(index=False))
print("Selected by validation AP", best)
