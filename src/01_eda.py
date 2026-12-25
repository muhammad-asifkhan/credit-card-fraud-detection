import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("data/creditcard.csv")
df.describe().T.to_csv("outputs/summary.csv")
sns.set_theme(style="whitegrid")
counts = df.Class.value_counts().sort_index()
ax = counts.plot.bar(color=["#127976", "#d65338"], rot=0, figsize=(7, 4))
ax.set_xticklabels(["Legitimate", "Fraud"])
ax.bar_label(ax.containers[0], labels=[f"{n:,} ({n/len(df):.2%})" for n in counts])
ax.set(title="Transactions by class", ylim=(0, counts.max()*1.15))
plt.savefig("outputs/01_class_imbalance.png", dpi=300, bbox_inches="tight")
plt.close()

df["Hour since start (mod 24)"] = df.Time // 3600 % 24
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col in zip(axes, ["Amount", "Hour since start (mod 24)"]):
    sns.histplot(df, x=col, hue="Class", common_norm=False, stat="percent",
                 bins=np.r_[0, np.geomspace(.01, df.Amount.max(), 65)] if col=="Amount" else np.arange(25), element="step",
                 palette=["#127976", "#d65338"], ax=ax)
    if col=="Amount":
        ax.set_xscale("symlog", linthresh=.1)
fig.tight_layout()
fig.savefig("outputs/02_amount_time_dist.png", dpi=300)
