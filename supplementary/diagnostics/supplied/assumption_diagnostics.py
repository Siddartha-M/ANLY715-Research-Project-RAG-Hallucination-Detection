"""Development-only descriptives and logistic-regression assumption checks.
Run from the repository root: python assumption_diagnostics.py
Post hoc: the frozen model and held-out results are not changed."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer

sys.path.insert(0, "phase1")
import export_pipeline as ep

meta = json.loads(Path("results/run_metadata.json").read_text())
ns, _ = ep.load_notebook_functions(42)
df = ep.load_training_frame(meta)
feats = meta["primary_features"]
X = pd.DataFrame([ns["extract_features"](row) for row in df.to_dict("records")])[feats].astype(float)
y, g = df.target.to_numpy(), df.source_id.to_numpy()

# 1. Descriptives by class (SMD = standardized mean difference)
a, b = X[y == 1], X[y == 0]
desc = pd.DataFrame({
    "halluc_mean": a.mean(), "halluc_sd": a.std(),
    "supported_mean": b.mean(), "supported_sd": b.std(),
    "SMD": (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)})

# 2. Multicollinearity: VIF = diagonal of the inverse correlation matrix
desc["VIF"] = np.diag(np.linalg.pinv(np.corrcoef(X.values, rowvar=False)))
print(desc.round(3).to_string())
desc.round(4).to_csv("descriptives_vif.csv")

# 3. Linearity of log-odds: linear vs cubic-spline terms, same grouped folds
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g))
def oof(model):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return average_precision_score(y, p), roc_auc_score(y, p)
lr = lambda: LogisticRegression(C=1.0, max_iter=5000, random_state=42)
print("linear  AP, AUROC: %.4f %.4f" % oof(lambda: make_pipeline(StandardScaler(), lr())))
print("spline  AP, AUROC: %.4f %.4f" % oof(lambda: make_pipeline(
    SplineTransformer(n_knots=4, degree=3, knots="quantile", include_bias=False),
    StandardScaler(), lr())))

# 4. Figure: empirical log-odds by feature decile
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for ax, f in zip(axes.ravel(), feats):
    bins = pd.qcut(X[f], 10, duplicates="drop")
    t = pd.DataFrame({"x": X[f], "y": y, "b": bins}).groupby("b", observed=True).agg(
        x=("x", "mean"), pos=("y", "sum"), n=("y", "size"))
    ax.plot(t.x, np.log((t.pos + .5) / (t.n - t.pos + .5)), "o-")
    ax.set_title(f.replace("_", " "), fontsize=9)
for ax in axes[:, 0]:
    ax.set_ylabel("empirical log-odds")
fig.tight_layout()
fig.savefig("logit_linearity.png", dpi=200)
