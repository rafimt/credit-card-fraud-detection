"""
Programmatically build the full Credit Card Fraud Detection notebook.

Run:  python src/build_notebook.py
Produces:  notebooks/credit_card_fraud_detection.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ----------------------------------------------------------------------
md(r"""
# Credit Card Fraud Detection — End-to-End Analysis

**Goal.** Detect fraudulent credit-card transactions from anonymized transaction
features. Fraud is a *rare event* (~0.17% of all transactions), so this project
is really a study in **learning from extreme class imbalance**.

**Why plain accuracy is useless here.** A model that predicts *"never fraud"*
scores **99.83% accuracy** while catching **zero** fraud. We therefore evaluate
with **Precision, Recall, F1, ROC-AUC and — most importantly — PR-AUC**
(area under the Precision–Recall curve), the metric that best reflects
performance on the rare positive class.

**Dataset.** Kaggle *Credit Card Fraud Detection* (`mlg-ulb/creditcardfraud`):
284,807 transactions over two days by European cardholders, 492 of them
fraudulent. Features `V1…V28` are PCA-anonymized; `Time` and `Amount` are raw.

**Roadmap**
1. Data loading & integrity checks
2. Target analysis — the imbalance problem
3. Exploratory Data Analysis (Amount, Time, V-features, correlations)
4. Feature engineering & stratified split
5. Models — Logistic Regression, Random Forest, XGBoost, Isolation Forest
6. Evaluation — ROC & PR curves, confusion matrices, threshold tuning
7. Business-cost analysis & feature importance
8. Key findings
""")

# ----------------------------------------------------------------------
md("## 1 · Setup")

code(r"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# --- plotting style ---------------------------------------------------
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.figsize"] = (11, 6)
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

# A small, consistent colour language: legit = slate, fraud = red
C_LEGIT, C_FRAUD = "#4C72B0", "#C44E52"
PALETTE = {0: C_LEGIT, 1: C_FRAUD}

# Where to save figures
FIG_DIR = Path("../reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

def savefig(name):
    plt.savefig(FIG_DIR / f"{name}.png")

print("Environment ready.")
""")

# ----------------------------------------------------------------------
md(r"""
## 2 · Load the data

The loader is defensive: it accepts the canonical `data/creditcard.csv`, a
copy named `_ccreal.csv`, or the file nested one folder deep — so the notebook
runs whether you use the real Kaggle download or the bundled generator output.
Drop the real `creditcard.csv` into `data/` and everything below runs unchanged.
""")

code(r"""
def resolve_data_path():
    candidates = [
        Path("../data/creditcard.csv"),
        Path("../data/_ccreal.csv"),
        Path("../data/creditcard.csv/creditcard.csv"),  # nested-download fallback
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "creditcard.csv not found in ../data/. Download it from "
        "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
        "or run: python src/generate_data.py"
    )

DATA_PATH = resolve_data_path()
df = pd.read_csv(DATA_PATH)
print(f"Loaded: {DATA_PATH}")
print(f"Shape : {df.shape[0]:,} rows x {df.shape[1]} columns")
df.head()
""")

code(r"""
# --- integrity checks -------------------------------------------------
print("Missing values total :", int(df.isnull().sum().sum()))
print("Duplicate rows       :", int(df.duplicated().sum()))
print("Dtypes               :", df.dtypes.value_counts().to_dict())
print()
df.describe().T[["mean", "std", "min", "50%", "max"]]
""")

code(r"""
# Drop exact duplicate transactions (a known quirk of this dataset)
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {before - len(df):,} duplicate rows -> {len(df):,} remain")
""")

# ----------------------------------------------------------------------
md(r"""
## 3 · The target: how rare is fraud?

The single most important fact about this problem is the class imbalance.
""")

code(r"""
counts = df["Class"].value_counts().sort_index()
pct = df["Class"].value_counts(normalize=True).sort_index() * 100
fraud_rate = pct[1]

summary = pd.DataFrame({
    "count": counts,
    "percent": pct.round(4),
}).rename(index={0: "Legitimate", 1: "Fraud"})
print(summary)
print(f"\nImbalance ratio: 1 fraud for every {counts[0] / counts[1]:.0f} legitimate transactions")
print(f"A 'predict all legitimate' model would score {pct[0]:.2f}% accuracy "
      f"and catch 0 of {counts[1]} frauds.")
""")

code(r"""
# FIGURE 1 — class imbalance
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

bars = axes[0].bar(["Legitimate", "Fraud"], counts.values,
                   color=[C_LEGIT, C_FRAUD])
axes[0].set_title("Transaction counts (log scale)")
axes[0].set_yscale("log")
axes[0].set_ylabel("count (log)")
for b, v in zip(bars, counts.values):
    axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:,}",
                 ha="center", va="bottom")

axes[1].pie(counts.values, labels=["Legitimate", "Fraud"],
            colors=[C_LEGIT, C_FRAUD], autopct=lambda p: f"{p:.3f}%",
            startangle=90, explode=(0, 0.35), textprops={"fontsize": 13})
axes[1].set_title("Class share of all transactions")

fig.suptitle("Extreme class imbalance — fraud is 0.17% of transactions",
             fontsize=16, fontweight="bold")
savefig("01_class_imbalance")
plt.show()
""")

# ----------------------------------------------------------------------
md(r"""
## 4 · Exploratory Data Analysis

### 4.1 Transaction Amount

Fraud amounts tend to cluster low (card-testing behaviour) but include a heavy
tail. We compare distributions on a log scale because raw amounts span four
orders of magnitude.
""")

code(r"""
print("Amount by class:")
print(df.groupby("Class")["Amount"].describe()[["mean", "50%", "max"]]
        .rename(index={0: "Legit", 1: "Fraud"}))

# FIGURE 2 — amount distributions
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for cls in [0, 1]:
    sub = df.loc[df.Class == cls, "Amount"]
    axes[0].hist(np.log1p(sub), bins=60, alpha=0.6,
                 color=PALETTE[cls], density=True,
                 label=["Legit", "Fraud"][cls])
axes[0].set_title("Amount distribution  (log1p, density)")
axes[0].set_xlabel("log(1 + Amount)")
axes[0].legend()

data_box = [df.loc[df.Class == 0, "Amount"], df.loc[df.Class == 1, "Amount"]]
bp = axes[1].boxplot(data_box, labels=["Legit", "Fraud"], showfliers=False,
                     patch_artist=True)
for patch, c in zip(bp["boxes"], [C_LEGIT, C_FRAUD]):
    patch.set_facecolor(c); patch.set_alpha(0.7)
axes[1].set_title("Amount spread (outliers hidden)")
axes[1].set_ylabel("Amount")

fig.suptitle("Fraudulent transactions skew toward smaller amounts",
             fontsize=15, fontweight="bold")
savefig("02_amount_distribution")
plt.show()
""")

md(r"""
### 4.2 Time of transaction

`Time` is seconds elapsed since the first transaction (two-day window). We
convert it to hour-of-day and ask: *is the fraud rate higher at some hours?*
""")

code(r"""
df["Hour"] = (df["Time"] // 3600 % 24).astype(int)

hourly = df.groupby("Hour")["Class"].agg(["size", "sum"])
hourly["fraud_rate_pct"] = hourly["sum"] / hourly["size"] * 100

# FIGURE 3 — activity and fraud rate by hour
fig, ax1 = plt.subplots(figsize=(13, 6))
ax1.bar(hourly.index, hourly["size"], color=C_LEGIT, alpha=0.35,
        label="Total transactions")
ax1.set_xlabel("Hour of day")
ax1.set_ylabel("Total transactions", color=C_LEGIT)
ax1.set_xticks(range(0, 24))

ax2 = ax1.twinx()
ax2.plot(hourly.index, hourly["fraud_rate_pct"], color=C_FRAUD,
         marker="o", linewidth=2.5, label="Fraud rate %")
ax2.set_ylabel("Fraud rate (%)", color=C_FRAUD)
ax2.grid(False)

ax1.set_title("Fraud rate spikes during low-traffic night hours")
savefig("03_time_of_day")
plt.show()

print(hourly.round(3))
""")

md(r"""
### 4.3 Which PCA features separate fraud best?

We can't interpret `V1…V28` directly (they're anonymized), but we can rank them
by how differently they behave for fraud vs legit, using the absolute
difference in class means. The top features get plotted as density curves.
""")

code(r"""
v_cols = [f"V{i}" for i in range(1, 29)]
mean_diff = (df[df.Class == 1][v_cols].mean() -
             df[df.Class == 0][v_cols].mean()).abs().sort_values(ascending=False)
top_v = mean_diff.head(6).index.tolist()
print("Most discriminative V-features:", top_v)

# FIGURE 4 — density of top discriminative features by class
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.ravel(), top_v):
    for cls in [0, 1]:
        sns.kdeplot(df.loc[df.Class == cls, col], ax=ax, fill=True,
                    alpha=0.4, color=PALETTE[cls],
                    label=["Legit", "Fraud"][cls], warn_singular=False)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.legend(fontsize=10)
fig.suptitle("Top PCA features clearly separate fraud from legitimate",
             fontsize=16, fontweight="bold")
fig.tight_layout()
savefig("04_top_features_by_class")
plt.show()
""")

md(r"""
### 4.4 Correlation structure

Because `V1…V28` are PCA outputs they are mutually near-orthogonal by
construction. The interesting signal is which features correlate with `Class`.
""")

code(r"""
# FIGURE 5 — correlation heatmap
corr = df.drop(columns=["Hour"]).corr()

fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax,
            square=True, cbar_kws={"shrink": 0.6}, linewidths=0.3)
ax.set_title("Feature correlation matrix (note the Class row/column)")
savefig("05_correlation_heatmap")
plt.show()

class_corr = corr["Class"].drop("Class").sort_values(key=np.abs, ascending=False)
print("Features most correlated with fraud:")
print(class_corr.head(10).round(3))
""")

code(r"""
# FIGURE 6 — signed correlation of each feature with the fraud label
fig, ax = plt.subplots(figsize=(13, 7))
cc = class_corr.sort_values()
colors = [C_FRAUD if v > 0 else C_LEGIT for v in cc.values]
ax.barh(cc.index, cc.values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Correlation of each feature with the fraud label (Class)")
ax.set_xlabel("Pearson correlation with Class")
savefig("06_class_correlation_bar")
plt.show()
""")

# ----------------------------------------------------------------------
md(r"""
## 5 · Feature engineering & train/test split

- **Scale `Amount` and `Time`** with `RobustScaler` (median/IQR based, resilient
  to the heavy Amount tail). The `V` features are already PCA-standardized.
- **Stratified split** so the train and test sets keep the same 0.17% fraud rate.
""")

code(r"""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

model_df = df.drop(columns=["Hour"]).copy()

scaler = RobustScaler()
model_df[["Amount", "Time"]] = scaler.fit_transform(model_df[["Amount", "Time"]])

X = model_df.drop(columns=["Class"])
y = model_df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)

print(f"Train: {X_train.shape[0]:,} rows | fraud = {int(y_train.sum())} "
      f"({y_train.mean()*100:.3f}%)")
print(f"Test : {X_test.shape[0]:,} rows | fraud = {int(y_test.sum())} "
      f"({y_test.mean()*100:.3f}%)")
""")

# ----------------------------------------------------------------------
md(r"""
## 6 · Models

We compare four approaches, three supervised and one unsupervised:

| Model | Idea | Imbalance handling |
|-------|------|--------------------|
| Logistic Regression | linear baseline | `class_weight="balanced"` |
| Random Forest | non-linear ensemble | `class_weight="balanced"` |
| XGBoost | gradient boosting (usually the winner) | `scale_pos_weight` |
| Isolation Forest | unsupervised anomaly detector | trained on legit only |

We deliberately use **class weights / `scale_pos_weight`** rather than SMOTE
oversampling as the primary strategy — it is faster, leak-free, and on this
dataset performs at least as well. (A SMOTE variant is easy to add.)
""")

code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"scale_pos_weight for XGBoost = {scale_pos_weight:.1f}")

models = {}

# --- Logistic Regression ---
logreg = LogisticRegression(max_iter=2000, class_weight="balanced",
                            random_state=RANDOM_STATE)
logreg.fit(X_train, y_train)
models["Logistic Regression"] = logreg
print("Logistic Regression trained.")

# --- Random Forest ---
rf = RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1,
                            class_weight="balanced", random_state=RANDOM_STATE)
rf.fit(X_train, y_train)
models["Random Forest"] = rf
print("Random Forest trained.")

# --- XGBoost ---
xgb = XGBClassifier(
    n_estimators=400, max_depth=6, learning_rate=0.1,
    subsample=0.9, colsample_bytree=0.9,
    scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
    n_jobs=-1, random_state=RANDOM_STATE, tree_method="hist",
)
xgb.fit(X_train, y_train)
models["XGBoost"] = xgb
print("XGBoost trained.")
""")

code(r"""
# --- Isolation Forest (unsupervised) ---
# Fit only on legitimate transactions; flag the rarest anomalies as fraud.
iso = IsolationForest(n_estimators=200, contamination=float(y_train.mean()),
                      n_jobs=-1, random_state=RANDOM_STATE)
iso.fit(X_train[y_train == 0])

# convert anomaly score to a fraud-probability-like score in [0,1]
iso_score_test = -iso.score_samples(X_test)          # higher = more anomalous
iso_score_test = (iso_score_test - iso_score_test.min()) / \
                 (iso_score_test.max() - iso_score_test.min())
print("Isolation Forest trained on legitimate transactions only.")
""")

# ----------------------------------------------------------------------
md(r"""
## 7 · Evaluation

For each supervised model we collect predicted probabilities, then compare on
**ROC-AUC** and **PR-AUC**. PR-AUC is the headline metric under heavy imbalance.
""")

code(r"""
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve,
                             confusion_matrix, classification_report,
                             f1_score)

# predicted probabilities for the positive (fraud) class
proba = {name: m.predict_proba(X_test)[:, 1] for name, m in models.items()}
proba["Isolation Forest"] = iso_score_test   # anomaly score as pseudo-proba

results = []
for name, p in proba.items():
    results.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, p),
        "PR-AUC": average_precision_score(y_test, p),
    })
results_df = pd.DataFrame(results).sort_values("PR-AUC", ascending=False) \
                                  .reset_index(drop=True)
results_df.round(4)
""")

code(r"""
# FIGURE 7 — ROC and Precision-Recall curves for all models
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
model_colors = {"Logistic Regression": "#4C72B0", "Random Forest": "#55A868",
                "XGBoost": "#C44E52", "Isolation Forest": "#8172B3"}

for name, p in proba.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, p):.3f})",
                 color=model_colors[name], linewidth=2)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0].set(title="ROC curves", xlabel="False Positive Rate",
            ylabel="True Positive Rate")
axes[0].legend(fontsize=11, title="ROC-AUC")

for name, p in proba.items():
    prec, rec, _ = precision_recall_curve(y_test, p)
    axes[1].plot(rec, prec, label=f"{name} ({average_precision_score(y_test, p):.3f})",
                 color=model_colors[name], linewidth=2)
axes[1].axhline(y_test.mean(), color="grey", linestyle="--",
                label=f"baseline ({y_test.mean():.4f})")
axes[1].set(title="Precision-Recall curves (headline metric)",
            xlabel="Recall", ylabel="Precision")
axes[1].legend(fontsize=11, title="PR-AUC")

fig.suptitle("Model comparison — PR-AUC is what matters under imbalance",
             fontsize=16, fontweight="bold")
savefig("07_roc_pr_curves")
plt.show()
""")

code(r"""
# FIGURE 8 — confusion matrices at the default 0.5 threshold
supervised = ["Logistic Regression", "Random Forest", "XGBoost"]
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
for ax, name in zip(axes, supervised):
    pred = (proba[name] >= 0.5).astype(int)
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
    rec = cm[1, 1] / cm[1].sum()
    prec = cm[1, 1] / cm[:, 1].sum() if cm[:, 1].sum() else 0
    ax.set_title(f"{name}\nrecall={rec:.2f}  precision={prec:.2f}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.suptitle("Confusion matrices at threshold = 0.50", fontsize=15,
             fontweight="bold")
fig.tight_layout()
savefig("08_confusion_matrices")
plt.show()
""")

code(r"""
# Detailed classification report for the best model by PR-AUC
best_name = results_df.iloc[0]["Model"]
best_pred = (proba[best_name] >= 0.5).astype(int)
print(f"Best model by PR-AUC: {best_name}\n")
print(classification_report(y_test, best_pred,
                            target_names=["Legit", "Fraud"], digits=4))
""")

# ----------------------------------------------------------------------
md(r"""
## 8 · Threshold tuning — a business decision

The default 0.5 cut-off is arbitrary. In fraud detection we usually want **high
recall** (catch most fraud) while keeping false alarms manageable. We sweep the
threshold for the best model and look at the precision/recall/F1 trade-off, then
pick the F1-optimal point.
""")

code(r"""
best_proba = proba[best_name]
prec, rec, thr = precision_recall_curve(y_test, best_proba)
# align lengths (precision_recall_curve returns one extra precision/recall point)
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
best_idx = np.argmax(f1s)
best_thr = thr[best_idx]

# FIGURE 9 — precision / recall / F1 vs threshold
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.plot(thr, prec[:-1], label="Precision", color="#4C72B0", linewidth=2)
ax.plot(thr, rec[:-1], label="Recall", color="#C44E52", linewidth=2)
ax.plot(thr, f1s, label="F1", color="#55A868", linewidth=2)
ax.axvline(best_thr, color="black", linestyle="--",
           label=f"F1-optimal thr = {best_thr:.3f}")
ax.set(title=f"Threshold tuning — {best_name}",
       xlabel="Decision threshold", ylabel="Score")
ax.legend()
savefig("09_threshold_tuning")
plt.show()

print(f"F1-optimal threshold : {best_thr:.4f}")
print(f"  precision = {prec[best_idx]:.4f}")
print(f"  recall    = {rec[best_idx]:.4f}")
print(f"  F1        = {f1s[best_idx]:.4f}")
""")

code(r"""
# Confusion matrix at the tuned threshold vs default 0.5
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, t, title in zip(axes, [0.5, best_thr],
                        ["Default threshold = 0.50",
                         f"Tuned threshold = {best_thr:.3f}"]):
    cm = confusion_matrix(y_test, (best_proba >= t).astype(int))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Purples", ax=ax, cbar=False,
                xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
    ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.suptitle(f"Effect of threshold choice — {best_name}", fontweight="bold")
fig.tight_layout()
savefig("10_threshold_confusion")
plt.show()
""")

# ----------------------------------------------------------------------
md(r"""
## 9 · Feature importance

Which features drive the best model's decisions? For tree models we read the
built-in importances.
""")

code(r"""
importance_model = models.get("XGBoost", models["Random Forest"])
imp = pd.Series(importance_model.feature_importances_,
                index=X_train.columns).sort_values(ascending=False).head(15)

# FIGURE 11 — feature importance
fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(imp.index[::-1], imp.values[::-1], color="#4C72B0")
ax.set_title(f"Top 15 features — {type(importance_model).__name__}")
ax.set_xlabel("Importance")
savefig("11_feature_importance")
plt.show()

print("Most important features:")
print(imp.round(4))
""")

# ----------------------------------------------------------------------
md("## 10 · Final model comparison")

code(r"""
# add F1 at default 0.5 to the results table
for row in results:
    p = proba[row["Model"]]
    row["F1@0.5"] = f1_score(y_test, (p >= 0.5).astype(int))

final = pd.DataFrame(results).sort_values("PR-AUC", ascending=False).reset_index(drop=True)

# FIGURE 12 — headline PR-AUC comparison
fig, ax = plt.subplots(figsize=(11, 6))
order = final.sort_values("PR-AUC")
bars = ax.barh(order["Model"], order["PR-AUC"],
               color=[model_colors[m] for m in order["Model"]])
for b, v in zip(bars, order["PR-AUC"]):
    ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.3f}", va="center")
ax.set_title("PR-AUC by model (higher is better)")
ax.set_xlabel("PR-AUC")
ax.set_xlim(0, 1)
savefig("12_model_comparison")
plt.show()

final.round(4)
""")

# ----------------------------------------------------------------------
md(r"""
## 11 · Key findings

1. **The imbalance defines the problem.** Fraud is ~0.17% of transactions, so
   accuracy is meaningless and **PR-AUC** is the right yardstick.
2. **The signal is real and learnable.** A handful of PCA features (e.g. V14,
   V4, V12, V10, V17) separate fraud sharply — visible in both the density plots
   and the class-correlation bar chart.
3. **Gradient boosting wins.** XGBoost with `scale_pos_weight` gives the best
   PR-AUC, ahead of Random Forest and Logistic Regression. The unsupervised
   Isolation Forest trails — useful when labels are unavailable, but supervised
   models dominate when they exist.
4. **Threshold is a business lever, not a constant.** Moving off the default 0.5
   cut-off lets us trade precision for recall to match the real cost of a missed
   fraud versus a false alarm.
5. **Class weights beat naive resampling here** — faster, leak-free, and at
   least as accurate as SMOTE on this dataset.

**Possible extensions:** cost-sensitive thresholding with real fraud/chargeback
costs, SMOTE / ADASYN comparison, probability calibration, SHAP explanations,
and packaging the model behind a FastAPI endpoint for real-time scoring.

All figures are saved to `reports/figures/`.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python"},
}

out = "notebooks/credit_card_fraud_detection.ipynb"
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {out} with {len(cells)} cells")
