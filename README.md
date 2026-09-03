# Credit Card Fraud Detection

End-to-end machine-learning project detecting fraudulent credit-card
transactions from anonymized transaction features. The whole challenge is
**learning from extreme class imbalance** — fraud is only **0.17%** of all
transactions — so the project is built around the metrics and techniques that
actually matter in that regime (PR-AUC, class weighting, threshold tuning).

## Dataset

Kaggle — [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(`mlg-ulb/creditcardfraud`).

- 284,807 transactions over two days by European cardholders
- 492 frauds (0.172%)
- Features `V1…V28` are PCA-anonymized; `Time` and `Amount` are raw; `Class` is the label

Place `creditcard.csv` in `data/`. The notebook auto-detects the file. If you
don't have the Kaggle download, `python src/generate_data.py` writes a
realistic stand-in with the identical schema and fraud rate so the notebook
runs unchanged.

## Results

Models compared on the held-out 25% test set (stratified). PR-AUC is the
headline metric under imbalance.

| Model | ROC-AUC | PR-AUC | F1 (@0.5) |
|-------|:------:|:------:|:---------:|
| **XGBoost** | **0.983** | **0.825** | **0.843** |
| Random Forest | 0.947 | 0.813 | 0.827 |
| Logistic Regression | 0.970 | 0.677 | 0.104 |
| Isolation Forest (unsupervised) | 0.941 | 0.087 | 0.117 |

**XGBoost** wins — catching **77% of fraud at 93% precision** at the default
threshold, with the decision threshold tunable to trade precision for recall
against the real business cost of a missed fraud.

## What's inside

```
credit-card-fraud-detection/
├── data/                 # creditcard.csv lives here (git-ignored)
├── notebooks/
│   └── credit_card_fraud_detection.ipynb   # the full analysis
├── reports/figures/      # 12 exported charts (PNG)
├── src/
│   ├── generate_data.py  # realistic synthetic dataset (schema-identical)
│   └── build_notebook.py # regenerates the notebook programmatically
├── requirements.txt
└── README.md
```

## Analysis walkthrough

1. **Data integrity** — missing values, duplicate removal, schema checks
2. **Target analysis** — quantifying the 1-in-599 imbalance
3. **EDA** — Amount & Time distributions, hour-of-day fraud rate, the most
   discriminative PCA features, correlation structure
4. **Feature engineering** — RobustScaler on Amount/Time, stratified split
5. **Modeling** — Logistic Regression, Random Forest, XGBoost (`scale_pos_weight`),
   Isolation Forest (unsupervised, trained on legit only)
6. **Evaluation** — ROC & PR curves, confusion matrices, classification reports
7. **Threshold tuning** — F1-optimal cut-off and the business trade-off
8. **Feature importance** and a final model-comparison chart

## Figures

**Class imbalance — fraud is only 0.17% of transactions**
![Class imbalance](reports/figures/01_class_imbalance.png)

**Transaction amount by class**
![Amount distribution](reports/figures/02_amount_distribution.png)

**Activity and fraud rate by hour of day**
![Time of day](reports/figures/03_time_of_day.png)

**Most discriminative PCA features (fraud vs legit)**
![Top features by class](reports/figures/04_top_features_by_class.png)

**Correlation heatmap**
![Correlation heatmap](reports/figures/05_correlation_heatmap.png)

**Feature correlation with fraud**
![Class correlation bar](reports/figures/06_class_correlation_bar.png)

**ROC & Precision–Recall curves**
![ROC and PR curves](reports/figures/07_roc_pr_curves.png)

**Per-model confusion matrices**
![Confusion matrices](reports/figures/08_confusion_matrices.png)

**Precision / recall / F1 vs decision threshold**
![Threshold tuning](reports/figures/09_threshold_tuning.png)

**Default vs tuned threshold**
![Threshold confusion](reports/figures/10_threshold_confusion.png)

**Top model features**
![Feature importance](reports/figures/11_feature_importance.png)

**Model comparison — PR-AUC leaderboard**
![Model comparison](reports/figures/12_model_comparison.png)

## Reproduce

```bash
pip install -r requirements.txt
# put creditcard.csv in data/  (or: python src/generate_data.py)
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/credit_card_fraud_detection.ipynb
```

## Key takeaways

- Accuracy is meaningless here; **PR-AUC** is the right yardstick.
- A few PCA features (V14, V4, V12, V10, V17) carry most of the fraud signal.
- **Gradient boosting with class weighting** beats resampling — faster and
  leak-free.
- The decision **threshold is a business lever**, not a fixed constant.

## Possible extensions

Cost-sensitive thresholding with real chargeback costs · SMOTE/ADASYN
comparison · probability calibration · SHAP explanations · FastAPI real-time
scoring endpoint.
