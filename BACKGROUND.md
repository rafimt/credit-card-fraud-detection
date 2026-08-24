# Background — Understanding the Problem

A plain-English guide to what this project does, what "fraud" means, what the
mysterious `V` columns are, and how detection actually works. Read this before
the notebook if the domain is new to you.

---

## 1. The purpose

Banks and card networks (Visa, Mastercard) process **billions** of transactions.
A tiny fraction are **fraudulent** — someone using a card that isn't theirs. The
bank wants to **automatically flag** those in real time so it can block the
transaction or alert the cardholder.

**The goal of this project:** build a model that looks at a transaction and
predicts *"is this fraud or legitimate?"* — and does it well despite fraud being
extremely rare.

---

## 2. What is "fraud" here?

A **fraudulent transaction** = a purchase made **without the real cardholder's
authorization**. Real-world examples:

- Someone **steals a card number** (from a hacked website, an ATM skimmer, or a
  phishing email) and buys things online.
- A **lost or stolen physical card** is used before it's cancelled.
- **"Card testing"** — a criminal with a stolen card makes tiny purchases first
  to check the card still works, before attempting big ones. This is why fraud
  amounts skew *small* (visible in the Amount chart).

A **legitimate transaction** = the real owner actually made the purchase.

In the dataset this is the **`Class`** column:

| `Class` | Meaning | Share |
|:------:|---------|------:|
| `0` | Legitimate | 99.83% |
| `1` | Fraud | 0.17% (492 of 284,807) |

---

## 3. What are the `V` values? (V1–V28)

The data comes from **real European card transactions**, so it contains highly
sensitive private information — who bought what, where, which merchant, etc. That
**cannot be published** (privacy law / GDPR).

So before release, the providers applied a math technique called
**PCA (Principal Component Analysis)**, which does two things:

1. **Anonymizes** — scrambles the original features (merchant, location,
   category…) into new numbers you *cannot* reverse-engineer.
2. **Compresses** — packs the important patterns into 28 numbers: **V1 … V28**.

So each `V` value is a **transformed combination of hidden original features**.
You *can't* say "V14 = merchant category" — its real meaning is deliberately
hidden. But the mathematical **signal is preserved**: frauds still sit in
different regions of these V-numbers than legitimate transactions do.

That's exactly what the figure `04_top_features_by_class.png` shows — for
features like **V14, V4, V12**, the fraud curve (red) sits clearly apart from the
legit curve (blue). The model exploits that separation.

The only **two non-anonymized** columns are:

- **`Time`** — seconds since the first transaction (a 2-day window).
- **`Amount`** — the transaction value (euros).

---

## 4. How do you actually *detect* fraud?

The model learns a **pattern** from thousands of past examples where the answer
is already known (the `Class` label). This is **supervised machine learning**.

| Step | What happens |
|------|--------------|
| **1. Learn** | Show the model ~213,000 past transactions *with* their true labels. It learns which combinations of V-values + amount + time tend to be fraud. |
| **2. Predict** | Give it a *new*, unseen transaction. It outputs a **probability**, e.g. "87% likely fraud." |
| **3. Decide** | If the probability is above a **threshold** (e.g. 0.5), flag it as fraud → block or alert the customer. |

The models used here learn this pattern in different ways:

- **Logistic Regression** — draws a (linear) boundary between fraud and legit.
- **Random Forest / XGBoost** — build hundreds of decision trees
  ("if V14 < −5 AND amount < €2 → probably fraud"). **XGBoost was the best**,
  catching **77% of frauds at 93% precision**.
- **Isolation Forest** — the odd one out: it ignores labels entirely. It learns
  what "normal" looks like and flags anything **anomalous** as suspected fraud —
  useful when you have *no* labeled fraud examples.

---

## 5. Why this is hard (and why the project is worth showing)

Because fraud is only **0.17%** of transactions, a lazy model that predicts
*"everything is legitimate"* is **99.83% accurate** — and completely useless
(it catches zero fraud).

That's why this project **does not judge models by accuracy**. It uses:

- **Recall** — *of the real frauds, how many did we catch?*
- **Precision** — *of the ones we flagged, how many were truly fraud?*
- **PR-AUC** (area under the Precision–Recall curve) — the single best summary
  metric under heavy imbalance.

---

## One-sentence summary (interview-ready)

> *"I built a model that flags fraudulent card transactions from anonymized
> (PCA-transformed) features. Because fraud is only 0.17% of the data, I focused
> on handling class imbalance and evaluated with PR-AUC rather than accuracy —
> my XGBoost model caught 77% of fraud at 93% precision."*

---

## Glossary

| Term | Plain meaning |
|------|---------------|
| **PCA** | A math technique that anonymizes and compresses features into new numbers (V1–V28). |
| **Class imbalance** | One outcome (fraud) is far rarer than the other (legit). |
| **Supervised learning** | Learning from past examples whose answers are known. |
| **Threshold** | The probability cut-off above which a transaction is flagged as fraud. |
| **Recall** | Fraction of actual frauds the model successfully catches. |
| **Precision** | Fraction of flagged transactions that are truly fraud. |
| **PR-AUC** | Summary score of the precision/recall trade-off; the headline metric here. |
| **ROC-AUC** | Another ranking-quality score; less informative than PR-AUC under heavy imbalance. |
