# Email Spam Classifier (Naive Bayes)

A coursework text-classification project that classifies emails as **ham (`0`)** or **spam (`1`)** and compares Multinomial, Bernoulli, and Gaussian Naive Bayes.

- **Author:** Md Tanjimul Islam
- **Notebook:** [`email_spam_classifier.ipynb`](email_spam_classifier.ipynb)
- **Summary:** [`summary.md`](summary.md)

*Coursework project only — do not connect to a live inbox or use as a production email filter.*

## Dataset & Attribution
- **Kaggle:** [Emails for spam or ham classification (SpamAssassin)](https://www.kaggle.com/datasets/bayes2003/emails-for-spam-or-ham-classification-spamassassin) (`email_text.csv`)
- **Original source:** [Apache SpamAssassin Public Mail Corpus](https://spamassassin.apache.org/old/publiccorpus/) (Apache 2.0)
- **Size:** 5,640 emails (4,072 ham, 1,568 spam — 27.8% spam) collected in 2002–2005.
- **Note:** `email_text.csv` is not uploaded to this repository to respect original sender copyright.

## Methods
- **Inspection & EDA:** Missing, empty, duplicate, and label checks + 5 readable plots (class balance, character length, word count, top 10 words per class, and average `escapenumber`/`http`/unique words).
- **Preprocessing:** Lowercasing, digits → `escapenumber`, removing symbols, removing stopwords while keeping negations (`no`, `not`, `never`, `nor`), and stratified 80/20 split (`random_state=42`) **before** fitting vectorizers inside scikit-learn `Pipeline`s.
- **Experiments:**
  - **A:** `CountVectorizer` + `MultinomialNB`
  - **B:** `TfidfVectorizer` + `MultinomialNB`
  - **C:** `CountVectorizer(binary=True)` + `BernoulliNB`
  - **D:** 9 hand-made numeric email features + `GaussianNB`
- **Prediction Demo:** `predict_email()` cleans and predicts new text with the fitted pipeline, tested on 2 hypothetical emails (spam & ham) plus empty and unknown-word edge cases.

## Test Results (1,128 Untouched Emails)

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Majority Baseline | 0.722 | 0.000 | 0.000 | 0.000 | 0.500 | 0.278 |
| **A: Count + MultinomialNB** | **0.976** | **0.977** | **0.936** | **0.956** | **0.987** | **0.983** |
| B: TF-IDF + MultinomialNB | 0.965 | 0.966 | 0.905 | 0.934 | 0.996 | 0.990 |
| C: Binary + BernoulliNB | 0.951 | 0.945 | 0.876 | 0.909 | 0.990 | 0.964 |
| D: Numeric + GaussianNB | 0.706 | 0.385 | 0.096 | 0.153 | 0.567 | 0.344 |

## How to Run
```bash
git clone https://github.com/md-tanjimul-islam/email-spam-nb-md-tanjimul-islam.git
cd email-spam-nb-md-tanjimul-islam
pip install -r requirements.txt
```
1. Download `email_text.csv` from the Kaggle link above and place it in the project folder (or inside `data/`).
2. Open and run all cells in `email_spam_classifier.ipynb`.
