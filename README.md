# Email Spam Classifier (Naive Bayes)

A coursework text-classification project that classifies email bodies as **ham (`0`)** or **spam (`1`)** and compares Multinomial, Bernoulli, and Gaussian Naive Bayes.

- **Author:** Md Tanjimul Islam
- **Notebook:** [`email_spam_classifier.ipynb`](email_spam_classifier.ipynb)
- **Summary:** [`summary.md`](summary.md)

*Coursework project only — do not connect to a live inbox or use as a production email filter.*

## Dataset & Attribution
- **Kaggle:** [Emails for spam or ham classification (SpamAssassin)](https://www.kaggle.com/datasets/bayes2003/emails-for-spam-or-ham-classification-spamassassin) (`email_text.csv`)
- **Original source:** [Apache SpamAssassin Public Mail Corpus](https://spamassassin.apache.org/old/publiccorpus/) (Apache 2.0)
- **Size:** 5,640 emails (4,072 ham, 1,568 spam, ~28% spam) from 2002–2005; 5,637 used after removing 3 spacing-only spam duplicates.
- **Note:** `email_text.csv` is excluded from this repo to respect original sender copyright.

## Methods
- **Inspection & EDA:** Missing/duplicate/label checks + 5 plots (class balance, character length, word count, top 15 words per class, and `escapenumber`/`http`/unique-word comparisons).
- **Preprocessing:** Lowercasing, numbers → `escapenumber`, negation-preserving cleaning (`no`, `not`, `never` kept), symbol stripping, and stratified 80/20 split (`random_state=42`) **before** fitting vectorizers inside scikit-learn `Pipeline`s.
- **Experiments:**
  - **A:** `CountVectorizer` + `MultinomialNB`
  - **B:** `TfidfVectorizer` + `MultinomialNB`
  - **C:** `CountVectorizer(binary=True)` + `BernoulliNB`
  - **D:** 10 numeric email features (`log1p`-transformed counts) + `GaussianNB`
- **Demo:** `predict_email()` cleans and scores new messages with the fitted pipeline, tested on 2 hypothetical emails plus empty and unknown-word edge cases.

## Test Results (1,128 Untouched Emails)

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline (always ham) | 0.723 | 0.000 | 0.000 | 0.000 | 0.500 | 0.278 |
| A: Count + MultinomialNB | 0.975 | 0.973 | 0.936 | 0.954 | 0.989 | 0.976 |
| **B: TF-IDF + MultinomialNB** | **0.973** | **0.970** | **0.930** | **0.949** | **0.998** | **0.994** |
| C: Binary + BernoulliNB | 0.964 | 0.986 | 0.882 | 0.931 | 0.995 | 0.983 |
| D: Numeric + GaussianNB | 0.699 | 0.429 | 0.262 | 0.325 | 0.666 | 0.411 |

Model **B (TF-IDF + MultinomialNB)** was chosen by 5-fold training CV F1 (`0.959`).

## How to Run
```bash
git clone https://github.com/md-tanjimul-islam/email-spam-nb-md-tanjimul-islam.git
cd email-spam-nb-md-tanjimul-islam
pip install -r requirements.txt
```
1. Download `email_text.csv` from the Kaggle link above and put it in the repo folder (or inside `data/`).
2. Run `jupyter notebook email_spam_classifier.ipynb` and execute all cells.
