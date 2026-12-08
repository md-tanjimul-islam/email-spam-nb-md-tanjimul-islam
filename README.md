# Email Spam Classifier with Naive Bayes

An end-to-end text classification project. It reads the body of an email and predicts whether it is **spam** or **ham** (legitimate email), and it compares Multinomial, Bernoulli and Gaussian Naive Bayes on different representations of the same text.

- **Author:** Md Tanjimul Islam
- **Course:** MLB2 – Project 3 (individual project)
- **Notebook:** [`email_spam_classifier.ipynb`](email_spam_classifier.ipynb)
- **One-page summary:** [`summary.md`](summary.md)

> This is an educational classifier built for coursework. It is not connected to any mailbox and should not be used as a real email security system.

## Problem and labels

Binary text classification on the email body:

| label | meaning |
|---|---|
| `0` | ham – legitimate email |
| `1` | spam |

## Dataset and attribution

- **Kaggle:** [Emails for spam or ham classification (SpamAssassin)](https://www.kaggle.com/datasets/bayes2003/emails-for-spam-or-ham-classification-spamassassin), file `email_text.csv` (about 11 MB)
- **Original source:** [Apache SpamAssassin Public Mail Corpus](https://spamassassin.apache.org/old/publiccorpus/)
- **Licence:** Apache 2.0. The message text remains the copyright of its original senders.
- **Size:** 5,640 emails, 4,072 ham and 1,568 spam (about 28% spam), collected 2002–2005. After removing 3 extra copies that differed only in spacing, 5,637 emails were used.

**The dataset is not included in this repository**, and the notebook only prints short snippets of emails, never full message bodies.

## Methods

1. **Loading and integrity checks:** shape, data types, missing values, empty texts, exact and whitespace-normalised duplicates, and conflicting labels.
2. **EDA:** five plots (class balance, character length, word count, top 15 words per class, number/link/unique-word comparison) plus written observations.
3. **Text preprocessing:** a safety lowercase step, numbers → `escapenumber` (matching the dataset's own format), splitting off glued placeholders, contraction expansion so negations survive, removal of non-letter symbols, tokenisation, and stopword removal that **keeps negation words** (`no`, `not`, `never`, …).
4. **Train/test split:** 80/20, stratified, `random_state=42`. The split is made before any vectorizer is fitted, and each vectorizer is inside a scikit-learn `Pipeline` to prevent leakage.
5. **Vectorisation and models**

   | Experiment | Representation | Model |
   |---|---|---|
   | A | `CountVectorizer` word counts | `MultinomialNB` |
   | B | `TfidfVectorizer` weights | `MultinomialNB` |
   | C | `CountVectorizer(binary=True)` presence | `BernoulliNB` |
   | D | 10 hand-made numeric features (length, unique-word ratio, stopword ratio, number/link counts, …), log-transformed | `GaussianNB` |

   Smoothing `alpha` and vocabulary size were tuned with 5-fold stratified cross-validation **on the training set only**.
6. **Evaluation:** accuracy, precision, recall, F1 for the spam class, confusion matrices, ROC-AUC, PR-AUC, ROC and precision-recall curves, a majority-class baseline, and error analysis.
7. **Prediction demo:** a function that cleans a new message the same way and classifies it with the fitted pipeline. It is tested on two hypothetical emails and on edge cases (empty input, unknown words).

## Results (untouched test set, 1,128 emails)

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Always-ham baseline | 0.723 | 0.000 | 0.000 | 0.000 | 0.500 | 0.278 |
| A: Count + MultinomialNB | 0.975 | 0.973 | 0.936 | 0.954 | 0.989 | 0.976 |
| **B: TF-IDF + MultinomialNB** | **0.973** | **0.970** | **0.930** | **0.949** | **0.998** | **0.994** |
| C: Binary + BernoulliNB | 0.960 | 0.986 | 0.869 | 0.924 | 0.992 | 0.980 |
| D: Numeric features + GaussianNB | 0.699 | 0.429 | 0.262 | 0.325 | 0.666 | 0.411 |

The final model, **B (TF-IDF + MultinomialNB)**, was chosen by training cross-validation F1, not by the test set. A and B are practically tied at the default threshold, and B ranks emails noticeably better. GaussianNB on numeric features performs poorly: length and count features overlap heavily between classes and break the independence assumption. The notebook discusses the error types, source bias and other limitations in detail.

## How to run

```bash
git clone https://github.com/md-tanjimul-islam/email-spam-nb-md-tanjimul-islam.git
cd email-spam-nb-md-tanjimul-islam
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Get the data:** sign in to Kaggle, open the [dataset page](https://www.kaggle.com/datasets/bayes2003/emails-for-spam-or-ham-classification-spamassassin), download `email_text.csv`, and put it either next to the notebook or in a `data/` folder. If the file is missing, the notebook tries to download it with `kagglehub`. On Kaggle itself you can attach the dataset with **Add Input** instead. On Google Colab, upload `email_text.csv` to the session.

Then open and run all cells:

```bash
jupyter notebook email_spam_classifier.ipynb
```

The full notebook runs in about two minutes on a laptop. All random steps use `random_state=42`.

## Repository contents

| File | Purpose |
|---|---|
| `email_spam_classifier.ipynb` | full analysis with code, plots and explanations |
| `summary.md` | one-page written summary |
| `requirements.txt` | Python packages needed to run the notebook |
| `README.md` | this file |

## Limitations and responsible use

The SpamAssassin corpus is an older public research collection (2002–2005). Most of its ham comes from technical mailing lists, so the model partly learns the sources rather than spam in general. These results should not be treated as evidence that the model can safely filter modern email. Do not send corpus messages to live email accounts, and do not use this notebook to delete, forward or block real messages.
