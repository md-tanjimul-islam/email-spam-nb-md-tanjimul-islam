# Email Spam Classifier — One-Page Summary

**Author:** Md Tanjimul Islam | **Project:** MLB2 Project 3 (Naive Bayes)

**Problem:** Build a binary classifier that reads an email body and predicts whether it is **ham (0)** or **spam (1)**, comparing Multinomial, Bernoulli, and Gaussian Naive Bayes.

**Dataset:** `email_text.csv` from Kaggle (Apache SpamAssassin Public Mail Corpus, 2002–2005, Apache 2.0). It has 5,640 labelled emails (4,072 ham, 1,568 spam — 27.8% spam) with no missing values or conflicting labels. Dropping 3 repeated spam copies that differed only in spacing left 5,637 emails. The text came pre-cleaned (all lowercase, numbers replaced by `escapenumber`, no subject line).

**Preprocessing:** Safety lowercasing, number-to-`escapenumber` replacement, expanding negations (`won't`, `can't`, `n't`), removing messy symbols, tokenizing, and removing stopwords while keeping negation words (`no`, `not`, `never`, etc.). Data was split 80/20 with stratification (`random_state=42`) **before** fitting any vectorizer inside scikit-learn `Pipeline`s to prevent leakage.

**Models:**
- **A:** `CountVectorizer` + `MultinomialNB`
- **B:** `TfidfVectorizer` + `MultinomialNB`
- **C:** `CountVectorizer(binary=True)` + `BernoulliNB`
- **D:** 10 hand-made numeric email features (`log1p`-transformed counts) + `GaussianNB`

**Best Result:** Chosen by 5-fold training CV F1 (**0.959**): **Model B (TF-IDF + MultinomialNB)**.

| Model (1,128 test emails) | Accuracy | Precision | Recall | F1 (spam) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline (always ham) | 0.723 | 0.000 | 0.000 | 0.000 | 0.500 | 0.278 |
| A: Count + MultinomialNB | 0.975 | 0.973 | 0.936 | 0.954 | 0.989 | 0.976 |
| **B: TF-IDF + MultinomialNB** | **0.973** | **0.970** | **0.930** | **0.949** | **0.998** | **0.994** |
| C: Binary + BernoulliNB | 0.964 | 0.986 | 0.882 | 0.931 | 0.995 | 0.983 |
| D: Numeric + GaussianNB | 0.699 | 0.429 | 0.262 | 0.325 | 0.666 | 0.411 |

**Three Key Findings:**
1. **Words beat message shape:** All three bag-of-words models reached 0.93–0.95 F1, while GaussianNB on length and count features dropped below the always-ham baseline (0.325 F1) because those features overlap heavily between classes.
2. **Representations shift error types:** Counts and TF-IDF performed almost identically at the 0.5 cutoff, though TF-IDF ranked probabilities better. BernoulliNB had the fewest false alarms (4 FPs) but missed more spam (37 FNs).
3. **Most mistakes are missed spam:** Model B had 22 false negatives (mostly plain-text sales or MIME notices) and 9 false positives (legitimate promotional or account renewal emails).

**Main Limitation:** The corpus is from 2002–2005 and most ham comes from technical mailing lists, so these scores reflect an older research dataset and should not be treated as a real-world spam filter.
