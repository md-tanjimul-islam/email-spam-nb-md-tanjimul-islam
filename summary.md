# Email Spam Classifier — One-Page Summary

**Author:** Md Tanjimul Islam | **Project:** MLB2 Project 3 (Naive Bayes)

**Problem:** Classify email body text as **ham (0)** or **spam (1)** using Python, pandas, and scikit-learn, and compare Multinomial, Bernoulli, and Gaussian Naive Bayes.

**Dataset:** `email_text.csv` from Kaggle (Apache SpamAssassin Public Mail Corpus, 2002–2005, Apache 2.0). It contains **5,640 labelled emails** (4,072 ham, 1,568 spam — 27.8% spam) with no missing values, no exact duplicates, and no conflicting labels. The text came already lowercased with digits replaced by `escapenumber` and no subject line.

**Preprocessing:** Lowercase text (safe for new messages), replace digits with `escapenumber`, remove remaining symbols, keep `http`/`www`/`com` and `escapenumber`, and remove English stopwords except negation words (`no`, `not`, `never`, `nor`). Data was split 80/20 with stratification (`random_state=42`) **before** fitting any vectorizer inside scikit-learn `Pipeline`s.

**Models:**
- **A:** `CountVectorizer` + `MultinomialNB`
- **B:** `TfidfVectorizer` + `MultinomialNB`
- **C:** `CountVectorizer(binary=True)` + `BernoulliNB`
- **D:** 9 hand-made numeric email features + `GaussianNB`

**Best Result:** **Model A (`CountVectorizer` + `MultinomialNB`)** achieved the highest F1 (**0.956**) and recall (**0.936**) while keeping precision very high (**0.977**).

| Model (1,128 test emails) | Accuracy | Precision | Recall | F1 (spam) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Majority Baseline | 0.722 | 0.000 | 0.000 | 0.000 | 0.500 | 0.278 |
| **A: Count + MultinomialNB** | **0.976** | **0.977** | **0.936** | **0.956** | **0.987** | **0.983** |
| B: TF-IDF + MultinomialNB | 0.965 | 0.966 | 0.905 | 0.934 | 0.996 | 0.990 |
| C: Binary + BernoulliNB | 0.951 | 0.945 | 0.876 | 0.909 | 0.990 | 0.964 |
| D: Numeric + GaussianNB | 0.706 | 0.385 | 0.096 | 0.153 | 0.567 | 0.344 |

**Three Findings:**
1. **Word features clearly outperform numeric summary features:** The three text models scored 0.91–0.96 F1, while GaussianNB on length and count features dropped below the majority baseline (0.153 F1) because those features are heavily skewed and overlap between classes.
2. **Word counts worked best with default smoothing:** `CountVectorizer` + `MultinomialNB` gave the best balance of precision and recall, while TF-IDF had the highest ROC-AUC (0.996) and PR-AUC (0.990) but slightly lower recall under default `alpha=1.0`.
3. **Most mistakes are missed spam:** Across the text models, false negatives (missed spam) happened more often than false positives (legitimate emails flagged as spam).

**Limitation:** The SpamAssassin corpus is from 2002–2005 and contains mostly technical mailing-list ham, so these results reflect coursework performance on an older dataset and should not be used as a live email security system.
