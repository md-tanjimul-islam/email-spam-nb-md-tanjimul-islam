# Email Spam Classifier – Project Summary

**Md Tanjimul Islam · MLB2 Project 3 · Naive Bayes text classification**

**Problem.** Decide from an email's body text alone whether it is spam (1) or a legitimate "ham" email (0), and compare how three kinds of Naive Bayes behave on different representations of the same text.

**Dataset.** SpamAssassin emails, `email_text.csv` from Kaggle (Apache SpamAssassin Public Mail Corpus, 2002–2005, Apache 2.0). It has 5,640 emails, 4,072 ham and 1,568 spam (27.8%). There were no missing or empty texts and no exact duplicates. Three extra copies that differed only in spacing were removed, so 5,637 emails were used. No labels conflicted. The text came already lowercased, with numbers replaced by `escapenumber` and most punctuation removed.

**Preprocessing.** Lowercasing and number replacement are kept as safety steps for new messages. Glued placeholders are split off, contractions are expanded (`don't` → `do not`), and non-letter symbols are removed. The text is tokenised and stopwords are dropped, but negation words (`no`, `not`, `never`…) are kept. The data is split 80/20 with stratification (`random_state=42`) *before* any vectorizer is fitted. Each vectorizer sits inside a scikit-learn `Pipeline`. Smoothing (`alpha`) and vocabulary size were tuned with 5-fold CV on the training set only.

**Models.** A: counts + MultinomialNB · B: TF-IDF + MultinomialNB · C: binary presence + BernoulliNB · D: ten numeric features (length, unique-word ratio, stopword ratio, number/link counts…, log-transformed) + GaussianNB.

**Best result.** The model was chosen by training CV F1: **TF-IDF + MultinomialNB (B)**.

| Test set (1,128 emails) | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Always-ham baseline | 0.723 | 0.000 | 0.000 | 0.000 | 0.500 | 0.278 |
| A Count + MNB | 0.975 | 0.973 | 0.936 | 0.954 | 0.989 | 0.976 |
| **B TF-IDF + MNB** | **0.973** | **0.970** | **0.930** | **0.949** | **0.998** | **0.994** |
| C Binary + BNB | 0.960 | 0.986 | 0.869 | 0.924 | 0.992 | 0.980 |
| D Numeric + GNB | 0.699 | 0.429 | 0.262 | 0.325 | 0.666 | 0.411 |

**Three findings**

1. **Word content matters far more than message shape.** The three bag-of-words models reach F1 0.92–0.95. GaussianNB on length and count features does worse than always guessing ham, because those features overlap heavily between classes and are strongly correlated with each other.
2. **The representation changes the kind of mistakes.** Counts and TF-IDF are almost tied on hard predictions, but TF-IDF ranks emails better. BernoulliNB makes the fewest false alarms (4) but misses the most spam (41).
3. **Errors are mostly missed spam.** Model B had 22 false negatives and 9 false positives. Missed spam was often non-English, deliberately broken-up text, or newsletter-style. False alarms were mostly genuine marketing emails. The strongest word signals (HTML font leftovers for spam, open-source project names for ham) show that the model partly learns where emails came from.

**One limitation.** The corpus is 20 years old and its ham comes mostly from technical mailing lists. These scores therefore reflect this dataset only and say nothing reliable about filtering modern email. The project is a coursework exercise, not a production spam filter.
