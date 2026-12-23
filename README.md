# SMS Spam Detector

Spam/ham classification of SMS messages, with a model comparison, error analysis, and a
Streamlit app that classifies a message and keeps a history of predictions in SQLite.

## Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (UCI / Kaggle):
5,572 English SMS messages labelled `ham` or `spam` (Almeida et al., 2011). A copy is included as `data_spam.csv`.

- 403 messages (7.2%) were exact duplicates. They were removed **before splitting** so the same text cannot appear in both train and test.
- After de-duplication: 5,169 messages (4,516 ham, 653 spam; 12.6% spam).
- The classes are imbalanced: a model that always says "ham" scores **87.3% accuracy**, so accuracy alone is misleading. Results below focus on the spam class (precision, recall, F1).

## Method

- Stratified 80/20 split (`random_state=42`); test set = 1,034 messages (131 spam).
- Four pipelines, all with default or lightly set parameters:
  1. Bag-of-Words (`CountVectorizer`) + Multinomial Naive Bayes
  2. TF-IDF + Multinomial Naive Bayes
  3. TF-IDF (1-2 grams) + Logistic Regression (balanced class weights)
  4. TF-IDF (1-2 grams) + Linear SVM (balanced class weights)
- Evaluation on the held-out test set, plus 5-fold stratified cross-validation (F1 for spam) on the training set.
- Error analysis of the final model (`errors.csv`).

## Results

Held-out test set, spam = positive class:

| Model | Accuracy | Precision | Recall | F1 | CV F1 (5-fold) | False alarms | Missed spam |
|---|---|---|---|---|---|---|---|
| **BoW + Naive Bayes** | **0.9865** | 0.9756 | **0.9160** | **0.9449** | 0.9345 ± 0.0115 | 3 | 11 |
| TF-IDF + Naive Bayes | 0.9516 | 1.0000 | 0.6183 | 0.7642 | 0.7626 ± 0.0251 | 0 | 50 |
| TF-IDF + Logistic Regression | 0.9807 | 0.9440 | 0.9008 | 0.9219 | 0.9282 ± 0.0205 | 7 | 13 |
| TF-IDF + Linear SVM | 0.9816 | 0.9590 | 0.8931 | 0.9249 | 0.9427 ± 0.0160 | 5 | 14 |

### Key takeaways
- **BoW + Naive Bayes, the simplest model, did best on the test set**, and it is the model used in the app. The top three models are within one standard deviation of each other in cross-validation, so the differences between them are small. With only 131 spam messages in the test set, small gaps should not be over-interpreted.
- **TF-IDF + Naive Bayes had perfect precision but missed 38% of spam** (recall 0.62), so the choice of feature weighting mattered a lot for Naive Bayes.
- **Error analysis:** the missed spam messages are mostly conversational or "chat-line" style texts ("Hi babe, I'm home alone, text me back...") and messages with phone numbers but few typical spam words. The few false alarms are short, ordinary messages.

## Run it

```bash
pip install -r requirements.txt
python train_and_evaluate.py     # compares models, writes results.csv / errors.csv, saves the model
streamlit run app.py
```

`train_and_evaluate.py` evaluates on a held-out split, then refits the chosen model on all de-duplicated data and saves `vectorizer.joblib` and `spam_classifier_model.joblib`, which `app.py` loads.

## Files

```
├── app.py                    # Streamlit app (prediction + history + statistics)
├── database.py               # SQLite helpers (messages are stored in emails.db)
├── train_and_evaluate.py     # comparison, error analysis, model saving
├── data_spam.csv
├── requirements.txt
└── README.md
```

## Limitations

- English SMS data from the 2000s; spam today (and in other languages, including Arabic) looks different, so the model would need new data.
- Small dataset, one split plus cross-validation, and no hyperparameter tuning.
- The app stores entered messages in a local `emails.db` file (not included in the repo).
- Possible next steps: character n-grams, a small transformer, Arabic/English data, threshold tuning to trade precision for recall.
