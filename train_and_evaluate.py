"""Spam/Ham SMS classification: compare models, analyse errors, save the deployed model.

Pipeline: load data -> drop duplicate messages -> stratified 80/20 split ->
compare 4 text-classification pipelines (held-out test set + 5-fold CV on train) ->
error analysis -> refit the chosen model on all de-duplicated data and save it for the app.
"""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

SEED = 42
df = pd.read_csv("data_spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]

n_before = len(df)
df = df.drop_duplicates(subset="text").reset_index(drop=True)
print(f"Messages: {n_before} -> {len(df)} after removing duplicates")
print(df["label"].value_counts().to_dict())

y = (df["label"] == "spam").astype(int)          # 1 = spam (positive class)
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], y, test_size=0.2, random_state=SEED, stratify=y)

models = {
    "BoW + Naive Bayes": make_pipeline(CountVectorizer(), MultinomialNB()),
    "TF-IDF + Naive Bayes": make_pipeline(TfidfVectorizer(), MultinomialNB()),
    "TF-IDF + Logistic Regression": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced")),
    "TF-IDF + Linear SVM": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LinearSVC(class_weight="balanced")),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, preds = [], {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    preds[name] = pred
    cv_f1 = cross_validate(pipe, X_train, y_train, cv=cv, scoring="f1")["test_score"]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (spam)": precision_score(y_test, pred),
        "Recall (spam)": recall_score(y_test, pred),
        "F1 (spam)": f1_score(y_test, pred),
        "CV F1 mean": cv_f1.mean(), "CV F1 std": cv_f1.std(),
        "False positives": fp, "False negatives": fn,
    })

results = pd.DataFrame(rows).round(4)
print("\n", results.to_string(index=False))
results.to_csv("results.csv", index=False)
print(f"\nBaseline: predicting 'ham' for everything gives accuracy {1 - y_test.mean():.4f}")

# ---------------- Error analysis ----------------
chosen = "BoW + Naive Bayes"
t = pd.DataFrame({"text": X_test.values, "actual": y_test.values, "pred": preds[chosen]})
errors = t[t.actual != t.pred].assign(
    error=lambda d: d.apply(lambda r: "missed spam" if r.actual == 1 else "false alarm", axis=1))
errors[["text", "error"]].to_csv("errors.csv", index=False)
print(f"\n{chosen}: {len(errors)} errors saved to errors.csv (examples):")
for _, r in errors.head(8).iterrows():
    print(f" [{r.error}] {r.text[:100]}")

# ---------------- Save the deployed model ----------------
# Refit on all de-duplicated data; file names match what app.py loads.
vec = CountVectorizer()
clf = MultinomialNB().fit(vec.fit_transform(df["text"]), df["label"])
joblib.dump(vec, "vectorizer.joblib")
joblib.dump(clf, "spam_classifier_model.joblib")
print("\nSaved vectorizer.joblib and spam_classifier_model.joblib")
