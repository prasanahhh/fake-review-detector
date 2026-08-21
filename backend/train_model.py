"""
Fake Review Detector — Model Training
Dataset: YelpZip (chiragdaryani/fake-review-detection, preprocessed)
Approach: TF-IDF + Logistic Regression (baseline) vs Linear SVM, pick best.
"""

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

print("Loading data...")
train_df = pd.read_csv("train.csv", sep="\t")
test_df = pd.read_csv("test.csv", sep="\t")

# Drop rows with missing review text
train_df = train_df.dropna(subset=["reviewContent", "flagged"])
test_df = test_df.dropna(subset=["reviewContent", "flagged"])

X_train_text, y_train = train_df["reviewContent"], train_df["flagged"]
X_test_text, y_test = test_df["reviewContent"], test_df["flagged"]

print(f"Train size: {len(X_train_text)}, Test size: {len(X_test_text)}")
print(f"Train label balance:\n{y_train.value_counts()}")

# ---- TF-IDF vectorization ----
print("\nVectorizing (TF-IDF, unigrams+bigrams, max_features=15000)...")
vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.9,
    sublinear_tf=True,
)
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

results = {}

# ---- Model 1: Logistic Regression ----
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
results["LogisticRegression"] = {
    "model": lr,
    "accuracy": accuracy_score(y_test, pred_lr),
    "precision": precision_score(y_test, pred_lr),
    "recall": recall_score(y_test, pred_lr),
    "f1": f1_score(y_test, pred_lr),
}

# ---- Model 2: Linear SVM (calibrated for probability outputs) ----
print("Training Linear SVM (calibrated)...")
svm = CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000), cv=3)
svm.fit(X_train, y_train)
pred_svm = svm.predict(X_test)
results["LinearSVM"] = {
    "model": svm,
    "accuracy": accuracy_score(y_test, pred_svm),
    "precision": precision_score(y_test, pred_svm),
    "recall": recall_score(y_test, pred_svm),
    "f1": f1_score(y_test, pred_svm),
}

# ---- Compare and pick best by F1 ----
print("\n===== Results =====")
for name, r in results.items():
    print(f"{name}: acc={r['accuracy']:.4f} prec={r['precision']:.4f} rec={r['recall']:.4f} f1={r['f1']:.4f}")

best_name = max(results, key=lambda n: results[n]["f1"])
best_model = results[best_name]["model"]
print(f"\nBest model: {best_name}")

pred_best = best_model.predict(X_test)
print("\nClassification report (best model):")
print(classification_report(y_test, pred_best, target_names=["genuine", "fake"]))

# ---- Save artifacts ----
joblib.dump(vectorizer, "vectorizer.joblib")
joblib.dump(best_model, "model.joblib")
with open("model_info.txt", "w") as f:
    f.write(f"Best model: {best_name}\n")
    for name, r in results.items():
        f.write(f"{name}: acc={r['accuracy']:.4f} prec={r['precision']:.4f} rec={r['recall']:.4f} f1={r['f1']:.4f}\n")

print("\nSaved: vectorizer.joblib, model.joblib, model_info.txt")
