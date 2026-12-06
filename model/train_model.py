"""Train and evaluate the Fake News Detection ML pipeline."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
DATASET_PATH = PROJECT_ROOT / "dataset" / "fake_or_real_news.csv"
MODEL_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BACKEND_DIR))
from nlp_preprocess import preprocess_text  # noqa: E402


def evaluate_classifier(model, X_test_vec, y_test) -> dict:
    """Compute classification metrics and confusion matrix on the test split."""
    y_pred = model.predict(X_test_vec)
    cm = confusion_matrix(y_test, y_pred, labels=["FAKE", "REAL"])

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="weighted")), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="weighted")), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "per_class": {
            "FAKE": {
                "precision": round(float(precision_score(y_test, y_pred, pos_label="FAKE")), 4),
                "recall": round(float(recall_score(y_test, y_pred, pos_label="FAKE")), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, pos_label="FAKE")), 4),
            },
            "REAL": {
                "precision": round(float(precision_score(y_test, y_pred, pos_label="REAL")), 4),
                "recall": round(float(recall_score(y_test, y_pred, pos_label="REAL")), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, pos_label="REAL")), 4),
            },
        },
        "confusion_matrix": {
            "labels": ["FAKE", "REAL"],
            "matrix": cm.tolist(),
        },
    }


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    print(f"Loading dataset from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[df["label"].isin(["FAKE", "REAL"])].copy()

    df["combined_raw"] = (df["title"] + " " + df["text"]).str.strip()
    print("Applying NLP preprocessing (cleaning, stopword removal, lemmatization)...")
    df["cleaned_text"] = df["combined_raw"].apply(preprocess_text)
    df = df[df["cleaned_text"].str.len() > 0].copy()

    label_counts = df["label"].value_counts().to_dict()

    X_train_raw, X_test_raw, y_train, y_test, idx_train, idx_test = train_test_split(
        df["cleaned_text"],
        df["label"],
        df.index,
        test_size=0.20,
        stratify=df["label"],
        random_state=42,
    )

    print("Extracting TF-IDF features (unigrams + bigrams)...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_df=0.75,
        min_df=2,
        max_features=30000,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train_raw)
    X_test_vec = vectorizer.transform(X_test_raw)

    print("Training Logistic Regression classifier...")
    lr_model = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    lr_model.fit(X_train_vec, y_train)
    lr_metrics = evaluate_classifier(lr_model, X_test_vec, y_test)

    print("Training Multinomial Naive Bayes baseline for comparison...")
    nb_model = MultinomialNB(alpha=0.5)
    nb_model.fit(X_train_vec, y_train)
    nb_metrics = evaluate_classifier(nb_model, X_test_vec, y_test)

    # Collect held-out test articles (never seen during training) for UI quick-test samples
    test_df = df.loc[idx_test].copy()
    test_df["text_len"] = test_df["text"].str.len()
    reasonable_test = test_df[(test_df["text_len"] >= 250) & (test_df["text_len"] <= 1400)]
    sample_real = reasonable_test[reasonable_test["label"] == "REAL"].head(2)
    sample_fake = reasonable_test[reasonable_test["label"] == "FAKE"].head(2)

    samples = []
    for _, row in pd.concat([sample_real, sample_fake]).iterrows():
        samples.append(
            {
                "title": row["title"],
                "content": f"{row['title']}\n\n{row['text']}",
                "ground_truth": row["label"],
            }
        )

    model_path = MODEL_DIR / "fake_news_model.joblib"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.joblib"
    metrics_path = MODEL_DIR / "model_metrics.json"

    joblib.dump(lr_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    metrics_payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "Fake and Real News Dataset (fake_or_real_news.csv)",
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train_raw)),
            "test_samples": int(len(X_test_raw)),
            "class_distribution": {
                "REAL": int(label_counts.get("REAL", 0)),
                "FAKE": int(label_counts.get("FAKE", 0)),
            },
        },
        "vectorizer": {
            "type": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "max_features": 30000,
            "sublinear_tf": True,
        },
        "primary_model": {
            "name": "Logistic Regression",
            "classes": lr_model.classes_.tolist(),
            "supports_confidence": True,
            "metrics": lr_metrics,
        },
        "comparison_models": [
            {
                "name": "Logistic Regression (Selected)",
                "metrics": lr_metrics,
            },
            {
                "name": "Multinomial Naive Bayes",
                "metrics": nb_metrics,
            },
        ],
        "held_out_samples": samples,
    }

    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n=== Training Complete ===")
    print(f"Logistic Regression Accuracy : {lr_metrics['accuracy']:.4f}")
    print(f"Logistic Regression F1-Score : {lr_metrics['f1_score']:.4f}")
    print(f"Logistic Regression CM       : {lr_metrics['confusion_matrix']['matrix']}")
    print(f"Multinomial NB Accuracy      : {nb_metrics['accuracy']:.4f}")
    print(f"Multinomial NB F1-Score      : {nb_metrics['f1_score']:.4f}")
    print(f"Saved model to               : {model_path}")
    print(f"Saved vectorizer to          : {vectorizer_path}")
    print(f"Saved metrics to             : {metrics_path}")


if __name__ == "__main__":
    main()
