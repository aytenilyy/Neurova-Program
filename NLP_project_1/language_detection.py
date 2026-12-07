
import re
import emoji
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from preprocess import preprocess_detection



BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "detect_df_clean.csv"

print("Loading dataset...", flush=True)

df = pd.read_csv(DATA_PATH)



X = df["clean_detect"].astype(str)
y = df["lang"]

print("Dataset loaded:", df.shape, flush=True)
print("\nLanguage distribution:")
print(y.value_counts())




print("\nSplitting dataset...", flush=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))




print("\nExtracting TF-IDF features...", flush=True)

tfidf = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    min_df=2,
    max_features=100000,
    dtype=np.float32
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Training matrix:", X_train_tfidf.shape)
print("Testing matrix:", X_test_tfidf.shape)




print("\nTraining Naive Bayes...", flush=True)

nb_model = MultinomialNB(alpha=0.1)

nb_model.fit(X_train_tfidf, y_train)

print("Training completed!")




print("\nEvaluating model...", flush=True)

y_pred = nb_model.predict(X_test_tfidf)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nLabel order:", nb_model.classes_)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))




print("\nSaving model...", flush=True)

joblib.dump(
    nb_model,
    BASE_DIR / "language_detection_model.pkl"
)

joblib.dump(
    tfidf,
    BASE_DIR / "language_detection_tfidf.pkl"
)

print("Model and vectorizer saved successfully!")


# test Custom Text


def detect_language(text):

    cleaned_text = preprocess_detection(text)

    text_tfidf = tfidf.transform([cleaned_text])

    prediction = nb_model.predict(text_tfidf)[0]

    return prediction


