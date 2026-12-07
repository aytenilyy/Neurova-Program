
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent

AR_PATH = BASE_DIR / "arabic_df_clean.csv"
EN_PATH = BASE_DIR / "eng_df_clean.csv"




def train_sentiment_model(df, language):

    print(f"\n{'='*45}", flush=True)
    print(f"Training {language} Sentiment Model", flush=True)
    print(f"{'='*45}", flush=True)

    X = df["clean_sent"].astype(str)
    y = df["rating"].astype(str).str.lower()

    print("\nClass distribution:")
    print(y.value_counts())

    # Train / Test Split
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
        analyzer="word",
        ngram_range=(1, 2),
    )

    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    print("Training matrix:", X_train_tfidf.shape)
    print("Testing matrix:", X_test_tfidf.shape)

    print("\nTraining Logistic Regression...", flush=True)

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    print("Training completed!")

    # Evaluation
    print("\nEvaluating model...", flush=True)

    y_pred = model.predict(X_test_tfidf)

    print("\nAccuracy:")
    print(accuracy_score(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nLabel order:", model.classes_)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save Model and Vectorizer
    model_path = BASE_DIR / f"{language}_sentiment_model.pkl"
    tfidf_path = BASE_DIR / f"{language}_sentiment_tfidf.pkl"

    joblib.dump(model, model_path)
    joblib.dump(tfidf, tfidf_path)

    print(f"\n{language} model saved successfully!")

    return model, tfidf




print("Loading Arabic dataset...", flush=True)

arabic_df = pd.read_csv(AR_PATH)

arabic_df = arabic_df.dropna(
    subset=["clean_sent", "rating"]
)

arabic_df = arabic_df[
    arabic_df["clean_sent"].str.strip() != ""
].copy()

arabic_df["rating"] = arabic_df["rating"].str.lower()

print("Arabic dataset shape:", arabic_df.shape)



print("\nLoading English dataset...", flush=True)

eng_df = pd.read_csv(EN_PATH)

eng_df = eng_df.dropna(
    subset=["clean_sent", "rating"]
)

eng_df = eng_df[
    eng_df["clean_sent"].str.strip() != ""
].copy()

eng_df["rating"] = eng_df["rating"].str.lower()

print("English dataset shape:", eng_df.shape)


# =====================================
# Train Arabic Mode
# =====================================

arabic_model, arabic_tfidf = train_sentiment_model(
    arabic_df,
    "arabic"
)


# =====================================
# Train English Model
# =====================================

english_model, english_tfidf = train_sentiment_model(
    eng_df,
    "english"
)




def predict_sentiment(text, language):

    if language.lower() in ["ar", "arabic"]:
        model = arabic_model
        vectorizer = arabic_tfidf
    elif language.lower() in ["en", "english"]:
        model = english_model
        vectorizer = english_tfidf
    else:
        raise ValueError("Language must be Arabic or English")

    X = vectorizer.transform([text])

    prediction = model.predict(X)[0]

    return prediction
