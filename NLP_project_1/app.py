
import streamlit as st
import joblib

from preprocess import (
    preprocess_detection,
    preprocess_ar_sentiment,
    english_sentiment_batch
)


lang_model = joblib.load("language_detection_model.pkl")
lang_tfidf = joblib.load("language_detection_tfidf.pkl")

ar_model = joblib.load("arabic_sentiment_model.pkl")
ar_tfidf = joblib.load("arabic_sentiment_tfidf.pkl")

en_model = joblib.load("english_sentiment_model.pkl")
en_tfidf = joblib.load("english_sentiment_tfidf.pkl")


def predict_review(review):
    clean_detect = preprocess_detection(review)
    language = lang_model.predict(lang_tfidf.transform([clean_detect]))[0]

    if language == "ar":
        clean_review = preprocess_ar_sentiment(review)
        prediction = ar_model.predict(ar_tfidf.transform([clean_review]))[0]

    else:
        clean_review = english_sentiment_batch([review])[0]
        prediction = en_model.predict(en_tfidf.transform([clean_review]))[0]

    return language, prediction



st.set_page_config(page_title="Review Analyzer", page_icon="💬")

st.title("Review Analyzer")
st.write("Enter a review to detect its language and sentiment.")

review = st.text_area("Your Review", placeholder="Write your review here...")

if st.button("Analyze Review"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        language, sentiment = predict_review(review)

        st.subheader("Analysis Result")
        st.write("**Detected Language:**", "Arabic" if language == "ar" else "English")

        if sentiment == "positive":
            st.success("Sentiment: Positive!")
        elif sentiment == "negative":
            st.error("Sentiment: Negative")
        else:
            st.info("Sentiment: Neutral")
