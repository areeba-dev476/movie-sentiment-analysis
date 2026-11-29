
import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords

# Page settings
st.set_page_config(
    page_title="Movie Sentiment Predictor",
    page_icon="🎬",
    layout="centered"
)

# Load trained model and TF-IDF vectorizer
@st.cache_resource
def load_files():
    model = joblib.load("best_sentiment_model.joblib")
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    return model, vectorizer

model, tfidf = load_files()

# Text preprocessing
nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"not", "no", "nor", "never"}

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# App heading
st.title("🎬 Movie Review Sentiment Predictor")

st.write(
    "Enter a movie review below and our machine learning "
    "model will predict whether it is positive or negative."
)

# Review input
review = st.text_area(
    "Enter your movie review:",
    placeholder="Write your movie review here..."
)

# Prediction button
if st.button("Predict Sentiment"):

    if review.strip():

        cleaned_review = clean_text(review)
        review_vector = tfidf.transform([cleaned_review])

        prediction = model.predict(review_vector)[0]

        st.subheader("Prediction Result")

        if prediction == "positive":
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")

    else:
        st.warning("Please enter a movie review first.")
