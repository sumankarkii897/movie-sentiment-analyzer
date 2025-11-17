import streamlit as st
import joblib

# Load trained model, tokenizer, and stopwords
classifier = joblib.load("sentiment_model.joblib")
tokenizer = joblib.load("tokenizer.joblib")
stopwords = joblib.load("stopwords.joblib")

# Feature extraction function
def extract_features(words):
    return {word: True for word in words}

# Sentiment analysis function
def analyze_sentiment(text):
    words = tokenizer.tokenize(text)
    words = [word for word in words if word.lower() not in stopwords]
    features = extract_features(words)
    return classifier.classify(features)

# Streamlit UI
st.title("Movie Review Sentiment Analysis")
st.write("Enter a movie review below and see if it is positive or negative!")

# Text input
user_input = st.text_area("Your Review:")

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        sentiment = analyze_sentiment(user_input)
        if sentiment == "pos":
            st.success(f"The review sentiment is Positive ")
        else:
            st.error(f"The review sentiment is Negative ")
