import nltk
from nltk.corpus import movie_reviews, stopwords
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy as nltk_accuracy
from nltk.tokenize import TreebankWordTokenizer
import random
import joblib

# Download required NLTK datasets
nltk.download("movie_reviews")
nltk.download("stopwords")

# Feature extraction function
def extract_features(words):
    return {word: True for word in words}

# Load movie reviews dataset
documents = [(list(movie_reviews.words(fileid)), category)
             for category in movie_reviews.categories()
             for fileid in movie_reviews.fileids(category)]

# Shuffle for random distribution
random.shuffle(documents)

# Prepare featuresets for training and testing
featuresets = [(extract_features(d), c) for (d, c) in documents]
train_set, test_set = featuresets[:1600], featuresets[1600:]

# Train Naive Bayes classifier
classifier = NaiveBayesClassifier.train(train_set)

# Evaluate classifier
accuracy = nltk_accuracy(classifier, test_set)
print(f"Accuracy: {accuracy*100:.2f}%")
classifier.show_most_informative_features(10)

# Initialize tokenizer and stopwords
tokenizer = TreebankWordTokenizer()
english_stopwords = set(stopwords.words("english"))

# Sentiment analysis function
def analyze_sentiment(text):
    words = tokenizer.tokenize(text)
    words = [word for word in words if word.lower() not in english_stopwords]
    features = extract_features(words)
    return classifier.classify(features)

# Test the classifier with sample sentences
test_sentences = [
    "I absolutely loved this movie. It was amazing!",
    "The film was terrible and boring.",
    "It was an okay movie. Not the best, but not the worst.",
    "What a fantastic performance by the lead actor!"
]

for sentence in test_sentences:
    print(f"Sentence: {sentence}")
    print(f"Predicted sentiment: {analyze_sentiment(sentence)}\n")

# Save the trained model and tokenizer using joblib
joblib.dump(classifier, "sentiment_model.joblib")
joblib.dump(tokenizer, "tokenizer.joblib")
joblib.dump(english_stopwords, "stopwords.joblib")
