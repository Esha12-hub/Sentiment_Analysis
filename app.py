import streamlit as st
import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ================== NLTK setup ==================
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words("english"))
lem = WordNetLemmatizer()

# ================== Preprocessing ==================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # keep only letters
    tokens = word_tokenize(text)
    filtered_tokens = [w for w in tokens if w not in stop_words]
    lemmatized_words = [lem.lemmatize(w, pos='v') for w in filtered_tokens]
    return " ".join(lemmatized_words)

# ================== Load Saved Models ==================
@st.cache_resource
def load_models():
    lr = joblib.load("logistic_model.pkl")
    nb = joblib.load("naive_bayes_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return lr, nb, vectorizer

lr_model, nb_model, vectorizer = load_models()

# ================== Streamlit UI ==================
st.title("🎬 IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review and choose a model to predict sentiment.")

review_input = st.text_area("✍️ Movie Review")
model_choice = st.selectbox("🤖 Select Model", ["Logistic Regression", "Naive Bayes"])

if st.button("🔍 Predict Sentiment"):
    if review_input.strip() == "":
        st.warning("Please enter a review!")
    else:
        cleaned_review = preprocess_text(review_input)
        vectorized_review = vectorizer.transform([cleaned_review])
        
        if model_choice == "Logistic Regression":
            prediction = lr_model.predict(vectorized_review)[0]
        else:
            prediction = nb_model.predict(vectorized_review)[0]
        
        if prediction == 1:
            st.success("🌟 Positive 😊")
        else:
            st.error("❌ Negative 😢")
