import pandas as pd
import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ================== NLTK setup ==================
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words("english"))
lem = WordNetLemmatizer()

# ================== Preprocessing ==================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # keep only letters & spaces
    tokens = word_tokenize(text)
    filtered_tokens = [w for w in tokens if w not in stop_words]
    lemmatized_words = [lem.lemmatize(w, pos='v') for w in filtered_tokens]
    return " ".join(lemmatized_words)

# ================== Load Data ==================
print("📥 Loading dataset...")
df = pd.read_csv("C:\\Users\\Public\\Documents\\VS_Projects\\sentiment_analysis\\IMDB Dataset.csv")

df.dropna(subset=['review', 'sentiment'], inplace=True)

# ⚡ Use smaller subset for debugging (remove this line for full training)
# df = df.sample(5000, random_state=42)

print("🧹 Preprocessing text...")
df['cleaned_review'] = df['review'].apply(preprocess_text)

# ================== Vectorization ==================
print("🔠 Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned_review'])
y = df['sentiment'].map({'positive': 1, 'negative': 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================== Train Models ==================
print("🤖 Training Logistic Regression...")
lr = LogisticRegression(max_iter=100, solver='saga')  # faster solver
lr.fit(X_train, y_train)

print("🤖 Training Naive Bayes...")
nb = MultinomialNB()
nb.fit(X_train, y_train)

# ================== Evaluate ==================
print("📊 Evaluating models...")
lr_acc = accuracy_score(y_test, lr.predict(X_test))
nb_acc = accuracy_score(y_test, nb.predict(X_test))

print(f"✅ Logistic Regression Accuracy: {lr_acc:.4f}")
print(f"✅ Naive Bayes Accuracy: {nb_acc:.4f}")

# ================== Save Models ==================
joblib.dump(lr, "logistic_model.pkl")
joblib.dump(nb, "naive_bayes_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("💾 Models and vectorizer saved successfully!")
