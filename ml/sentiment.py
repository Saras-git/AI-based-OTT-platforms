import pandas as pd
import numpy as np
import os
import joblib
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

def preprocess_text(text):
    if pd.isna(text) or not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stopwords = {'the','a','an','is','it','in','on','at','to','for','of','and','or','but',
                 'this','that','are','was','were','be','been','being','have','has','had',
                 'do','does','did','will','would','could','should','may','might','shall'}
    tokens = [w for w in text.split() if w not in stopwords and len(w) > 2]
    return ' '.join(tokens)

def train_sentiment_model():
    from preprocessing.preprocess import get_cleaned_df
    df = get_cleaned_df()
    df = df.dropna(subset=['description', 'sentiment_label'])
    df['cleaned_desc'] = df['description'].apply(preprocess_text)
    X = df['cleaned_desc']
    y = df['sentiment_label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=2)),
        ('clf', LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs'))
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Sentiment Model Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    model_path = os.path.join(MODELS_DIR, 'sentiment_model.pkl')
    joblib.dump(pipeline, model_path)
    print(f"Saved sentiment model to {model_path}")
    return pipeline, acc

def load_sentiment_model():
    model_path = os.path.join(MODELS_DIR, 'sentiment_model.pkl')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    print("Sentiment model not found, training now...")
    model, _ = train_sentiment_model()
    return model

def predict_sentiment(text):
    model = load_sentiment_model()
    cleaned = preprocess_text(text)
    proba = model.predict_proba([cleaned])[0]
    classes = model.classes_
    label = classes[np.argmax(proba)]
    score = float(np.max(proba))
    return label, round(score, 3)

if __name__ == '__main__':
    train_sentiment_model()
