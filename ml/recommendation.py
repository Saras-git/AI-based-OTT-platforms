import pandas as pd
import numpy as np
import os
import joblib
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

_rec_data = None

def build_recommendation_engine():
    from preprocessing.preprocess import get_cleaned_df
    global _rec_data
    df = get_cleaned_df().reset_index(drop=True)
    df['content_str'] = (
        df['listed_in'].fillna('') + ' ' +
        df['type'].fillna('') + ' ' +
        df['description'].fillna('') + ' ' +
        df['director'].fillna('') + ' ' +
        df['country'].fillna('')
    )
    tfidf = TfidfVectorizer(max_features=3000, stop_words='english', ngram_range=(1,2))
    tfidf_matrix = tfidf.fit_transform(df['content_str'])
    cos_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    _rec_data = {
        'df': df,
        'cos_sim': cos_sim,
        'indices': pd.Series(df.index, index=df['title'].str.lower())
    }
    model_path = os.path.join(MODELS_DIR, 'rec_engine.pkl')
    joblib.dump({'df_cols': df[['title','type','listed_in','platform','rating','prediction_label','sentiment_score']],
                 'cos_sim': cos_sim,
                 'indices': _rec_data['indices']}, model_path)
    print(f"Recommendation engine saved to {model_path}")
    return _rec_data

def load_rec_engine():
    global _rec_data
    if _rec_data is not None:
        return _rec_data
    model_path = os.path.join(MODELS_DIR, 'rec_engine.pkl')
    if os.path.exists(model_path):
        data = joblib.load(model_path)
        _rec_data = data
        return _rec_data
    print("Building recommendation engine...")
    return build_recommendation_engine()

def get_recommendations(title, n=5):
    data = load_rec_engine()
    title_lower = title.lower()
    indices = data['indices']
    if title_lower not in indices.index:
        matches = [t for t in indices.index if title_lower in t]
        if not matches:
            return []
        title_lower = matches[0]
    idx = indices[title_lower]
    if hasattr(idx, '__len__'):
        idx = idx.iloc[0]
    cos_sim = data['cos_sim']
    sim_scores = list(enumerate(cos_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:n]
    df = data.get('df', data.get('df_cols'))
    results = []
    for i, score in sim_scores:
        row = df.iloc[i]
        results.append({
            'title': str(row.get('title', '')),
            'type': str(row.get('type', '')),
            'genre': str(row.get('listed_in', '')),
            'platform': str(row.get('platform', '')),
            'rating': str(row.get('rating', '')),
            'prediction_label': str(row.get('prediction_label', 'Average')),
            'sentiment_score': float(row.get('sentiment_score', 0.5)),
            'similarity': round(float(score), 3)
        })
    return results

if __name__ == '__main__':
    build_recommendation_engine()
    recs = get_recommendations('Squid Game')
    for r in recs:
        print(r)
