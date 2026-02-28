import pandas as pd
import numpy as np
import re
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def clean_title(title):
    if pd.isna(title):
        return ""
    title = str(title).strip()
    title = re.sub(r'\s+', ' ', title)
    return title

def normalize_genre(genre_str):
    if pd.isna(genre_str):
        return "Unknown"
    genres = [g.strip() for g in str(genre_str).split(',')]
    genre_map = {
        'drama': 'Drama', 'dramas': 'Drama',
        'comedy': 'Comedy', 'comedies': 'Comedy',
        'action': 'Action', 'action & adventure': 'Action',
        'thriller': 'Thriller', 'thrillers': 'Thriller',
        'horror': 'Horror', 'horror movies': 'Horror',
        'documentary': 'Documentary', 'documentaries': 'Documentary',
        'animation': 'Animation', 'animated': 'Animation',
        'family': 'Family', "children & family movies": 'Family',
        'romance': 'Romance', 'romantic movies': 'Romance',
        'sci-fi': 'Sci-Fi', 'sci-fi & fantasy': 'Sci-Fi',
        'crime': 'Crime', 'crime tv shows': 'Crime',
        'reality': 'Reality TV', 'reality tv': 'Reality TV',
        'international': 'International', 'international movies': 'International',
        'kids': 'Kids', "kids' tv": 'Kids',
        'music': 'Music', 'music & musicals': 'Music',
        'sports': 'Sports',
    }
    normalized = []
    for g in genres:
        key = g.lower()
        normalized.append(genre_map.get(key, g.strip()))
    return ', '.join(list(dict.fromkeys(normalized)))[:200]

def extract_duration_minutes(duration_str):
    if pd.isna(duration_str):
        return 0
    duration_str = str(duration_str)
    min_match = re.search(r'(\d+)\s*min', duration_str)
    if min_match:
        return int(min_match.group(1))
    season_match = re.search(r'(\d+)\s*[Ss]eason', duration_str)
    if season_match:
        return int(season_match.group(1)) * 600
    return 0

def compute_sentiment(desc):
    if not desc:
        return 0.5, 'Neutral'
    positive_words = ['love', 'amazing', 'great', 'brilliant', 'wonderful', 'exciting', 'laugh', 'joy', 'triumph', 'hero', 'friendship', 'hope', 'adventure']
    negative_words = ['dark', 'murder', 'death', 'war', 'tragedy', 'horror', 'scary', 'violent', 'crime', 'evil', 'monster', 'blood', 'kill']
    desc_lower = desc.lower()
    pos = sum(1 for w in positive_words if w in desc_lower)
    neg = sum(1 for w in negative_words if w in desc_lower)
    score = (pos - neg + 5) / 10
    score = max(0.1, min(0.9, score))
    if score >= 0.6:
        return round(score, 2), 'Positive'
    elif score <= 0.4:
        return round(score, 2), 'Negative'
    else:
        return round(score, 2), 'Neutral'

def load_and_merge_datasets():
    base = SCRIPT_DIR
    dfs = []
    for fname, platform in [
        ('netflix_titles.csv', 'Netflix'),
        ('amazon_prime_titles.csv', 'Amazon Prime'),
        ('disney_plus_titles.csv', 'Disney+')
    ]:
        path = os.path.join(base, fname)
        if os.path.exists(path):
            df = pd.read_csv(path, encoding='utf-8', on_bad_lines='skip')
            df['platform'] = platform
            dfs.append(df)
            print(f"Loaded {len(df)} rows from {fname}")
    if not dfs:
        raise FileNotFoundError("No CSV datasets found")
    merged = pd.concat(dfs, ignore_index=True)
    print(f"Total rows before cleaning: {len(merged)}")
    merged['title'] = merged['title'].apply(clean_title)
    merged = merged.dropna(subset=['title'])
    merged = merged[merged['title'] != '']
    merged = merged.drop_duplicates(subset=['title', 'platform'], keep='first')
    merged['director'] = merged['director'].fillna('Unknown')
    merged['cast'] = merged['cast'].fillna('Unknown')
    merged['country'] = merged['country'].fillna('Unknown')
    merged['date_added'] = merged['date_added'].fillna('Unknown')
    merged['rating'] = merged['rating'].fillna('Not Rated')
    merged['duration'] = merged['duration'].fillna('Unknown')
    merged['description'] = merged['description'].fillna('')
    merged['release_year'] = pd.to_numeric(merged['release_year'], errors='coerce').fillna(2000).astype(int)
    merged['type'] = merged['type'].fillna('Movie')
    merged['listed_in'] = merged['listed_in'].apply(normalize_genre)
    sentiments = merged['description'].apply(compute_sentiment)
    merged['sentiment_score'] = sentiments.apply(lambda x: x[0])
    merged['sentiment_label'] = sentiments.apply(lambda x: x[1])
    merged['duration_minutes'] = merged['duration'].apply(extract_duration_minutes)
    merged['engagement_score'] = (
        merged['sentiment_score'] * 40 +
        np.clip(merged['duration_minutes'] / 200 * 30, 0, 30) +
        np.clip((merged['release_year'] - 1990) / 35 * 30, 0, 30)
    ).round(2)
    merged['engagement_score'] = merged['engagement_score'].clip(0, 100)
    def predict_label(row):
        score = row['engagement_score']
        if score >= 65:
            return 'Hit'
        elif score >= 40:
            return 'Average'
        else:
            return 'Flop'
    merged['prediction_label'] = merged.apply(predict_label, axis=1)
    print(f"Total rows after cleaning: {len(merged)}")
    output_path = os.path.join(base, 'cleaned_dataset.csv')
    merged.to_csv(output_path, index=False)
    print(f"Saved cleaned dataset to {output_path}")
    return merged

def get_cleaned_df():
    cleaned_path = os.path.join(SCRIPT_DIR, 'cleaned_dataset.csv')
    if os.path.exists(cleaned_path):
        return pd.read_csv(cleaned_path, on_bad_lines='skip')
    return load_and_merge_datasets()

def get_stats():
    df = get_cleaned_df()
    return {
        'total': int(len(df)),
        'netflix': int((df['platform'] == 'Netflix').sum()),
        'amazon': int((df['platform'] == 'Amazon Prime').sum()),
        'disney': int((df['platform'] == 'Disney+').sum()),
        'movies': int((df['type'] == 'Movie').sum()),
        'tv_shows': int((df['type'] == 'TV Show').sum()),
        'hits': int((df['prediction_label'] == 'Hit').sum()),
        'average': int((df['prediction_label'] == 'Average').sum()),
        'flops': int((df['prediction_label'] == 'Flop').sum()),
        'positive_sentiment': int((df['sentiment_label'] == 'Positive').sum()),
        'neutral_sentiment': int((df['sentiment_label'] == 'Neutral').sum()),
        'negative_sentiment': int((df['sentiment_label'] == 'Negative').sum()),
    }

if __name__ == '__main__':
    load_and_merge_datasets()
