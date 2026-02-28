import pandas as pd
import numpy as np
import os
import joblib
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

def extract_features(df):
    features = pd.DataFrame()
    features['release_year'] = pd.to_numeric(df['release_year'], errors='coerce').fillna(2000)
    import re
    def get_dur(d):
        if pd.isna(d): return 90
        m = re.search(r'(\d+)\s*min', str(d))
        if m: return int(m.group(1))
        m = re.search(r'(\d+)\s*[Ss]eason', str(d))
        if m: return int(m.group(1)) * 600
        return 90
    features['duration_minutes'] = df['duration'].apply(get_dur)
    features['sentiment_score'] = df['sentiment_score'].fillna(0.5)
    features['description_len'] = df['description'].fillna('').apply(len)
    features['is_movie'] = (df['type'] == 'Movie').astype(int)
    platform_map = {'Netflix': 0, 'Amazon Prime': 1, 'Disney+': 2}
    features['platform_id'] = df['platform'].map(platform_map).fillna(0)
    features['has_director'] = (df['director'].fillna('Unknown') != 'Unknown').astype(int)
    features['has_cast'] = (df['cast'].fillna('Unknown') != 'Unknown').astype(int)
    features['cast_count'] = df['cast'].fillna('').apply(lambda x: len(x.split(',')) if x else 0)
    def year_bucket(y):
        if y >= 2020: return 4
        elif y >= 2015: return 3
        elif y >= 2010: return 2
        elif y >= 2000: return 1
        else: return 0
    features['year_bucket'] = features['release_year'].apply(year_bucket)
    rating_map = {'G': 0,'TV-G': 0,'PG': 1,'TV-PG': 1,'TV-Y': 0,'TV-Y7': 1,
                  'PG-13': 2,'TV-14': 2,'R': 3,'TV-MA': 3,'NC-17': 4,'18+': 3,'16+': 2,'13+': 2,'ALL': 1}
    features['rating_num'] = df['rating'].map(rating_map).fillna(2)
    return features

def train_prediction_model():
    from preprocessing.preprocess import get_cleaned_df
    df = get_cleaned_df()
    df = df.dropna(subset=['prediction_label'])
    X = extract_features(df)
    label_enc = LabelEncoder()
    y = label_enc.fit_transform(df['prediction_label'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, y_pred_rf)
    print(f"Random Forest Accuracy: {rf_acc:.4f}")
    best_model = rf
    best_acc = rf_acc
    if HAS_XGB:
        xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='mlogloss', verbosity=0)
        xgb.fit(X_train, y_train)
        y_pred_xgb = xgb.predict(X_test)
        xgb_acc = accuracy_score(y_test, y_pred_xgb)
        print(f"XGBoost Accuracy: {xgb_acc:.4f}")
        if xgb_acc > best_acc:
            best_model = xgb
            best_acc = xgb_acc
    feat_imp = dict(zip(X.columns, best_model.feature_importances_))
    print("Feature Importances:", feat_imp)
    joblib.dump({'model': best_model, 'label_enc': label_enc, 'feature_names': list(X.columns), 'feature_importances': feat_imp, 'accuracy': best_acc}, 
                os.path.join(MODELS_DIR, 'prediction_model.pkl'))
    print(f"Prediction model saved. Best accuracy: {best_acc:.4f}")
    return best_model, label_enc, best_acc

def load_prediction_model():
    model_path = os.path.join(MODELS_DIR, 'prediction_model.pkl')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    print("Training prediction model...")
    train_prediction_model()
    return joblib.load(model_path)

def predict_content(content_info):
    data = load_prediction_model()
    model = data['model']
    label_enc = data['label_enc']
    df_row = pd.DataFrame([content_info])
    X = extract_features(df_row)
    proba = model.predict_proba(X)[0]
    pred_idx = np.argmax(proba)
    pred_label = label_enc.inverse_transform([pred_idx])[0]
    confidence = float(np.max(proba))
    all_proba = {label_enc.inverse_transform([i])[0]: float(p) for i, p in enumerate(proba)}
    return {
        'label': pred_label,
        'confidence': round(confidence, 3),
        'probabilities': all_proba,
        'feature_importances': data.get('feature_importances', {}),
        'accuracy': data.get('accuracy', 0)
    }

def get_feature_importances():
    data = load_prediction_model()
    return data.get('feature_importances', {})

if __name__ == '__main__':
    train_prediction_model()
