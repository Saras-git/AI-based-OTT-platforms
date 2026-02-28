"""
Run this script once to train all ML models and preprocess data.
Usage: python train_models.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("="*60)
print("OTT Platform - ML Training Pipeline")
print("="*60)

print("\n[1/4] Preprocessing and merging datasets...")
from preprocessing.preprocess import load_and_merge_datasets
df = load_and_merge_datasets()
print(f"Dataset ready: {len(df)} records")

print("\n[2/4] Training Sentiment Analysis Model...")
from ml.sentiment import train_sentiment_model
model, acc = train_sentiment_model()
print(f"Sentiment model trained. Accuracy: {acc:.4f}")

print("\n[3/4] Training Hit/Flop Prediction Model...")
from ml.prediction import train_prediction_model
best_model, label_enc, best_acc = train_prediction_model()
print(f"Prediction model trained. Accuracy: {best_acc:.4f}")

print("\n[4/4] Building Recommendation Engine...")
from ml.recommendation import build_recommendation_engine
build_recommendation_engine()
print("Recommendation engine built.")

print("\n" + "="*60)
print("All models trained successfully!")
print("You can now run: python app.py")
print("="*60)
