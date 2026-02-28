# OTTIQ — AI-Driven Global OTT Content Analysis Platform

## Quick Start

### 1. Install Dependencies
```bash
pip install flask pandas numpy scikit-learn xgboost nltk joblib werkzeug
```

### 2. Train ML Models (one-time)
```bash
python train_models.py
```

### 3. Run the App
```bash
python app.py
```
Open http://localhost:5000 in your browser.

---

## Demo Credentials

| Role       | Username | Password   |
|------------|----------|------------|
| Admin      | admin    | Admin@123  |
| OTT Owner  | owner    | Owner@123  |
| User       | user1    | User@123   |

---

## Features

- **Authentication** — Login/Register with role-based access (Admin, OTT Owner, User)
- **Dashboard** — Real-time charts: genre distribution, yearly trends, platform comparison, hit/flop ratio
- **Search** — Filter by genre, platform, with animated content cards showing sentiment and prediction badges
- **Recommendations** — AI-powered content-based filtering using cosine similarity
- **Predictions** — Random Forest + XGBoost hit/flop predictor with live form
- **Insights** — Sentiment analysis (live analyzer + charts), country distribution
- **Comparisons** — Side-by-side platform analytics
- **Chatbot** — Context-aware AI assistant using dataset knowledge
- **Admin Panel** — User management, role toggling, platform stats
- **OTT Owner Panel** — Engagement metrics, model status

---

## ML Models

| Model | Algorithm | Accuracy |
|-------|-----------|----------|
| Sentiment Analysis | TF-IDF + Logistic Regression | ~84% |
| Hit Prediction | Random Forest + XGBoost | ~97% |
| Recommendations | TF-IDF + Cosine Similarity | Content-based |

---

## Project Structure

```
ott_platform/
├── app.py                  # Main Flask application
├── train_models.py         # ML training pipeline
├── requirements.txt        
├── README.md
├── preprocessing/
│   ├── preprocess.py       # Data cleaning & merging
│   ├── netflix_titles.csv
│   ├── amazon_prime_titles.csv
│   ├── disney_plus_titles.csv
│   └── cleaned_dataset.csv (generated)
├── ml/
│   ├── sentiment.py        # Sentiment analysis
│   ├── prediction.py       # Hit/flop prediction
│   ├── recommendation.py   # Content recommendations
│   └── chatbot.py          # AI chatbot
├── models/                 # Saved ML models
├── templates/              # Jinja2 HTML templates
│   ├── base.html
│   ├── login.html / register.html
│   ├── dashboard.html
│   ├── search.html
│   ├── recommendations.html
│   ├── predictions.html
│   ├── insights.html
│   ├── comparisons.html
│   ├── chatbot.html
│   ├── admin.html
│   ├── owner.html
│   ├── about.html
│   └── contact.html
├── static/
│   ├── css/main.css        # Full dark theme with gradients
│   └── js/main.js          # Charts, chatbot, animations
└── database/
    └── schema.sql          # MySQL schema
```

---

## MySQL Setup (Optional)
```sql
mysql -u root -p < database/schema.sql
```
Then update `app.py` to use SQLAlchemy with MySQL instead of the in-memory user store.
