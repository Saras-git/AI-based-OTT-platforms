import os
import sys
import json
import hashlib
import functools
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)
app.secret_key = 'ott_secret_key_change_in_production_2024'

# ---- In-memory user store (replace with MySQL in production) ----
USERS = {
    'admin': {'password': generate_password_hash('Admin@123'), 'role': 'admin', 'email': 'admin@ott.com'},
    'owner': {'password': generate_password_hash('Owner@123'), 'role': 'ott_owner', 'email': 'owner@ott.com'},
    'user1': {'password': generate_password_hash('User@123'), 'role': 'user', 'email': 'user@ott.com'},
}

# Load dataset lazily
_df = None
_stats = None

def get_df():
    global _df
    if _df is None:
        from preprocessing.preprocess import get_cleaned_df
        _df = get_cleaned_df()
    return _df

def get_stats():
    global _stats
    if _stats is None:
        from preprocessing.preprocess import get_stats
        _stats = get_stats()
    return _stats

def login_required(f):
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        if 'username' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def role_required(*roles):
    def decorator(f):
        @functools.wraps(f)
        def decorated(*args, **kwargs):
            if 'username' not in session:
                return redirect(url_for('login'))
            if session.get('role') not in roles:
                flash('Access denied. Insufficient permissions.', 'danger')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated
    return decorator

# ===================== AUTH ROUTES =====================

@app.route('/')
def index():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = USERS.get(username)
        if user and check_password_hash(user['password'], password):
            session['username'] = username
            session['role'] = user['role']
            session['email'] = user['email']
            flash(f'Welcome back, {username}! 🎬', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials. Try admin/Admin@123', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        role = request.form.get('role', 'user')
        if username in USERS:
            flash('Username already exists.', 'danger')
        elif len(password) < 6:
            flash('Password must be at least 6 characters.', 'danger')
        else:
            USERS[username] = {
                'password': generate_password_hash(password),
                'role': role,
                'email': email
            }
            flash('Account created! Please log in.', 'success')
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

# ===================== MAIN PAGES =====================

@app.route('/dashboard')
@login_required
def dashboard():
    stats = get_stats()
    df = get_df()
    # Genre distribution
    genres = []
    for g in df['listed_in'].dropna():
        genres.extend([x.strip() for x in str(g).split(',')])
    from collections import Counter
    genre_counts = Counter(genres).most_common(10)
    # Year trend
    year_data = df.groupby('release_year').size().reset_index(name='count')
    year_data = year_data[year_data['release_year'] >= 2000].tail(22)
    # Platform counts
    plat_data = df.groupby('platform').size().to_dict()
    return render_template('dashboard.html',
        stats=stats,
        genre_labels=json.dumps([g[0] for g in genre_counts]),
        genre_values=json.dumps([g[1] for g in genre_counts]),
        year_labels=json.dumps(year_data['release_year'].tolist()),
        year_values=json.dumps(year_data['count'].tolist()),
        plat_data=json.dumps(plat_data)
    )

@app.route('/search')
@login_required
def search():
    query = request.args.get('q', '').strip()
    genre = request.args.get('genre', '')
    platform = request.args.get('platform', '')
    page = int(request.args.get('page', 1))
    per_page = 12
    df = get_df()
    filtered = df.copy()
    if query:
        filtered = filtered[filtered['title'].str.contains(query, case=False, na=False)]
    if genre:
        filtered = filtered[filtered['listed_in'].str.contains(genre, case=False, na=False)]
    if platform:
        filtered = filtered[filtered['platform'] == platform]
    total = len(filtered)
    start = (page - 1) * per_page
    end = start + per_page
    results = filtered.iloc[start:end]
    # All genres for filter
    all_genres = []
    for g in df['listed_in'].dropna():
        all_genres.extend([x.strip() for x in str(g).split(',')])
    from collections import Counter
    top_genres = [g for g, _ in Counter(all_genres).most_common(20)]
    results_list = results.fillna('').to_dict('records')
    total_pages = (total + per_page - 1) // per_page
    return render_template('search.html',
        results=results_list,
        query=query, genre=genre, platform=platform,
        total=total, page=page, total_pages=total_pages,
        top_genres=top_genres
    )

@app.route('/recommendations')
@login_required
def recommendations():
    title = request.args.get('title', 'Squid Game')
    recs = []
    if title:
        try:
            from ml.recommendation import get_recommendations
            recs = get_recommendations(title, n=6)
        except Exception as e:
            flash(f'Recommendation engine error: {str(e)}', 'warning')
    df = get_df()
    sample_titles = df['title'].dropna().sample(min(20, len(df))).tolist()
    return render_template('recommendations.html', recs=recs, title=title, sample_titles=sample_titles)

@app.route('/predictions')
@login_required
def predictions():
    df = get_df()
    hit_df = df[df['prediction_label'] == 'Hit'].head(10)
    flop_df = df[df['prediction_label'] == 'Flop'].head(10)
    avg_df = df[df['prediction_label'] == 'Average'].head(10)
    pred_counts = df['prediction_label'].value_counts().to_dict()
    platform_pred = {}
    for plat in ['Netflix', 'Amazon Prime', 'Disney+']:
        sub = df[df['platform'] == plat]['prediction_label'].value_counts().to_dict()
        platform_pred[plat] = sub
    try:
        feat_imp = {}
        from ml.prediction import get_feature_importances
        feat_imp = get_feature_importances()
    except:
        feat_imp = {}
    return render_template('predictions.html',
        hits=hit_df.fillna('').to_dict('records'),
        flops=flop_df.fillna('').to_dict('records'),
        averages=avg_df.fillna('').to_dict('records'),
        pred_counts=json.dumps(pred_counts),
        platform_pred=json.dumps(platform_pred),
        feat_imp=json.dumps({k: round(float(v), 4) for k, v in feat_imp.items()}) if feat_imp else '{}'
    )

@app.route('/insights')
@login_required
def insights():
    df = get_df()
    sent_counts = df['sentiment_label'].value_counts().to_dict()
    plat_sent = {}
    for plat in ['Netflix', 'Amazon Prime', 'Disney+']:
        sub = df[df['platform'] == plat]['sentiment_label'].value_counts().to_dict()
        plat_sent[plat] = sub
    avg_sentiment = {}
    for plat in ['Netflix', 'Amazon Prime', 'Disney+']:
        sub = df[df['platform'] == plat]['sentiment_score'].mean()
        avg_sentiment[plat] = round(float(sub), 3)
    type_counts = df['type'].value_counts().to_dict()
    top_countries = df['country'].fillna('Unknown').apply(lambda x: x.split(',')[0].strip()).value_counts().head(10).to_dict()
    return render_template('insights.html',
        sent_counts=json.dumps(sent_counts),
        plat_sent=json.dumps(plat_sent),
        avg_sentiment=json.dumps(avg_sentiment),
        type_counts=json.dumps(type_counts),
        top_countries=json.dumps(top_countries)
    )

@app.route('/comparisons')
@login_required
def comparisons():
    df = get_df()
    plat_stats = {}
    for plat in ['Netflix', 'Amazon Prime', 'Disney+']:
        sub = df[df['platform'] == plat]
        plat_stats[plat] = {
            'total': int(len(sub)),
            'movies': int((sub['type'] == 'Movie').sum()),
            'tv_shows': int((sub['type'] == 'TV Show').sum()),
            'hits': int((sub['prediction_label'] == 'Hit').sum()),
            'avg_engagement': round(float(sub['engagement_score'].mean()), 1),
            'avg_sentiment': round(float(sub['sentiment_score'].mean()), 3),
        }
    genres_by_platform = {}
    for plat in ['Netflix', 'Amazon Prime', 'Disney+']:
        sub = df[df['platform'] == plat]
        genres = []
        for g in sub['listed_in'].dropna():
            genres.extend([x.strip() for x in str(g).split(',')])
        from collections import Counter
        genres_by_platform[plat] = dict(Counter(genres).most_common(6))
    return render_template('comparisons.html',
        plat_stats=json.dumps(plat_stats),
        genres_by_platform=json.dumps(genres_by_platform)
    )

@app.route('/chatbot')
@login_required
def chatbot():
    return render_template('chatbot.html')

@app.route('/api/chat', methods=['POST'])
@login_required
def api_chat():
    data = request.json
    message = data.get('message', '').strip()
    if not message:
        return jsonify({'response': 'Please enter a message.'})
    try:
        from ml.chatbot import chatbot_response
        response = chatbot_response(message)
    except Exception as e:
        response = f"I encountered an error: {str(e)}. Please try again!"
    return jsonify({'response': response})

@app.route('/about')
@login_required
def about():
    return render_template('about.html')

@app.route('/contact')
@login_required
def contact():
    return render_template('contact.html')

# ===================== ADMIN PANEL =====================

@app.route('/admin')
@login_required
@role_required('admin')
def admin_panel():
    stats = get_stats()
    return render_template('admin.html', users=USERS, stats=stats)

@app.route('/admin/delete_user/<username>', methods=['POST'])
@login_required
@role_required('admin')
def delete_user(username):
    if username == session['username']:
        flash('Cannot delete your own account.', 'danger')
    elif username in USERS:
        del USERS[username]
        flash(f'User {username} deleted.', 'success')
    return redirect(url_for('admin_panel'))

@app.route('/admin/toggle_role/<username>', methods=['POST'])
@login_required
@role_required('admin')
def toggle_role(username):
    if username in USERS:
        roles = ['user', 'ott_owner', 'admin']
        curr = USERS[username]['role']
        idx = roles.index(curr)
        USERS[username]['role'] = roles[(idx + 1) % len(roles)]
        flash(f'Role updated for {username}.', 'success')
    return redirect(url_for('admin_panel'))

# ===================== OTT OWNER PANEL =====================

@app.route('/owner')
@login_required
@role_required('admin', 'ott_owner')
def owner_panel():
    stats = get_stats()
    df = get_df()
    engagement_by_plat = df.groupby('platform')['engagement_score'].mean().round(2).to_dict()
    return render_template('owner.html', stats=stats, engagement=json.dumps(engagement_by_plat))

@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    data = request.json
    try:
        from ml.prediction import predict_content
        result = predict_content(data)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sentiment', methods=['POST'])
@login_required
def api_sentiment():
    data = request.json
    text = data.get('text', '')
    try:
        from ml.sentiment import predict_sentiment
        label, score = predict_sentiment(text)
        return jsonify({'label': label, 'score': score})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats')
@login_required
def api_stats():
    return jsonify(get_stats())

@app.route('/api/content/<int:idx>')
@login_required
def api_content_detail(idx):
    df = get_df()
    if idx < 0 or idx >= len(df):
        return jsonify({'error': 'Not found'}), 404
    row = df.iloc[idx].fillna('').to_dict()
    return jsonify(row)

if __name__ == '__main__':
    print("Starting OTT Platform...")
    print("Run 'python train_models.py' first if models aren't trained.")
    app.run(debug=True, host='0.0.0.0', port=5000)
