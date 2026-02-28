import os
import sys
import re
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_df = None

def get_df():
    global _df
    if _df is None:
        from preprocessing.preprocess import get_cleaned_df
        _df = get_cleaned_df()
    return _df

def chatbot_response(user_message):
    df = get_df()
    msg = user_message.lower().strip()

    greetings = ['hello', 'hi', 'hey', 'good morning', 'good evening', 'howdy']
    if any(msg.startswith(g) for g in greetings):
        return "Hello! 👋 I'm your OTT Content Assistant. I can help you find movies and shows, tell you about genres, platforms, ratings, and more. What are you looking for today?"

    if 'how many' in msg and 'total' in msg:
        return f"Our platform has a combined catalog of {len(df):,} titles across Netflix, Amazon Prime, and Disney+! 🎬"

    for platform in ['netflix', 'amazon prime', 'amazon', 'disney']:
        if platform in msg and ('how many' in msg or 'count' in msg or 'total' in msg or 'number' in msg):
            p_map = {'netflix': 'Netflix', 'amazon prime': 'Amazon Prime', 'amazon': 'Amazon Prime', 'disney': 'Disney+'}
            p = p_map[platform]
            count = int((df['platform'] == p).sum())
            return f"{p} has {count:,} titles in our catalog! 📺"

    if 'top' in msg and 'genre' in msg:
        genres = []
        for g_list in df['listed_in'].dropna():
            genres.extend([g.strip() for g in str(g_list).split(',')])
        from collections import Counter
        top = Counter(genres).most_common(5)
        result = "🎭 Top 5 Genres across all platforms:\n"
        for i, (g, c) in enumerate(top, 1):
            result += f"{i}. {g} ({c:,} titles)\n"
        return result.strip()

    if 'hit' in msg and ('how many' in msg or 'count' in msg):
        hits = int((df['prediction_label'] == 'Hit').sum())
        return f"Our AI predicts {hits:,} titles as 'Hit' content across all platforms! 🏆"

    if 'recommend' in msg or 'suggest' in msg or 'similar' in msg:
        title_match = re.search(r'(?:like|similar to|recommend|suggest)\s+(.+?)(?:\?|$)', msg)
        if title_match:
            title = title_match.group(1).strip()
            from ml.recommendation import get_recommendations
            recs = get_recommendations(title, n=3)
            if recs:
                result = f"🎬 Based on '{title.title()}', you might enjoy:\n"
                for r in recs:
                    result += f"• {r['title']} ({r['platform']}) - {r['prediction_label']}\n"
                return result.strip()
            else:
                return f"I couldn't find '{title}' in our database. Try searching by exact title!"
        return "Sure! Tell me a show or movie you like and I'll find similar titles. Example: 'recommend something like Squid Game'"

    for platform in ['netflix', 'amazon prime', 'disney']:
        if platform in msg and ('best' in msg or 'top' in msg or 'popular' in msg):
            p_map = {'netflix': 'Netflix', 'amazon prime': 'Amazon Prime', 'disney': 'Disney+'}
            p = p_map[platform]
            hits = df[(df['platform'] == p) & (df['prediction_label'] == 'Hit')].head(5)
            result = f"🏆 Top content on {p}:\n"
            for _, row in hits.iterrows():
                result += f"• {row['title']} ({row['type']}) - {row['listed_in'][:30]}\n"
            return result.strip()

    genre_match = re.search(r'(drama|comedy|action|thriller|horror|documentary|animation|family|romance|sci-fi|crime|reality)', msg)
    if genre_match:
        genre = genre_match.group(1).title()
        subset = df[df['listed_in'].str.contains(genre, case=False, na=False)]
        hits = subset[subset['prediction_label'] == 'Hit'].head(5)
        if not hits.empty:
            result = f"🎬 Top {genre} content:\n"
            for _, row in hits.iterrows():
                result += f"• {row['title']} ({row['platform']})\n"
            return result.strip()
        return f"I found {len(subset)} {genre} titles. Try searching in the Search section for more!"

    if 'sentiment' in msg or 'positive' in msg or 'negative' in msg:
        pos = int((df['sentiment_label'] == 'Positive').sum())
        neg = int((df['sentiment_label'] == 'Negative').sum())
        neu = int((df['sentiment_label'] == 'Neutral').sum())
        return f"📊 Sentiment Analysis across all content:\n✅ Positive: {pos:,}\n⚪ Neutral: {neu:,}\n❌ Negative: {neg:,}"

    if 'movie' in msg and ('how many' in msg or 'count' in msg):
        movies = int((df['type'] == 'Movie').sum())
        return f"There are {movies:,} movies in our platform catalog! 🎥"

    if 'tv show' in msg or 'series' in msg or ('show' in msg and 'how many' in msg):
        shows = int((df['type'] == 'TV Show').sum())
        return f"There are {shows:,} TV Shows in our platform catalog! 📺"

    title_keywords = re.findall(r'"([^"]+)"', msg)
    if not title_keywords:
        title_keywords = re.findall(r"'([^']+)'", msg)
    if title_keywords:
        t = title_keywords[0]
        matches = df[df['title'].str.lower().str.contains(t.lower(), na=False)]
        if not matches.empty:
            row = matches.iloc[0]
            return (f"🎬 Found: **{row['title']}**\n"
                    f"Platform: {row['platform']}\n"
                    f"Type: {row['type']}\n"
                    f"Genre: {row['listed_in'][:60]}\n"
                    f"Rating: {row['rating']}\n"
                    f"Prediction: {row['prediction_label']}\n"
                    f"Sentiment: {row['sentiment_label']} ({row['sentiment_score']})")
        return f"I couldn't find '{t}' in our database. Try the Search page for advanced filtering!"

    fallbacks = [
        "I can help you with content recommendations, genre stats, platform comparisons, and more! Try asking: 'recommend something like Breaking Bad' or 'top horror movies on Netflix'",
        "Not sure what you're looking for? Try: 'What are the top genres?' or 'How many hits are on Amazon Prime?'",
        "I'm your OTT Assistant! Ask me about movies, shows, genres, platforms, or get personalized recommendations 🎬"
    ]
    return random.choice(fallbacks)

if __name__ == '__main__':
    print(chatbot_response("Hello"))
    print(chatbot_response("recommend something like Squid Game"))
    print(chatbot_response("top genres"))
