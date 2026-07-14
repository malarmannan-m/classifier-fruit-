import os
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import difflib

# Import custom collaborative filtering models
from collaborative import FunkSVD, CustomKNNUser, CustomKNNItem

# Paths to data and models
MOVIES_PATH = 'dataset/movies.csv'
RATINGS_PATH = 'dataset/ratings.csv'
MODEL_DIR = 'model'

def get_closest_title(title, titles_list):
    """Find the closest match for a movie title in the dataset."""
    title_lower = title.lower().strip()
    list_lower = [t.lower().strip() for t in titles_list]
    
    matches = difflib.get_close_matches(title_lower, list_lower, n=1, cutoff=0.4)
    if matches:
        matched_idx = list_lower.index(matches[0])
        return titles_list[matched_idx]
    
    # Fallback to simple substring match
    for original_title in titles_list:
        if title_lower in original_title.lower():
            return original_title
            
    return None

def load_data_and_models():
    """Load the movies, ratings, and trained models."""
    if not os.path.exists(MOVIES_PATH) or not os.path.exists(RATINGS_PATH):
        raise FileNotFoundError("Dataset files not found. Please run generate_dataset.py first.")
        
    movies_df = pd.read_csv(MOVIES_PATH)
    ratings_df = pd.read_csv(RATINGS_PATH)
    
    # Load serialized model artifacts if they exist
    artifacts = {}
    
    try:
        # Load TF-IDF components
        with open(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'), 'rb') as f:
            artifacts['tfidf_vectorizer'] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'tfidf_sim.pkl'), 'rb') as f:
            artifacts['tfidf_sim'] = pickle.load(f)
            
        # Load Count Vectorizer components
        with open(os.path.join(MODEL_DIR, 'count_vectorizer.pkl'), 'rb') as f:
            artifacts['count_vectorizer'] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'count_sim.pkl'), 'rb') as f:
            artifacts['count_sim'] = pickle.load(f)
            
        # Load SVD Collaborative Filter
        with open(os.path.join(MODEL_DIR, 'svd_model.pkl'), 'rb') as f:
            artifacts['svd_model'] = pickle.load(f)
            
        # Load KNN models
        with open(os.path.join(MODEL_DIR, 'knn_user_model.pkl'), 'rb') as f:
            artifacts['knn_user'] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'knn_item_model.pkl'), 'rb') as f:
            artifacts['knn_item'] = pickle.load(f)
            
    except FileNotFoundError:
        print("Warning: Trained model files not found in model/ directory. Run train.py to train the models.")
        
    return movies_df, ratings_df, artifacts

# ==========================================
# 1. Content-Based Recommendation System
# ==========================================
def recommend_content_based(movie_title, top_n=5, method='tfidf'):
    """
    Suggests movies similar to the input movie based on genres, descriptions, and keywords.
    Uses TF-IDF or Count Vectorizer with Cosine Similarity.
    """
    movies_df, _, artifacts = load_data_and_models()
    
    # Check if models are loaded
    sim_matrix_key = 'tfidf_sim' if method == 'tfidf' else 'count_sim'
    if sim_matrix_key not in artifacts:
        # If model artifacts are missing, compute them on the fly
        print(f"Computing {method} similarity on the fly...")
        movies_df['combined_features'] = (
            movies_df['genres'].str.replace('|', ' ', regex=False) + ' ' + 
            movies_df['description'] + ' ' + 
            movies_df['keywords']
        )
        movies_df['combined_features'] = movies_df['combined_features'].fillna('').str.lower()
        
        if method == 'tfidf':
            vectorizer = TfidfVectorizer(stop_words='english')
            feature_matrix = vectorizer.fit_transform(movies_df['combined_features'])
        else:
            vectorizer = CountVectorizer(stop_words='english')
            feature_matrix = vectorizer.fit_transform(movies_df['combined_features'])
            
        sim_matrix = cosine_similarity(feature_matrix, feature_matrix)
    else:
        sim_matrix = artifacts[sim_matrix_key]
        
    # Match the movie title
    titles_list = movies_df['title'].tolist()
    matched_title = get_closest_title(movie_title, titles_list)
    
    if not matched_title:
        return {"error": f"Movie '{movie_title}' not found in the dataset.", "recommendations": []}
        
    # Get movie index
    idx = movies_df[movies_df['title'] == matched_title].index[0]
    
    # Get pairwise similarity scores of all movies with that movie
    sim_scores = list(enumerate(sim_matrix[idx]))
    
    # Sort the movies based on the similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get the scores of the top_n similar movies (excluding the movie itself)
    recommended_indices = []
    recommended_scores = []
    
    for i, score in sim_scores:
        if i != idx: # exclude input movie
            recommended_indices.append(i)
            recommended_scores.append(score)
            if len(recommended_indices) == top_n:
                break
                
    # Get recommended movies details
    recommended_movies = movies_df.iloc[recommended_indices].copy()
    recommended_movies['similarity_score'] = recommended_scores
    
    results = []
    for _, row in recommended_movies.iterrows():
        results.append({
            "movieId": int(row['movieId']),
            "title": row['title'],
            "genres": row['genres'],
            "score": round(float(row['similarity_score']), 4)
        })
        
    return {
        "query_movie": matched_title,
        "method": f"Content-Based ({method.upper()})",
        "recommendations": results
    }

# ==========================================
# 2. Collaborative Filtering (Item-Based similarity)
# ==========================================
def recommend_item_collaborative(movie_title, top_n=5):
    """
    Suggests movies similar to the input movie based on ratings patterns (Item-Based CF).
    Uses rating vectors cosine similarity computed by CustomKNNItem.
    """
    movies_df, ratings_df, artifacts = load_data_and_models()
    
    # Match title
    titles_list = movies_df['title'].tolist()
    matched_title = get_closest_title(movie_title, titles_list)
    
    if not matched_title:
        return {"error": f"Movie '{movie_title}' not found in the dataset.", "recommendations": []}
        
    movie_id = movies_df[movies_df['title'] == matched_title]['movieId'].values[0]
    
    # Use saved KNN Item model if available
    if 'knn_item' in artifacts:
        knn_model = artifacts['knn_item']
        
        if movie_id in knn_model.item_sim_df.index:
            # Find similarity values for this movie, exclude self
            sim_series = knn_model.item_sim_df[movie_id].drop(labels=[movie_id], errors='ignore').sort_values(ascending=False)
            top_indices = sim_series.head(top_n)
            
            results = []
            for m_id, sim_score in top_indices.items():
                m_info = movies_df[movies_df['movieId'] == m_id].iloc[0]
                results.append({
                    "movieId": int(m_id),
                    "title": m_info['title'],
                    "genres": m_info['genres'],
                    "score": round(float(sim_score), 4)
                })
                
            return {
                "query_movie": matched_title,
                "method": "Item-Based Collaborative Filtering (KNN)",
                "recommendations": results
            }
            
    # Fallback: compute on the fly if model not saved
    print("Computing Item-Based similarity on the fly...")
    pivot_matrix = ratings_df.pivot(index='movieId', columns='userId', values='rating').fillna(0)
    
    if movie_id not in pivot_matrix.index:
        return {"error": f"No ratings recorded for movie '{matched_title}'. Cannot perform collaborative filtering.", "recommendations": []}
        
    item_sim = cosine_similarity(pivot_matrix)
    item_sim_df = pd.DataFrame(item_sim, index=pivot_matrix.index, columns=pivot_matrix.index)
    
    sim_series = item_sim_df[movie_id].drop(labels=[movie_id], errors='ignore').sort_values(ascending=False)
    top_indices = sim_series.head(top_n)
    
    results = []
    for m_id, sim_score in top_indices.items():
        m_info = movies_df[movies_df['movieId'] == m_id].iloc[0]
        results.append({
            "movieId": int(m_id),
            "title": m_info['title'],
            "genres": m_info['genres'],
            "score": round(float(sim_score), 4)
        })
        
    return {
        "query_movie": matched_title,
        "method": "Item-Based Collaborative Filtering (On-the-Fly Cosine)",
        "recommendations": results
    }

# ==========================================
# 3. Collaborative Filtering (User-Based predictions)
# ==========================================
def recommend_user_collaborative(user_id, top_n=5, method='svd'):
    """
    Suggests movies to a specific user using Matrix Factorization (SVD) or User-Based KNN.
    Predicts ratings for movies the user hasn't rated yet, then suggests the highest predicted ratings.
    """
    movies_df, ratings_df, artifacts = load_data_and_models()
    
    # Cast user_id to int in case it's a string
    try:
        user_id = int(user_id)
    except ValueError:
        return {"error": "User ID must be a numeric integer.", "recommendations": []}
        
    if user_id not in ratings_df['userId'].unique():
        # User not found (Cold start), return popular movies
        movie_stats = ratings_df.groupby('movieId').agg(
            avg_rating=('rating', 'mean'),
            count_rating=('rating', 'count')
        ).reset_index()
        
        popular_movies = movie_stats[movie_stats['count_rating'] >= 5].sort_values(by='avg_rating', ascending=False).head(top_n)
        
        results = []
        for _, row in popular_movies.iterrows():
            m_info = movies_df[movies_df['movieId'] == row['movieId']].iloc[0]
            results.append({
                "movieId": int(row['movieId']),
                "title": m_info['title'],
                "genres": m_info['genres'],
                "score": round(float(row['avg_rating']), 2)
            })
            
        return {
            "query_user": int(user_id),
            "method": "Popularity-Based (User Cold Start)",
            "recommendations": results
        }
        
    # Get movies already rated by the user
    user_rated_movies = ratings_df[ratings_df['userId'] == user_id]['movieId'].unique()
    all_movies = movies_df['movieId'].unique()
    movies_to_predict = [m for m in all_movies if m not in user_rated_movies]
    
    predictions = []
    
    if method == 'svd' and 'svd_model' in artifacts:
        model = artifacts['svd_model']
        model_name = "User-Based Collaborative Filtering (SVD)"
    elif method == 'knn' and 'knn_user' in artifacts:
        model = artifacts['knn_user']
        model_name = "User-Based Collaborative Filtering (KNN)"
    else:
        # Fallback if specific trained model missing: compute simple rating projection
        print(f"Trained model '{method}' not found. Using simple mean offset projection...")
        global_mean = ratings_df['rating'].mean()
        user_mean = ratings_df[ratings_df['userId'] == user_id]['rating'].mean()
        user_offset = user_mean - global_mean
        
        for m_id in movies_to_predict:
            item_ratings = ratings_df[ratings_df['movieId'] == m_id]['rating']
            item_mean = item_ratings.mean() if len(item_ratings) > 0 else global_mean
            predicted_rating = max(1.0, min(5.0, item_mean + user_offset))
            predictions.append((m_id, predicted_rating))
            
        model = None
        model_name = "User-Based Collaborative (Fallback Mean-Offset)"
        
    if model is not None:
        for m_id in movies_to_predict:
            pred_rating = model.predict(user_id, m_id)
            predictions.append((m_id, pred_rating))
            
    # Sort predictions in descending order of predicted ratings
    predictions = sorted(predictions, key=lambda x: x[1], reverse=True)[:top_n]
    
    results = []
    for m_id, pred_rating in predictions:
        m_info = movies_df[movies_df['movieId'] == m_id].iloc[0]
        results.append({
            "movieId": int(m_id),
            "title": m_info['title'],
            "genres": m_info['genres'],
            "score": round(float(pred_rating), 2)
        })
        
    return {
        "query_user": int(user_id),
        "method": model_name,
        "recommendations": results
    }

# ==========================================
# 4. Genre-Based Recommendation (Cold Start / Filter)
# ==========================================
def recommend_by_genre(genre_name, top_n=5):
    """
    Returns top rated movies of a specific genre.
    Used for cold start or when a preferred genre is entered.
    """
    movies_df, ratings_df, _ = load_data_and_models()
    
    # Find matching movies for the genre (case-insensitive check)
    movies_df['genre_lower'] = movies_df['genres'].str.lower()
    matching_movies = movies_df[movies_df['genre_lower'].str.contains(genre_name.lower().strip())]
    
    if len(matching_movies) == 0:
        # Try fuzzy match on genres
        all_genres = set()
        for gs in movies_df['genres'].str.split('|'):
            for g in gs:
                all_genres.add(g.lower())
                
        matches = difflib.get_close_matches(genre_name.lower().strip(), list(all_genres), n=1, cutoff=0.5)
        if matches:
            matched_genre = matches[0]
            matching_movies = movies_df[movies_df['genre_lower'].str.contains(matched_genre)]
        else:
            return {"error": f"Genre '{genre_name}' not found.", "recommendations": []}
            
    # Calculate average ratings and counts for these movies
    movie_ratings = ratings_df.groupby('movieId').agg(
        avg_rating=('rating', 'mean'),
        rating_count=('rating', 'count')
    ).reset_index()
    
    # Merge with matching movies
    genre_movies = pd.merge(matching_movies, movie_ratings, on='movieId', how='left')
    genre_movies['avg_rating'] = genre_movies['avg_rating'].fillna(3.0)
    genre_movies['rating_count'] = genre_movies['rating_count'].fillna(0)
    
    # Bayesian average rating score to smooth out low-count outliers
    global_mean = ratings_df['rating'].mean()
    m = 2
    genre_movies['weighted_score'] = (
        (genre_movies['rating_count'] * genre_movies['avg_rating'] + m * global_mean) / 
        (genre_movies['rating_count'] + m)
    )
    
    top_genre_movies = genre_movies.sort_values(by='weighted_score', ascending=False).head(top_n)
    
    results = []
    for _, row in top_genre_movies.iterrows():
        results.append({
            "movieId": int(row['movieId']),
            "title": row['title'],
            "genres": row['genres'],
            "score": round(float(row['weighted_score']), 2)
        })
        
    return {
        "query_genre": genre_name,
        "method": "Genre-Based Popularity Ranking",
        "recommendations": results
    }

if __name__ == "__main__":
    # Test Content-Based recommendation
    print("\nTesting Content-Based Recommendations for 'Avatar':")
    res_cb = recommend_content_based("Avatar", top_n=5, method='tfidf')
    if "error" in res_cb:
        print(res_cb["error"])
    else:
        print(f"Query: {res_cb['query_movie']}")
        for idx, rec in enumerate(res_cb['recommendations'], 1):
            print(f"{idx}. {rec['title']} (Similarity: {rec['score']}, Genres: {rec['genres']})")
            
    # Test Collaborative Item-Based recommendation
    print("\nTesting Collaborative Item-Based Recommendations for 'Avatar':")
    res_cf_item = recommend_item_collaborative("Avatar", top_n=5)
    if "error" in res_cf_item:
        print(res_cf_item["error"])
    else:
        print(f"Query: {res_cf_item['query_movie']}")
        for idx, rec in enumerate(res_cf_item['recommendations'], 1):
            print(f"{idx}. {rec['title']} (Similarity/Pattern Match: {rec['score']}, Genres: {rec['genres']})")
            
    # Test User-Based SVD recommendation
    print("\nTesting Collaborative User-Based SVD Recommendations for User 1:")
    res_cf_user_svd = recommend_user_collaborative(1, top_n=5, method='svd')
    if "error" in res_cf_user_svd:
        print(res_cf_user_svd["error"])
    else:
        print(f"User ID: {res_cf_user_svd['query_user']}")
        for idx, rec in enumerate(res_cf_user_svd['recommendations'], 1):
            print(f"{idx}. {rec['title']} (Predicted Rating: {rec['score']}, Genres: {rec['genres']})")

    # Test User-Based KNN recommendation
    print("\nTesting Collaborative User-Based KNN Recommendations for User 1:")
    res_cf_user_knn = recommend_user_collaborative(1, top_n=5, method='knn')
    if "error" in res_cf_user_knn:
        print(res_cf_user_knn["error"])
    else:
        print(f"User ID: {res_cf_user_knn['query_user']}")
        for idx, rec in enumerate(res_cf_user_knn['recommendations'], 1):
            print(f"{idx}. {rec['title']} (Predicted Rating: {rec['score']}, Genres: {rec['genres']})")
