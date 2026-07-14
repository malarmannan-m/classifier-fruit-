import os
import shutil
from flask import Flask, request, jsonify, render_template, send_from_directory
import pandas as pd

# Import recommendation engine functions
from recommend import (
    recommend_content_based,
    recommend_item_collaborative,
    recommend_user_collaborative,
    recommend_by_genre,
    load_data_and_models
)

app = Flask(__name__)
app.config['STATIC_PLOTS_DIR'] = 'static/plots'
os.makedirs(app.config['STATIC_PLOTS_DIR'], exist_ok=True)

def copy_evaluation_plots():
    """Copy the trained comparison plots to Flask's static directory."""
    src = 'model/evaluation_plots/model_comparison.png'
    dest = os.path.join(app.config['STATIC_PLOTS_DIR'], 'model_comparison.png')
    if os.path.exists(src):
        try:
            shutil.copy(src, dest)
            print("Copied evaluation plot to static directory.")
        except Exception as e:
            print(f"Error copying plot: {e}")

@app.route('/')
def index():
    # Refresh plots and check system status
    copy_evaluation_plots()
    
    # Load movies for dropdown/autocomplete selection
    try:
        movies_df, ratings_df, artifacts = load_data_and_models()
        movies_list = movies_df[['movieId', 'title', 'genres']].to_dict(orient='records')
        
        # Get evaluation metrics from JSON
        metrics = {}
        metrics_path = 'model/evaluation_metrics.json'
        if os.path.exists(metrics_path):
            import json
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
                
        system_ready = len(artifacts) > 0
        total_users = int(ratings_df['userId'].nunique())
        total_ratings = int(len(ratings_df))
    except Exception as e:
        print(f"System not fully initialized: {e}")
        movies_list = []
        metrics = {}
        system_ready = False
        total_users = 0
        total_ratings = 0
        
    has_comparison = os.path.exists(os.path.join(app.config['STATIC_PLOTS_DIR'], 'model_comparison.png'))
    return render_template(
        'index.html',
        movies=movies_list,
        metrics=metrics,
        system_ready=system_ready,
        total_users=total_users,
        total_ratings=total_ratings,
        has_comparison=has_comparison
    )

@app.route('/api/movies', methods=['GET'])
def get_movies():
    """Endpoint for retrieval of all available movies."""
    try:
        movies_df, _, _ = load_data_and_models()
        movies_list = movies_df[['movieId', 'title', 'genres']].to_dict(orient='records')
        return jsonify({"success": True, "movies": movies_list})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/recommend/content', methods=['GET'])
def api_content_recommend():
    """Content-Based Filtering API."""
    movie = request.args.get('movie', '')
    method = request.args.get('method', 'tfidf') # tfidf or count
    limit = int(request.args.get('limit', 5))
    
    if not movie:
        return jsonify({"success": False, "error": "Movie parameter is required"}), 400
        
    try:
        results = recommend_content_based(movie, top_n=limit, method=method)
        if "error" in results:
            return jsonify({"success": False, "error": results["error"]}), 404
        return jsonify({"success": True, "data": results})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/recommend/item-collaborative', methods=['GET'])
def api_item_collab_recommend():
    """Item-Based Collaborative Filtering API."""
    movie = request.args.get('movie', '')
    limit = int(request.args.get('limit', 5))
    
    if not movie:
        return jsonify({"success": False, "error": "Movie parameter is required"}), 400
        
    try:
        results = recommend_item_collaborative(movie, top_n=limit)
        if "error" in results:
            return jsonify({"success": False, "error": results["error"]}), 404
        return jsonify({"success": True, "data": results})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/recommend/user-collaborative', methods=['GET'])
def api_user_collab_recommend():
    """User-Based Collaborative Filtering (SVD/KNN) API."""
    user_id_str = request.args.get('userId', '')
    method = request.args.get('method', 'svd') # svd or knn
    limit = int(request.args.get('limit', 5))
    
    if not user_id_str:
        return jsonify({"success": False, "error": "userId parameter is required"}), 400
        
    try:
        user_id = int(user_id_str)
        results = recommend_user_collaborative(user_id, top_n=limit, method=method)
        if "error" in results:
            return jsonify({"success": False, "error": results["error"]}), 404
        return jsonify({"success": True, "data": results})
    except ValueError:
        return jsonify({"success": False, "error": "userId must be a valid integer"}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/recommend/genre', methods=['GET'])
def api_genre_recommend():
    """Genre-Based Popularity Filtering API."""
    genre = request.args.get('genre', '')
    limit = int(request.args.get('limit', 5))
    
    if not genre:
        return jsonify({"success": False, "error": "Genre parameter is required"}), 400
        
    try:
        results = recommend_by_genre(genre, top_n=limit)
        if "error" in results:
            return jsonify({"success": False, "error": results["error"]}), 404
        return jsonify({"success": True, "data": results})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == '__main__':
    # Initial prep of plots
    copy_evaluation_plots()
    
    print("\nStarting Movie Recommendation Web App on http://127.0.0.1:5000/")
    app.run(debug=True, port=5000)
