import os
import pickle
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# Import custom collaborative filtering models
from collaborative import FunkSVD, CustomKNNUser, CustomKNNItem

# Paths
MOVIES_PATH = 'dataset/movies.csv'
RATINGS_PATH = 'dataset/ratings.csv'
MODEL_DIR = 'model'
PLOT_DIR = 'model/evaluation_plots'

def preprocess_content_data(movies_df):
    """
    Handle missing values and combine genres, descriptions, and keywords 
    into a single string for content representation.
    """
    print("Preprocessing content metadata...")
    # Fill missing values
    movies_df['genres'] = movies_df['genres'].fillna('')
    movies_df['description'] = movies_df['description'].fillna('')
    movies_df['keywords'] = movies_df['keywords'].fillna('')
    
    # Combine fields
    # Replace "|" in genres with spaces
    genre_space = movies_df['genres'].str.replace('|', ' ', regex=False)
    combined = genre_space + ' ' + movies_df['description'] + ' ' + movies_df['keywords']
    
    # Lowercase & clean text
    movies_df['combined_features'] = combined.str.lower().str.strip()
    
    # Check for duplicates
    duplicates_count = movies_df.duplicated(subset=['title']).sum()
    if duplicates_count > 0:
        print(f"Removing {duplicates_count} duplicate movies...")
        movies_df = movies_df.drop_duplicates(subset=['title'])
        
    return movies_df

def train_content_models(movies_df):
    """Build and save content-based vectorizers and similarity matrices."""
    print("Training Content-Based Models...")
    
    # 1. TF-IDF Representation
    tfidf = TfidfVectorizer(stop_words='english', min_df=1)
    tfidf_matrix = tfidf.fit_transform(movies_df['combined_features'])
    tfidf_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    # 2. Count Vectorizer Representation (Alternative)
    count_vec = CountVectorizer(stop_words='english', min_df=1)
    count_matrix = count_vec.fit_transform(movies_df['combined_features'])
    count_sim = cosine_similarity(count_matrix, count_matrix)
    
    # Save TF-IDF Vectorizer and similarity matrix
    with open(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(tfidf, f)
    with open(os.path.join(MODEL_DIR, 'tfidf_sim.pkl'), 'wb') as f:
        pickle.dump(tfidf_sim, f)
        
    # Save Count Vectorizer and similarity matrix
    with open(os.path.join(MODEL_DIR, 'count_vectorizer.pkl'), 'wb') as f:
        pickle.dump(count_vec, f)
    with open(os.path.join(MODEL_DIR, 'count_sim.pkl'), 'wb') as f:
        pickle.dump(count_sim, f)
        
    print(f"Content-based similarity matrices saved to {MODEL_DIR}")
    return tfidf_sim, count_sim

def calculate_metrics(model, test_df):
    """Calculate RMSE and MAE for a given custom model."""
    y_true = test_df['rating'].values
    y_pred = []
    for _, row in test_df.iterrows():
        pred = model.predict(row['userId'], row['movieId'])
        y_pred.append(pred)
    y_pred = np.array(y_pred)
    
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    return rmse, mae

def train_collaborative_models(ratings_df):
    """
    Train Custom SVD, User-Based KNN, and Item-Based KNN.
    Evaluate them on a 80-20 train-test split, then retrain on the full dataset.
    """
    print("Training Collaborative Filtering Models...")
    
    # 1. Evaluate models using Train-Test Split (80% train, 20% test)
    train_df, test_df = train_test_split(ratings_df, test_size=0.2, random_state=42)
    
    print("\n--- Model Evaluation (80/20 Split) ---")
    
    # A. Matrix Factorization (SVD)
    print("Fitting SVD model...")
    svd_eval = FunkSVD(n_factors=15, n_epochs=30, random_state=42)
    svd_eval.fit(train_df)
    rmse_svd, mae_svd = calculate_metrics(svd_eval, test_df)
    print(f"SVD RMSE: {rmse_svd:.4f}, MAE: {mae_svd:.4f}")
    
    # B. User-Based Collaborative Filtering (KNN)
    print("Fitting User-Based KNN model...")
    knn_user_eval = CustomKNNUser(k=15)
    knn_user_eval.fit(train_df)
    rmse_user, mae_user = calculate_metrics(knn_user_eval, test_df)
    print(f"User KNN RMSE: {rmse_user:.4f}, MAE: {mae_user:.4f}")
    
    # C. Item-Based Collaborative Filtering (KNN)
    print("Fitting Item-Based KNN model...")
    knn_item_eval = CustomKNNItem(k=15)
    knn_item_eval.fit(train_df)
    rmse_item, mae_item = calculate_metrics(knn_item_eval, test_df)
    print(f"Item KNN RMSE: {rmse_item:.4f}, MAE: {mae_item:.4f}")
    
    # Save evaluation results
    metrics = {
        "SVD": {"RMSE": float(rmse_svd), "MAE": float(mae_svd)},
        "User-KNN": {"RMSE": float(rmse_user), "MAE": float(mae_user)},
        "Item-KNN": {"RMSE": float(rmse_item), "MAE": float(mae_item)}
    }
    
    with open(os.path.join(MODEL_DIR, 'evaluation_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Generate evaluation plots
    generate_evaluation_plots(metrics)
    
    # 2. Retrain final models on the FULL dataset for maximum accuracy in recommendations
    print("\nRetraining final models on the entire dataset...")
    
    svd_final = FunkSVD(n_factors=15, n_epochs=30, random_state=42)
    svd_final.fit(ratings_df)
    
    knn_user_final = CustomKNNUser(k=15)
    knn_user_final.fit(ratings_df)
    
    knn_item_final = CustomKNNItem(k=15)
    knn_item_final.fit(ratings_df)
    
    # Save the models
    with open(os.path.join(MODEL_DIR, 'svd_model.pkl'), 'wb') as f:
        pickle.dump(svd_final, f)
    with open(os.path.join(MODEL_DIR, 'knn_user_model.pkl'), 'wb') as f:
        pickle.dump(knn_user_final, f)
    with open(os.path.join(MODEL_DIR, 'knn_item_model.pkl'), 'wb') as f:
        pickle.dump(knn_item_final, f)
        
    print(f"Collaborative filtering models retrained and saved to {MODEL_DIR}")

def generate_evaluation_plots(metrics):
    """Create and save comparative bar plots for RMSE and MAE."""
    print("Generating performance evaluation charts...")
    os.makedirs(PLOT_DIR, exist_ok=True)
    
    models = list(metrics.keys())
    rmse_vals = [metrics[m]["RMSE"] for m in models]
    mae_vals = [metrics[m]["MAE"] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    # Create plot
    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, rmse_vals, width, label='RMSE', color='#4f46e5')
    rects2 = ax.bar(x + width/2, mae_vals, width, label='MAE', color='#10b981')
    
    ax.set_ylabel('Error Score')
    ax.set_title('Recommendation Performance Evaluation (Lower is Better)')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
            
    autolabel(rects1)
    autolabel(rects2)
    
    fig.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'model_comparison.png'), dpi=300)
    plt.close()
    print(f"Saved performance charts to {PLOT_DIR}/model_comparison.png")

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Load dataset
    print(f"Loading datasets from dataset/ directory...")
    if not os.path.exists(MOVIES_PATH) or not os.path.exists(RATINGS_PATH):
        raise FileNotFoundError("Dataset files missing. Please run generate_dataset.py first.")
        
    movies_df = pd.read_csv(MOVIES_PATH)
    ratings_df = pd.read_csv(RATINGS_PATH)
    
    # Content-based preparation
    movies_df = preprocess_content_data(movies_df)
    train_content_models(movies_df)
    
    # Collaborative filtering preparation
    train_collaborative_models(ratings_df)
    
    print("\nTraining completed successfully! Ready for recommendations.")

if __name__ == "__main__":
    main()
