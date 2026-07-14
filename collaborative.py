import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class FunkSVD:
    """
    Custom Matrix Factorization model (Funk SVD) trained via Stochastic Gradient Descent.
    Predicts rating as: r_hat = global_mean + b_u + b_i + p_u . q_i
    """
    def __init__(self, n_factors=15, lr=0.005, reg=0.02, n_epochs=30, random_state=42):
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.global_mean = 0
        self.user_to_idx = {}
        self.movie_to_idx = {}
        self.idx_to_user = {}
        self.idx_to_movie = {}
        self.b_u = None
        self.b_i = None
        self.P = None
        self.Q = None
        
    def fit(self, ratings_df):
        # Compute global mean rating
        self.global_mean = ratings_df['rating'].mean()
        
        # Create user and movie index mappings
        self.user_to_idx = {uid: idx for idx, uid in enumerate(ratings_df['userId'].unique())}
        self.movie_to_idx = {mid: idx for idx, mid in enumerate(ratings_df['movieId'].unique())}
        
        self.idx_to_user = {idx: uid for uid, idx in self.user_to_idx.items()}
        self.idx_to_movie = {idx: mid for mid, idx in self.movie_to_idx.items()}
        
        n_users = len(self.user_to_idx)
        n_items = len(self.movie_to_idx)
        
        # Initialize biases
        self.b_u = np.zeros(n_users)
        self.b_i = np.zeros(n_items)
        
        # Initialize latent factor matrices P (users) and Q (items)
        rng = np.random.default_rng(self.random_state)
        self.P = rng.normal(0, 0.1, (n_users, self.n_factors))
        self.Q = rng.normal(0, 0.1, (n_items, self.n_factors))
        
        # Map userIds and movieIds in dataframe
        u_indices = ratings_df['userId'].map(self.user_to_idx).values
        i_indices = ratings_df['movieId'].map(self.movie_to_idx).values
        ratings = ratings_df['rating'].values
        
        # Stochastic Gradient Descent (SGD)
        for epoch in range(self.n_epochs):
            indices = np.arange(len(ratings))
            rng.shuffle(indices)
            
            for idx in indices:
                u = u_indices[idx]
                i = i_indices[idx]
                r = ratings[idx]
                
                # Predict rating
                pred = self.global_mean + self.b_u[u] + self.b_i[i] + np.dot(self.P[u], self.Q[i])
                err = r - pred
                
                # Update biases
                self.b_u[u] += self.lr * (err - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (err - self.reg * self.b_i[i])
                
                # Update latent factors
                p_u_old = self.P[u].copy()
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * p_u_old - self.reg * self.Q[i])
                
        return self
        
    def predict(self, user_id, movie_id):
        u_known = user_id in self.user_to_idx
        i_known = movie_id in self.movie_to_idx
        
        if u_known and i_known:
            u = self.user_to_idx[user_id]
            i = self.movie_to_idx[movie_id]
            pred = self.global_mean + self.b_u[u] + self.b_i[i] + np.dot(self.P[u], self.Q[i])
        elif u_known:
            # Cold item: use user bias
            u = self.user_to_idx[user_id]
            pred = self.global_mean + self.b_u[u]
        elif i_known:
            # Cold user: use item bias
            i = self.movie_to_idx[movie_id]
            pred = self.global_mean + self.b_i[i]
        else:
            # Both unknown
            pred = self.global_mean
            
        # Bound predictions to rating range
        return max(1.0, min(5.0, pred))


class CustomKNNUser:
    """
    User-Based Collaborative Filtering (KNN with Means) from scratch.
    Normalizes rating data by mean-centering user ratings to adjust for user rating scale bias.
    """
    def __init__(self, k=15):
        self.k = k
        self.global_mean = 0
        self.user_means = {}
        self.user_item_matrix = None
        self.mean_centered = None
        self.user_sim_df = None
        self.ratings_df = None
        
    def fit(self, ratings_df):
        self.ratings_df = ratings_df.copy()
        self.global_mean = ratings_df['rating'].mean()
        
        # User averages
        self.user_means = ratings_df.groupby('userId')['rating'].mean().to_dict()
        
        # Create User-Item matrix
        self.user_item_matrix = ratings_df.pivot(index='userId', columns='movieId', values='rating')
        
        # Center the user ratings around their means to avoid scale bias
        # For users with all NaN, set to 0. Subtract mean of each user.
        self.mean_centered = self.user_item_matrix.apply(lambda row: row - row.mean(), axis=1).fillna(0)
        
        # Compute user similarity using Cosine Similarity on centered rating profiles
        sim_matrix = cosine_similarity(self.mean_centered)
        self.user_sim_df = pd.DataFrame(
            sim_matrix,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )
        return self
        
    def predict(self, user_id, movie_id):
        if user_id not in self.user_item_matrix.index:
            # Unseen user: average movie rating
            movie_ratings = self.ratings_df[self.ratings_df['movieId'] == movie_id]['rating']
            return movie_ratings.mean() if len(movie_ratings) > 0 else self.global_mean
            
        if movie_id not in self.user_item_matrix.columns:
            # Unseen movie: user's average rating
            return self.user_means.get(user_id, self.global_mean)
            
        # If user has already rated it, return it
        actual = self.user_item_matrix.loc[user_id, movie_id]
        if not np.isnan(actual):
            return actual
            
        # Get users who rated the movie
        other_users = self.ratings_df[self.ratings_df['movieId'] == movie_id]['userId'].unique()
        if len(other_users) == 0:
            return self.user_means[user_id]
            
        # Get similarities between the target user and other users who rated this movie
        similarities = self.user_sim_df.loc[user_id, other_users]
        
        # Filter neighbors with positive similarity and sort
        neighbors = similarities[similarities > 0].sort_values(ascending=False).head(self.k)
        
        if len(neighbors) == 0:
            return self.user_means[user_id]
            
        # Calculate weighted deviation
        deviations = []
        sim_sum = 0
        for other_uid, sim in neighbors.items():
            rating = self.user_item_matrix.loc[other_uid, movie_id]
            mean_rating = self.user_means[other_uid]
            deviations.append(sim * (rating - mean_rating))
            sim_sum += abs(sim)
            
        if sim_sum == 0:
            return self.user_means[user_id]
            
        predicted_rating = self.user_means[user_id] + sum(deviations) / sim_sum
        return max(1.0, min(5.0, predicted_rating))


class CustomKNNItem:
    """
    Item-Based Collaborative Filtering (KNN) from scratch.
    Calculates similarity between items based on rating vectors.
    """
    def __init__(self, k=15):
        self.k = k
        self.global_mean = 0
        self.item_means = {}
        self.user_item_matrix = None
        self.item_sim_df = None
        self.ratings_df = None
        
    def fit(self, ratings_df):
        self.ratings_df = ratings_df.copy()
        self.global_mean = ratings_df['rating'].mean()
        
        # Item averages
        self.item_means = ratings_df.groupby('movieId')['rating'].mean().to_dict()
        
        # User-Item pivot matrix
        self.user_item_matrix = ratings_df.pivot(index='userId', columns='movieId', values='rating')
        
        # Compute item similarity matrix (movies as columns)
        # Unrated movies are filled with 0 (neutral/unrated) for dot product
        item_vectors = self.user_item_matrix.fillna(0).T
        sim_matrix = cosine_similarity(item_vectors)
        
        self.item_sim_df = pd.DataFrame(
            sim_matrix,
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns
        )
        return self
        
    def predict(self, user_id, movie_id):
        if movie_id not in self.user_item_matrix.columns:
            # Unseen movie: user's average rating
            user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]['rating']
            return user_ratings.mean() if len(user_ratings) > 0 else self.global_mean
            
        if user_id not in self.user_item_matrix.index:
            # Unseen user: movie's average rating
            return self.item_means.get(movie_id, self.global_mean)
            
        # If user has already rated it, return it
        actual = self.user_item_matrix.loc[user_id, movie_id]
        if not np.isnan(actual):
            return actual
            
        # Get movies that the user has rated
        user_rated_movies = self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'].unique()
        if len(user_rated_movies) == 0:
            return self.item_means[movie_id]
            
        # Get similarities between the target movie and other movies rated by the user
        similarities = self.item_sim_df.loc[movie_id, user_rated_movies]
        
        # Get positive similarity neighbors
        neighbors = similarities[similarities > 0].sort_values(ascending=False).head(self.k)
        
        if len(neighbors) == 0:
            return self.item_means[movie_id]
            
        # Compute weighted rating prediction
        weighted_ratings = []
        sim_sum = 0
        for sim_mid, sim in neighbors.items():
            rating = self.user_item_matrix.loc[user_id, sim_mid]
            weighted_ratings.append(sim * rating)
            sim_sum += abs(sim)
            
        if sim_sum == 0:
            return self.item_means[movie_id]
            
        predicted_rating = sum(weighted_ratings) / sim_sum
        return max(1.0, min(5.0, predicted_rating))
